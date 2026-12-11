"""
Process-wide inference runtime: the loaded models, the seed data window, the grid and the
timeline artifacts, plus the helpers that resolve a request to the model and data it needs.

Held in one place so that every route reads the same objects. Route modules stay free of
state and never import each other.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from functools import lru_cache

import torch
from fastapi import HTTPException
from sqlalchemy.orm import Session

from core import settings
from db.crud import ModelCRUD
from db.session import SessionLocal
from services.domains import DOMAIN_ERA5, DOMAIN_OCEAN, normalize_domain
from services.era5_window_manager import manager
from services.graph import grid_spacing_deg
from services.inference import (
    DEVICE,
    FIELDS_ZARR_PATH,
    PRESET_MODELS,
    get_available_pred_timestamps,
    get_era5_step_inputs,
    load_grid,
    load_model,
    preload_era5_tensors,
)

logger = logging.getLogger(__name__)

DEFAULT_MODEL_ID = "1"

# Single source of truth in services/ocean.py: the window manager builds the ocean cache on
# that device, and the tensors it holds must match the ones built per request.
from services.ocean import OCEAN_DEVICE, VRAM_LIMIT_MIB  # noqa: E402

# Hard ceiling on VRAM, matching the `vram: "16384"` request in helm/values.yaml.
#
# The cluster shares GPUs by VRAM reservation rather than handing out whole cards, so the
# request is a promise to other tenants, not something the driver enforces -- nothing stops a
# process from allocating past it. set_per_process_memory_fraction makes it real: allocations
# beyond the cap raise torch.cuda.OutOfMemoryError, which is a normal catchable exception, so
# an oversized attribution returns a 500 instead of eating into somebody else's share.


# Ocean attribution is a backward pass over a 3.4M-edge graph, which retains every layer's
# activations: an estimated 9-30 GB, against ~0.4 GB for ERA5. On CUDA an over-allocation
# raises a catchable OutOfMemoryError and only that request fails. On CPU the kernel SIGKILLs
# the process instead, so a shared deployment loses every in-flight request and the API is down
# for the ~2 minutes the pod needs to restart.
#
# Enabled by default: on a workstation that trade-off belongs to whoever is running it, and
# defaulting to off would make the feature impossible to develop locally. Set
# OCEAN_ATTRIBUTION=0 on a deployment that cannot absorb the restart.
OCEAN_ATTRIBUTION_ENABLED: bool = settings.OCEAN_ATTRIBUTION_ENABLED




@dataclass
class RuntimeState:
    """Mutable runtime objects. One instance, `state`, filled by initialize_inference_runtime."""

    model_cache: dict[str, torch.nn.Module] = field(default_factory=dict)  # preset keys + DB model IDs
    model_cache_lock: threading.Lock = field(default_factory=threading.Lock)
    active_model_key: str = "graphcast"            # preset reported by /model_info
    era5_cache: dict | None = None
    grid: dict | None = None
    timelines: dict[str, dict] = field(default_factory=dict)   # model id -> timeline dict


state = RuntimeState()


def _cap_vram() -> None:
    """Apply VRAM_LIMIT_MIB to every visible CUDA device. No-op without CUDA."""
    if not torch.cuda.is_available():
        return
    for i in range(torch.cuda.device_count()):
        total_mib = torch.cuda.get_device_properties(i).total_memory / (1024 ** 2)
        # A card smaller than the cap needs no restriction; fraction > 1 is rejected anyway.
        fraction = min(1.0, VRAM_LIMIT_MIB / total_mib)
        torch.cuda.set_per_process_memory_fraction(fraction, device=i)
        logger.info(
            "[vram] device %d: %.0f MiB total, capped at %.0f MiB (fraction %.3f)",
            i, total_mib, min(VRAM_LIMIT_MIB, total_mib), fraction,
        )


def _warmup_torchscript() -> None:
    """One forward pass at startup so the first user-triggered IG request doesn't pay
    TorchScript JIT-compile cost (~1–2 s on first call). Failure here must never block
    the server from coming up — explainability is not required for the rest of the API."""
    if state.era5_cache is None:
        return
    try:
        model = state.model_cache.get(DEFAULT_MODEL_ID)
        if model is None:
            return
        timestamps = get_available_pred_timestamps(state.era5_cache, as_str=True)
        if not timestamps:
            return
        prev, prev_prev, forcing = get_era5_step_inputs(state.era5_cache, timestamps[0], DEVICE)
        with torch.no_grad():
            model(prev, prev_prev, forcing)
    except Exception as e:
        print(f"[warmup] TorchScript warmup skipped: {e}")


def _resolve_model_record(db: Session, model_id: str | None):
    requested = model_id or DEFAULT_MODEL_ID
    model_record = ModelCRUD.get(db, requested)
    if model_record is None and model_id is None:
        all_models = ModelCRUD.list_all(db)
        if all_models:
            model_record = all_models[0]
    if model_record is None:
        raise HTTPException(status_code=404, detail=f"Model '{requested}' not found")
    return model_record


def _window_for_model(db: Session, model_id: str | None):
    """
    The active window for a model's domain, building the domain if needed.

    Used by the endpoints that only advertise which timestamps are selectable -- they need
    the right domain's timestamps but not its model, so they skip the model load that
    get_explain_context does.
    """
    model_record = _resolve_model_record(db, model_id)
    domain = _model_domain(model_record)
    try:
        manager.ensure_domain(domain)
        return manager.get_current_window(domain)
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"No '{domain}' window available: {e}")


@lru_cache(maxsize=1)
def _era5_grid_spacing() -> float:
    """
    Spacing of the ERA5 inference grid, from the same helper the graph endpoint uses.

    Cached: `state.grid` is loaded once at startup and never changes, and the computation sorts
    every latitude. Falls back to the 1.5 deg ERA5 step if the grid is unavailable, so a
    missing grid file degrades cell sizing rather than failing the request.
    """
    if state.grid is None:
        return 1.5
    gll = torch.stack([
        torch.as_tensor(state.grid["lat"], dtype=torch.float32),
        torch.as_tensor(state.grid["lon"], dtype=torch.float32),
    ], dim=1)
    return grid_spacing_deg(gll)


def _device_for(domain: str) -> str:
    """Device a domain's tensors and model live on. They must agree, or TorchScript fails
    deep inside with 'Passed CPU tensor to MPS op'."""
    return OCEAN_DEVICE if domain == DOMAIN_OCEAN else DEVICE


def _attribution_available(domain: str) -> bool:
    """Whether attribution is offered for a domain. ERA5 is always fine -- two orders of
    magnitude smaller, and it ran on CPU for the whole project. Ocean follows
    OCEAN_ATTRIBUTION; see the note there for why it is a deployment decision."""
    return True if domain != DOMAIN_OCEAN else OCEAN_ATTRIBUTION_ENABLED


def _model_domain(model_record) -> str:
    """The domain a model record routes to, validated."""
    try:
        return normalize_domain(getattr(model_record, "domain", None))
    except ValueError as e:
        raise HTTPException(status_code=500, detail=str(e))


def _get_or_load_model(model_record) -> torch.nn.Module:
    model_id = str(model_record.model_id)
    with state.model_cache_lock:
        cached = state.model_cache.get(model_id)
    if cached is not None:
        return cached

    domain = _model_domain(model_record)
    try:
        if domain == DOMAIN_OCEAN:
            # The SeaCast export takes a fourth atmosphere argument; load_ocean_model wraps
            # it so it presents the 3-argument signature the rest of the backend calls.
            # Going through load_model here yields a bare ScriptModule that fails at call
            # time with "forward() is missing value for argument 'a'".
            # CPU, not DEVICE: one pass over 675,219 nodes overruns Apple MPS's cap.
            from services.ocean import load_ocean_model  # noqa: PLC0415

            loaded = load_ocean_model(model_record.model_path, device=OCEAN_DEVICE)
        else:
            loaded = load_model(path=model_record.model_path, device=DEVICE)
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load model '{model_id}': {e}")

    with state.model_cache_lock:
        state.model_cache[model_id] = loaded
    return loaded


def get_runtime_for_request(db: Session, model_id: str | None) -> tuple[str, torch.nn.Module, dict]:
    _check_ready()
    # When no explicit model_id is given and a preset is active, use the preset
    # directly — bypassing the DB
    # lookup entirely.  Explicit model_id in the URL always takes precedence and
    # goes through the DB path as before.
    # Presets are ERA5-only (see PRESET_MODELS), so this branch never serves ocean.
    if model_id is None and state.active_model_key in state.model_cache:
        return state.active_model_key, state.model_cache[state.active_model_key], state.era5_cache
    model_record = _resolve_model_record(db, model_id)
    model = _get_or_load_model(model_record)
    return str(model_record.model_id), model, state.era5_cache


def get_explain_context(db: Session, model_id: str | None) -> tuple[str, torch.nn.Module, str, dict]:
    """
    Resolve everything one Explain request needs: (model_key, model, domain, cache).

    Replaces the `manager.is_initialized()` / `manager.get_current_cache()` pair that every
    Explain endpoint used to open with. The order matters and is the reason this exists: the
    domain is a property of the *model*, so the model must be resolved before the manager can
    be asked for the matching data. Checking the manager first -- as the endpoints did --
    can only ever check ERA5.

    The domain is resolved per request rather than held as manager state. The manager is
    process-wide and shared across concurrent requests, so a mutable "active domain" would
    let one caller's model switch redirect another caller's in-flight request to the wrong
    dataset, and both would still return a plausible-looking field.
    """
    _check_ready()

    if model_id is None and state.active_model_key in state.model_cache:
        return state.active_model_key, state.model_cache[state.active_model_key], DOMAIN_ERA5, state.era5_cache

    model_record = _resolve_model_record(db, model_id)
    domain = _model_domain(model_record)
    model = _get_or_load_model(model_record)

    try:
        manager.ensure_domain(domain)
    except Exception as e:
        raise HTTPException(
            status_code=503,
            detail=f"Data for domain '{domain}' could not be loaded: {e}",
        )
    if not manager.is_initialized(domain):
        raise HTTPException(status_code=503, detail=f"No '{domain}' window is loaded")

    cache = manager.get_current_cache(domain)
    # Assert the pairing rather than trusting it. An ocean model fed the ERA5 cache does not
    # fail loudly -- the shapes differ (675,219x28 vs 29,040x83), but the first thing it hits
    # is a timestamp lookup, so it surfaces as "Timestamp not found in loaded ERA5 subset"
    # from a route the user asked about the ocean. That cost an afternoon once; a domain is
    # cheap to check and the failure names the real problem.
    if bool(cache.get("_ocean")) != (domain == DOMAIN_OCEAN):
        raise HTTPException(
            status_code=500,
            detail=(
                f"Domain/cache mismatch: model '{model_record.model_id}' resolves to domain "
                f"'{domain}' but the loaded cache is "
                f"{'ocean' if cache.get('_ocean') else 'ERA5'}. Refusing to run inference."
            ),
        )
    return str(model_record.model_id), model, domain, cache


def initialize_inference_runtime() -> None:
    # TODO: state.era5_cache and state.grid are only consumed by Explain mode.
    # Move both to lazy-on-first-Explain-request once thread-safety is handled.
    # Before anything touches the GPU: the cap only binds allocations made after it is set.
    _cap_vram()
    # Preload all preset models so switching is instant (no reload cost).
    for key, path in PRESET_MODELS.items():
        if path.exists():
            try:
                state.model_cache[key] = load_model(path=path, device=DEVICE)
                print(f"[startup] Loaded preset model '{key}' from {path}")
            except Exception as e:
                print(f"[startup] Failed to load preset model '{key}': {e}")
        else:
            print(f"[startup] Preset model '{key}' not found at {path} — skipping")
    if state.model_cache.get(state.active_model_key) is None:
        try:
            load_model(device=DEVICE)
        except Exception as e:
            print(f"[startup] Default model load skipped: {e}", flush=True)
    # Lazy: this module-global cache is a fallback (warmup, the IG seed path) — every Explain
    # endpoint reads the manager's window, which is itself built lazily. Loading it eagerly
    # materialised the whole seed month up front and pinned ~1.1 GB for the life of the
    # process, which is most of what pushed an ocean forward pass past the container limit.
    # Missing PVC data must not take the process down — /health has to stay up so the
    # pod is Running and the claim can be filled by hand.
    try:
        state.era5_cache = preload_era5_tensors(FIELDS_ZARR_PATH, device=DEVICE, lazy=True)
    except Exception as e:
        print(f"[startup] ERA5 preload skipped: {e}", flush=True)

    # Eager-load default model when available so first explain request is faster.
    try:
        db = SessionLocal()
        try:
            model_record = _resolve_model_record(db, None)
            _get_or_load_model(model_record)
        finally:
            db.close()
    except Exception as e:
        print(f"[startup] Default model warmload skipped: {e}")

    _warmup_torchscript()
    try:
        state.grid = load_grid()
    except FileNotFoundError as e:
        print(f"[startup] Grid file not found — /inference/grid will return 503: {e}")


def _check_ready() -> None:
    if state.era5_cache is None:
        raise HTTPException(status_code=503, detail="Inference runtime not ready")
