"""
Inference execution, and the single import point for everything inference-related.

This module runs the forward pass (run_inference*, with its cache) and picks the compute
device. The rest lives in focused modules and is re-exported here, so code outside the
backend (scripts, notebooks, experiments) keeps importing from `services.inference`:

    services.data_paths         dataset, checkpoint and grid locations
    services.model_loading      TorchScript and Lightning checkpoint loaders
    services.era5_data          ERA5 state/forcing tensors, timestamps, grid
    services.timeline           precomputed timeline artifacts
    services.prediction_errors  per-node errors, prediction fields, colour ranges

DEVICE stays here on purpose. Offline code sets `services.inference.DEVICE = "cpu"` before
running, and the functions that read it must live in this module's namespace to see that.
"""
from __future__ import annotations

import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from core import settings
from services.data_paths import (  # noqa: F401
    _DATA_ROOT,
    _GRAPH_FALLBACKS,
    _GRAPHS_BASE,
    _MODEL_CONFIGS,
    _MODEL_CONFIGS_PATH,
    _MODEL_ROOT,
    _NEURAL_LAM_PATH,
    _PRECOMPUTED_DIR,
    _PROJECT_ROOT,
    FIELDS_ZARR_PATH,
    GRID_LAT_LON_PATH,
    MODEL_PATH,
    PRESET_MODELS,
    STATIC_FILES_PATH,
    TOA_NORM_PATH,
    _load_model_configs,
)
from services.era5_data import (  # noqa: F401
    _ERA5_SLICE_CACHE_MAX,
    _clear_era5_slice_caches,
    _compute_forcing,
    _ensure_constants,
    _load_lazy_window,
    _load_static,
    _load_toa_normalization,
    _stack_state,
    _to_datetime64_ns,
    denormalize,
    get_available_pred_timestamps,
    get_era5_normalized_state,
    get_era5_step_inputs,
    list_era5_timestamps,
    load_grid,
    preload_era5_tensors,
    resolve_pred_idx,
)
from services.model_loading import (  # noqa: F401
    _build_args,
    _detect_model_name,
    _ensure_neural_lam,
    _get,
    _ModelArgs,
    _read_hparams,
    _resolve_graph,
    load_checkpoint,
    load_torchscript,
)
from services.prediction_errors import (  # noqa: F401
    _resolve_component_idx,
    compute_error_range,
    compute_physical_scales,
    compute_prediction_errors,
    get_prediction_field,
    resolve_state_columns,
    state_column_names,
)
from services.timeline import (  # noqa: F401
    BUNDLED_TIMELINE_DIR,
    load_timeline,
    resolve_timeline_path,
)

DEVICE: str = (
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)


# ---------------------------------------------------------------------------
# Unified model loader
# ---------------------------------------------------------------------------

def load_model(path: str | Path | None = None, device: str | None = None) -> torch.nn.Module:
    """
    Load a model from a .pt (TorchScript) or .ckpt (PyTorch Lightning) file.
    Defaults to MODULE_PATH when path is omitted.
    """
    path = Path(path) if path is not None else MODEL_PATH
    device = device or DEVICE
    if path.suffix == ".pt":
        return load_torchscript(path, device=device)
    if path.suffix == ".ckpt":
        return load_checkpoint(path, device=device)
    raise ValueError(f"Unknown model extension '{path.suffix}'. Expected .pt or .ckpt.")


# ---------------------------------------------------------------------------
# Inference caching — keyed on model + pred_time + device
# ---------------------------------------------------------------------------

# Module-level cache for raw inference output. Keyed on
# (model_cache_key, pred_time_str, device),
# value is the normalized prediction tensor (1, N_grid, d_state).
# Bounded by BYTES, not entry count. An ERA5 prediction is (29040, 83) = 9.6 MB, but an
# ocean one is (675219, 28) = 75.6 MB — 8x larger. A 50-entry cap that means 480 MB for
# weather means 3.8 GB for ocean, which on its own exceeds a typical container limit, so
# scrubbing a handful of ocean timestamps would OOM the process. The budget below holds
# either domain to the same footprint; it just stores fewer ocean entries.
# All variable slices and error aggregations (compute_prediction_errors cases 1-4)
# derive from this one cached tensor, so switching variables for the same timestep
# costs zero extra inference.
_INFERENCE_CACHE_MAX_BYTES = settings.INFERENCE_CACHE_MB * 1024 * 1024
_inference_cache: OrderedDict[tuple[str, str, str], torch.Tensor] = OrderedDict()

# Per-key locks so two concurrent requests for the *same* pred_time dedup onto a
# single forward pass, while requests for *different* keys still run fully
# concurrent (a single global lock would serialize unrelated work while still
# looking correct). Guarded by _inference_locks_guard, which is only ever held
# for dict bookkeeping — never across the actual compute.
_inference_locks: dict[tuple[str, str, str], threading.Lock] = {}
_inference_locks_guard = threading.Lock()


def _clear_inference_cache() -> None:
    """Manually clear the inference cache (useful for testing or forced refresh)."""
    global _inference_cache
    _inference_cache.clear()


def run_inference_cached(
    model: torch.nn.Module,
    era5_cache: dict[str, Any],
    pred_time: str | np.datetime64,
    model_cache_key: str = "default",
    device: str | None = None,
) -> torch.Tensor:
    """
    Run inference with caching on pred_time.

    Returns the normalized prediction tensor (1, N_grid, d_state) — shape is consistent
    with run_inference(..., batch_size=1, return_denormalized=False)["prediction_normalized"].

    Cache key: (model_cache_key, str(pred_time), device).
    Cache size: up to 50 entries (~480 MB total).
    When cache is full, oldest entry (FIFO) is evicted.

    Args:
        model:      Loaded GNN.
        era5_cache: Result of preload_era5_tensors.
        pred_time:  Prediction timestamp (ISO string or numpy datetime64).
        device:     Device to run inference on. Defaults to DEVICE.

    Returns:
        Normalized prediction tensor of shape (1, N_grid, d_state) in float32.
    """
    global _inference_cache

    if device is None:
        # The cache records the device its tensors were built on. Prefer that over the global
        # DEVICE, which is ERA5's: on a Mac it is "mps", and an ocean cache is never built
        # there (the graph overruns Apple's allocation cap), so defaulting to it would fail
        # with a device mismatch rather than an obvious error.
        device = era5_cache.get("_device") or DEVICE

    # Normalize pred_time to string for cache key
    pred_time_str = str(pred_time)
    # Include model identity so switching models never returns a stale cached prediction.
    cache_key = (pred_time_str, device, id(model))

    # Check cache. Entries live in RAM (see the store below), so every hit moves to the
    # compute device -- ~70 MB over PCIe, order 10 ms, against a multi-second forward pass.
    if cache_key in _inference_cache:
        return _inference_cache[cache_key].to(device)

    # Acquire (or create) this key's lock so a second concurrent caller for the
    # same pred_time blocks here instead of launching a duplicate forward pass.
    with _inference_locks_guard:
        if cache_key in _inference_cache:
            return _inference_cache[cache_key].to(device)
        lock = _inference_locks.setdefault(cache_key, threading.Lock())

    with lock:
        # Re-check: the lock holder that actually computed it may have already
        # populated the cache while we were waiting.
        if cache_key in _inference_cache:
            return _inference_cache[cache_key].to(device)

        # Cache miss — run inference
        result_dict = run_inference(
            model=model,
            era5_cache=era5_cache,
            pred_time=pred_time_str,
            device=device,
            nearest=False,
            with_grad=False,
            return_denormalized=False,
            batch_size=1,
        )
        pred_norm = result_dict["prediction_normalized"]  # (1, N_grid, d_state)

        with _inference_locks_guard:
            # Cached on CPU: an attribution backward pass allocates ~15 GiB against a 16 GiB
            # VRAM cap, so anything resident on the accelerator between requests comes
            # straight off that margin. Returned tensor stays on its compute device; only the
            # stored copy moves.
            _inference_cache[cache_key] = pred_norm.detach().to("cpu")

            # Evict oldest entries until the cache fits its byte budget. Always keeps at
            # least the entry just inserted, so a single prediction larger than the budget
            # still works rather than being evicted before it can be returned.
            while len(_inference_cache) > 1 and sum(
                t.numel() * t.element_size() for t in _inference_cache.values()
            ) > _INFERENCE_CACHE_MAX_BYTES:
                _inference_cache.popitem(last=False)

            _inference_locks.pop(cache_key, None)

    return pred_norm


# ---------------------------------------------------------------------------
# Run Inference
# ---------------------------------------------------------------------------

def run_inference(
    model: torch.nn.Module,
    era5_cache: dict[str, Any],
    pred_time: str | np.datetime64,
    device: str | None = None,
    nearest: bool = False,
    with_grad: bool = False,
    return_denormalized: bool = False,
    batch_size: int = 1,
) -> dict[str, Any]:
    """
    Unified one-step inference for TorchScript and checkpoint-loaded models.

    Dispatch strategy:
      - TorchScript (.pt): call model(prev, prev_prev, forcing)
      - Checkpoint wrappers (e.g. LightningModule without forward): call
        model.predict_step(prev, prev_prev, forcing)

    Args:
        with_grad:   If True, run under torch.enable_grad() and mark inputs as
                     requiring grad (useful for saliency / IG).
        batch_size:  Repeat the single-timestep input batch_size times along
                     the batch dimension before the forward pass.  The returned
                     prediction_normalized has shape (batch_size, N_grid, d_state).
                     Useful for throughput profiling: the model sees a realistic
                     batch without requiring multiple distinct ERA5 timesteps.
    """
    idx = resolve_pred_idx(
        era5_cache,
        pred_time=pred_time,
        nearest=nearest,
    )

    if era5_cache.get("_ocean"):
        # Ocean caches carry their own step-inputs builder. It returns the same three-tuple,
        # with the day-of-year and atmospheric forcing windows concatenated into one block;
        # the model adapter splits them again. Nothing below this point differs.
        from services.ocean import get_ocean_step_inputs  # noqa: PLC0415

        prev, prev_prev, forcing = get_ocean_step_inputs(
            era5_cache, pred_time=era5_cache["time"][idx], device=device
        )
    else:
        prev, prev_prev, forcing = get_era5_step_inputs(
            era5_cache=era5_cache,
            pred_time=era5_cache["time"][idx],
            device=device,
        )

    if batch_size > 1:
        prev      = prev.expand(batch_size, -1, -1).contiguous()
        prev_prev = prev_prev.expand(batch_size, -1, -1).contiguous()
        forcing   = forcing.expand(batch_size, -1, -1).contiguous()

    if with_grad:
        prev      = prev.requires_grad_(True)
        prev_prev = prev_prev.requires_grad_(True)
        forcing   = forcing.requires_grad_(True)

    model.eval()
    grad_ctx = torch.enable_grad() if with_grad else torch.no_grad()
    with grad_ctx:
        if isinstance(model, torch.jit.ScriptModule):
            out = model(prev, prev_prev, forcing)
        elif hasattr(model, "predict_step"):
            out = model.predict_step(prev, prev_prev, forcing)
        else:
            out = model(prev, prev_prev, forcing)

    pred_norm = out[0] if isinstance(out, tuple) else out

    result = {
        "prediction_normalized": pred_norm,
        "pred_idx": idx,
        "batch_size": batch_size,
    }
    if "time" in era5_cache:
        result["pred_time"] = era5_cache["time"][idx]
    if with_grad:
        result["inputs"] = {
            "prev": prev,
            "prev_prev": prev_prev,
            "forcing": forcing,
        }
    if return_denormalized:
        if era5_cache.get("_ocean"):
            # Ocean constants are 27 features, ERA5's are 83 -- using the wrong ones is a
            # shape error rather than a silent rescale, but only because the counts differ.
            from services.ocean import denormalize as _ocean_denormalize  # noqa: PLC0415

            result["prediction"] = _ocean_denormalize(pred_norm)
        else:
            result["prediction"] = denormalize(pred_norm)

    return result


def run_inference_batch(
    model: torch.nn.Module,
    inputs: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    device: str = DEVICE,
) -> torch.Tensor:
    """
    Run one batched model call over multiple distinct timestep inputs.

    Each element of `inputs` is a (prev, prev_prev, forcing) tuple as returned
    by get_era5_step_inputs for a single timestep — shape (1, N_grid, d_state).
    All tuples are stacked along the batch dimension and passed through the model
    in a single forward call.

    Args:
        model:  Loaded GNN (TorchScript or checkpoint).
        inputs: List of (prev, prev_prev, forcing) tuples, one per timestep.
        device: Device to move tensors to before stacking.

    Returns:
        Tensor of shape (B, N_grid, d_state) — one normalized prediction per input.
    """
    if not inputs:
        raise ValueError("inputs must not be empty")

    prevs     = torch.cat([p.to(device)   for p, _, _ in inputs], dim=0)  # (B, N_grid, d_state)
    prev_prevs = torch.cat([pp.to(device) for _, pp, _ in inputs], dim=0)
    forcings  = torch.cat([f.to(device)   for _, _, f in inputs], dim=0)  # (B, N_grid, 15)

    model.eval()
    with torch.no_grad():
        if isinstance(model, torch.jit.ScriptModule):
            out = model(prevs, prev_prevs, forcings)
        elif hasattr(model, "predict_step"):
            out = model.predict_step(prevs, prev_prevs, forcings)
        else:
            out = model(prevs, prev_prevs, forcings)

    pred = out[0] if isinstance(out, tuple) else out  # (B, N_grid, d_state)
    return pred
