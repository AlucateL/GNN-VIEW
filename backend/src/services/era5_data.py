"""
ERA5 data access: normalized state and forcing tensors, timestamps, the inference grid.
"""
from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from services.data_paths import (
    _DATA_ROOT,
    GRID_LAT_LON_PATH,
    STATIC_FILES_PATH,
    TOA_NORM_PATH,
)
from services.model_loading import _ensure_neural_lam

# ---------------------------------------------------------------------------
# ERA5 data loading
# ---------------------------------------------------------------------------
# Load ERA5 data from a local zarr written by fetch_era5_and_inference.ipynb
# and prepare the normalized (prev_state, prev_prev_state, forcing) tensors
# expected by model.predict_step().
# Normalization stats come from STATIC_FILES_PATH — same source as load_checkpoint().

_nlam_constants = None   # populated lazily by _ensure_constants()


def _ensure_constants():
    global _nlam_constants
    if _nlam_constants is not None:
        return _nlam_constants
    _ensure_neural_lam()              # adds models/neural-lam to sys.path
    from neural_lam import constants  # noqa: PLC0415
    _nlam_constants = constants
    return constants


def _stack_state(ds) -> np.ndarray:
    """
    Stack model state variables from an xr.Dataset into (T, N_grid, d_state).
    Order: ATMOSPHERIC_PARAMS (×levels) then SURFACE_PARAMS — matches neural-lam.
    """
    c = _ensure_constants()
    T     = len(ds.time)
    Nlon  = len(ds.longitude)
    Nlat  = len(ds.latitude)
    Ngrid = Nlon * Nlat

    atm_vars  = [v for v in c.ATMOSPHERIC_PARAMS if v in ds.data_vars]
    surf_vars = [v for v in c.SURFACE_PARAMS      if v in ds.data_vars]

    atm = (
        ds[atm_vars]
        .to_dataarray("state_var")
        .transpose("time", "longitude", "latitude", "state_var", "level")
        .values.astype(np.float32)
        .reshape(T, Ngrid, len(atm_vars) * len(c.PRESSURE_LEVELS))
    )
    surf = (
        ds[surf_vars]
        .to_dataarray("state_var")
        .transpose("time", "longitude", "latitude", "state_var")
        .values.astype(np.float32)
        .reshape(T, Ngrid, len(surf_vars))
    )
    return np.concatenate([atm, surf], axis=-1)   # (T, N_grid, d_state)


def _load_toa_normalization(norm_path: Path) -> tuple[float, float] | None:
    """
    Load (toa_min=0, toa_max) from toa_solar_radiation_max.pt.
    Returns None if the file does not exist.
    """
    if not norm_path.exists():
        print(f"[inference] TOA normalization file not found: {norm_path}\n")
        return None
    stats = torch.load(str(norm_path), map_location="cpu", weights_only=True)
    return 0.0, float(stats["toa_max"])


def _compute_forcing(ds, toa_norm: tuple[float, float] | None = None) -> np.ndarray:
    """
    Compute forcing features with the same datetime logic as neural-lam's
    create_global_forcing.py (GraphCast data_utils + solar_radiation).

    Feature order (kept checkpoint-compatible):
      [cos_day_progress, cos_year_progress, sin_day_progress,
       sin_year_progress, toa_incident_radiation]

    toa_norm: (toa_min, toa_max) from the full training dataset, produced by
        scripts/extract_toa_subset.py. When provided, TOA is computed on the fly
        and normalized with global statistics. When None, local-window min/max is
        used which is incorrect for short subsets.

    Returns:
      (T, N_grid, 5) float32.
    """
    time_vals = ds.time.values.astype("datetime64[s]")
    lon = ds.longitude.values.astype(np.float32)
    lat = ds.latitude.values.astype(np.float32)
    T, Nlon, Nlat = len(time_vals), len(lon), len(lat)
    Ngrid = Nlon * Nlat

    sec = time_vals.astype(np.int64)

    try:
        import graphcast.data_utils as _gc_du  # noqa: PLC0415

        year_progress = _gc_du.get_year_progress(sec)  # (T,)
        day_progress = _gc_du.get_day_progress(sec, lon)  # (T, Nlon)
    except Exception:
        # Fallback if graphcast utilities are unavailable.
        year_start = (
            time_vals.astype("datetime64[Y]").astype("datetime64[s]").astype(np.int64)
        )
        year_next = (
            (time_vals.astype("datetime64[Y]") + np.timedelta64(1, "Y"))
            .astype("datetime64[s]").astype(np.int64)
        )
        year_progress = (sec - year_start) / np.maximum(year_next - year_start, 1)

        utc_day_frac = (sec % 86400) / 86400.0
        day_progress = (utc_day_frac[:, None] + lon[None, :] / 360.0) % 1.0

    sin_year = ((np.sin(2 * np.pi * year_progress) + 1.0) / 2.0).astype(np.float32)
    cos_year = ((np.cos(2 * np.pi * year_progress) + 1.0) / 2.0).astype(np.float32)
    sin_day = ((np.sin(2 * np.pi * day_progress) + 1.0) / 2.0).astype(np.float32)
    cos_day = ((np.cos(2 * np.pi * day_progress) + 1.0) / 2.0).astype(np.float32)

    try:
        import graphcast.solar_radiation as _gc_sr  # noqa: PLC0415
        toa = _gc_sr.get_toa_incident_solar_radiation(time_vals, lat, lon).astype(np.float32)
        toa = np.transpose(toa, (0, 2, 1))  # → (T, Nlon, Nlat)
        if toa_norm is not None:
            toa_min, toa_max = toa_norm
        else:
            # Local-window fallback: normalization will be off for short subsets
            toa_min, toa_max = float(toa.min()), float(toa.max())
        toa = (
            (toa - toa_min) / (toa_max - toa_min)
            if toa_max > toa_min
            else np.zeros((T, Nlon, Nlat), dtype=np.float32)
        )
    except Exception:
        toa = np.zeros((T, Nlon, Nlat), dtype=np.float32)

    # Broadcast scalars to (T, Nlon, Nlat) before stacking
    cos_day_3d  = np.repeat(cos_day[:, :, None],       Nlat, axis=2)
    sin_day_3d  = np.repeat(sin_day[:, :, None],       Nlat, axis=2)
    cos_year_3d = np.repeat(cos_year[:, None, None], Nlon, axis=1).repeat(Nlat, axis=2)
    sin_year_3d = np.repeat(sin_year[:, None, None], Nlon, axis=1).repeat(Nlat, axis=2)

    return np.stack(
        [cos_day_3d, cos_year_3d, sin_day_3d, sin_year_3d, toa], axis=-1
    ).reshape(T, Ngrid, 5).astype(np.float32)


def _load_static(device: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (data_mean, data_std) from STATIC_FILES_PATH."""
    if not STATIC_FILES_PATH.exists():
        raise FileNotFoundError(
            f"Static dir not found: {STATIC_FILES_PATH}\n"
            "Run fetch_era5_and_inference.ipynb to create it, or update "
            "STATIC_FILES_PATH at the top of this file."
        )
    mean = torch.load(STATIC_FILES_PATH / "parameter_mean.pt", map_location=device, weights_only=True)
    std  = torch.load(STATIC_FILES_PATH / "parameter_std.pt",  map_location=device, weights_only=True)
    return mean, std


# Small LRUs on the two uncached ERA5 zarr reads (§S8). Both are keyed on `idx`
# alone and store CPU tensors — the expensive part is the zarr load + stack +
# normalization, not the (cheap) device transfer, which is applied after the
# cache lookup so one cache entry serves every device. `_clear_era5_slice_caches`
# is called from era5_window_manager.load_window as a guard: if the active ERA5
# window ever changes at runtime, a stale idx→tensor mapping must not leak across
# windows. Today GCS_FETCH_ENABLED is false and the window never changes, but the
# guard keeps that assumption from being silently load-bearing.
_ERA5_SLICE_CACHE_MAX = 4
_era5_lazy_window_cache: OrderedDict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = OrderedDict()
_era5_state_cache: OrderedDict[int, torch.Tensor] = OrderedDict()


def _clear_era5_slice_caches() -> None:
    """Drop cached ERA5 slices. Call whenever the active window changes."""
    _era5_lazy_window_cache.clear()
    _era5_state_cache.clear()


def _load_lazy_window(
    era5_cache: dict[str, Any],
    idx: int,
    device: str | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Load timesteps [idx-2, idx-1, idx] from the lazy zarr cache on demand."""
    cached = _era5_lazy_window_cache.get(idx)
    if cached is not None:
        _era5_lazy_window_cache.move_to_end(idx)
        prev, prev_prev, forcing = cached
    else:
        window_ds = era5_cache["ds"].isel(time=slice(idx - 2, idx + 1)).load()

        state_np   = _stack_state(window_ds)                              # (3, N_grid, d_state)
        forcing_np = _compute_forcing(window_ds, era5_cache["toa_norm"])  # (3, N_grid, 5)

        # Forcing window at prediction time idx: stack [t-2, t-1, t] on last axis
        forcing_win_np = np.concatenate(
            [forcing_np[0], forcing_np[1], forcing_np[2]], axis=-1
        )[None]  # (1, N_grid, 15)

        data_mean = era5_cache["data_mean"].cpu()
        data_std  = era5_cache["data_std"].cpu()
        state_t   = torch.tensor(state_np, dtype=torch.float32)
        state_norm = (state_t - data_mean) / data_std  # (3, N_grid, d_state)

        prev_prev = state_norm[0].unsqueeze(0)  # state at idx-2
        prev      = state_norm[1].unsqueeze(0)  # state at idx-1
        forcing   = torch.tensor(forcing_win_np, dtype=torch.float32)

        _era5_lazy_window_cache[idx] = (prev, prev_prev, forcing)
        if len(_era5_lazy_window_cache) > _ERA5_SLICE_CACHE_MAX:
            _era5_lazy_window_cache.popitem(last=False)

    if device is not None:
        prev_prev = prev_prev.to(device)
        prev      = prev.to(device)
        forcing   = forcing.to(device)

    return prev, prev_prev, forcing


def get_era5_normalized_state(
    era5_cache: dict[str, Any],
    idx: int,
    device: str | None = None,
) -> torch.Tensor:
    """
    Return the normalized state tensor at time index idx.

    Works with both lazy and eager caches. Used by the precompute script and
    compute_prediction_errors to obtain ground-truth in normalized space.
    """
    # Ocean is checked first: its cache also sets _lazy, but the ERA5 lazy branch below
    # reads cache["ds"] and stacks ERA5 variable names, neither of which an ocean cache has.
    if era5_cache.get("_ocean"):
        from services.ocean import ocean_state_at  # noqa: PLC0415

        state_norm = ocean_state_at(era5_cache, idx, device)
    elif era5_cache.get("_lazy"):
        cached = _era5_state_cache.get(idx)
        if cached is not None:
            _era5_state_cache.move_to_end(idx)
            state_norm = cached
        else:
            slice_ds   = era5_cache["ds"].isel(time=slice(idx, idx + 1)).load()
            state_np   = _stack_state(slice_ds)  # (1, N_grid, d_state)
            data_mean  = era5_cache["data_mean"].cpu()
            data_std   = era5_cache["data_std"].cpu()
            state_norm = (torch.tensor(state_np[0], dtype=torch.float32) - data_mean) / data_std
            _era5_state_cache[idx] = state_norm
            if len(_era5_state_cache) > _ERA5_SLICE_CACHE_MAX:
                _era5_state_cache.popitem(last=False)
    else:
        state_norm = era5_cache["state_normalized"][idx]

    if device is not None:
        state_norm = state_norm.to(device)
    return state_norm


def preload_era5_tensors(
    fields_zarr: str | Path,
    time_start: str | None = None,
    n_steps: int | None = None,
    device: str = "cpu",
    toa_norm_path: str | Path | None = "auto",
    lazy: bool = True,
    storage_options: dict | None = None,
) -> dict[str, Any]:
    """
    Open an ERA5 zarr and return a cache dict for downstream inference helpers.

    fields_zarr may be a local path or a remote URL (gs://, s3://, filecache::gs://, …).
    For GCS access pass storage_options, e.g.:
        storage_options={
            "filecache": {"cache_storage": "/tmp/era5_cache"},
            "gs": {"token": "anon"},
        }
    The filecache layer saves downloaded chunks to disk so repeat accesses
    to the same timestep window are served locally at <50 ms.

    lazy=True (default): only the time coordinate and static stats are loaded at
    startup (~2 MB total). Per-timestep data is read on demand inside
    get_era5_step_inputs — RAM stays flat regardless of dataset size.

    lazy=False: full eager load (original behaviour). Useful for short dev datasets
    or notebooks where repeated random access into the tensor is convenient.

    toa_norm_path:
      "auto" (default) — use TOA_NORM_PATH from module config if it exists.
      Path             — explicit path to a toa_normalization.pt file.
      None             — skip; compute TOA with local-window min/max (incorrect
                         for short subsets).
    """
    import xarray as xr

    zarr_url = str(fields_zarr)
    is_remote = "://" in zarr_url

    if is_remote:
        if zarr_url.startswith("gs://"):
            # gcsfs mapper — works with zarr 3 (filecache:: wrapper is incompatible
            # with zarr 3's async _cat_file protocol).
            import gcsfs  # noqa: PLC0415
            gs_opts = (storage_options or {}).get("gs", {})
            token = gs_opts.get("token", "anon")
            fs = gcsfs.GCSFileSystem(token=token)
            store = fs.get_mapper(zarr_url)
            ds = xr.open_zarr(store, consolidated=True)
        else:
            ds = xr.open_zarr(zarr_url, storage_options=storage_options or {}, consolidated=True)
    else:
        fields_zarr = Path(zarr_url)
        if not fields_zarr.is_absolute():
            fields_zarr = _DATA_ROOT / fields_zarr
        if not fields_zarr.exists():
            raise FileNotFoundError(f"fields.zarr not found: {fields_zarr}")
        ds = xr.open_zarr(str(fields_zarr), consolidated=True)
    if time_start is not None:
        ds = ds.sel(time=slice(time_start, None))
    if n_steps is not None:
        ds = ds.isel(time=slice(0, n_steps))

    # Time coordinate is tiny — read it regardless of lazy flag.
    time_vals = ds.time.values.astype("datetime64[ns]")
    T = len(time_vals)
    if T < 3:
        raise ValueError(f"Need at least 3 timesteps, got {T}")

    c = _ensure_constants()
    atm_vars = [v for v in c.ATMOSPHERIC_PARAMS if v in ds.data_vars]
    surf_vars = [v for v in c.SURFACE_PARAMS if v in ds.data_vars]

    # Resolve TOA normalization constants
    if toa_norm_path == "auto":
        toa_norm_path = TOA_NORM_PATH
    toa_norm: tuple[float, float] | None = None
    if toa_norm_path is not None:
        toa_norm = _load_toa_normalization(Path(toa_norm_path))
        if toa_norm is not None:
            print(f"[inference] Using global TOA normalization from {Path(toa_norm_path).name}")
        else:
            print("[inference] toa_normalization.pt not found — using local-window normalization (may be off).")

    data_mean, data_std = _load_static(device)

    if lazy:
        # Store the open (unloaded) dataset. Each get_era5_step_inputs call will
        # slice exactly 3 timesteps and call .load() on just those (~10 MB freed
        # after each call). OS page cache warms naturally for hot timesteps.
        return {
            "_lazy": True,
            "ds": ds,
            "time": time_vals,
            "toa_norm": toa_norm,
            "atm_vars": atm_vars,
            "surf_vars": surf_vars,
            "levels": [int(lv) for lv in c.PRESSURE_LEVELS],
            "data_mean": data_mean,
            "data_std": data_std,
        }

    # --- Eager path (lazy=False) ---
    ds = ds.load()
    state_np = _stack_state(ds)                      # (T, N_grid, d_state)
    forcing_np = _compute_forcing(ds, toa_norm)      # (T, N_grid, 5)

    forcing_win_np = np.concatenate(
        [forcing_np[:-2], forcing_np[1:-1], forcing_np[2:]], axis=-1
    )  # (T-2, N_grid, 15)

    state_t = torch.tensor(state_np, dtype=torch.float32, device=device)
    state_norm = (state_t - data_mean) / data_std
    forcing_win = torch.tensor(forcing_win_np, dtype=torch.float32, device=device)

    return {
        "state_normalized": state_norm,
        "forcing_window": forcing_win,
        "time": time_vals,
        "atm_vars": atm_vars,
        "surf_vars": surf_vars,
        "levels": [int(lv) for lv in c.PRESSURE_LEVELS],
        "data_std": data_std,
    }


def _to_datetime64_ns(pred_time: str | np.datetime64) -> np.datetime64:
    """Parse timestamp input into numpy datetime64[ns]."""
    if isinstance(pred_time, np.datetime64):
        return pred_time.astype("datetime64[ns]")
    if isinstance(pred_time, str) and pred_time.endswith("Z"):
        pred_time = pred_time[:-1]
    return np.datetime64(pred_time, "ns")


def get_available_pred_timestamps(
    era5_cache: dict[str, Any],
    as_str: bool = True,
) -> list[str] | np.ndarray:
    """
    Return valid prediction timestamps from a preloaded ERA5 cache.

    Notes:
      - Cache stores full time axis of length T.
      - Valid prediction indices are [2, T-1], so valid prediction timestamps
        are time[2:].

    Args:
        era5_cache: Output of preload_era5_tensors(...).
        as_str: If True, return ISO strings; else return np.datetime64[ns] array.
    """
    time_vals = era5_cache.get("time")
    if time_vals is None:
        raise ValueError(
            "ERA5 cache has no 'time'. Recreate cache with preload_era5_tensors()."
        )

    pred_times = time_vals[2:]  # pred_idx valid range starts at 2
    if as_str:
        return [str(t) for t in pred_times]
    return pred_times


def list_era5_timestamps(
    fields_zarr: str | Path,
    time_start: str | None = None,
    n_steps: int | None = None,
    prediction_only: bool = False,
    as_str: bool = True,
) -> list[str] | np.ndarray:
    """
    Read available timestamps directly from an ERA5 zarr without preloading tensors.

    Args:
        fields_zarr: Path to fields.zarr (absolute or project-relative).
        time_start: Optional lower bound for time selection.
        n_steps: Optional cap on number of steps after slicing.
        prediction_only: If True, return only times valid as prediction targets
            for get_era5_step_inputs/run_inference, i.e. time[2:].
        as_str: If True, return ISO strings; else return np.datetime64[ns] array.
    """
    import xarray as xr

    fields_zarr = Path(fields_zarr)
    if not fields_zarr.is_absolute():
        fields_zarr = _DATA_ROOT / fields_zarr
    if not fields_zarr.exists():
        raise FileNotFoundError(f"fields.zarr not found: {fields_zarr}")

    ds = xr.open_zarr(str(fields_zarr), consolidated=True)
    if time_start is not None:
        ds = ds.sel(time=slice(time_start, None))
    if n_steps is not None:
        ds = ds.isel(time=slice(0, n_steps))

    time_vals = ds.time.values.astype("datetime64[ns]")
    if prediction_only:
        time_vals = time_vals[2:]

    if as_str:
        return [str(t) for t in time_vals]
    return time_vals


def resolve_pred_idx(
    era5_cache: dict[str, Any],
    pred_idx: int | None = None,
    pred_time: str | np.datetime64 | None = None,
    nearest: bool = False,
) -> int:
    """
    Resolve prediction index either from pred_idx or pred_time.

    Valid prediction indices are [2, T-1].
    """
    if era5_cache.get("_lazy"):
        T = len(era5_cache["time"])
    else:
        T = era5_cache["state_normalized"].shape[0]

    if pred_idx is not None:
        idx = int(pred_idx)
    else:
        if pred_time is None:
            raise ValueError("Provide either pred_idx or pred_time.")

        time_vals = era5_cache.get("time")
        if time_vals is None:
            raise ValueError(
                "ERA5 cache has no 'time'. Recreate cache with preload_era5_tensors()."
            )

        target = _to_datetime64_ns(pred_time)
        if nearest:
            idx = int(np.argmin(np.abs(time_vals - target)))
        else:
            matches = np.where(time_vals == target)[0]
            if len(matches) == 0:
                raise ValueError(
                    f"Timestamp {target} not found in loaded ERA5 subset. "
                    f"Available range: [{time_vals[0]}, {time_vals[-1]}]"
                )
            idx = int(matches[0])

    if idx < 2 or idx > T - 1:
        raise ValueError(f"pred_idx={idx} out of range; valid range is [2, {T-1}]")

    return idx


def get_era5_step_inputs(
    era5_cache: dict[str, Any],
    pred_time: str | np.datetime64,
    device: str | None = None,
    nearest: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Build one model input triplet to predict state at a selected timepoint.

    Meaning:
    pred_time = target time to predict
    prev_prev = state[idx - 2]
    prev      = state[idx - 1]
    forcing   = forcing_window[idx - 2]  # uses times [idx-2, idx-1, idx]
    """
    idx = resolve_pred_idx(era5_cache, pred_time=pred_time, nearest=nearest)

    if era5_cache.get("_lazy"):
        return _load_lazy_window(era5_cache, idx, device)

    state_norm  = era5_cache["state_normalized"]   # (T, N, d)
    forcing_win = era5_cache["forcing_window"]     # (T-2, N, 15)

    i         = idx - 2
    prev_prev = state_norm[i].unsqueeze(0)
    prev      = state_norm[i + 1].unsqueeze(0)
    forcing   = forcing_win[i].unsqueeze(0)

    if device is not None:
        prev_prev = prev_prev.to(device)
        prev      = prev.to(device)
        forcing   = forcing.to(device)

    return prev, prev_prev, forcing


def denormalize(pred: torch.Tensor) -> torch.Tensor:
    """
    Convert a normalized model output back to physical units using STATIC_FILES_PATH.

    Args:
        pred: (B, N_grid, d_state) tensor in normalized space.

    Returns:
        Tensor in physical units, same shape and device as pred.
    """
    mean, std = _load_static(str(pred.device))
    return pred * std + mean

# ---------------------------------------------------------------------------
# Grid loading
# ---------------------------------------------------------------------------

def load_grid(path: Path | None = None) -> dict[str, np.ndarray]:
    """
    Load the ERA5 inference grid from grid_lat_lon.pt.

    Returns { "lat": [...], "lon": [...] } with N_grid = 29,040 entries, as
    numpy arrays (ORJSONResponse serializes these directly, no list conversion).
    Longitude is normalised from [0, 360] to [-180, 180].
    """
    p = path or GRID_LAT_LON_PATH
    if not p.exists():
        raise FileNotFoundError(
            f"Grid file not found: {p}\n"
            "Copy data/grid/grid_lat_lon.pt into the project data directory."
        )
    g = torch.load(str(p), map_location="cpu", weights_only=True)  # (N_grid, 2)
    # Column selects are non-contiguous views; orjson's numpy passthrough requires
    # C-contiguous arrays.
    lat = g[:, 0].contiguous().numpy()
    lon = ((g[:, 1] + 180.0) % 360.0 - 180.0).contiguous().numpy()
    return {"lat": lat, "lon": lon}
