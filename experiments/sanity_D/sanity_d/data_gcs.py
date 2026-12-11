"""WeatherBench2 (GCS) data for the scan and the per-target fetch.

Design: Steps 3a, 3b and 3d of neurips_review_D_XAI_sanity_checks.md.
Built on the helpers of `scripts/precompute_timeline.py` (open, normalize state, forcing),
so the scan, the per-target fetch and the timeline file share one data path.

Node order is the model's: `grid_lat_lon.pt`, longitude in [-180, 180]. The zarr's
flattened (longitude, latitude) order is checked against it once per run, and that grid is
the only source of lat/lon in every output.

Every forcing build is guarded (task 01's `forcing_guard`): a fallback in
`_compute_forcing` is an error here, while `precompute_timeline.py` keeps its own behaviour.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from . import env_setup  # noqa: F401  (DATA_ROOT, NEURAL_LAM_PATH, sys.path)

import precompute_timeline as PT  # noqa: E402  (scripts/ is on sys.path via env_setup)
from services import inference as inf  # noqa: E402

from .forcing_guard import check_forcing, check_forcing_environment  # noqa: E402

N_NODES = 29040
POLAR_LAT = 85.05            # |lat| above this is never a target
N_POLAR = 1920
STEP = np.timedelta64(6, "h")
COORD_TOL = 1e-4             # degrees

_order_checked = False


@dataclass
class Chunk:
    index: int
    times: np.ndarray                   # (T,) datetime64[h] prediction times
    inputs: list                        # T × (prev, prev_prev, forcing), CPU, (1, N, 83) (1, N, 83) (1, N, 15)
    truths: list                        # T × normalized (N, 83), CPU
    precip_raw: np.ndarray              # (T, N) raw total_precipitation_6hr truth, metres


# ── grid ──────────────────────────────────────────────────────────────────────

def grid_latlon() -> tuple[np.ndarray, np.ndarray]:
    """(lat, lon) in model node order, longitude in [-180, 180]."""
    g = inf.load_grid()
    return g["lat"], g["lon"]


def selectable_nodes() -> np.ndarray:
    """False for the polar nodes (|lat| > 85.05°), True elsewhere."""
    lat, _ = grid_latlon()
    sel = np.abs(lat) <= POLAR_LAT
    if int((~sel).sum()) != N_POLAR:
        raise RuntimeError(f"expected {N_POLAR} polar nodes, found {int((~sel).sum())}")
    return sel


def _check_node_order(ds) -> None:
    """Raise unless the zarr's flattened (longitude, latitude) order is the model's node order."""
    lon = ds.longitude.values.astype(np.float64)
    lat = ds.latitude.values.astype(np.float64)
    zarr_lon = np.repeat((lon + 180.0) % 360.0 - 180.0, len(lat))
    zarr_lat = np.tile(lat, len(lon))
    grid_lat, grid_lon = grid_latlon()
    if zarr_lat.shape != grid_lat.shape:
        raise RuntimeError(f"zarr grid has {zarr_lat.size} nodes, grid_lat_lon.pt has {grid_lat.size}")
    d_lat = np.abs(zarr_lat - grid_lat)
    d_lon = np.abs((zarr_lon - grid_lon + 180.0) % 360.0 - 180.0)
    bad = np.flatnonzero((d_lat > COORD_TOL) | (d_lon > COORD_TOL))
    if bad.size:
        i = int(bad[0])
        raise RuntimeError(
            f"zarr node order differs from grid_lat_lon.pt at {bad.size} nodes; first: node {i} "
            f"zarr ({zarr_lat[i]}, {zarr_lon[i]}) vs grid ({grid_lat[i]}, {grid_lon[i]})")


def _check_node_order_once(ds) -> None:
    global _order_checked
    if not _order_checked:
        _check_node_order(ds)
        _order_checked = True


def land_sea_mask(cfg) -> np.ndarray:
    """(29040,) bool, land = mask > targets.land_sea_threshold. Static field of the same zarr."""
    ds = PT.open_gcs(None, None, variables=["land_sea_mask"])
    _check_node_order(ds)
    mask = ds["land_sea_mask"].transpose("longitude", "latitude").values.reshape(-1)
    return mask > cfg["targets"]["land_sea_threshold"]


# ── state and forcing ─────────────────────────────────────────────────────────

_static: tuple[torch.Tensor, torch.Tensor] | None = None


def _mean_std() -> tuple[torch.Tensor, torch.Tensor]:
    global _static
    if _static is None:
        _static = inf._load_static("cpu")
    return _static


def _toa_norm():
    """The global TOA normalization; raises if any forcing fallback would be taken."""
    toa_norm = inf._load_toa_normalization(inf.TOA_NORM_PATH) if inf.TOA_NORM_PATH else None
    check_forcing_environment(toa_norm)
    return toa_norm


def _precip_index() -> int:
    return PT._era5_column_names().index("total_precipitation_6hr")


def iter_chunks(cfg, start_chunk: int = 0):
    """Yield a `Chunk` per `data.gcs_chunk` prediction times of the config window, from `start_chunk`.

    Chunk k holds prediction times k*C .. k*C+C-1 (the last one may be shorter) and loads
    data steps k*C .. k*C+C+1, as `precompute_timeline._run_gcs` does.
    """
    toa_norm = _toa_norm()
    mean, std = _mean_std()
    d = cfg["data"]
    ds = PT.open_gcs(d["time_start"], d["time_end"])
    _check_node_order_once(ds)

    data_times = ds.time.values.astype("datetime64[h]")
    if not np.array_equal(data_times, cfg.data_times()):
        raise RuntimeError(
            f"zarr window has {len(data_times)} steps ({data_times[0]} .. {data_times[-1]}), "
            f"config expects {len(cfg.data_times())}")
    pred_times = data_times[2:]
    n, size = len(pred_times), d["gcs_chunk"]
    p = _precip_index()

    for k in range(start_chunk, cfg.n_chunks()):
        lo, hi = k * size, min(k * size + size, n)
        chunk_ds = ds.isel(time=slice(lo, hi + 2)).load()
        inputs, truths, state_np = PT.chunk_to_inputs(chunk_ds, mean, std, toa_norm)
        for _, _, forcing in inputs:
            check_forcing(forcing.numpy())
        yield Chunk(k, pred_times[lo:hi], inputs, truths, state_np[2:, :, p].copy())
        del chunk_ds, state_np


def fetch_target_inputs(cfg, pred_time):
    """(prev, prev_prev, forcing) for one prediction time, CPU float32, batch 1.

    Reads only the 2 input steps (t-12h, t-6h); the forcing comes from the timestamps and
    the grid via the forcing-window helper.
    """
    toa_norm = _toa_norm()
    mean, std = _mean_std()
    t = np.datetime64(pred_time, "h")
    ds = PT.open_gcs(str(t - 2 * STEP), str(t - STEP))
    _check_node_order_once(ds)
    got = ds.time.values.astype("datetime64[h]")
    if not np.array_equal(got, np.array([t - 2 * STEP, t - STEP])):
        raise RuntimeError(f"expected input steps {t - 2 * STEP}, {t - STEP} for {t}; zarr gave {got}")
    ds = ds.load()

    _, state_norm = PT.normalize_state(ds, mean, std)
    forcing = PT.forcing_window(t, ds.longitude.values, ds.latitude.values, toa_norm)
    check_forcing(forcing)
    return (state_norm[1].unsqueeze(0),
            state_norm[0].unsqueeze(0),
            torch.tensor(forcing[None], dtype=torch.float32))
