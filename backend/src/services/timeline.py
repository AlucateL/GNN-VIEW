"""
Precomputed timeline artifacts: where they live and how they are read.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from core import settings

# ---------------------------------------------------------------------------
# Timeline loading
# ---------------------------------------------------------------------------

# Directory of timeline artifacts baked into the image, set by backend/Dockerfile. Unset
# outside the container, where the artifacts sit next to their checkpoints already.
BUNDLED_TIMELINE_DIR: Path | None = settings.BUNDLED_TIMELINE_DIR


def resolve_timeline_path(model_path: Path | str) -> Path:
    """
    Where to read '<model_stem>_timeline_errors.npy' from, bundled copy first.

    In production the checkpoint lives on the data-neurip PVC, which is written out of band
    and therefore drifts from the code: a deploy that adds a new series keeps serving the
    PVC's older artifact, and load_timeline degrades it to mean_error alone with the other
    chips disabled. The bundled copy is built from the same commit as the reader, so it wins.

    Falls through to the checkpoint's own directory when there is no bundled artifact for
    this stem -- which is every uploaded model, whose timeline is written beside it.
    """
    model_path = Path(model_path)
    name = f"{model_path.stem}_timeline_errors.npy"
    if BUNDLED_TIMELINE_DIR is not None:
        bundled = BUNDLED_TIMELINE_DIR / name
        if bundled.exists():
            return bundled
    return model_path.parent / name


def load_timeline(path: Path) -> dict:
    """
    Load the precomputed per-timestep error series from a .npy file.

    Returns { range_start, range_end, timestamps, mean_error, peak_error, peak_top3,
              error_concentration, column_names }.

    mean_error           RMSE over every scoreable (node, component) cell.
    peak_error           largest single component error anywhere on the grid, before
                         any averaging.
    peak_top3            (T, 3) component indices into column_names -- the three
                         components with the largest per-component maxima. -1 pads a
                         domain with fewer than three components.
    error_concentration  max over nodes of how many components put their own global
                         argmax on that node. A unit-free count, whose ceiling is
                         d_state and which is therefore not comparable across domains.
    column_names         d_state names, so peak_top3 is decodable without knowing the
                         domain layout ("vertical_velocity@150" / "thetao_47m").

    Backward compatibility: files written before this format stored only `rmse` (and,
    on one intermediate branch, a (T, d_state) `comp_max` matrix). Those are mapped
    forward -- `rmse` becomes mean_error, and peak_error / peak_top3 are derived from
    comp_max when it is there. error_concentration cannot be recovered from an old
    file and is returned as None, which disables its chip in the UI. Anything absent
    is None rather than an error, so an un-regenerated artifact degrades to the series
    it does carry instead of failing the request. Re-run scripts/precompute_timeline.py
    to populate the rest.

    Raises FileNotFoundError if the file does not exist.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Timeline file not found: {path}. "
            "Expected a '<model_stem>_timeline_errors.npy' file co-located with the model."
        )

    data = np.load(path, allow_pickle=True).item()
    timestamps = [str(ts) for ts in data["timestamps"]]
    n_t = len(timestamps)

    def _series(key: str) -> list[float] | None:
        """A float series, or None when absent or the wrong length for these timestamps."""
        vals = data.get(key)
        if vals is None:
            return None
        vals = [float(v) for v in vals]
        return vals if len(vals) == n_t else None

    mean_error = _series("mean_error")
    peak_error = _series("peak_error")

    concentration = data.get("error_concentration")
    if concentration is not None:
        concentration = [int(v) for v in concentration]
        if len(concentration) != n_t:
            concentration = None

    top3 = data.get("peak_top3")
    if top3 is not None:
        top3 = np.asarray(top3, dtype=np.int64)
        top3 = top3.tolist() if top3.ndim == 2 and top3.shape[0] == n_t else None

    column_names = data.get("column_names")
    column_names = [str(c) for c in column_names] if column_names is not None else None

    # --- legacy formats -----------------------------------------------------
    if mean_error is None:
        mean_error = _series("rmse")
    if mean_error is None:
        raise ValueError(
            f"Timeline file {path} has neither 'mean_error' nor 'rmse'. "
            "Re-run scripts/precompute_timeline.py."
        )
    if peak_error is None or top3 is None:
        comp_max = data.get("comp_max")
        if comp_max is not None:
            comp_max = np.asarray(comp_max, dtype=np.float32)
            if comp_max.ndim == 2 and comp_max.shape[0] == n_t:
                if peak_error is None:
                    peak_error = comp_max.max(axis=1).tolist()
                if top3 is None:
                    k = min(3, comp_max.shape[1])
                    idx = np.argsort(-comp_max, axis=1)[:, :k]
                    if k < 3:                       # pad a degenerate d_state < 3
                        idx = np.pad(idx, ((0, 0), (0, 3 - k)), constant_values=-1)
                    top3 = idx.astype(np.int64).tolist()

    return {
        "range_start":         timestamps[0],
        "range_end":           timestamps[-1],
        "timestamps":          timestamps,
        "mean_error":          mean_error,
        "peak_error":          peak_error,
        "peak_top3":           top3,
        "error_concentration": concentration,
        "column_names":        column_names,
    }
