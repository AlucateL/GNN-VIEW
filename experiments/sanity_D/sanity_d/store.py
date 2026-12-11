"""Per-target storage under `<output_root>/attributions/`. The only writer into that folder.

One folder per target id:
  <name>.npy      the 7 tensors (trained, random_s0..s4, input) and forcing, float32
  rankings.npz    the 7 full-grid 166-row shares, identity entry kept
  done            run metadata as JSON; written last, so its presence means complete

Tensor layout: axis 0 is the input step (0 = t-6h `prev`, 1 = t-12h `prev_prev`), axis 1
the grid node in `_stack_state` order, axis 2 the 83 state components in
`_era5_column_names` order. Ranking rows: t-6h components 0..82, then t-12h 0..82.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

N_NODES = 29040
N_COMPONENTS = 83
N_FORCING = 15

TENSOR_NAMES = ("trained", "random_s0", "random_s1", "random_s2", "random_s3", "random_s4", "input")
ARRAY_NAMES = TENSOR_NAMES + ("forcing",)
TENSOR_SHAPE = (2, N_NODES, N_COMPONENTS)
FORCING_SHAPE = (N_NODES, N_FORCING)
RANKING_SHAPE = (2 * N_COMPONENTS,)

DONE = "done"
RANKINGS = "rankings.npz"


# ── target ids ────────────────────────────────────────────────────────────────

def make_target_id(time, node: int, component: str) -> str:
    """`<YYYY-MM-DDTHH>_<node>_<component>`. `time` is a string or datetime64, on the hour."""
    t = np.datetime64(time, "m")
    if int(t.astype(np.int64)) % 60 != 0:
        raise ValueError(f"target time {time!r} has nonzero minutes")
    if isinstance(node, bool) or not isinstance(node, (int, np.integer)) or node < 0:
        raise ValueError(f"node must be a non-negative int, got {node!r}")
    if not component or not isinstance(component, str):
        raise ValueError(f"component must be a non-empty string, got {component!r}")
    return f"{np.datetime_as_string(t.astype('datetime64[h]'), unit='h')}_{int(node)}_{component}"


def parse_target_id(target_id: str) -> tuple[np.datetime64, int, str]:
    """Inverse of `make_target_id`: (datetime64[h], node, component). Splits on the first two `_` only."""
    parts = target_id.split("_", 2)
    if len(parts) != 3:
        raise ValueError(f"not a target id: {target_id!r}")
    time_s, node_s, component = parts
    if not node_s.isdigit() or not component:
        raise ValueError(f"not a target id: {target_id!r}")
    return np.datetime64(time_s, "h"), int(node_s), component


# ── storage ───────────────────────────────────────────────────────────────────

def _folder(root: Path | str, target_id: str) -> Path:
    return Path(root) / target_id


def _check_inputs(tensors: dict, rankings: dict) -> None:
    if set(tensors) != set(ARRAY_NAMES):
        raise ValueError(f"tensors must have exactly {ARRAY_NAMES}, got {sorted(tensors)}")
    if set(rankings) != set(TENSOR_NAMES):
        raise ValueError(f"rankings must have exactly {TENSOR_NAMES}, got {sorted(rankings)}")
    for name, arr in tensors.items():
        shape = FORCING_SHAPE if name == "forcing" else TENSOR_SHAPE
        if arr.dtype != np.float32:
            raise ValueError(f"tensor {name!r}: dtype {arr.dtype}, expected float32")
        if arr.shape != shape:
            raise ValueError(f"tensor {name!r}: shape {arr.shape}, expected {shape}")
    for name, arr in rankings.items():
        if not np.issubdtype(arr.dtype, np.floating) or arr.shape != RANKING_SHAPE:
            raise ValueError(f"ranking {name!r}: {arr.dtype}{arr.shape}, expected float {RANKING_SHAPE}")


def is_done(root: Path | str, target_id: str) -> bool:
    return (_folder(root, target_id) / DONE).is_file()


def write_target(root: Path | str, target_id: str, tensors: dict[str, np.ndarray],
                 rankings: dict[str, np.ndarray], meta: dict, *, overwrite: bool = False) -> None:
    """Write all .npy files, then rankings.npz, then `done` (holding `meta` as JSON).

    A folder left without `done` by an interrupted run is cleared first, so a target is
    never partly kept. A done target is refused unless `overwrite=True`; then `done` is
    removed before anything else, so an interrupted overwrite leaves a not-done folder,
    never a stale done one.
    """
    parse_target_id(target_id)
    _check_inputs(tensors, rankings)
    folder = _folder(root, target_id)
    if is_done(root, target_id):
        if not overwrite:
            raise FileExistsError(f"target {target_id} is already done (pass overwrite=True): {folder}")
        (folder / DONE).unlink()
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)

    for name in ARRAY_NAMES:
        np.save(folder / f"{name}.npy", tensors[name])
    np.savez(folder / RANKINGS, **{name: rankings[name] for name in TENSOR_NAMES})
    meta_json = json.dumps(meta, indent=2, default=str)
    tmp = folder / f"{DONE}.tmp"
    tmp.write_text(meta_json)
    tmp.rename(folder / DONE)


def load_target(root: Path | str, target_id: str, names=None) -> dict[str, np.ndarray]:
    """Load only the requested arrays (default: all 8). Raises if the target is not done."""
    if not is_done(root, target_id):
        raise FileNotFoundError(f"target {target_id} is not done under {root}")
    names = ARRAY_NAMES if names is None else tuple(names)
    unknown = set(names) - set(ARRAY_NAMES)
    if unknown:
        raise KeyError(f"unknown array name(s) {sorted(unknown)}; expected {ARRAY_NAMES}")
    folder = _folder(root, target_id)
    return {name: np.load(folder / f"{name}.npy") for name in names}


def load_rankings(root: Path | str, target_id: str) -> dict[str, np.ndarray]:
    if not is_done(root, target_id):
        raise FileNotFoundError(f"target {target_id} is not done under {root}")
    with np.load(_folder(root, target_id) / RANKINGS) as z:
        return {name: z[name] for name in TENSOR_NAMES}


def list_done(root: Path | str) -> list[str]:
    """Sorted ids of sub-folders that contain `done`. Plain files in `root` are ignored."""
    root = Path(root)
    if not root.is_dir():
        return []
    return sorted(p.name for p in root.iterdir() if p.is_dir() and (p / DONE).is_file())
