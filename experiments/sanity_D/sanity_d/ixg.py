"""Input × Gradient (IxG): the tensors, their files in the store folder, and the CPU checks.

Design: "IxG companion", Data (Step 3e), of neurips_review_D_XAI_sanity_checks.md.

IxG = X ⊙ ∂f/∂x evaluated at the real input x, with f the model output at (target node,
target component) and baseline zero, so (x − baseline) = X. It is not IG with one step:
the IG entry point's midpoint rule would take the gradient at x/2. One forward and one
backward pass per model; forcing is held fixed and gets no gradient.

Files next to the IG files, in `<attributions>/<target_id>/`:
  ixg_<name>.npy     float32 (2, 29040, 83) for the 6 model names (trained, random_s0..s4)
  rankings_ixg.npz   the 6 full-grid 166-row shares, identity entry kept, keyed by model name
  done_ixg           run metadata as JSON; written last, so its presence means complete
The IG files (`<name>.npy`, `rankings.npz`, `done`) are never opened for writing here.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from . import env_setup  # noqa: F401  (must come before services imports)
from . import perturbation as P
from . import store
from .attribute import MODEL_NAMES
from .metrics import component_index, ranking_shares

DONE_IXG = "done_ixg"
RANKINGS_IXG = "rankings_ixg.npz"
TOP_FIELDS_CHECK = 3


def ixg_filename(name: str) -> str:
    return f"ixg_{name}.npy"


# ── computation ───────────────────────────────────────────────────────────────

def _inputs(x, forcing, device: str, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.as_tensor(np.asarray(x)).to(device=device, dtype=dtype)
    forcing = torch.as_tensor(np.asarray(forcing)).to(device=device, dtype=dtype)
    if x.ndim != 3 or x.shape[0] != 2:
        raise ValueError(f"x: shape {tuple(x.shape)}, expected (2, N, d)")
    if forcing.ndim != 2 or forcing.shape[0] != x.shape[1]:
        raise ValueError(f"forcing: shape {tuple(forcing.shape)}, expected ({x.shape[1]}, d_forcing)")
    return x, forcing


def _output(model, x: torch.Tensor, forcing: torch.Tensor, target_node: int, target_idx: int) -> torch.Tensor:
    """f(x): the model output at (target node, target component), called as the IG entry point does."""
    from services.integrated_gradients import _forward  # noqa: PLC0415

    pred = _forward(model, x[0:1], x[1:2], forcing[None])
    return pred[0, int(target_node), target_idx]


def ixg_tensor(model, x, forcing, target_node: int, target_component: str, device: str,
               dtype: torch.dtype = torch.float32) -> np.ndarray:
    """IxG `(2, N, 83)` = X ⊙ ∂f/∂x at x; [0] = t-6h (`prev`), [1] = t-12h (`prev_prev`).

    `x` is the stored `(2, N, 83)` input, `forcing` the stored `(N, 15)`. The model must be on
    `device` in `dtype`. Returns a numpy array in `dtype` (float32 by default, as stored).
    Model-agnostic: the stored tensors and every check link call this same function.
    """
    target_idx = component_index(target_component)
    x, forcing = _inputs(x, forcing, device, dtype)
    if not 0 <= int(target_node) < x.shape[1]:
        raise ValueError(f"target_node {target_node} outside 0..{x.shape[1] - 1}")
    model.eval()
    x = x.detach().requires_grad_(True)
    with torch.enable_grad():
        (grad,) = torch.autograd.grad(_output(model, x, forcing.detach(), target_node, target_idx), [x])
    return (x.detach() * grad.detach()).cpu().numpy()


def forward_value(model, x, forcing, target_node: int, target_component: str, device: str,
                  dtype: torch.dtype = torch.float32) -> float:
    """f(x) alone, no gradient."""
    x, forcing = _inputs(x, forcing, device, dtype)
    with torch.no_grad():
        return float(_output(model, x, forcing, target_node, component_index(target_component)))


# ── checks ────────────────────────────────────────────────────────────────────

def check_sets(ixg: np.ndarray, identity: int) -> list[tuple[str, np.ndarray]]:
    """(label, sorted flat indices) for F: the whole tensor, then each of the top-3 fields by
    IxG field share (`perturbation.field_shares`). The identity entry is never in F."""
    everything = np.arange(ixg.size, dtype=np.int64)
    out = [("whole tensor", everything[everything != identity])]
    order = P.field_order(P.field_shares(ixg, identity))
    names = store_row_names()
    for rank, row in enumerate(order[:TOP_FIELDS_CHECK], 1):
        out.append((f"field #{rank}: {names[row]}", P.field_entries([row], identity)))
    return out


def store_row_names() -> list[str]:
    """The 166 ranking-row labels, `<component> (t-6h)` then `<component> (t-12h)`."""
    from .targets import state_column_names  # noqa: PLC0415

    cols = state_column_names()
    return [f"{c} ({step})" for step in ("t-6h", "t-12h") for c in cols]


def finite_difference_check(model, x, forcing, target_node: int, target_component: str, ixg: np.ndarray,
                            device: str, dtype: torch.dtype, eps: float, rtol: float,
                            sets: list[tuple[str, np.ndarray]] | None = None) -> list[dict]:
    """Per F: sum of `ixg` over F against (f(x + εX_F) − f(x − εX_F)) / 2ε.

    The relative error is |sum − cd| / max(|cd|, 1e-3 · |cd over the whole tensor|); the
    floor stops a near-zero field sum from failing on noise. `sets` defaults to `check_sets`;
    its first entry must be the whole tensor.
    """
    identity = P.identity_flat(target_node, target_component)
    sets = check_sets(ixg, identity) if sets is None else sets
    x = np.asarray(x, dtype=np.float64 if dtype == torch.float64 else np.float32)
    rows, cd_whole = [], None
    for label, idx in sets:
        if np.any(idx == identity):
            raise ValueError(f"F {label!r} contains the identity entry")
        direction = np.zeros_like(x)
        direction.reshape(-1)[idx] = x.reshape(-1)[idx]
        f_plus = forward_value(model, x + eps * direction, forcing, target_node, target_component, device, dtype)
        f_minus = forward_value(model, x - eps * direction, forcing, target_node, target_component, device, dtype)
        cd = (f_plus - f_minus) / (2 * eps)
        if cd_whole is None:
            cd_whole = cd
        s = float(np.asarray(ixg, dtype=np.float64).reshape(-1)[idx].sum())
        denom = max(abs(cd), 1e-3 * abs(cd_whole))
        rel = abs(s - cd) / denom if denom > 0 else float("inf")
        rows.append({"F": label, "n_entries": int(idx.size), "sum_ixg": s, "central_difference": cd,
                     "denominator": denom, "rel_err": rel, "pass": bool(rel <= rtol)})
    return rows


def link_check(a: np.ndarray, ref: np.ndarray, tol: float = 1e-3) -> dict:
    """max|a − ref| against `tol` · max|ref|."""
    a64, r64 = np.asarray(a, dtype=np.float64), np.asarray(ref, dtype=np.float64)
    max_diff, max_ref = float(np.max(np.abs(a64 - r64))), float(np.max(np.abs(r64)))
    return {"max_diff": max_diff, "max_ref": max_ref, "rel": max_diff / max_ref if max_ref > 0 else float("inf"),
            "tol": tol, "pass": bool(max_diff <= tol * max_ref)}


# ── files in the store folder ─────────────────────────────────────────────────

def _folder(root: Path | str, target_id: str) -> Path:
    return Path(root) / target_id


def ixg_files(root: Path | str, target_id: str) -> list[Path]:
    """Every IxG file a target folder can hold, written or partial (existing ones only)."""
    folder = _folder(root, target_id)
    names = [ixg_filename(n) for n in MODEL_NAMES] + [RANKINGS_IXG, DONE_IXG, f"{DONE_IXG}.tmp"]
    return [folder / n for n in names if (folder / n).exists()]


def is_done_ixg(root: Path | str, target_id: str) -> bool:
    return (_folder(root, target_id) / DONE_IXG).is_file()


def clear_partial_ixg(root: Path | str, target_id: str) -> list[str]:
    """Remove the IxG files of a target without `done_ixg`. Returns the names removed."""
    if is_done_ixg(root, target_id):
        raise FileExistsError(f"target {target_id} has {DONE_IXG}; refusing to clear it")
    removed = []
    for p in ixg_files(root, target_id):
        p.unlink()
        removed.append(p.name)
    return removed


def write_ixg(root: Path | str, target_id: str, tensors: dict[str, np.ndarray], meta: dict) -> None:
    """Write the 6 `ixg_<name>.npy`, then `rankings_ixg.npz`, then `done_ixg` (temp + rename).

    The IG target must be done. A done IxG target is refused; partial IxG files are removed
    first. Only IxG files are touched.
    """
    store.parse_target_id(target_id)
    if not store.is_done(root, target_id):
        raise FileNotFoundError(f"target {target_id} has no IG `done` under {root}")
    if set(tensors) != set(MODEL_NAMES):
        raise ValueError(f"tensors must have exactly {MODEL_NAMES}, got {sorted(tensors)}")
    for name, arr in tensors.items():
        if arr.dtype != np.float32 or arr.shape != store.TENSOR_SHAPE:
            raise ValueError(f"IxG {name!r}: {arr.dtype}{arr.shape}, expected float32{store.TENSOR_SHAPE}")
    if is_done_ixg(root, target_id):
        raise FileExistsError(f"target {target_id} already has {DONE_IXG}")
    clear_partial_ixg(root, target_id)

    folder = _folder(root, target_id)
    for name in MODEL_NAMES:
        np.save(folder / ixg_filename(name), tensors[name])
    np.savez(folder / RANKINGS_IXG, **{name: ranking_shares(tensors[name]) for name in MODEL_NAMES})
    tmp = folder / f"{DONE_IXG}.tmp"
    tmp.write_text(json.dumps(meta, indent=2, default=str))
    tmp.rename(folder / DONE_IXG)


def load_ixg(root: Path | str, target_id: str, names=None) -> dict[str, np.ndarray]:
    """The IxG tensors keyed by model name (default: all 6). Raises without `done_ixg`."""
    if not is_done_ixg(root, target_id):
        raise FileNotFoundError(f"target {target_id} has no {DONE_IXG} under {root}")
    names = MODEL_NAMES if names is None else tuple(names)
    unknown = set(names) - set(MODEL_NAMES)
    if unknown:
        raise KeyError(f"unknown model name(s) {sorted(unknown)}; expected {MODEL_NAMES}")
    folder = _folder(root, target_id)
    return {name: np.load(folder / ixg_filename(name)) for name in names}


def load_rankings_ixg(root: Path | str, target_id: str) -> dict[str, np.ndarray]:
    if not is_done_ixg(root, target_id):
        raise FileNotFoundError(f"target {target_id} has no {DONE_IXG} under {root}")
    with np.load(_folder(root, target_id) / RANKINGS_IXG) as z:
        return {name: z[name] for name in MODEL_NAMES}


def list_done_ixg(root: Path | str) -> list[str]:
    """Sorted ids of sub-folders that contain `done_ixg`."""
    root = Path(root)
    if not root.is_dir():
        return []
    return sorted(p.name for p in root.iterdir() if p.is_dir() and (p / DONE_IXG).is_file())
