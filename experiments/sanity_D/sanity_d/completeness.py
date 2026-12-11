"""IG completeness per step count m: the computation, the storage and the public loader.

Design: Quantities and Location of neurips_review_IG_completeness.md. The only writer into
`<output_root>/completeness/`; `attributions/` is only read.

One folder per target id:
  ig_m{m:03d}.npy   the trained model's IG tensor at m steps, float32 `(2, 29040, 83)`
  scalars.json      f_x, f_base, delta_f, x_t, delta_delta, the gaps per m, the consistency check
  done              run metadata as JSON; written last, so its presence means complete

Next to the folders:
  per_target_completeness.csv   one row per done target × m, rebuilt from every scalars.json
  timing.csv                    one row per computed target

Gaps are in normalized units (σ of the target variable). gap_pct = 100 · abs_gap / |Δf| is
the headline; gap_learned_pct divides by the learned change Δδ = Δf − x_t instead. Each is
NaN when its denominator is below `NAN_BELOW`.
"""

from __future__ import annotations

import csv
import json
import math
import os
import shutil
import time
from pathlib import Path

import numpy as np

from .metrics import component_index, ranking_shares
from .store import FORCING_SHAPE, TENSOR_SHAPE

DONE = "done"
SCALARS = "scalars.json"
CSV_FILE = "per_target_completeness.csv"
TIMING_FILE = "timing.csv"
CSV_COLUMNS = ("target_id", "sets", "m", "f_x", "f_base", "delta_f", "x_t", "delta_delta",
               "sum_ig", "abs_gap", "gap_pct", "gap_learned_pct")
TIMING_COLUMNS = ("target_id", "device", "m_list", "seconds_per_m", "seconds_forward", "seconds_total")

NAN_BELOW = 0.01           # σ; |Δf| or |Δδ| below this gives a NaN relative gap
CONSISTENCY_RTOL = 1e-3    # max |IG_m − IG_D| ≤ rtol · max |IG_D|
TOP_N = 10                 # ranking rows that must be identical, in order


def ig_filename(m: int) -> str:
    return f"ig_m{int(m):03d}.npy"


# ── targets ───────────────────────────────────────────────────────────────────

def merge_targets(*groups) -> list:
    """Concatenate target groups in order, keeping each id once at its first position, with the
    union of its sets (in first-seen order). The inputs are not modified."""
    by_id: dict = {}
    for group in groups:
        for t in group:
            if t.target_id in by_id:
                kept = by_id[t.target_id]
                kept.sets += [s for s in t.sets if s not in kept.sets]
            else:
                by_id[t.target_id] = type(t)(**{**t.__dict__, "sets": list(t.sets)})
    return list(by_id.values())


def ordered_targets(cfg, only_laura: bool = False) -> list:
    """Laura (both components), then `completeness.sets[0]`, then `completeness.sets[1]`."""
    from .targets import laura_targets, targets_of_set  # noqa: PLC0415

    groups = [laura_targets(cfg)]
    if not only_laura:
        groups += [targets_of_set(cfg, s) for s in cfg["completeness"]["sets"]]
    return merge_targets(*groups)


# ── quantities ────────────────────────────────────────────────────────────────

def sum_ig(tensor) -> float:
    """Sum of every entry, identity entry included, accumulated in float64."""
    return float(np.sum(np.asarray(tensor), dtype=np.float64))


def _ratio_pct(num: float, den: float) -> float:
    return 100.0 * num / abs(den) if abs(den) >= NAN_BELOW else math.nan


def gaps(sum_ig_m: float, delta_f: float, delta_delta: float) -> dict:
    abs_gap = abs(sum_ig_m - delta_f)
    return {"sum_ig": float(sum_ig_m), "abs_gap": float(abs_gap),
            "gap_pct": _ratio_pct(abs_gap, delta_f), "gap_learned_pct": _ratio_pct(abs_gap, delta_delta)}


def base_scalars(f_x: float, f_base: float, x_t: float) -> dict:
    delta_f = f_x - f_base
    return {"f_x": float(f_x), "f_base": float(f_base), "delta_f": float(delta_f),
            "x_t": float(x_t), "delta_delta": float(delta_f - x_t)}


def _top_rows(tensor) -> list[int]:
    shares = ranking_shares(tensor)
    return [int(i) for i in np.argsort(-shares, kind="stable")[:TOP_N]]


def consistency(ig_m, ig_d) -> dict:
    """Compare the tensor at m = ig.steps with the stored D trained tensor."""
    max_diff = float(np.max(np.abs(np.asarray(ig_m, np.float64) - np.asarray(ig_d, np.float64))))
    max_d = float(np.max(np.abs(ig_d)))
    top_m, top_d = _top_rows(ig_m), _top_rows(ig_d)
    ratio = max_diff / max_d if max_d > 0 else math.inf
    return {"max_abs_diff": max_diff, "max_abs_ig_d": max_d, "ratio": ratio,
            "top10_m": top_m, "top10_d": top_d, "top10_identical": top_m == top_d,
            "passed": bool(ratio <= CONSISTENCY_RTOL and top_m == top_d)}


def check_consistency(target_id: str, result: dict) -> None:
    if not result["passed"]:
        raise RuntimeError(
            f"consistency check failed for {target_id}: max |IG_m − IG_D| = {result['max_abs_diff']:.6g}, "
            f"max |IG_D| = {result['max_abs_ig_d']:.6g} (ratio {result['ratio']:.3g}, limit "
            f"{CONSISTENCY_RTOL}); top-{TOP_N} rows identical: {result['top10_identical']} "
            f"({result['top10_m']} vs {result['top10_d']})")


# ── model calls ───────────────────────────────────────────────────────────────

def _torch_inputs(x: np.ndarray, forcing: np.ndarray, device: str):
    import torch  # noqa: PLC0415

    if x.shape != TENSOR_SHAPE or forcing.shape != FORCING_SHAPE:
        raise ValueError(f"inputs {x.shape}, forcing {forcing.shape}; expected {TENSOR_SHAPE}, {FORCING_SHAPE}")
    t = torch.from_numpy(np.ascontiguousarray(x)).to(device=device, dtype=torch.float32)
    f = torch.from_numpy(np.ascontiguousarray(forcing))[None].to(device=device, dtype=torch.float32)
    return t[0:1], t[1:2], f


def forward_pair(model, x: np.ndarray, forcing: np.ndarray, node: int, comp_idx: int,
                 device: str) -> tuple[float, float]:
    """f(x) and f(x′): the model at the target with the real state, and with both state steps at
    zero; the real forcing in both. Batch 1, no grad."""
    import torch  # noqa: PLC0415

    prev, prev_prev, f = _torch_inputs(x, forcing, device)
    out = []
    with torch.no_grad():
        for a, b in ((prev, prev_prev), (torch.zeros_like(prev), torch.zeros_like(prev_prev))):
            pred = model(a, b, f)
            if not isinstance(pred, torch.Tensor) or tuple(pred.shape) != (1, TENSOR_SHAPE[1], TENSOR_SHAPE[2]):
                raise RuntimeError(f"model output {type(pred).__name__} "
                                   f"{getattr(pred, 'shape', None)}; expected a (1, 29040, 83) tensor")
            out.append(float(pred[0, int(node), int(comp_idx)].item()))
    return out[0], out[1]


def ig_tensor(model, x: np.ndarray, forcing: np.ndarray, node: int, comp_idx: int, m: int,
              batch_size: int, device: str) -> np.ndarray:
    """IG at m steps, called as attribute.attribute_target calls it."""
    import torch  # noqa: PLC0415

    from . import env_setup  # noqa: F401, PLC0415  (must come before services imports)
    from services.integrated_gradients import integrated_gradients_from_inputs  # noqa: PLC0415

    prev, prev_prev, f = _torch_inputs(x, forcing, device)
    out = integrated_gradients_from_inputs(model, prev, prev_prev, f, target_idx=comp_idx,
                                           target_node=int(node), steps=int(m),
                                           batch_size=batch_size, device=device)
    del prev, prev_prev, f
    # The service clears the pool only on CUDA. On MPS the cached blocks of earlier m runs
    # piled up until m = 128 ran out of memory, so release them after every run.
    if str(device).startswith("mps"):
        torch.mps.empty_cache()
    if out.shape != TENSOR_SHAPE or out.dtype != np.float32:
        raise RuntimeError(f"IG at m={m}: {out.dtype}{out.shape}, expected float32{TENSOR_SHAPE}")
    return out


# ── storage ───────────────────────────────────────────────────────────────────

def _folder(root, target_id: str) -> Path:
    return Path(root) / target_id


def is_done(root, target_id: str) -> bool:
    return (_folder(root, target_id) / DONE).is_file()


def list_done(root) -> list[str]:
    root = Path(root)
    if not root.is_dir():
        return []
    return sorted(p.name for p in root.iterdir() if p.is_dir() and (p / DONE).is_file())


def start_target(root, target_id: str, *, overwrite: bool = False) -> Path:
    """Empty folder for a target. A done target is refused unless `overwrite`; then `done` goes
    first, so an interrupted overwrite leaves a not-done folder. A not-done folder is cleared."""
    folder = _folder(root, target_id)
    if is_done(root, target_id):
        if not overwrite:
            raise FileExistsError(f"target {target_id} is already done (pass overwrite=True): {folder}")
        (folder / DONE).unlink()
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    return folder


def write_ig(root, target_id: str, m: int, tensor: np.ndarray) -> None:
    if tensor.shape != TENSOR_SHAPE or tensor.dtype != np.float32:
        raise ValueError(f"IG at m={m}: {tensor.dtype}{tensor.shape}, expected float32{TENSOR_SHAPE}")
    np.save(_folder(root, target_id) / ig_filename(m), tensor)


def _json_safe(v):
    if isinstance(v, float) and not math.isfinite(v):
        return None
    if isinstance(v, dict):
        return {k: _json_safe(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_json_safe(x) for x in v]
    return v


def write_scalars(root, target_id: str, scalars: dict) -> None:
    (_folder(root, target_id) / SCALARS).write_text(json.dumps(_json_safe(scalars), indent=2))


def write_done(root, target_id: str, meta: dict) -> None:
    folder = _folder(root, target_id)
    tmp = folder / f"{DONE}.tmp"
    tmp.write_text(json.dumps(meta, indent=2, default=str))
    tmp.rename(folder / DONE)


def _nan_from_none(v):
    if v is None:
        return math.nan
    if isinstance(v, dict):
        return {k: _nan_from_none(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_nan_from_none(x) for x in v]
    return v


def load_scalars(root, target_id: str) -> dict:
    """scalars.json of a done target; null values come back as NaN."""
    if not is_done(root, target_id):
        raise FileNotFoundError(f"completeness target {target_id} is not done under {root}")
    return _nan_from_none(json.loads((_folder(root, target_id) / SCALARS).read_text()))


def load_ig(root, target_id: str, m: int) -> np.ndarray:
    """The stored IG tensor at m steps of a done target."""
    if not is_done(root, target_id):
        raise FileNotFoundError(f"completeness target {target_id} is not done under {root}")
    path = _folder(root, target_id) / ig_filename(m)
    if not path.is_file():
        raise FileNotFoundError(f"completeness target {target_id} has no tensor for m={m}: {path}")
    return np.load(path)


def _fmt(v) -> str:
    return "nan" if isinstance(v, float) and math.isnan(v) else repr(v) if isinstance(v, float) else str(v)


def rebuild_csv(root, order: list[str] | None = None) -> Path:
    """Rewrite per_target_completeness.csv from every done target's scalars.json: ids in `order`
    first, in that order, then the other done ids sorted; m ascending inside each target."""
    root = Path(root)
    done = list_done(root)
    pos = {tid: i for i, tid in enumerate(order or [])}
    ids = sorted(done, key=lambda t: (0, pos[t], "") if t in pos else (1, 0, t))
    rows = []
    for tid in ids:
        s = load_scalars(root, tid)
        for p in sorted(s["per_m"], key=lambda r: r["m"]):
            rows.append({"target_id": tid, "sets": ";".join(s["sets"]), "m": p["m"],
                         **{k: s[k] for k in ("f_x", "f_base", "delta_f", "x_t", "delta_delta")},
                         **{k: p[k] for k in ("sum_ig", "abs_gap", "gap_pct", "gap_learned_pct")}})
    path = root / CSV_FILE
    tmp = path.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        w.writeheader()
        w.writerows({k: _fmt(v) for k, v in r.items()} for r in rows)
    os.replace(tmp, path)
    return path


def write_timing_row(root, row: dict) -> None:
    """Replace the target's row (if any) and rewrite timing.csv through a temp file + rename."""
    path = Path(root) / TIMING_FILE
    rows = []
    if path.is_file():
        with open(path, newline="") as f:
            rows = [r for r in csv.DictReader(f) if r["target_id"] != row["target_id"]]
    rows.append(row)
    tmp = path.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=TIMING_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


# ── one target ────────────────────────────────────────────────────────────────

def compute_target(cfg, model, target, device: str, meta: dict) -> dict:
    """Compute and store one target, every m; `done` last. Returns its timing row.

    Raises (leaving the target without `done`) if its D folder is not done, if D's ig_steps
    differs from `ig.steps`, or if the consistency check at m = ig.steps fails."""
    from . import store  # noqa: PLC0415
    from .forcing_guard import check_forcing  # noqa: PLC0415

    root, tid = cfg.completeness_dir, target.target_id
    ig_steps, batch = cfg["ig"]["steps"], cfg["ig"]["batch_size"]
    steps = list(cfg["completeness"]["steps"])

    d_meta_path = Path(cfg.attributions_dir) / tid / store.DONE
    if not d_meta_path.is_file():
        raise FileNotFoundError(f"target {tid}: no D attribution `done` under {cfg.attributions_dir}")
    d_ig_steps = json.loads(d_meta_path.read_text()).get("ig_steps")
    if d_ig_steps != ig_steps:
        raise ValueError(f"target {tid}: D tensor was computed with ig_steps={d_ig_steps}, "
                         f"config ig.steps={ig_steps}")
    d = store.load_target(cfg.attributions_dir, tid, ("input", "forcing", "trained"))
    x, forcing = d["input"], d["forcing"]
    check_forcing(forcing)

    comp_idx = component_index(target.component)
    start_target(root, tid)
    t0 = time.perf_counter()
    f_x, f_base = forward_pair(model, x, forcing, target.node, comp_idx, device)
    seconds_forward = time.perf_counter() - t0
    scalars = {"target_id": tid, "component": target.component, "node": int(target.node),
               "sets": list(target.sets),
               **base_scalars(f_x, f_base, float(x[0, target.node, comp_idx])), "per_m": []}

    seconds_per_m, check = [], None
    for m in steps:
        t1 = time.perf_counter()
        ig = ig_tensor(model, x, forcing, target.node, comp_idx, m, batch, device)
        seconds_per_m.append(time.perf_counter() - t1)
        write_ig(root, tid, m, ig)
        scalars["per_m"].append({"m": int(m), **gaps(sum_ig(ig), scalars["delta_f"], scalars["delta_delta"])})
        if m == ig_steps:
            check = consistency(ig, d["trained"])
            check_consistency(tid, check)
        del ig
    scalars["consistency"] = check
    write_scalars(root, tid, scalars)
    seconds_total = time.perf_counter() - t0
    write_done(root, tid, {**meta, "target_id": tid, "device": device, "m_list": steps,
                           "ig_batch_size": batch, "consistency": check,
                           "seconds_forward": seconds_forward, "seconds_per_m": seconds_per_m,
                           "seconds_total": seconds_total})
    return {"target_id": tid, "device": device, "m_list": ";".join(str(m) for m in steps),
            "seconds_per_m": ";".join(f"{s:.3f}" for s in seconds_per_m),
            "seconds_forward": f"{seconds_forward:.3f}", "seconds_total": f"{seconds_total:.3f}"}
