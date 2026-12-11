"""Convergence of IG in m: ρ and τ between the stored tensors of one target at different m.

Design: Quantities ("Successive-m similarity", "Also computed", "Storage") of
neurips_review_IG_completeness.md; the metrics are the D doc's, through `sanity_d.metrics`.

For a step list m_0 < … < m_n, the pairs of one target are
  successive  (m_{i−1}, m_i) for i = 1..n
  vs_max      (m_i, m_n)     for i = 0..n−1
and each pair gives one row with
  ρ  the selected metric on |IG|, identity entry excluded: `full` over all other entries,
     `crop` also restricted to the crop square; `topk` is always full with k = metrics.topk_k;
  τ  Kendall τ between the 166-row ranking shares, identity entry kept, full-grid shares in
     `full` mode and crop shares in `crop` mode.
The `mode` column is the requested mode, also for `topk` (as in D).

One CSV per metric, `<completeness_dir>/per_target_convergence_<corr>-<mode>.csv`. A target
already in the file is skipped, so a target redone by run_13 keeps its stale rows until they
are deleted by hand. The file is rewritten through a temp file + rename after each target.
"""

from __future__ import annotations

import csv
import json
import os
from collections.abc import Callable
from pathlib import Path

import numpy as np

from . import completeness as C
from .metrics import (METRICS, MODES, _corr, _masked_abs, _ranks, _standardize, _topk_indices,
                      crop_node_mask, identity_mask, kendall_tau, ranking_shares)

COLUMNS = ("target_id", "kind", "m_a", "m_b", "metric", "mode", "k", "rho", "tau")


def csv_path(root, corr: str, mode: str) -> Path:
    return Path(root) / f"per_target_convergence_{corr}-{mode}.csv"


def pairs(steps) -> list[tuple[str, int, int]]:
    """(kind, m_a, m_b): the successive pairs, then every m against the largest, by ascending m_a."""
    ms = sorted(int(m) for m in steps)
    if len(ms) < 2 or len(set(ms)) != len(ms):
        raise ValueError(f"step list {list(steps)} needs at least 2 distinct values")
    out = [("successive", a, b) for a, b in zip(ms[:-1], ms[1:])]
    out += [("vs_max", a, ms[-1]) for a in ms[:-1]]
    return out


# ── one target ────────────────────────────────────────────────────────────────

def target_rows(load: Callable[[int], np.ndarray], steps, node: int, component: str, lat, lon,
                corr: str, mode: str, crop_km: float, k: int) -> list[dict]:
    """ρ and τ for every pair of `steps`, from `load(m)` → the IG tensor at m. Each tensor is
    loaded once and reduced at once to its prepared vector and shares; at most three prepared
    tensors (the largest m, the previous m and the current m) are held at a time.
    Returns the rows without `target_id`, in `pairs` order."""
    if corr not in METRICS:
        raise ValueError(f"corr {corr!r} not in {METRICS}")
    if mode not in MODES:
        raise ValueError(f"mode {mode!r} not in {MODES}")

    ident = identity_mask(node, component)
    crop = crop_node_mask(lat, lon, node, crop_km) if mode == "crop" else None
    entry = ident if (corr == "topk" or mode == "full") else ident & crop[None, :, None]

    def prepare(m: int):
        t = load(m)
        if corr == "pearson":
            p = _standardize(_masked_abs(t, entry))
        elif corr == "spearman":
            p = _standardize(_ranks(t, entry))
        else:
            p = _topk_indices(t, k, entry)
        return p, ranking_shares(t, crop)

    def score(pa, pb) -> float:
        if corr == "topk":
            return np.intersect1d(pa, pb, assume_unique=True).size / k
        return _corr(pa, pb)

    ms = sorted(int(m) for m in steps)
    values: dict[tuple[str, int, int], tuple[float, float]] = {}
    top = prepare(ms[-1])
    prev = None
    for m in ms[:-1]:
        cur = prepare(m)
        if prev is not None:
            values[("successive", prev[0], m)] = (score(prev[1][0], cur[0]), kendall_tau(prev[1][1], cur[1]))
        values[("vs_max", m, ms[-1])] = (score(cur[0], top[0]), kendall_tau(cur[1], top[1]))
        prev = (m, cur)
    values[("successive", prev[0], ms[-1])] = (score(prev[1][0], top[0]), kendall_tau(prev[1][1], top[1]))

    return [{"kind": kind, "m_a": a, "m_b": b, "metric": corr, "mode": mode,
             "k": int(k) if corr == "topk" else None,
             "rho": values[(kind, a, b)][0], "tau": values[(kind, a, b)][1]}
            for kind, a, b in pairs(ms)]


def check_m_list(root, target_id: str, steps) -> None:
    """Raise if the target's stored m list (its `done` meta) differs from `steps`."""
    meta = json.loads((Path(root) / target_id / C.DONE).read_text())
    stored = [int(m) for m in meta.get("m_list", [])]
    if stored != [int(m) for m in steps]:
        raise ValueError(f"completeness target {target_id}: stored m_list {stored} differs from "
                         f"completeness.steps {list(steps)}")


def compute_target(root, target_id: str, steps, lat, lon, corr: str, mode: str,
                   crop_km: float, k: int) -> list[dict]:
    """Rows of one done target, node and component from its scalars.json."""
    check_m_list(root, target_id, steps)
    s = C.load_scalars(root, target_id)
    rows = target_rows(lambda m: C.load_ig(root, target_id, m), steps, int(s["node"]), s["component"],
                       lat, lon, corr, mode, crop_km, k)
    return [{"target_id": target_id, **r} for r in rows]


# ── file ──────────────────────────────────────────────────────────────────────

def _cell(v) -> str:
    if v is None:
        return ""
    return repr(float(v)) if isinstance(v, float) else str(v)


def read_rows(path: Path) -> list[dict]:
    """Existing rows as strings, exactly as stored, so a rewrite keeps them byte for byte."""
    if not path.is_file():
        return []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        if tuple(reader.fieldnames or ()) != COLUMNS:
            raise ValueError(f"{path}: columns {reader.fieldnames}, expected {list(COLUMNS)}")
        return list(reader)


def write_rows(path: Path, rows: list[dict]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows({c: _cell(r[c]) for c in COLUMNS} for r in rows)
    os.replace(tmp, path)


def run(root, steps, corr: str, mode: str, crop_km: float, k: int,
        latlon: Callable[[], tuple]) -> tuple[list[str], list[str]]:
    """Compute every done target under `root` not yet in the CSV and append it, rewriting the
    file after each target. `latlon()` is called once, only if something is computed.
    Returns (computed ids, skipped ids)."""
    root = Path(root)
    path = csv_path(root, corr, mode)
    rows = read_rows(path)
    present = {r["target_id"] for r in rows}
    done = C.list_done(root)
    todo = [t for t in done if t not in present]
    skipped = [t for t in done if t in present]

    lat = lon = None
    for i, tid in enumerate(todo, 1):
        if lat is None:
            lat, lon = (np.asarray(a, dtype=np.float64) for a in latlon())
        print(f"[convergence] ({i}/{len(todo)}) {tid}")
        rows += compute_target(root, tid, steps, lat, lon, corr, mode, crop_km, k)
        write_rows(path, rows)
    return todo, skipped
