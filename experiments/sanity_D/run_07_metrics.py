"""
Step 3 (metrics): the selected metric plus τ in the same mode, for every stored target.

For each target of `targets.target_list(cfg)` that is done in the store, runs the 4
comparisons through `metrics.compare_target`: 21 records for the selected metric and 21 for τ.
`--corr topk` uses `metrics.topk_k` and is always full-grid; `--mode` then applies to τ only.
The crop uses `metrics.crop_km`.

Writes <output_root>/metrics/per_target_metrics_<corr>-<mode>.csv with columns
target_id, comparison, member, metric, mode, k, value, device (device from the store meta).

Incremental:
  - a target whose rows in the file are exactly its 42 expected keys is read back, not recomputed;
  - a target with a partial record set has its rows dropped and is recomputed;
  - new and recomputed targets are appended; the file is rewritten atomically after each one;
  - when nothing is computed the file is not touched;
  - rows of targets no longer in the target list are kept and listed in a warning.
Targets not done in the store are listed in a warning and skipped (exit code still 0).
Known limit: the rows do not record crop_km, so changing it does not trigger a recompute.

With --ixg (IxG companion), the same runner on the Input × Gradient tensors: T and R_s are the
6 tensors of `ixg.load_ixg`, X is the stored `input`; same comparisons, columns and incremental
rules, written to <output_root>/metrics/per_target_metrics_ixg_<corr>-<mode>.csv. The device is
taken from `done_ixg`; a target without `done` or `done_ixg` is skipped as not done.
`rankings_ixg.npz` is not read (τ comes from compare_target's own shares). Refused under a
rerun config: IxG lives in the main root only. The IG metrics files are not opened.

Run (from the repo root):
    conda run -n cute_GNNs python experiments/sanity_D/run_07_metrics.py [--config <yaml>]
        [--corr spearman|pearson|topk] [--mode full|crop] [--ixg]
"""

import argparse
import csv
import json
import os
import sys
from pathlib import Path

from sanity_d import env_setup  # noqa: F401  (must come before services imports)

import numpy as np

from sanity_d import ixg as IXG
from sanity_d import metrics as MX
from sanity_d import store
from sanity_d.config import DEFAULT_CONFIG_PATH, load_config
from sanity_d.targets import grid_latlon, target_list

COLUMNS = ("target_id", "comparison", "member", "metric", "mode", "k", "value", "device")
KEY_COLUMNS = ("comparison", "member", "metric", "mode", "k")


# ── file ──────────────────────────────────────────────────────────────────────

def _cell(v) -> str:
    return "" if v is None else str(v)


def expected_keys(corr: str, mode: str, k: int) -> set[tuple[str, ...]]:
    """The 42 (comparison, member, metric, mode, k) keys of one target, as CSV strings."""
    metric_mode = "full" if corr == "topk" else mode
    k_cell = str(int(k)) if corr == "topk" else ""
    keys = set()
    for c, m, _, _ in MX._pairs():
        keys.add((c, m, corr, metric_mode, k_cell))
        keys.add((c, m, "tau", mode, ""))
    return keys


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
        for r in rows:
            w.writerow({c: _cell(r[c]) for c in COLUMNS})
    os.replace(tmp, path)


def is_complete(rows: list[dict], keys: set[tuple[str, ...]]) -> bool:
    got = [tuple(r[c] for c in KEY_COLUMNS) for r in rows]
    return len(got) == len(keys) and set(got) == keys


# ── metrics ───────────────────────────────────────────────────────────────────

def is_ready(cfg, target_id: str, use_ixg: bool) -> bool:
    attr_dir = cfg.attributions_dir
    return store.is_done(attr_dir, target_id) and (not use_ixg or IXG.is_done_ixg(attr_dir, target_id))


def target_rows(cfg, t, corr: str, mode: str, lat, lon, use_ixg: bool = False) -> list[dict]:
    attr_dir = cfg.attributions_dir
    marker = IXG.DONE_IXG if use_ixg else store.DONE
    meta = json.loads((attr_dir / t.target_id / marker).read_text())
    if "node" in meta and int(meta["node"]) != t.node:
        raise RuntimeError(f"{t.target_id}: {marker} meta node {meta['node']} != target list node {t.node}")
    if use_ixg:
        tensors = {**IXG.load_ixg(attr_dir, t.target_id),
                   **store.load_target(attr_dir, t.target_id, names=["input"])}
    else:
        tensors = store.load_target(attr_dir, t.target_id, names=store.TENSOR_NAMES)
    m = cfg["metrics"]
    records = MX.compare_target(tensors, t.node, t.component, lat, lon, corr, mode,
                                m["crop_km"], m["topk_k"])
    del tensors
    return [{"target_id": t.target_id, **r, "device": meta["device"]} for r in records]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=DEFAULT_CONFIG_PATH)
    ap.add_argument("--corr", choices=MX.METRICS, default=None, help="default: plot.corr")
    ap.add_argument("--mode", choices=MX.MODES, default=None, help="default: plot.mode")
    ap.add_argument("--ixg", action="store_true",
                    help="the Input × Gradient tensors, into per_target_metrics_ixg_<corr>-<mode>.csv")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.ixg and cfg.is_rerun:
        raise SystemExit(f"[metrics] refusing --ixg under a rerun config ({cfg.source}): IxG lives in "
                         "the main root only (python experiments/sanity_D/run_07_metrics.py --config "
                         "experiments/sanity_D/config.yaml --ixg ...)")
    corr = args.corr or cfg["plot"]["corr"]
    mode = args.mode or cfg["plot"]["mode"]
    if corr not in MX.METRICS or mode not in MX.MODES:
        raise SystemExit(f"plot.corr {corr!r} / plot.mode {mode!r} in {cfg.source} are not valid")

    metrics_dir = cfg.metrics_dir
    path = metrics_dir / f"per_target_metrics_{'ixg_' if args.ixg else ''}{corr}-{mode}.csv"
    keys = expected_keys(corr, mode, cfg["metrics"]["topk_k"])
    print(f"[metrics] corr={corr}  mode={mode}  output={path}")

    targets = target_list(cfg)
    listed = {t.target_id for t in targets}
    done = [t for t in targets if is_ready(cfg, t.target_id, args.ixg)]
    not_done = [t.target_id for t in targets if not is_ready(cfg, t.target_id, args.ixg)]

    rows = read_rows(path)
    by_target: dict[str, list[dict]] = {}
    for r in rows:
        by_target.setdefault(r["target_id"], []).append(r)
    complete = {tid for tid, rs in by_target.items() if is_complete(rs, keys)}
    stale = sorted(tid for tid in by_target if tid not in listed)

    todo = [t for t in done if t.target_id not in complete]
    read_back = [t for t in done if t.target_id in complete]
    partial = [t.target_id for t in todo if t.target_id in by_target]
    if partial:
        print(f"[metrics] {len(partial)} target(s) with a partial record set, recomputed: {partial}")
        rows = [r for r in rows if r["target_id"] not in set(partial)]

    lat = lon = None
    for i, t in enumerate(todo, 1):
        if lat is None:
            lat, lon = (np.asarray(a, dtype=np.float64) for a in grid_latlon())
        print(f"[metrics] ({i}/{len(todo)}) {t.target_id}")
        rows += target_rows(cfg, t, corr, mode, lat, lon, args.ixg)
        metrics_dir.mkdir(parents=True, exist_ok=True)
        write_rows(path, rows)

    if not_done:
        print(f"WARNING: {len(not_done)} target(s) not done in the store"
              f"{' (done and done_ixg)' if args.ixg else ''}, skipped: {not_done}",
              file=sys.stderr)
    if stale:
        print(f"WARNING: {len(stale)} target(s) in {path.name} are not in the target list, kept: {stale}",
              file=sys.stderr)
    print(f"[metrics] computed {len(todo)}, read back {len(read_back)}, not done {len(not_done)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
