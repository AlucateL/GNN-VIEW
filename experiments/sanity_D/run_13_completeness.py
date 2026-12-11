"""
IG completeness per step count m (neurips_review_IG_completeness.md: Quantities, Location).

For every target, in order: the two Laura targets, then `completeness.sets[0]` (rand), then
`completeness.sets[1]` (S2); each id once, with the union of its sets. Per target, from its
stored D inputs (nothing is fetched):
  - f(x) and f(x′) of the trained re-export (both state steps at zero, real forcing);
  - the trained IG tensor at every m of `completeness.steps`, each a separate run;
  - the consistency check of the m = ig.steps tensor against the stored D trained tensor
    (a failure stops the run there, leaving the target without `done`).

The resumption unit is the target: a target with `done` is skipped, one without is redone in
full, every m. The trained model is loaded once per run. At the end of every run, one
checkpoint table per done Laura target is printed (rows m; gap_pct, gap_learned_pct, abs_gap).

Writes only under <output_root>/completeness/, through sanity_d.completeness. Refuses a rerun
config (source_root set): completeness data lives in the main root only.

Run (from the repo root):
    conda run -n cute_GNNs python experiments/sanity_D/run_13_completeness.py [--config <yaml>] [--only laura] [--limit N] [--dry-run]
"""

import argparse
import math
import subprocess
import sys

from sanity_d import env_setup  # noqa: F401  (must come before services imports)

import torch

from sanity_d import completeness as C
from sanity_d import models as M
from sanity_d.config import DEFAULT_CONFIG_PATH, load_config, resolve_device
from sanity_d.targets import LAURA


SCRIPT = "run_13_completeness"


def git_info() -> dict:
    run = lambda *a: subprocess.run(["git", *a], cwd=M.REPO_ROOT, capture_output=True,  # noqa: E731
                                    text=True, check=True).stdout.strip()
    return {"git_hash": run("rev-parse", "HEAD"), "git_dirty": bool(run("status", "--porcelain"))}


def _cell(v: float, fmt: str) -> str:
    return "–" if math.isnan(v) else format(v, fmt)


def print_checkpoint(root, laura_ids: list[str]) -> None:
    for tid in laura_ids:
        if not C.is_done(root, tid):
            continue
        s = C.load_scalars(root, tid)
        print(f"\n[completeness] {tid}  Δf = {s['delta_f']:.6g} σ, x_t = {s['x_t']:.6g} σ, "
              f"Δδ = {s['delta_delta']:.6g} σ")
        print(f"{'m':>5}  {'gap_pct':>12}  {'gap_learned_pct':>16}  {'abs_gap (σ)':>12}")
        for p in sorted(s["per_m"], key=lambda r: r["m"]):
            print(f"{p['m']:>5}  {_cell(p['gap_pct'], '.4g'):>12}  "
                  f"{_cell(p['gap_learned_pct'], '.4g'):>16}  {_cell(p['abs_gap'], '.4g'):>12}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=DEFAULT_CONFIG_PATH)
    ap.add_argument("--only", choices=["laura"], default=None,
                    help="restrict the run to the two Laura targets")
    ap.add_argument("--limit", type=int, default=None,
                    help="stop after computing N targets (skipped done targets don't count)")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the ordered target ids, their sets and which are done, then exit")
    args = ap.parse_args()
    if args.limit is not None and args.limit < 1:
        ap.error("--limit must be a positive int")
    cfg = load_config(args.config)
    if cfg.is_rerun:
        print(f"{SCRIPT}: completeness data is computed in the main root only; {args.config} is a "
              "rerun config (source_root set)", file=sys.stderr)
        return 2
    root = cfg.completeness_dir

    targets = C.ordered_targets(cfg, only_laura=args.only == "laura")
    full_order = [t.target_id for t in (C.ordered_targets(cfg) if args.only else targets)]
    laura_ids = [t.target_id for t in targets if LAURA in t.sets]
    done = {t.target_id for t in targets if C.is_done(root, t.target_id)}
    print(f"[completeness] output_root={cfg.output_root}  {len(targets)} targets, {len(done)} done, "
          f"m = {cfg['completeness']['steps']}")
    if args.dry_run:
        for i, t in enumerate(targets, 1):
            state = "done" if t.target_id in done else "todo"
            print(f"{i:4d}  {state}  {t.target_id}  sets={';'.join(t.sets)}")
        return 0

    todo = [t for t in targets if t.target_id not in done]
    if args.limit is not None:
        todo = todo[:args.limit]
    if todo:
        device = resolve_device(cfg["device"])
        print(f"[completeness] device={device}  loading the trained model from {cfg.models_dir}")
        model = M.load_model(cfg, M.TRAINED, device)
        meta = {"ig_steps": cfg["ig"]["steps"], **git_info(), "torch_version": torch.__version__}
        root.mkdir(parents=True, exist_ok=True)
        for i, t in enumerate(todo, 1):
            print(f"[completeness] {i}/{len(todo)}  {t.target_id}  sets={';'.join(t.sets)}")
            try:
                row = C.compute_target(cfg, model, t, device, {**meta, "sets": t.sets})
            except Exception as e:
                print(f"[completeness] FAILED on target {t.target_id}: {type(e).__name__}: {e}",
                      file=sys.stderr)
                raise
            C.write_timing_row(root, row)
            C.rebuild_csv(root, full_order)
            print(f"[completeness]   done in {float(row['seconds_total']):.1f} s")
        print(f"[completeness] computed {len(todo)} targets")
    else:
        print("[completeness] nothing to compute")

    print_checkpoint(root, laura_ids)
    return 0


if __name__ == "__main__":
    sys.exit(main())
