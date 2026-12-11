"""
IG convergence in m (neurips_review_IG_completeness.md: Quantities): ρ and τ between the stored
IG tensors of every done completeness target, for one metric per run.

For each done target under <output_root>/completeness/ (node and component from its
scalars.json), with m from `completeness.steps`:
  - successive: (m_{i−1}, m_i) for each consecutive pair of the list;
  - vs_max:     every m below the largest, against the largest.
ρ is the selected metric (`--corr`, `--mode`; `topk` is always full with k = metrics.topk_k),
identity entry excluded; τ is Kendall τ between the 166-row ranking shares in `--mode`
(crop uses metrics.crop_km), identity entry kept. The `mode` column is the requested mode.
A target whose stored m list differs from `completeness.steps` stops the run.

Writes <output_root>/completeness/per_target_convergence_<corr>-<mode>.csv with columns
target_id, kind, m_a, m_b, metric, mode, k, rho, tau.

Refuses a rerun config (source_root set): completeness data lives in the main root only.

Incremental: a target already in the file is skipped; new targets are appended and the file is
rewritten atomically after each one. Ids in the file that are no longer done are kept.
NOTE: a target redone by run_13 after its rows were written keeps its stale rows. After
redoing a target, delete its rows (or the CSV) by hand.

Run (from the repo root):
    conda run -n cute_GNNs python experiments/sanity_D/run_14_completeness_metrics.py [--config <yaml>]
        --corr spearman|pearson|topk --mode full|crop
"""

import argparse
import sys

from sanity_d import completeness_metrics as CM
from sanity_d.config import DEFAULT_CONFIG_PATH, load_config
from sanity_d.metrics import METRICS, MODES
from sanity_d.targets import grid_latlon


SCRIPT = "run_14_completeness_metrics"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=DEFAULT_CONFIG_PATH)
    ap.add_argument("--corr", choices=METRICS, required=True)
    ap.add_argument("--mode", choices=MODES, required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    if cfg.is_rerun:
        print(f"{SCRIPT}: completeness data is computed in the main root only; {args.config} is a "
              "rerun config (source_root set)", file=sys.stderr)
        return 2
    root = cfg.completeness_dir
    steps = list(cfg["completeness"]["steps"])
    m = cfg["metrics"]
    print(f"[convergence] corr={args.corr}  mode={args.mode}  m = {steps}  "
          f"output={CM.csv_path(root, args.corr, args.mode)}")

    computed, skipped = CM.run(root, steps, args.corr, args.mode, m["crop_km"], m["topk_k"], grid_latlon)
    print(f"[convergence] computed {len(computed)}, skipped {len(skipped)} (already in the file)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
