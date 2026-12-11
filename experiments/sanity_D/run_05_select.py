"""
Step 3c: select the high-error target sets from the scan's candidate table.

Reads   <output_root>/scan/candidates.csv, scan/scan_state.json (must be complete)
Writes  <output_root>/targets/high_error_S{n}.csv for each set in `active_sets`
        <output_root>/targets/selection_log.txt

Deterministic: rerunning on the same candidates overwrites the outputs with identical files.

Run (from the repo root):
    conda run -n cute_GNNs python experiments/sanity_D/run_05_select.py [--config <yaml>]
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

from sanity_d.config import DEFAULT_CONFIG_PATH, SET_NAMES, load_config
from sanity_d.selection import check_scan_complete, select_set, set_rules


def run(cfg) -> None:
    check_scan_complete(cfg)
    cand_path = Path(cfg.scan_dir) / "candidates.csv"
    if not cand_path.is_file():
        raise FileNotFoundError(f"{cand_path} is missing; create it with: "
                                f"python experiments/sanity_D/run_04_scan.py --config {cfg.source}")
    candidates = pd.read_csv(cand_path)
    n = cfg["targets"]["n_high_error"]
    rules = set_rules(cfg)

    out_dir = Path(cfg.targets_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log = [f"config: {cfg.source}", f"candidates: {cand_path} ({len(candidates)} rows)", f"n: {n}"]
    for name in (s for s in SET_NAMES if s in cfg["active_sets"]):
        cap, tl = rules[name]
        picked, lines = select_set(candidates, cap, tl, n)
        path = out_dir / f"high_error_{name}.csv"
        picked.to_csv(path, index=False)
        log += ["", f"== {name}: family_cap={cap}, time_location={tl}, picked {len(picked)} of {n} =="]
        log += lines
        if len(picked) < n:
            print(f"WARNING: {name}: candidates ran out, {len(picked)} of {n} picked", file=sys.stderr)
        print(f"{name}: {len(picked)} targets → {path}")
    (out_dir / "selection_log.txt").write_text("\n".join(log) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=DEFAULT_CONFIG_PATH)
    cfg = load_config(ap.parse_args().config)
    if cfg.is_rerun:
        raise SystemExit(f"[select] refusing a rerun config ({cfg.source}): a rerun reads the main root's "
                         f"target sets and is never reselected. For the rerun's IG run: python "
                         f"experiments/sanity_D/run_06_attribute.py --config {cfg.source} --from-stored")
    run(cfg)


if __name__ == "__main__":
    main()
