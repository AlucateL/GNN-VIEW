"""
Build the dev fixture for the acceptance checks of tasks 09–13 (see
design_docs/tasks/neurips_review_D_XAI_sanity_checks/00_index.md#dev-fixture).

Under the config's output_root, which must lie in experiments/sanity_D/_dev*:
  1. deletes everything already there (attributions, metrics, curves, figures, tables);
  2. copies the two Laura store folders from experiments/sanity_D/attributions/ (task 05);
  3. writes scan/random_targets_resolved.csv and targets/high_error_S2.csv, both listing
     the two Laura ids, and scan/scan_state.json = {"complete": true}.

Run (from the repo root):
    conda run -n cute_GNNs python experiments/sanity_D/make_dev_fixture.py [--config <yaml>]
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from sanity_d import store
from sanity_d.config import REPO_ROOT, load_config
from sanity_d.selection import SET_COLUMNS, family_of
from sanity_d.targets import grid_latlon, nearest_node

DEFAULT_DEV_CONFIG = "experiments/sanity_D/config_dev.yaml"
SANITY_D = REPO_ROOT / "experiments" / "sanity_D"
LAURA_SOURCE = SANITY_D / "attributions"
LAURA_NODE = 21619
LAURA_LAND_OCEAN = "land"     # 31.5° N 93.0° W, Louisiana; no local land-sea mask to read it from
RANDOM_COLUMNS = ("target_id", "time", "node", "lat", "lon", "component", "land_ocean", "rank",
                  "redrawn", "original_node")


def check_dev_root(root: Path) -> None:
    """Refuse any output root outside experiments/sanity_D/_dev*: this script wipes it."""
    root = Path(root).resolve()
    try:
        rel = root.relative_to(SANITY_D)
    except ValueError:
        rel = None
    if rel is None or not rel.parts or not rel.parts[0].startswith("_dev"):
        raise SystemExit(f"refusing to build the dev fixture under {root}: the output root must "
                         f"start with {SANITY_D / '_dev'}, because everything under it is deleted")


def build(cfg) -> None:
    root = Path(cfg.output_root)
    check_dev_root(root)
    if cfg["active_sets"] != ["S2"]:
        raise SystemExit(f"the dev fixture writes only high_error_S2.csv, but active_sets is "
                         f"{cfg['active_sets']} in {cfg.source}")

    laura = cfg["laura"]
    grid_lat, grid_lon = grid_latlon()
    node = nearest_node(laura["lat"], laura["lon"], grid_lat, grid_lon)
    assert node == LAURA_NODE, f"laura lat/lon map to node {node}, expected {LAURA_NODE}"
    time = np.datetime_as_string(np.datetime64(laura["time"], "h"), unit="h")
    ids = [store.make_target_id(time, node, c) for c in laura["components"]]
    for tid in ids:
        if not store.is_done(LAURA_SOURCE, tid):
            raise SystemExit(f"{LAURA_SOURCE / tid} is missing or not done; run task 05 first: "
                             f"python experiments/sanity_D/run_02_laura.py")

    if root.exists():
        for child in root.iterdir():
            shutil.rmtree(child) if child.is_dir() and not child.is_symlink() else child.unlink()
    attr = Path(cfg.attributions_dir)
    for tid in ids:
        shutil.copytree(LAURA_SOURCE / tid, attr / tid)
        if not store.is_done(attr, tid):
            raise SystemExit(f"copy of {tid} into {attr} is not done")

    common = {
        "target_id": ids, "time": [time] * len(ids), "node": [node] * len(ids),
        "lat": [float(grid_lat[node])] * len(ids), "lon": [float(grid_lon[node])] * len(ids),
        "component": list(laura["components"]), "land_ocean": [LAURA_LAND_OCEAN] * len(ids),
        "rank": list(range(1, len(ids) + 1)),
    }
    scan, targets = Path(cfg.scan_dir), Path(cfg.targets_dir)
    scan.mkdir(parents=True)
    targets.mkdir(parents=True)
    rand = pd.DataFrame({**common, "redrawn": [False] * len(ids), "original_node": [node] * len(ids)})
    rand.loc[:, list(RANDOM_COLUMNS)].to_csv(scan / "random_targets_resolved.csv", index=False)
    s2 = pd.DataFrame({**common, "family": [family_of(c) for c in laura["components"]],
                       "error": [np.nan] * len(ids)})
    s2.loc[:, list(SET_COLUMNS)].to_csv(targets / "high_error_S2.csv", index=False)
    (scan / "scan_state.json").write_text(json.dumps({"complete": True}) + "\n")
    print(f"dev fixture built under {root}: {', '.join(ids)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=DEFAULT_DEV_CONFIG)
    build(load_config(ap.parse_args().config))


if __name__ == "__main__":
    main()
