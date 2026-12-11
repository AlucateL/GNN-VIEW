"""Which targets, in which order: the single source for the attribution, metrics,
perturbation and plot steps.

`target_list(cfg)` order: the random set (file rank order), S2 if active, the other active
sets in S1, S3, S4 order, then `extra_targets` in config order. Deduplicated by target id:
a target keeps its first position and `sets` lists every set it is in.
Both functions refuse to run on an incomplete scan, so they never return a shorter list.

`laura_targets(cfg)`: the two Fig. 3 (Laura) targets of Step 1b, in `laura.components` order,
with `sets == ["laura"]`, for Step 7c (D4_new_laura). They are not part of `target_list`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from sanity_d.selection import check_scan_complete, format_time, great_circle_km
from sanity_d.store import is_done, make_target_id

RANDOM = "rand"
EXTRA = "extra"
LAURA = "laura"
_SET_ORDER = ("S2", "S1", "S3", "S4")
_FILE_COLUMNS = ("target_id", "time", "node", "lat", "lon", "component", "rank")


@dataclass
class Target:
    target_id: str
    time: str            # YYYY-MM-DDTHH
    node: int
    lat: float
    lon: float
    component: str
    sets: list[str] = field(default_factory=list)


def grid_latlon() -> tuple[np.ndarray, np.ndarray]:
    """Model node order, longitude in [-180, 180], from backend/data/grid/grid_lat_lon.pt."""
    from sanity_d import env_setup  # noqa: F401, PLC0415  (before services imports)
    from services.inference import load_grid  # noqa: PLC0415

    g = load_grid()
    return g["lat"], g["lon"]


def nearest_node(lat: float, lon: float, grid_lat: np.ndarray, grid_lon: np.ndarray) -> int:
    """Great-circle nearest grid node; ties go to the lowest node index."""
    return int(np.argmin(great_circle_km(lat, lon, grid_lat, grid_lon)))


def _fig3_nearest_node(lat: float, lon: float, grid_lat: np.ndarray, grid_lon: np.ndarray) -> int:
    """Fig. 3's node formula (notebooks/figure3_builder.node_index, run_02_laura.py, sec_d1):
    squared degree distance with wrapped longitude. The stored Laura folders use this node."""
    return int(np.argmin((grid_lat - lat) ** 2 + (((grid_lon - lon + 180) % 360) - 180) ** 2))


def state_column_names() -> list[str]:
    from sanity_d import env_setup  # noqa: F401, PLC0415
    from precompute_timeline import _era5_column_names  # noqa: PLC0415

    return _era5_column_names()


def _set_path(cfg, set_name: str) -> tuple[Path, str]:
    if set_name == RANDOM:
        return (Path(cfg.scan_dir) / "random_targets_resolved.csv",
                f"python experiments/sanity_D/run_04_scan.py --config {cfg.source}")
    return (Path(cfg.targets_dir) / f"high_error_{set_name}.csv",
            f"python experiments/sanity_D/run_05_select.py --config {cfg.source}")


def _read_set(cfg, set_name: str) -> list[Target]:
    path, cmd = _set_path(cfg, set_name)
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing; create it with: {cmd}")
    df = pd.read_csv(path)
    missing = [c for c in _FILE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    df = df.sort_values("rank", kind="mergesort")
    out = []
    for r in df.itertuples(index=False):
        tid = make_target_id(r.time, int(r.node), r.component)
        if tid != r.target_id:
            raise ValueError(f"{path}: target_id {r.target_id!r} does not match its "
                             f"time/node/component, which give {tid!r}")
        out.append(Target(tid, format_time(r.time), int(r.node), float(r.lat), float(r.lon),
                          r.component, [set_name]))
    return out


def _extra_targets(cfg) -> list[Target]:
    entries = cfg["extra_targets"]
    if not entries:
        return []
    columns = set(state_column_names())
    grid_lat, grid_lon = grid_latlon()
    out = []
    for i, e in enumerate(entries):
        if e["component"] not in columns:
            raise ValueError(f"extra_targets[{i}].component: {e['component']!r} is not a state column")
        node = nearest_node(e["lat"], e["lon"], grid_lat, grid_lon)
        out.append(Target(make_target_id(e["time"], node, e["component"]), format_time(e["time"]),
                          node, float(grid_lat[node]), float(grid_lon[node]), e["component"], [EXTRA]))
    return out


def laura_targets(cfg) -> list[Target]:
    """The two Laura targets, in `laura.components` order, each with `sets == ["laura"]`.
    Each target's attributions folder must exist and be done."""
    columns = set(state_column_names())
    grid_lat, grid_lon = grid_latlon()
    la = cfg["laura"]
    node = _fig3_nearest_node(la["lat"], la["lon"], grid_lat, grid_lon)
    out = []
    for comp in la["components"]:
        if comp not in columns:
            raise ValueError(f"laura.components: {comp!r} is not a state column")
        tid = make_target_id(la["time"], node, comp)
        if not is_done(cfg.attributions_dir, tid):
            raise FileNotFoundError(f"{Path(cfg.attributions_dir) / tid}: missing or not done; "
                                    f"create it with: python experiments/sanity_D/run_02_laura.py "
                                    f"--config {cfg.source}")
        out.append(Target(tid, format_time(la["time"]), node, float(grid_lat[node]),
                          float(grid_lon[node]), comp, [LAURA]))
    return out


def target_list(cfg) -> list[Target]:
    check_scan_complete(cfg)
    groups = [_read_set(cfg, RANDOM)]
    groups += [_read_set(cfg, s) for s in _SET_ORDER if s in cfg["active_sets"]]
    groups.append(_extra_targets(cfg))

    by_id: dict[str, Target] = {}
    for group in groups:
        for t in group:
            if t.target_id in by_id:
                kept = by_id[t.target_id]
                kept.sets += [s for s in t.sets if s not in kept.sets]
            else:
                by_id[t.target_id] = t
    return list(by_id.values())


def targets_of_set(cfg, set_name: str) -> list[Target]:
    """One set (`rand` or `S{n}`) in its own rank order; `sets` holds only that set."""
    if set_name != RANDOM and set_name not in _SET_ORDER:
        raise ValueError(f"unknown set {set_name!r}; expected {RANDOM!r} or one of S1..S4")
    if set_name != RANDOM and set_name not in cfg["active_sets"]:
        raise ValueError(f"set {set_name} is not active (active_sets: {cfg['active_sets']} "
                         f"in {cfg.source})")
    check_scan_complete(cfg)
    return _read_set(cfg, set_name)
