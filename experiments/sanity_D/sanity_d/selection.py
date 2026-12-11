"""Step 3c: greedy selection of the high-error target sets S1–S4 from `scan/candidates.csv`.

Candidates are sorted by error, descending (ties: time ascending, then family name
ascending), and walked once. A candidate is taken unless a rule of its set rejects it:
  family cap      the family already has `family_cap` picks;
  time-location   an earlier pick (earlier in pick order, i.e. higher error) of the same
                  family lies within ≤ `hours` and ≤ `km` great-circle distance, both
                  limits inclusive. Only picks are compared against, never skipped rows.
The walk stops at n picks; if the candidates run out first, what was picked is returned.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from sanity_d.store import make_target_id

POLAR_LAT = 85.05
EARTH_RADIUS_KM = 6371.0

CANDIDATE_COLUMNS = ("time", "family", "node", "lat", "lon", "component", "error", "land_ocean")
SET_COLUMNS = ("target_id", "time", "node", "lat", "lon", "component", "family", "error",
               "land_ocean", "rank")

SCAN_STATE = "scan_state.json"


def family_of(component: str) -> str:
    """The variable name with the level ignored: `temperature@925` → `temperature`."""
    return component.split("@", 1)[0]


def format_time(t) -> str:
    """`YYYY-MM-DDTHH`, the time format of target ids and every target CSV."""
    return np.datetime_as_string(np.datetime64(t, "h"), unit="h")


def great_circle_km(lat1, lon1, lat2, lon2):
    """Haversine distance in km; degrees in, any broadcastable shapes."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp, dl = p2 - p1, np.radians(np.asarray(lon2) - np.asarray(lon1))
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def check_scan_complete(cfg) -> None:
    """Raise unless `scan/scan_state.json` exists and its `complete` flag is true."""
    path = Path(cfg.scan_dir) / SCAN_STATE
    hint = f"run: python experiments/sanity_D/run_04_scan.py --config {cfg.source}"
    if not path.is_file():
        raise RuntimeError(f"{path} is missing: the scan has not run ({hint})")
    if json.loads(path.read_text()).get("complete") is not True:
        raise RuntimeError(f"{path}: the scan is not complete ({hint})")


def set_rules(cfg) -> dict[str, tuple[int | None, tuple[float, float] | None]]:
    """Set name → (family_cap, time_location) as in the design's S1–S4 table."""
    t = cfg["targets"]
    cap, tl = t["family_cap"], (t["time_location_hours"], t["time_location_km"])
    return {"S1": (None, None), "S2": (cap, None), "S3": (cap, tl), "S4": (None, tl)}


def _sorted_candidates(candidates: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in CANDIDATE_COLUMNS if c not in candidates.columns]
    if missing:
        raise ValueError(f"candidates: missing columns {missing}")
    df = candidates.loc[:, list(CANDIDATE_COLUMNS)].copy()
    df["time"] = df["time"].map(lambda t: np.datetime64(t, "h"))
    polar = df[df["lat"].abs() > POLAR_LAT]
    if len(polar):
        raise ValueError(
            f"{len(polar)} candidate(s) lie on polar nodes (|lat| > {POLAR_LAT}°), which are "
            f"never selectable; first: {polar.iloc[0].to_dict()}")
    df = df.sort_values(["error", "time", "family"], ascending=[False, True, True], kind="mergesort")
    return df.reset_index(drop=True)


def _describe(row) -> str:
    return (f"{format_time(row.time)} {row.family} node {int(row.node)} {row.component} "
            f"error {row.error:.6g}")


def select_set(candidates: pd.DataFrame, family_cap: int | None,
               time_location: tuple[float, float] | None, n: int) -> tuple[pd.DataFrame, list[str]]:
    """Greedy pick of up to n candidates under the given rules.

    Returns the set in `SET_COLUMNS` (rank 1 = highest error) and the log lines: every
    skipped candidate with its reason, a warning if fewer than n were found, and the
    per-family count of the final set.
    """
    df = _sorted_candidates(candidates)
    picks: list = []
    per_family: Counter = Counter()
    log: list[str] = []

    for row in df.itertuples(index=False):
        if len(picks) == n:
            break
        if family_cap is not None and per_family[row.family] >= family_cap:
            log.append(f"skip {_describe(row)}: family cap ({row.family} has {family_cap} picks)")
            continue
        if time_location is not None:
            hours, km = time_location
            hit = None
            for rank, p in enumerate(picks, start=1):
                if p.family != row.family:
                    continue
                dt_h = abs((row.time - p.time) / np.timedelta64(1, "h"))
                if dt_h > hours:
                    continue
                d_km = float(great_circle_km(row.lat, row.lon, p.lat, p.lon))
                if d_km <= km:
                    hit = (rank, p, dt_h, d_km)
                    break
            if hit is not None:
                rank, p, dt_h, d_km = hit
                log.append(f"skip {_describe(row)}: time-location, collides with pick #{rank} "
                           f"({_describe(p)}; |dt| {dt_h:g} h, {d_km:.1f} km)")
                continue
        picks.append(row)
        per_family[row.family] += 1

    if len(picks) < n:
        log.append(f"WARNING: candidates ran out, {len(picks)} of {n} picked")
    log.append("per-family count: " + ", ".join(f"{f} {c}" for f, c in sorted(per_family.items())))

    out = pd.DataFrame(picks, columns=list(CANDIDATE_COLUMNS))
    out["target_id"] = [make_target_id(t, int(nd), c)
                        for t, nd, c in zip(out["time"], out["node"], out["component"])]
    out["time"] = out["time"].map(format_time)
    out["node"] = out["node"].astype(int)
    out["rank"] = np.arange(1, len(out) + 1)
    return out.loc[:, list(SET_COLUMNS)], log
