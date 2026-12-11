"""
Step 3a/3b/3c: scan the test set with the trained re-export, and resolve the random targets.

One forward pass (batch 1) per prediction time of the config window. Error = |pred - truth|
in normalized units, (29040, 83), the quantity of the timeline file.

Writes under <output_root>/:
  targets/random_targets.csv          the up-front draw (reused if it exists)
  scan/candidates.csv                 one row per (prediction time, family): the largest error
                                      over selectable nodes
  scan/random_targets_resolved.csv    random targets whose time was scanned, precipitation
                                      redraws applied
  scan/scan_state.json                last finished chunk, per-time peaks, complete flag

The three scan files are rewritten after every chunk, scan_state.json last: it is the commit
point. A restarted scan drops rows past the last committed chunk and resumes after it.

Checks (each stops the run):
  - every per-time peak (over all nodes) matches the timeline file within relative 1e-3;
  - if 2020-08-27T12 is scanned: peak 26.40 on precipitation at 31.5N 93.0W;
  - on the full test window: 1,503 prediction times.

Run (from the repo root):
    conda run -n cute_GNNs python experiments/sanity_D/run_04_scan.py [--config <yaml>] [--max-chunks N]
"""

import argparse
import json
import os
from pathlib import Path

from sanity_d import env_setup  # noqa: F401  (must come before services imports)

import numpy as np
import pandas as pd
import torch

import precompute_timeline as PT
from services.inference import run_inference_batch

from sanity_d import data_gcs as G
from sanity_d import models as M
from sanity_d.config import DEFAULT_CONFIG_PATH, load_config, resolve_device
from sanity_d.store import make_target_id

PRECIP = "total_precipitation_6hr"
TOL_TIMELINE = 1e-3
LAURA_TIME = np.datetime64("2020-08-27T12", "h")
LAURA_PEAK, LAURA_PEAK_TOL = 26.40, 0.005
LAURA_LAT, LAURA_LON = 31.5, -93.0
FULL_WINDOW = ("2019-12-31T18", "2021-01-10T18")
FULL_N_TIMES = 1503

CANDIDATE_COLUMNS = ["time", "family", "node", "lat", "lon", "component", "error", "land_ocean"]
RANDOM_COLUMNS = ["target_id", "time", "node", "lat", "lon", "component", "land_ocean", "rank"]
RESOLVED_COLUMNS = RANDOM_COLUMNS + ["redrawn", "original_node"]


def fmt_time(t) -> str:
    return np.datetime_as_string(np.datetime64(t, "h"), unit="h")


def land_ocean(is_land: bool) -> str:
    return "land" if is_land else "ocean"


def write_atomic(path: Path, write) -> None:
    tmp = path.with_name(path.name + ".tmp")
    write(tmp)
    os.replace(tmp, path)


def read_csv(path: Path) -> pd.DataFrame:
    # round_trip: a resumed scan re-writes the floats it read back bit-identically.
    return pd.read_csv(path, float_precision="round_trip")


def write_csv(path: Path, df: pd.DataFrame) -> None:
    write_atomic(path, lambda p: df.to_csv(p, index=False))


def write_json(path: Path, obj: dict) -> None:
    def w(p):
        with open(p, "w") as f:
            json.dump(obj, f, indent=1)
    write_atomic(path, w)


# ── random draw (Step 3b) ─────────────────────────────────────────────────────

def draw_random_targets(cfg, columns, lat, lon, sel, land) -> pd.DataFrame:
    n = cfg["targets"]["n_random"]
    if n % 2:
        raise ValueError(f"targets.n_random must be even (half land, half ocean), got {n}")
    times = cfg.prediction_times()
    pools = {True: np.flatnonzero(sel & land), False: np.flatnonzero(sel & ~land)}
    rng = np.random.default_rng(cfg["seeds"]["sampling"])
    rows = []
    for i in range(n):
        is_land = i % 2 == 0                     # rank 1 land, 2 ocean, ...
        t = times[rng.integers(len(times))]
        comp = columns[rng.integers(len(columns))]
        node = int(pools[is_land][rng.integers(len(pools[is_land]))])
        rows.append({"target_id": make_target_id(t, node, comp), "time": fmt_time(t), "node": node,
                     "lat": float(lat[node]), "lon": float(lon[node]), "component": comp,
                     "land_ocean": land_ocean(is_land), "rank": i + 1})
    return pd.DataFrame(rows, columns=RANDOM_COLUMNS)


def check_random_targets(cfg, df: pd.DataFrame, columns, sel, land, path: Path) -> None:
    times = set(fmt_time(t) for t in cfg.prediction_times())
    problems = []
    if list(df.columns) != RANDOM_COLUMNS:
        problems.append(f"columns {list(df.columns)} != {RANDOM_COLUMNS}")
    elif len(df) != cfg["targets"]["n_random"]:
        problems.append(f"{len(df)} rows, config targets.n_random = {cfg['targets']['n_random']}")
    else:
        for r in df.itertuples(index=False):
            if r.time not in times:
                problems.append(f"rank {r.rank}: time {r.time} is outside the config window")
            if r.component not in columns:
                problems.append(f"rank {r.rank}: unknown component {r.component}")
            if not sel[r.node]:
                problems.append(f"rank {r.rank}: node {r.node} is polar")
            if r.land_ocean != land_ocean(bool(land[r.node])):
                problems.append(f"rank {r.rank}: land_ocean {r.land_ocean} disagrees with the mask")
    if problems:
        raise RuntimeError(f"{path} does not match the config ({cfg.source}): " + "; ".join(problems[:5])
                           + ". Delete it to redraw.")


def resolve_target(cfg, r, precip_raw_t, lat, lon, sel, land) -> dict:
    """The resolved row of random target `r` at its time, applying the precipitation rule."""
    row = {c: getattr(r, c) for c in RANDOM_COLUMNS}
    row.update(redrawn=False, original_node=int(r.node))
    thresh = cfg["targets"]["rain_thresh_m"]
    if r.component != PRECIP or precip_raw_t[r.node] > thresh:
        return row
    is_land = r.land_ocean == "land"
    pool = np.flatnonzero(sel & (land == is_land) & (precip_raw_t > thresh))
    if pool.size == 0:
        raise RuntimeError(f"random target rank {r.rank} ({r.target_id}): no rainy selectable "
                           f"{r.land_ocean} node at {r.time} (rain_thresh_m = {thresh})")
    rng = np.random.default_rng([cfg["seeds"]["sampling"], int(r.rank)])
    node = int(pool[rng.integers(pool.size)])
    print(f"[scan] redraw rank {r.rank}: {r.target_id} has {precip_raw_t[r.node]:.3g} m <= {thresh} m; "
          f"node {r.node} -> {node} (one of {pool.size} rainy {r.land_ocean} nodes)")
    row.update(target_id=make_target_id(r.time, node, r.component), node=node,
               lat=float(lat[node]), lon=float(lon[node]), redrawn=True)
    return row


# ── scan state ────────────────────────────────────────────────────────────────

def state_header(cfg, device: str) -> dict:
    d = cfg["data"]
    return {"time_start": d["time_start"], "time_end": d["time_end"], "gcs_chunk": d["gcs_chunk"],
            "n_chunks": cfg.n_chunks(), "device": device}


def load_state(path: Path, header: dict) -> dict | None:
    if not path.exists():
        return None
    with open(path) as f:
        state = json.load(f)
    diff = {k: (state.get(k), v) for k, v in header.items() if state.get(k) != v}
    if diff:
        raise RuntimeError(f"{path} was written with different settings (stored, now): {diff}. "
                           "Use the same config and device, or delete the scan folder to restart.")
    return state


def keep_committed(df: pd.DataFrame, cfg, last_chunk: int) -> pd.DataFrame:
    """Rows up to the last committed chunk; rows a crash left past it are dropped."""
    times = cfg.prediction_times()
    end = (last_chunk + 1) * cfg["data"]["gcs_chunk"]
    if end >= len(times):
        return df
    keep = pd.to_datetime(df["time"]).values.astype("datetime64[h]") < times[end]
    return df[keep].reset_index(drop=True)


# ── per-time scoring ──────────────────────────────────────────────────────────

def families_of(columns) -> dict[str, np.ndarray]:
    fam: dict[str, list[int]] = {}
    for i, c in enumerate(columns):
        fam.setdefault(c.split("@")[0], []).append(i)
    if len(fam) != 11:
        raise RuntimeError(f"expected 11 variable families, got {len(fam)}: {list(fam)}")
    return {k: np.array(v) for k, v in fam.items()}


def candidate_rows(t, err: np.ndarray, families, columns, sel_idx, lat, lon, land) -> list[dict]:
    err_sel = err[sel_idx]                                     # (N_selectable, 83)
    rows = []
    for fam, comps in families.items():
        sub = err_sel[:, comps]
        n_local, c_local = np.unravel_index(int(np.argmax(sub)), sub.shape)
        node, comp = int(sel_idx[n_local]), int(comps[c_local])
        rows.append({"time": fmt_time(t), "family": fam, "node": node, "lat": float(lat[node]),
                     "lon": float(lon[node]), "component": columns[comp], "error": float(sub[n_local, c_local]),
                     "land_ocean": land_ocean(bool(land[node]))})
    return rows


def check_timeline(times, peaks, timeline: dict) -> None:
    for t, p in zip(times, peaks):
        key = fmt_time(t)
        if key not in timeline:
            raise RuntimeError(f"scanned time {key} is not in the timeline file")
        ref = timeline[key]
        if abs(p - ref) > TOL_TIMELINE * abs(ref):
            raise RuntimeError(f"peak at {key}: scan {p:.6f} vs timeline {ref:.6f} "
                               f"(relative diff {abs(p - ref) / abs(ref):.2e} > {TOL_TIMELINE})")


def check_laura(peak: float, node: int, comp: str, lat, lon) -> None:
    ok = (abs(peak - LAURA_PEAK) < LAURA_PEAK_TOL and comp == PRECIP
          and abs(lat[node] - LAURA_LAT) < G.COORD_TOL and abs(lon[node] - LAURA_LON) < G.COORD_TOL)
    msg = (f"Laura peak at {fmt_time(LAURA_TIME)}: {peak:.4f} on {comp} at node {node} "
           f"({lat[node]}, {lon[node]}); expected {LAURA_PEAK} on {PRECIP} at ({LAURA_LAT}, {LAURA_LON})")
    if not ok:
        raise RuntimeError(msg)
    print(f"[scan] check passed: {msg}")


def final_checks(cfg, peaks: dict, res_rows: list, random_df: pd.DataFrame) -> None:
    """Run before the last chunk is committed, so a failure never leaves `complete: true`."""
    n_times = len(cfg.prediction_times())
    if len(peaks) != n_times:
        raise RuntimeError(f"scan reached the last chunk with {len(peaks)} times, window has {n_times}")
    if len(res_rows) != len(random_df):
        raise RuntimeError(f"{len(res_rows)} of {len(random_df)} random targets resolved")
    if (cfg["data"]["time_start"], cfg["data"]["time_end"]) == FULL_WINDOW:
        if len(peaks) != FULL_N_TIMES:
            raise RuntimeError(f"full test window scanned {len(peaks)} times, expected {FULL_N_TIMES}")
        print(f"[scan] check passed: {FULL_N_TIMES} prediction times")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=DEFAULT_CONFIG_PATH)
    ap.add_argument("--max-chunks", type=int, default=None,
                    help="stop cleanly after this many chunks in this invocation (to test resuming)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if cfg.is_rerun:
        raise SystemExit(f"[scan] refusing a rerun config ({cfg.source}): a rerun reads the main root's scan "
                         f"and is never rescanned. For the rerun's IG run: python experiments/sanity_D/"
                         f"run_06_attribute.py --config {cfg.source} --from-stored")
    device = resolve_device(cfg["device"])
    scan_dir, targets_dir = Path(cfg.scan_dir), Path(cfg.targets_dir)
    scan_dir.mkdir(parents=True, exist_ok=True)
    targets_dir.mkdir(parents=True, exist_ok=True)
    paths = {"random": targets_dir / "random_targets.csv", "resolved": scan_dir / "random_targets_resolved.csv",
             "candidates": scan_dir / "candidates.csv", "state": scan_dir / "scan_state.json"}

    columns = PT._era5_column_names()
    families = families_of(columns)
    lat, lon = G.grid_latlon()
    sel = G.selectable_nodes()
    sel_idx = np.flatnonzero(sel)
    land = G.land_sea_mask(cfg)

    if paths["random"].exists():
        random_df = read_csv(paths["random"])
        check_random_targets(cfg, random_df, columns, sel, land, paths["random"])
        print(f"[scan] reusing {paths['random']}")
    else:
        random_df = draw_random_targets(cfg, columns, lat, lon, sel, land)
        write_csv(paths["random"], random_df)
        print(f"[scan] drew {len(random_df)} random targets -> {paths['random']}")

    header = state_header(cfg, device)
    state = load_state(paths["state"], header)
    if state is not None and state["complete"]:
        print(f"[scan] {paths['state']} says the scan is complete; nothing to do")
        return
    last = state["last_chunk"] if state else -1
    peaks: dict[str, float] = dict(state["peaks"]) if state else {}
    if last >= 0:
        cand_df = keep_committed(read_csv(paths["candidates"]), cfg, last)
        res_df = keep_committed(read_csv(paths["resolved"]), cfg, last)
        print(f"[scan] resuming after chunk {last} of {cfg.n_chunks()}")
    else:
        cand_df = pd.DataFrame(columns=CANDIDATE_COLUMNS)
        res_df = pd.DataFrame(columns=RESOLVED_COLUMNS)
    cand_rows = cand_df.to_dict("records")
    res_rows = res_df.to_dict("records")

    tl = np.load(cfg["paths"]["timeline"], allow_pickle=True).item()
    timeline = {fmt_time(np.datetime64(t)): float(p) for t, p in zip(tl["timestamps"], tl["peak_error"])}
    random_by_time: dict[str, list] = {}
    for r in random_df.itertuples(index=False):
        random_by_time.setdefault(r.time, []).append(r)

    model = M.load_model(cfg, M.TRAINED, device)
    print(f"[scan] device {device}; {cfg.n_chunks()} chunks of {cfg['data']['gcs_chunk']} prediction times")

    done_now = 0
    for chunk in G.iter_chunks(cfg, start_chunk=last + 1):
        chunk_peaks = []
        for b, t in enumerate(chunk.times):
            with torch.no_grad():
                pred = run_inference_batch(model, [chunk.inputs[b]], device=device)[0]
            err = (pred - chunk.truths[b].to(device)).abs().cpu().numpy()     # (29040, 83)
            flat = int(np.argmax(err))
            peak = float(err.reshape(-1)[flat])
            chunk_peaks.append(peak)
            if t == LAURA_TIME:
                node, comp = divmod(flat, err.shape[1])
                check_laura(peak, node, columns[comp], lat, lon)
            cand_rows += candidate_rows(t, err, families, columns, sel_idx, lat, lon, land)
            for r in random_by_time.get(fmt_time(t), []):
                res_rows.append(resolve_target(cfg, r, chunk.precip_raw[b], lat, lon, sel, land))

        check_timeline(chunk.times, chunk_peaks, timeline)
        peaks.update({fmt_time(t): p for t, p in zip(chunk.times, chunk_peaks)})
        complete = chunk.index == cfg.n_chunks() - 1
        if complete:
            final_checks(cfg, peaks, res_rows, random_df)

        write_csv(paths["candidates"], pd.DataFrame(cand_rows, columns=CANDIDATE_COLUMNS))
        res_out = pd.DataFrame(res_rows, columns=RESOLVED_COLUMNS).sort_values("rank", kind="mergesort")
        write_csv(paths["resolved"], res_out)
        write_json(paths["state"], {**header, "last_chunk": chunk.index, "complete": complete, "peaks": peaks})
        print(f"[scan] chunk {chunk.index + 1}/{cfg.n_chunks()} committed: {fmt_time(chunk.times[0])} .. "
              f"{fmt_time(chunk.times[-1])}, max peak {max(chunk_peaks):.3f}")

        done_now += 1
        if args.max_chunks is not None and done_now >= args.max_chunks and not complete:
            print(f"[scan] stopping after {done_now} chunk(s) (--max-chunks); rerun to resume")
            return

    print(f"[scan] complete: {len(peaks)} times, {len(cand_rows)} candidates, "
          f"{sum(bool(r['redrawn']) for r in res_rows)} precipitation redraws")

if __name__ == "__main__":
    main()
