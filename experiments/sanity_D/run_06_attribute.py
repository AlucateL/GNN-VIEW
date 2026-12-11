"""
Step 3d: the multi-target attribution runner.

For every target of `targets.target_list(cfg)` (random set, S2, the other active sets,
extra_targets; deduplicated by target id), in that order:
  - fetch its 2 input steps from the WeatherBench2 zarr and build its forcing (task 07's
    `fetch_target_inputs`, forcing guard included);
  - compute the IG tensors of the trained re-export and the 5 random models;
  - store X, forcing, the 6 IG tensors, the rankings and the `done` marker (task 01's store).

The resumption unit is the target: a target with `done` is skipped, one without is redone in
full (the store clears its folder). The 6 models are loaded once per run. A failing target
stops the run, naming its id; rerunning resumes from it.

Writes under <output_root>/attributions/:
  <target_id>/...    through sanity_d.store; `done` holds the run metadata
  timing.csv         one row per target id the runner computed, written after its `done`:
                     target_id, device, seconds_fetch, seconds_ig_total, seconds_per_model
                     (seconds_per_model is the mean, seconds_ig_total / 6). A redone target
                     replaces its row.

Run (from the repo root):
    conda run -n cute_GNNs python experiments/sanity_D/run_06_attribute.py [--config <yaml>] [--limit N] [--dry-run]
This mode refuses a rerun config (it would fetch from GCS into the rerun root).

--from-stored (rerun configs only, `source_root` set; design "Rerun at m = 4", "Any step count,
one config"): IG at m = ig.steps of the rerun config, from the main root's stored X and forcing,
for the two Laura targets, then `target_list(cfg)`. No GCS, no zarr; the source store is only read.
Per target:
  - load `input` and `forcing` from <source_root>/attributions/<target_id>/ (must be done there);
  - compute the 6 IG tensors at the rerun's m;
  - check the trained tensor against the IG completeness feature's
    <source_root>/completeness/<target_id>/ig_m<NNN>.npy when that target is done there:
    max|IG_N − IG_ref| ≤ 1e-3 · max|IG_ref|, and the top-10 ranking rows equal up to swaps
    between rows less than 0.05 percentage points apart (a swap across the rank-10 boundary
    included). Each swap is recorded with its gap. If m is not in completeness.steps, no
    target has a reference and the check is skipped;
  - a failing target is not written and the run stops with the numbers;
  - otherwise write a complete store folder: `input.npy` and `forcing.npy` byte-identical to the
    source's (sha256-checked), `done` adding source_root, inputs_from = "stored", ig_steps and
    the check numbers.
Also writes <output_root>/attributions/rerun_checks.txt: a header naming m and the reference
file, then one line per done target (from its `done`), plus a FAIL line for a failing target.
It is rebuilt on every run. timing.csv as above, seconds_fetch = time to load the stored inputs.

    conda run -n cute_GNNs python experiments/sanity_D/run_06_attribute.py --config experiments/sanity_D/config_m4.yaml --from-stored [--limit N] [--dry-run]
"""

import argparse
import csv
import hashlib
import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from sanity_d import env_setup  # noqa: F401  (must come before services imports)

import numpy as np
import torch

from sanity_d import completeness as C
from sanity_d import metrics as MX
from sanity_d import models as M
from sanity_d import store
from sanity_d.attribute import MODEL_NAMES, attribute_target, rankings_for
from sanity_d.config import DEFAULT_CONFIG_PATH, load_config, resolve_device
from sanity_d.data_gcs import fetch_target_inputs
from sanity_d.forcing_guard import check_forcing
from sanity_d.selection import format_time
from sanity_d.targets import LAURA, Target, _fig3_nearest_node, grid_latlon, target_list

GCS_ZARR = "1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr"
TIMING_FILE = "timing.csv"
TIMING_COLUMNS = ("target_id", "device", "seconds_fetch", "seconds_ig_total", "seconds_per_model")
CHECKS_FILE = "rerun_checks.txt"
CHECK_RTOL = 1e-3          # max|IG_N − IG_ref| ≤ rtol · max|IG_ref|
TOP_N = 10                 # ranking rows compared as a set
SWAP_GAP_PP = 0.05         # an order swap between rows closer than this (percentage points) passes
STEP_LABELS = ("t-6h", "t-12h")
STORED_INPUTS = ("input", "forcing")


def git_info() -> dict:
    run = lambda *a: subprocess.run(["git", *a], cwd=M.REPO_ROOT, capture_output=True,  # noqa: E731
                                    text=True, check=True).stdout.strip()
    return {"git_hash": run("rev-parse", "HEAD"), "git_dirty": bool(run("status", "--porcelain"))}


def write_timing_row(attr_dir: Path, row: dict) -> None:
    """Replace the target's row (if any) and rewrite the file through a temp file + rename."""
    path = attr_dir / TIMING_FILE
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


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=DEFAULT_CONFIG_PATH)
    ap.add_argument("--limit", type=int, default=None,
                    help="stop after computing N targets (skipped done targets don't count)")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the ordered target ids, their sets and which are done, then exit")
    ap.add_argument("--from-stored", action="store_true",
                    help="rerun config only: IG at its ig.steps from the source root's stored X and forcing")
    args = ap.parse_args()
    if args.limit is not None and args.limit < 1:
        ap.error("--limit must be a positive int")
    cfg = load_config(args.config)
    if args.from_stored:
        return main_from_stored(cfg, args)
    if cfg.is_rerun:
        print(f"[attribute] refusing a rerun config ({cfg.source}) without --from-stored: it would fetch "
              f"from GCS into the rerun root. Run: python experiments/sanity_D/run_06_attribute.py "
              f"--config {cfg.source} --from-stored", file=sys.stderr)
        return 2
    attr_dir = cfg.attributions_dir

    targets = target_list(cfg)
    done = {t.target_id for t in targets if store.is_done(attr_dir, t.target_id)}
    print(f"[attribute] output_root={cfg.output_root}  {len(targets)} targets, {len(done)} done")
    if args.dry_run:
        for i, t in enumerate(targets, 1):
            state = "done" if t.target_id in done else "todo"
            print(f"{i:4d}  {state}  {t.target_id}  sets={','.join(t.sets)}")
        return 0

    todo = [t for t in targets if t.target_id not in done]
    if args.limit is not None:
        todo = todo[:args.limit]
    if not todo:
        print("[attribute] nothing to compute")
        return 0

    device = resolve_device(cfg["device"])
    print(f"[attribute] device={device}  loading {len(MODEL_NAMES)} models from {cfg.models_dir}")
    models = {name: M.load_model(cfg, name, device) for name in MODEL_NAMES}
    common = {"device": device, "ig_steps": cfg["ig"]["steps"], "ig_batch_size": cfg["ig"]["batch_size"],
              **git_info(), "torch_version": torch.__version__, "data_source": "gcs", "data_zarr": GCS_ZARR}
    attr_dir.mkdir(parents=True, exist_ok=True)

    for i, t in enumerate(todo, 1):
        print(f"[attribute] {i}/{len(todo)}  {t.target_id}  sets={','.join(t.sets)}")
        try:
            t0 = time.perf_counter()
            prev, prev_prev, forcing = fetch_target_inputs(cfg, t.time)
            t1 = time.perf_counter()
            tensors = attribute_target(models, prev, prev_prev, forcing, t.node, t.component, cfg)
            t2 = time.perf_counter()
            seconds_fetch, seconds_ig = t1 - t0, t2 - t1
            meta = {"target_id": t.target_id, "component": t.component, "time": t.time, "sets": t.sets,
                    **common, "node": t.node, "node_lat": t.lat, "node_lon": t.lon,
                    "seconds_fetch": seconds_fetch, "seconds_ig_total": seconds_ig}
            store.write_target(attr_dir, t.target_id, tensors, rankings_for(tensors), meta)
        except Exception as e:
            print(f"[attribute] FAILED on target {t.target_id}: {type(e).__name__}: {e}", file=sys.stderr)
            raise
        write_timing_row(attr_dir, {
            "target_id": t.target_id, "device": device, "seconds_fetch": f"{seconds_fetch:.3f}",
            "seconds_ig_total": f"{seconds_ig:.3f}",
            "seconds_per_model": f"{seconds_ig / len(MODEL_NAMES):.3f}"})
        print(f"[attribute]   done: fetch {seconds_fetch:.1f} s, IG {seconds_ig:.1f} s")
        del tensors

    print(f"[attribute] computed {len(todo)} targets")
    return 0



# ── --from-stored: IG at the rerun's m from the source root's stored inputs ───

def source_attributions_dir(cfg) -> Path:
    return Path(cfg.read_root) / "attributions"


def stored_laura_targets(cfg) -> list[Target]:
    """The two Laura targets, as run_02_laura.py builds their ids, checked done in the source store.
    (`targets.laura_targets` checks the rerun root, which is still empty.)"""
    grid_lat, grid_lon = grid_latlon()
    la = cfg["laura"]
    node = _fig3_nearest_node(la["lat"], la["lon"], grid_lat, grid_lon)
    src = source_attributions_dir(cfg)
    out = []
    for comp in la["components"]:
        tid = store.make_target_id(la["time"], node, comp)
        if not store.is_done(src, tid):
            raise FileNotFoundError(f"{src / tid}: missing or not done in the source store")
        out.append(Target(tid, format_time(la["time"]), node, float(grid_lat[node]),
                          float(grid_lon[node]), comp, [LAURA]))
    return out


def stored_targets(cfg) -> list[Target]:
    """Laura first, then `target_list(cfg)`; deduplicated by id. Every one must be done in the source."""
    out = stored_laura_targets(cfg)
    seen = {t.target_id for t in out}
    out += [t for t in target_list(cfg) if t.target_id not in seen]
    src = source_attributions_dir(cfg)
    missing = [t.target_id for t in out if not store.is_done(src, t.target_id)]
    if missing:
        raise FileNotFoundError(f"{len(missing)} target(s) not done in the source store {src}, "
                                f"e.g. {missing[:3]}")
    return out


def reference_info(cfg, target_id: str) -> tuple[Path | None, str | None]:
    """(path of the completeness tensor at m = ig.steps, None) or (None, why there is none)."""
    m = cfg["ig"]["steps"]
    if m not in cfg["completeness"]["steps"]:
        return None, f"m = {m} is not in completeness.steps"
    root = Path(cfg.completeness_dir)
    if not (root / target_id).is_dir():
        return None, "no completeness target"
    if not C.is_done(root, target_id):
        return None, "completeness target not done"
    path = root / target_id / C.ig_filename(m)
    if not path.is_file():
        return None, f"{C.ig_filename(m)} missing"
    return path, None


def row_name(row: int) -> str:
    return f"{MX._column_names()[row % MX.N_COMPONENTS]} {STEP_LABELS[row // MX.N_COMPONENTS]}"


def compare_top_rows(shares_n, shares_ref, n: int = TOP_N, gap_pp: float = SWAP_GAP_PP) -> dict:
    """Top-n rows of two share vectors. Over the union of both top-n sets, every pair of rows
    ordered differently is a swap; its gap is the larger of the two share differences, in pp.
    Passes when every gap is below `gap_pp` (so a near-tie across the rank-n boundary passes)."""
    shares_n, shares_ref = np.asarray(shares_n, np.float64), np.asarray(shares_ref, np.float64)
    order_n = np.argsort(-shares_n, kind="stable")
    order_ref = np.argsort(-shares_ref, kind="stable")
    rank_n, rank_ref = np.empty_like(order_n), np.empty_like(order_ref)
    rank_n[order_n] = np.arange(len(order_n))
    rank_ref[order_ref] = np.arange(len(order_ref))
    top_n, top_ref = [int(r) for r in order_n[:n]], [int(r) for r in order_ref[:n]]
    union = sorted(set(top_n) | set(top_ref), key=lambda r: rank_ref[r])
    swaps = []
    for i, a in enumerate(union):
        for b in union[i + 1:]:
            if (rank_n[a] < rank_n[b]) != (rank_ref[a] < rank_ref[b]):
                gap = 100 * max(abs(shares_n[a] - shares_n[b]), abs(shares_ref[a] - shares_ref[b]))
                swaps.append({"rows": [a, b], "names": [row_name(a), row_name(b)],
                              "ref_ranks": [int(rank_ref[a]) + 1, int(rank_ref[b]) + 1],
                              "gap_pp": float(gap), "ok": bool(gap < gap_pp)})
    return {"top10_set_same": set(top_n) == set(top_ref), "top10_rows": top_n, "top10_rows_ref": top_ref,
            "swaps": swaps, "top10_ok": all(s["ok"] for s in swaps)}


def check_against_reference(ig_n, ig_ref) -> dict:
    max_diff = float(np.max(np.abs(np.asarray(ig_n, np.float64) - np.asarray(ig_ref, np.float64))))
    max_ref = float(np.max(np.abs(ig_ref)))
    rel = max_diff / max_ref if max_ref > 0 else float("inf")
    top = compare_top_rows(MX.ranking_shares(ig_n), MX.ranking_shares(ig_ref))
    values_ok = bool(rel <= CHECK_RTOL)
    return {"has_reference": True, "max_abs_diff": max_diff, "max_abs_ref": max_ref, "rel_diff": rel,
            "values_ok": values_ok, **top, "passed": bool(values_ok and top["top10_ok"])}


def no_reference(reason: str) -> dict:
    return {"has_reference": False, "reason": reason, "max_abs_diff": None, "max_abs_ref": None,
            "rel_diff": None, "values_ok": None, "top10_set_same": None, "top10_rows": None,
            "top10_rows_ref": None, "swaps": None, "top10_ok": None, "passed": None}


def checks_header(cfg) -> str:
    m = cfg["ig"]["steps"]
    if m not in cfg["completeness"]["steps"]:
        return f"IG rerun check: m = {m}; no reference: m = {m} is not in completeness.steps"
    return (f"IG rerun check: m = {m}; reference completeness/<target_id>/{C.ig_filename(m)}; pass: "
            f"max|IG_{m} - IG_ref| <= {CHECK_RTOL:g} * max|IG_ref| and top-{TOP_N} rows equal up to "
            f"swaps between rows < {SWAP_GAP_PP} pp apart")


def check_line(target: Target, check: dict) -> str:
    head = f"{target.target_id}  sets={','.join(target.sets)}"
    if not check["has_reference"]:
        return f"{head}  no reference ({check['reason']})"
    swaps = check["swaps"]
    swap_s = ("none" if not swaps else "; ".join(
        f"{s['names'][0]} <-> {s['names'][1]} (ref ranks {s['ref_ranks'][0]},{s['ref_ranks'][1]}) "
        f"{s['gap_pp']:.4f} pp{'' if s['ok'] else ' FAIL'}" for s in swaps))
    return (f"{head}  reference yes  {'PASS' if check['passed'] else 'FAIL'}  "
            f"rel_diff={check['rel_diff']:.3e}  top{TOP_N}_set_same={'yes' if check['top10_set_same'] else 'no'}  "
            f"swaps: {swap_s}")


def write_checks_file(cfg, targets: list[Target], failed: tuple[Target, dict] | None = None) -> Path:
    """Rebuild rerun_checks.txt from every done target's `done` meta, in run order, plus a FAIL line."""
    attr_dir = cfg.attributions_dir
    lines = [checks_header(cfg)]
    for t in targets:
        if store.is_done(attr_dir, t.target_id):
            meta = json.loads((attr_dir / t.target_id / store.DONE).read_text())
            lines.append(check_line(t, meta["check"]))
    if failed is not None:
        lines.append(check_line(*failed))
    path = attr_dir / CHECKS_FILE
    tmp = path.with_suffix(".txt.tmp")
    tmp.write_text("\n".join(lines) + "\n")
    os.replace(tmp, path)
    return path


def _sha256(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _npy_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.save(buf, arr)
    return buf.getvalue()


def load_stored_inputs(cfg, target_id: str) -> dict[str, np.ndarray]:
    """`input` and `forcing` from the source store, checked to save back to the same bytes."""
    src = source_attributions_dir(cfg)
    arrays = store.load_target(src, target_id, STORED_INPUTS)
    for name in STORED_INPUTS:
        if hashlib.sha256(_npy_bytes(arrays[name])).hexdigest() != _sha256(src / target_id / f"{name}.npy"):
            raise RuntimeError(f"{target_id}: {name}.npy would not be saved byte-identical to the source's")
    check_forcing(arrays["forcing"])
    return arrays


def verify_copies(cfg, target_id: str) -> None:
    """The written input.npy / forcing.npy against the source's, by sha256; a mismatch removes `done`."""
    src, out = source_attributions_dir(cfg) / target_id, cfg.attributions_dir / target_id
    bad = [n for n in STORED_INPUTS if _sha256(src / f"{n}.npy") != _sha256(out / f"{n}.npy")]
    if bad:
        (out / store.DONE).unlink()
        raise RuntimeError(f"{target_id}: {bad} not byte-identical to the source's; `done` removed")


def main_from_stored(cfg, args) -> int:
    if not cfg.is_rerun:
        print(f"[attribute] --from-stored needs a rerun config (source_root set); {cfg.source} has "
              "source_root: null", file=sys.stderr)
        return 2
    attr_dir, m = cfg.attributions_dir, cfg["ig"]["steps"]
    targets = stored_targets(cfg)
    done = {t.target_id for t in targets if store.is_done(attr_dir, t.target_id)}
    print(f"[attribute] from stored inputs: source_root={cfg.source_root}  output_root={cfg.output_root}  "
          f"IG m = {m}  {len(targets)} targets, {len(done)} done")
    if args.dry_run:
        for i, t in enumerate(targets, 1):
            state = "done" if t.target_id in done else "todo"
            ref = "reference" if reference_info(cfg, t.target_id)[0] is not None else "no reference"
            print(f"{i:4d}  {state}  {t.target_id}  sets={','.join(t.sets)}  {ref}")
        return 0

    todo = [t for t in targets if t.target_id not in done]
    if args.limit is not None:
        todo = todo[:args.limit]
    attr_dir.mkdir(parents=True, exist_ok=True)
    if not todo:
        write_checks_file(cfg, targets)
        print("[attribute] nothing to compute")
        return 0

    device = resolve_device(cfg["device"])
    print(f"[attribute] device={device}  loading {len(MODEL_NAMES)} models from {cfg.models_dir}")
    models = {name: M.load_model(cfg, name, device) for name in MODEL_NAMES}
    common = {"device": device, "ig_steps": m, "ig_batch_size": cfg["ig"]["batch_size"],
              **git_info(), "torch_version": torch.__version__,
              "source_root": str(cfg.source_root), "inputs_from": "stored"}
    src = source_attributions_dir(cfg)

    for i, t in enumerate(todo, 1):
        print(f"[attribute] {i}/{len(todo)}  {t.target_id}  sets={','.join(t.sets)}")
        t0 = time.perf_counter()
        inputs = load_stored_inputs(cfg, t.target_id)
        source_meta = json.loads((src / t.target_id / store.DONE).read_text())
        t1 = time.perf_counter()
        x = inputs["input"]
        tensors = attribute_target(models, x[0], x[1], inputs["forcing"], t.node, t.component, cfg)
        t2 = time.perf_counter()
        # Store X and forcing exactly as loaded, so the files stay byte-identical to the source's.
        tensors.update(inputs)
        if device == "mps":
            torch.mps.empty_cache()

        ref_path, reason = reference_info(cfg, t.target_id)
        check = (check_against_reference(tensors["trained"], np.load(ref_path)) if ref_path is not None
                 else no_reference(reason))
        if check["has_reference"] and not check["passed"]:
            path = write_checks_file(cfg, targets, failed=(t, check))
            raise RuntimeError(
                f"rerun check failed for {t.target_id}: max|IG_{m} - IG_ref| = {check['max_abs_diff']:.6g}, "
                f"max|IG_ref| = {check['max_abs_ref']:.6g} (rel {check['rel_diff']:.3e}, limit {CHECK_RTOL:g}); "
                f"top-{TOP_N} set same: {check['top10_set_same']}; swaps: "
                f"{[(s['names'], round(s['gap_pp'], 4)) for s in check['swaps']]}. Not written; see {path}")

        seconds_fetch, seconds_ig = t1 - t0, t2 - t1
        meta = {"target_id": t.target_id, "component": t.component, "time": t.time, "sets": t.sets,
                **common, "data_source": source_meta.get("data_source"), "node": t.node,
                "node_lat": t.lat, "node_lon": t.lon, "seconds_fetch": seconds_fetch,
                "seconds_ig_total": seconds_ig, "check": check}
        store.write_target(attr_dir, t.target_id, tensors, rankings_for(tensors), meta)
        verify_copies(cfg, t.target_id)
        write_timing_row(attr_dir, {
            "target_id": t.target_id, "device": device, "seconds_fetch": f"{seconds_fetch:.3f}",
            "seconds_ig_total": f"{seconds_ig:.3f}",
            "seconds_per_model": f"{seconds_ig / len(MODEL_NAMES):.3f}"})
        write_checks_file(cfg, targets)
        status = ("no reference" if not check["has_reference"] else
                  f"check PASS (rel {check['rel_diff']:.2e}, {len(check['swaps'])} swap(s))")
        print(f"[attribute]   done: load {seconds_fetch:.1f} s, IG {seconds_ig:.1f} s, {status}")
        del tensors, inputs

    print(f"[attribute] computed {len(todo)} targets; checks in {attr_dir / CHECKS_FILE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
