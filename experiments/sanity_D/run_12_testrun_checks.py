"""
Step 4: the test-run checks. Everything is read from and written to the test run's output root
(`config_testrun.yaml` → experiments/sanity_D/_testrun/); the real tree is only read.

Subcommands, in the order the test run uses them:
  snapshot          before the chain: path, mtime and size of every file under experiments/sanity_D/
                    except _testrun/, _dev*/ and __pycache__/, plus `git status --porcelain`
                    → _testrun/real_tree_before.json
  resume            the chain's attribution step: runs run_06_attribute.py, sends SIGINT while the
                    second computed target is in IG, restarts it and lets it finish
                    → _testrun/resume_log.json. Needs an attributions folder with no done target.
                    If the interrupt lands after the second target's `done` (a race), the log says
                    the test is invalid and the command exits 1: delete _testrun/attributions and rerun.
  prepare-notebook  copies figures_sanity_D.ipynb to _testrun/figures_sanity_D_testrun.ipynb with
                    `config` set to config_testrun.yaml and nothing else changed
  report            (default) every Step 4 acceptance item with its number and pass/fail
                    → _testrun/testrun_report.txt. Exit code 1 if any item fails.

Report items: scan (per-time peaks vs the timeline file, the Laura 26.40 peak), targets (overlap of
S2 with the Laura targets), inputs (Laura X and forcing from GCS vs task 05's local ones, TOA not
zero), metrics (every Laura key of the 6 per_target_metrics files vs laura_metrics.csv, same
device), resume, timing (per target, extrapolated to Step 5), figures (executed notebook copy and
the files per corr-mode), real tree untouched. If the inputs fail, the metrics are not compared.

Run (from the repo root):
    conda run -n cute_GNNs python experiments/sanity_D/run_12_testrun_checks.py [snapshot|resume|prepare-notebook|report]
        [--config experiments/sanity_D/config_testrun.yaml]
"""

import argparse
import csv
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

from sanity_d import env_setup  # noqa: F401  (must come before services imports)

import numpy as np

from sanity_d import forcing_guard as FG
from sanity_d import store
from sanity_d.config import load_config
from sanity_d.targets import EXTRA, target_list

REPO_ROOT = env_setup.REPO_ROOT
HERE = REPO_ROOT / "experiments" / "sanity_D"
REAL_CONFIG = HERE / "config.yaml"
TEST_CONFIG = "experiments/sanity_D/config_testrun.yaml"
NOTEBOOK = HERE / "figures_sanity_D.ipynb"
NOTEBOOK_COPY = "figures_sanity_D_testrun.ipynb"
NOTEBOOK_CONFIG_LINE = 'config     = "experiments/sanity_D/config.yaml",'

SNAPSHOT_FILE = "real_tree_before.json"
RESUME_LOG = "resume_log.json"
REPORT_FILE = "testrun_report.txt"

# Step 4 tolerances (design, "Step 4: test run before the long experiment").
PEAK_REL_TOL = 1e-3
LAURA_TIME, LAURA_PEAK, LAURA_PEAK_TOL = "2020-08-27T12", 26.40, 0.005
LAURA_LAT, LAURA_LON, COORD_TOL = 31.5, -93.0, 1e-6
PRECIP = "total_precipitation_6hr"
X_TOL, FORCING_TOL, METRIC_TOL = 1e-3, 1e-5, 0.01
CORRS, MODES = ("spearman", "pearson", "topk"), ("full", "crop")
METRIC_KEY = ("target_id", "comparison", "member", "metric", "mode", "k")

# Step 5 target count: the design's estimate (the full scan has not run).
N_RANDOM_FULL, N_S1S2_RANGE = 50, (70, 90)

COMPUTING_RE = re.compile(r"^\[attribute\] (\d+)/(\d+)\s+(\S+)\s+sets=")
DONE_RE = re.compile(r"^\[attribute\]\s+done: fetch ([\d.]+) s, IG ([\d.]+) s")


def _rel(p: Path) -> str:
    return str(p.relative_to(REPO_ROOT)) if p.is_relative_to(REPO_ROOT) else str(p)


def _git_status() -> list[str]:
    out = subprocess.run(["git", "status", "--porcelain"], cwd=REPO_ROOT, capture_output=True,
                         text=True, check=True).stdout
    return sorted(line for line in out.splitlines() if line.strip())


def _real_tree() -> dict[str, list]:
    """path → [mtime_ns, size] for the real tree, skipping test-run, dev and cache folders."""
    out = {}
    for dirpath, dirnames, filenames in os.walk(HERE):
        d = Path(dirpath)
        if d == HERE:
            dirnames[:] = [n for n in dirnames if n != "_testrun" and not n.startswith("_dev")]
        dirnames[:] = [n for n in dirnames if n != "__pycache__"]
        for n in filenames:
            p = d / n
            st = p.stat()
            out[_rel(p)] = [st.st_mtime_ns, st.st_size]
    return out


def _file_stats(folder: Path) -> dict[str, float]:
    return {p.name: p.stat().st_mtime for p in sorted(folder.iterdir())} if folder.is_dir() else {}


def _read_csv(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


# ── snapshot ──────────────────────────────────────────────────────────────────

def cmd_snapshot(cfg) -> int:
    out = cfg.output_root / SNAPSHOT_FILE
    if out.exists():
        print(f"[checks] {_rel(out)} exists; delete it to retake the snapshot", file=sys.stderr)
        return 1
    cfg.output_root.mkdir(parents=True, exist_ok=True)
    snap = {"taken": time.strftime("%Y-%m-%dT%H:%M:%S"), "files": _real_tree(), "git_status": _git_status()}
    out.write_text(json.dumps(snap, indent=1))
    print(f"[checks] snapshot of {len(snap['files'])} files -> {_rel(out)}")
    return 0


# ── resume ────────────────────────────────────────────────────────────────────

def _run_attribute(args: list[str], on_line=None) -> tuple[int, list[str]]:
    """Run run_06_attribute.py, echo and collect its output; `on_line(line, proc)` sees each line."""
    cmd = [sys.executable, "-u", str(HERE / "run_06_attribute.py"), *args]
    proc = subprocess.Popen(cmd, cwd=REPO_ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    lines = []
    for line in proc.stdout:
        line = line.rstrip("\n")
        print(line, flush=True)
        lines.append(line)
        if on_line is not None:
            on_line(line, proc)
    return proc.wait(), lines


def cmd_resume(cfg, config_path: str) -> int:
    attr_dir = cfg.attributions_dir
    if store.list_done(attr_dir):
        print(f"[checks] {_rel(attr_dir)} already has done targets; the resume test needs a fresh "
              "attributions folder (delete it and rerun)", file=sys.stderr)
        return 1
    n_targets = len(target_list(cfg))
    if n_targets < 2:
        print(f"[checks] {n_targets} target(s): the resume test needs at least 2", file=sys.stderr)
        return 1

    # Run 1: interrupt the second computed target, once it is past its fetch and into IG.
    state = {"first_id": None, "first_fetch": None, "first_ig": None, "interrupted_id": None,
             "sigint_at": None}

    def on_line(line, proc):
        m = COMPUTING_RE.match(line)
        if m and state["first_id"] is None:
            state["first_id"] = m.group(3)
        elif m and state["interrupted_id"] is None:
            state["interrupted_id"] = m.group(3)
            # The runner prints nothing between fetch and IG: wait the first target's fetch time
            # plus a quarter of its IG time, then interrupt.
            time.sleep(state["first_fetch"] + 0.25 * state["first_ig"])
            state["sigint_at"] = time.time()
            proc.send_signal(signal.SIGINT)
            print(f"[checks] SIGINT sent during {state['interrupted_id']}", flush=True)
        d = DONE_RE.match(line)
        if d and state["first_fetch"] is None:
            state["first_fetch"], state["first_ig"] = float(d.group(1)), float(d.group(2))

    rc1, out1 = _run_attribute(["--config", config_path], on_line)
    tid = state["interrupted_id"]
    log = {"config": config_path, "n_targets": n_targets, "run1_returncode": rc1, "run1_stdout": out1,
           "first_target": state["first_id"], "interrupted_target": tid, "sigint_at": state["sigint_at"]}
    if tid is None:
        log["valid"] = False
        log["invalid_reason"] = "run 1 ended before a second target started"
    else:
        folder = attr_dir / tid
        done_before = store.list_done(attr_dir)
        timing_before = [r["target_id"] for r in _read_csv(attr_dir / "timing.csv")] \
            if (attr_dir / "timing.csv").is_file() else []
        log.update({
            "done_before_restart": done_before,
            "interrupted_in_done_before_restart": tid in done_before,
            "interrupted_folder_existed_without_done": folder.is_dir() and not store.is_done(attr_dir, tid),
            "interrupted_files_before_restart": _file_stats(folder),
            "timing_ids_before_restart": timing_before,
            "done_targets_mtimes_before_restart": {t: _file_stats(attr_dir / t) for t in done_before},
        })
        if tid in done_before:
            log["valid"] = False
            log["invalid_reason"] = (f"race: {tid} finished before SIGINT; delete {_rel(attr_dir)} and rerun")
        else:
            # Run 2: restart and let it finish.
            time.sleep(1.0)            # mtime resolution margin
            restart_at = time.time()
            rc2, out2 = _run_attribute(["--config", config_path])
            done_after = store.list_done(attr_dir)
            timing_after = {r["target_id"]: r for r in _read_csv(attr_dir / "timing.csv")}
            log.update({
                "valid": True, "restart_at": restart_at, "run2_returncode": rc2, "run2_stdout": out2,
                "run2_computing": [m.group(3) for m in map(COMPUTING_RE.match, out2) if m],
                "done_after_restart": done_after,
                "interrupted_files_after_restart": _file_stats(attr_dir / tid),
                "interrupted_timing_row_after": timing_after.get(tid),
                "done_targets_mtimes_after_restart": {t: _file_stats(attr_dir / t) for t in done_before},
            })
    out = cfg.output_root / RESUME_LOG
    out.write_text(json.dumps(log, indent=1))
    print(f"[checks] resume log -> {_rel(out)}")
    if not log["valid"]:
        print(f"[checks] resume test INVALID: {log['invalid_reason']}", file=sys.stderr)
        return 1
    return 0 if log["run2_returncode"] == 0 else 1


# ── notebook copy ─────────────────────────────────────────────────────────────

def cmd_prepare_notebook(cfg, config_path: str) -> int:
    nb = json.loads(NOTEBOOK.read_text())
    new_line = f'config     = "{config_path}",'
    hits = 0
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        src = cell["source"] if isinstance(cell["source"], list) else [cell["source"]]
        for i, s in enumerate(src):
            if NOTEBOOK_CONFIG_LINE in s:
                src[i] = s.replace(NOTEBOOK_CONFIG_LINE, new_line)
                hits += 1
        cell["source"] = src
    if hits != 1:
        print(f"[checks] expected exactly one `{NOTEBOOK_CONFIG_LINE}` in {_rel(NOTEBOOK)}, found {hits}",
              file=sys.stderr)
        return 1
    out = cfg.output_root / NOTEBOOK_COPY
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
    print(f"[checks] {_rel(NOTEBOOK)} -> {_rel(out)} with config {config_path}")
    return 0


# ── report ────────────────────────────────────────────────────────────────────

class Report:
    def __init__(self):
        self.lines: list[str] = []
        self.results: list[tuple[str, bool]] = []

    def section(self, title: str) -> None:
        self.lines += ["", f"== {title}"]

    def note(self, text: str) -> None:
        self.lines.append(f"   {text}")

    def item(self, name: str, ok: bool, detail: str) -> None:
        self.results.append((name, ok))
        self.lines.append(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


def check_scan(r: Report, cfg) -> None:
    r.section("Scan (2 GCS chunks)")
    state_path = cfg.scan_dir / "scan_state.json"
    if not state_path.is_file():
        r.item("scan", False, f"{_rel(state_path)} missing")
        return
    state = json.loads(state_path.read_text())
    peaks = state["peaks"]
    n_expected = len(cfg.prediction_times())
    r.item("scan complete", bool(state["complete"]) and len(peaks) == n_expected,
           f"complete={state['complete']}, {len(peaks)} of {n_expected} prediction times, "
           f"device {state['device']}")

    tl = np.load(cfg["paths"]["timeline"], allow_pickle=True).item()
    timeline = {np.datetime_as_string(np.datetime64(t, "h"), unit="h"): float(p)
                for t, p in zip(tl["timestamps"], tl["peak_error"])}
    missing = [t for t in peaks if t not in timeline]
    rel = {t: abs(p - timeline[t]) / abs(timeline[t]) for t, p in peaks.items() if t in timeline}
    worst = max(rel, key=rel.get) if rel else None
    r.item("per-time peaks vs timeline file", not missing and bool(rel) and rel[worst] < PEAK_REL_TOL,
           f"{len(rel)} times compared, max relative diff {rel[worst]:.2e} at {worst} (tol {PEAK_REL_TOL:g})"
           + (f"; {len(missing)} times not in the timeline file" if missing else "") if rel else "no times compared")

    peak = peaks.get(LAURA_TIME)
    cands = _read_csv(cfg.scan_dir / "candidates.csv")
    row = next((c for c in cands if c["time"] == LAURA_TIME and c["family"] == PRECIP), None)
    if peak is None or row is None:
        r.item("Laura peak 26.40", False, f"{LAURA_TIME} not scanned or no precipitation candidate")
        return
    lat, lon, err = float(row["lat"]), float(row["lon"]), float(row["error"])
    ok = (abs(peak - LAURA_PEAK) < LAURA_PEAK_TOL and abs(err - peak) < 1e-6 and row["component"] == PRECIP
          and abs(lat - LAURA_LAT) < COORD_TOL and abs(lon - LAURA_LON) < COORD_TOL)
    r.item("Laura peak 26.40", ok,
           f"peak at {LAURA_TIME} = {peak:.4f} (tol {LAURA_PEAK_TOL}); precipitation candidate {err:.4f} at "
           f"node {row['node']} ({lat}, {lon}), component {row['component']}")


def check_targets(r: Report, cfg) -> list:
    r.section("Targets")
    targets = target_list(cfg)
    for t in targets:
        r.note(f"{t.target_id}  sets={','.join(t.sets)}")
    overlap = [t.target_id for t in targets if EXTRA in t.sets and len(t.sets) > 1]
    n_req = cfg["targets"]["n_random"] + cfg["targets"]["n_high_error"] + len(cfg["extra_targets"])
    r.note(f"{len(targets)} unique targets for {n_req} requested (n_random + n_high_error + extra_targets)")
    if overlap:
        r.note(f"overlap with the Laura targets (deduplicated by target id): {', '.join(overlap)}")
    return targets


def check_inputs(r: Report, cfg, real_cfg) -> bool:
    r.section("Inputs: Laura X and forcing, GCS (test run) vs local zarr (task 05)")
    ok_all = True
    for comp in cfg["laura"]["components"]:
        tid = next(t.target_id for t in target_list(cfg) if EXTRA in t.sets and t.component == comp)
        try:
            gcs = store.load_target(cfg.attributions_dir, tid, ("input", "forcing"))
            loc = store.load_target(real_cfg.attributions_dir, tid, ("input", "forcing"))
        except FileNotFoundError as e:
            r.item(f"inputs {tid}", False, str(e))
            ok_all = False
            continue
        dx = float(np.max(np.abs(gcs["input"] - loc["input"])))
        df = float(np.max(np.abs(gcs["forcing"] - loc["forcing"])))
        r.item(f"X {tid}", dx < X_TOL, f"max abs diff {dx:.3e} (normalized, tol {X_TOL:g})")
        r.item(f"forcing {tid}", df < FORCING_TOL, f"max abs diff {df:.3e} (tol {FORCING_TOL:g})")
        toa_msgs, toa_ok = [], True
        for name, f in (("GCS", gcs["forcing"]), ("local", loc["forcing"])):
            try:
                FG.check_forcing(f)
                chans = range(FG.TOA_CHANNEL, f.shape[-1], FG.N_FORCING_FEATURES)
                toa_msgs.append(f"{name} nonzero TOA nodes per step " +
                                "/".join(str(int(np.count_nonzero(f[:, c]))) for c in chans))
            except FG.ForcingFallbackError as e:
                toa_ok = False
                toa_msgs.append(f"{name}: {e}")
        r.item(f"TOA not all zero {tid}", toa_ok, "; ".join(toa_msgs))
        ok_all = ok_all and dx < X_TOL and df < FORCING_TOL and toa_ok
    return ok_all


def _norm_k(k: str) -> str:
    return "" if k in ("", None) else str(int(float(k)))


def _metric_rows(path: Path, ids: set[str]) -> dict[tuple, tuple[float, str]]:
    out = {}
    for row in _read_csv(path):
        if row["target_id"] in ids:
            key = tuple(_norm_k(row[c]) if c == "k" else row[c] for c in METRIC_KEY)
            out[key] = (float(row["value"]), row["device"])
    return out


def check_metrics(r: Report, cfg, real_cfg, laura_ids: list[str]) -> None:
    r.section("Metrics: Laura targets, test run vs laura_metrics.csv (task 05)")
    ids = set(laura_ids)
    ref = _metric_rows(real_cfg.metrics_dir / "laura_metrics.csv", ids)
    ref_devices = sorted({d for _, d in ref.values()})
    test_devices = sorted({json.loads((cfg.attributions_dir / t / store.DONE).read_text())["device"]
                           for t in laura_ids if store.is_done(cfg.attributions_dir, t)})
    r.item("same device", len(ref_devices) == 1 and ref_devices == test_devices,
           f"laura_metrics.csv {ref_devices}, test-run Laura targets {test_devices} (from their done meta)")
    for corr in CORRS:
        for mode in MODES:
            path = cfg.metrics_dir / f"per_target_metrics_{corr}-{mode}.csv"
            name = f"metrics {corr}-{mode}"
            if not path.is_file():
                r.item(name, False, f"{_rel(path)} missing")
                continue
            test = _metric_rows(path, ids)
            keys = sorted(set(test) & set(ref))
            if not keys:
                r.item(name, False, f"0 matched keys ({len(test)} Laura rows in the file)")
                continue
            diffs = {k: abs(test[k][0] - ref[k][0]) for k in keys}
            worst = max(diffs, key=diffs.get)
            n_over = sum(d > METRIC_TOL for d in diffs.values())
            r.item(name, n_over == 0,
                   f"{len(keys)} keys matched of {len(test)} Laura rows; max abs diff {diffs[worst]:.2e} "
                   f"({'/'.join(worst[1:5])}{'@' + worst[5] if worst[5] else ''}, {worst[0]}); "
                   f"{n_over} over {METRIC_TOL}")


def check_resume(r: Report, cfg) -> None:
    r.section("Resume (attribution interrupted and restarted)")
    path = cfg.output_root / RESUME_LOG
    if not path.is_file():
        r.item("resume", False, f"{_rel(path)} missing (run the `resume` subcommand)")
        return
    log = json.loads(path.read_text())
    if not log.get("valid"):
        r.item("resume", False, f"test invalid: {log.get('invalid_reason')}")
        return
    tid, restart = log["interrupted_target"], log["restart_at"]
    done_before = log["done_before_restart"]
    r.note(f"interrupted target: {tid} (SIGINT {log['sigint_at'] and time.strftime('%H:%M:%S', time.localtime(log['sigint_at']))}, "
           f"run 1 exit code {log['run1_returncode']}); folder existed without done before restart: "
           f"{log['interrupted_folder_existed_without_done']}")
    r.item("interrupted target not done before restart", not log["interrupted_in_done_before_restart"],
           f"done before restart: {done_before}")

    skipped = [t for t in done_before if t in log["run2_computing"]]
    unchanged = [t for t in done_before
                 if log["done_targets_mtimes_before_restart"][t] == log["done_targets_mtimes_after_restart"][t]]
    r.item("done targets skipped", bool(done_before) and not skipped and len(unchanged) == len(done_before),
           f"{len(done_before)} done before restart; {len(skipped)} recomputed in run 2; "
           f"{len(unchanged)} with every file mtime unchanged")

    files = log["interrupted_files_after_restart"]
    expected = {f"{n}.npy" for n in store.ARRAY_NAMES} | {store.RANKINGS, store.DONE}
    stale = sorted(n for n in expected if files.get(n, 0) <= restart)
    row = log["interrupted_timing_row_after"]
    run2_done = [m for m in map(DONE_RE.match, log["run2_stdout"]) if m]
    row_from_run2 = (row is not None and tid not in log["timing_ids_before_restart"]
                     and any(abs(float(m.group(2)) - float(row["seconds_ig_total"])) < 0.051 for m in run2_done))
    r.item("interrupted target redone in full",
           tid in log["done_after_restart"] and not stale and row_from_run2 and tid in log["run2_computing"],
           f"done after restart: {tid in log['done_after_restart']}; {len(expected) - len(stale)} of {len(expected)} "
           f"files written after the restart{' (stale: ' + ', '.join(stale) + ')' if stale else ''}; "
           f"timing row from run 2: {row_from_run2}")
    r.item("restart finished", log["run2_returncode"] == 0,
           f"run 2 exit code {log['run2_returncode']}, {len(log['done_after_restart'])} of {log['n_targets']} targets done")


def _perturbation_seconds(cfg) -> float | None:
    path = cfg.perturbation_dir / "summary.txt"
    if not path.is_file():
        return None
    m = re.search(r"mean seconds per computed target: ([\d.]+)", path.read_text())
    return float(m.group(1)) if m else None


def check_timing(r: Report, cfg) -> None:
    r.section("Timing and Step 5 estimate")
    path = cfg.attributions_dir / "timing.csv"
    rows = _read_csv(path) if path.is_file() else []
    pert = _perturbation_seconds(cfg)
    if not rows or pert is None:
        r.item("timing", False, f"timing.csv rows {len(rows)}, perturbation seconds per target {pert}")
        return
    fetch = float(np.mean([float(x["seconds_fetch"]) for x in rows]))
    ig = float(np.mean([float(x["seconds_ig_total"]) for x in rows]))
    devices = sorted({x["device"] for x in rows})
    lo, hi = N_RANDOM_FULL + N_S1S2_RANGE[0], N_RANDOM_FULL + N_S1S2_RANGE[1]
    r.note(f"measured on {devices}, {len(rows)} targets: GCS fetch {fetch:.1f} s/target, "
           f"IG (6 models) {ig:.1f} s/target ({ig / 6:.1f} s/model), perturbation {pert:.1f} s/target")
    r.note(f"N = {N_RANDOM_FULL} random + {N_S1S2_RANGE[0]}–{N_S1S2_RANGE[1]} in S1 ∪ S2 = {lo}–{hi} targets "
           "(the design's estimate: the full scan has not run)")
    tot_lo = tot_hi = 0.0
    for name, s in (("GCS fetch", fetch), ("IG", ig), ("perturbation", pert)):
        r.note(f"{name}: {s * lo / 3600:.2f}–{s * hi / 3600:.2f} h")
        tot_lo, tot_hi = tot_lo + s * lo, tot_hi + s * hi
    r.item("timing estimate", True, f"Step 5 attribution + perturbation ≈ {tot_lo / 3600:.1f}–{tot_hi / 3600:.1f} h "
                                    "(scan not included)")


def check_figures(r: Report, cfg) -> None:
    r.section("Figures and table (figure notebook)")
    nb_path = cfg.output_root / NOTEBOOK_COPY
    if not nb_path.is_file():
        r.item("executed notebook copy", False, f"{_rel(nb_path)} missing")
    else:
        nb = json.loads(nb_path.read_text())
        code = [c for c in nb["cells"] if c["cell_type"] == "code"]
        errors = [o.get("ename") for c in code for o in c.get("outputs", []) if o.get("output_type") == "error"]
        unexecuted = sum(c.get("execution_count") is None for c in code)
        text = "\n".join("".join(o.get("text", "")) for c in code for o in c.get("outputs", [])
                         if o.get("output_type") == "stream")
        waiting = [ln for ln in text.splitlines() if ": waiting for " in ln]
        d1_waits = all(ln.startswith("D1:") for ln in waiting) and any(ln.startswith("D1:") for ln in waiting)
        r.item("executed notebook copy", not errors and unexecuted == 0 and d1_waits,
               f"{len(code)} code cells, {unexecuted} unexecuted, errors {errors or 'none'}; waiting lines: "
               f"{waiting or 'none'}")
    for corr in CORRS:
        for mode in MODES:
            tag = f"_{corr}-{mode}"
            fdir, tdir = cfg.figures_dir / f"{corr}-{mode}", cfg.tables_dir / f"{corr}-{mode}"
            figs = sorted(p.name for p in fdir.glob(f"*{tag}*.pdf")) if fdir.is_dir() else []
            tabs = sorted(p.name for p in tdir.glob(f"*{tag}*.tex")) if tdir.is_dir() else []
            got = {s for s in ("D2_rand", "D2_top", "D3_t") if any(f.startswith(s + "_") for f in figs + tabs)}
            r.item(f"renders {corr}-{mode}", got == {"D2_rand", "D2_top", "D3_t"},
                   f"{', '.join(figs + tabs) or 'none'}")
    d4dir = cfg.figures_dir / "perturbation"
    d4 = sorted(p.name for p in d4dir.glob("D4_*_xlog-y*.pdf")) if d4dir.is_dir() else []
    r.item("renders D4", bool(d4), ", ".join(d4) or "none")


def check_real_tree(r: Report, cfg) -> None:
    r.section("Real output tree untouched")
    path = cfg.output_root / SNAPSHOT_FILE
    if not path.is_file():
        r.item("real tree", False, f"{_rel(path)} missing (run the `snapshot` subcommand first)")
        return
    snap = json.loads(path.read_text())
    now = _real_tree()
    before = snap["files"]
    added = sorted(set(now) - set(before))
    removed = sorted(set(before) - set(now))
    changed = sorted(p for p in set(now) & set(before) if now[p] != before[p])
    # This script is the task's own file and may change during the run; it is not part of the check.
    me = _rel(Path(__file__).resolve())
    added, removed, changed = ([p for p in lst if p != me] for lst in (added, removed, changed))
    nb = _rel(NOTEBOOK)
    r.item("real tree files (mtime + size)", not (added or removed or changed) and nb in now,
           f"{len(before)} files in the snapshot of {snap['taken']}; added {added or 'none'}, removed "
           f"{removed or 'none'}, changed {changed or 'none'}; notebook in snapshot: {nb in before}")
    git_now = _git_status()
    git_diff = sorted(set(git_now) ^ set(snap["git_status"]))
    r.item("git status", not git_diff, f"lines differing from the snapshot: {git_diff or 'none'}")


def cmd_report(cfg) -> int:
    real_cfg = load_config(REAL_CONFIG)
    r = Report()
    r.lines += [f"Step 4 test-run report — {time.strftime('%Y-%m-%d %H:%M:%S')}",
                f"config {cfg.source}, output root {_rel(cfg.output_root)}"]
    check_scan(r, cfg)
    targets = check_targets(r, cfg)
    laura_ids = [t.target_id for t in targets if EXTRA in t.sets]
    if check_inputs(r, cfg, real_cfg):
        check_metrics(r, cfg, real_cfg, laura_ids)
    else:
        r.section("Metrics")
        r.item("metrics", False, "not compared: the inputs differ (see above)")
    check_resume(r, cfg)
    check_timing(r, cfg)
    check_figures(r, cfg)
    check_real_tree(r, cfg)

    n_fail = sum(not ok for _, ok in r.results)
    r.lines += ["", f"== Verdict: {len(r.results) - n_fail} pass, {n_fail} fail -> "
                    f"{'GO for the long run' if n_fail == 0 else 'NO-GO'}"]
    if n_fail:
        r.lines += [f"   failed: {name}" for name, ok in r.results if not ok]
    text = "\n".join(r.lines) + "\n"
    out = cfg.output_root / REPORT_FILE
    out.write_text(text)
    print(text)
    print(f"[checks] wrote {_rel(out)}")
    return 1 if n_fail else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", nargs="?", default="report",
                    choices=("snapshot", "resume", "prepare-notebook", "report"))
    ap.add_argument("--config", default=TEST_CONFIG)
    args = ap.parse_args()
    cfg = load_config(args.config)
    if cfg.output_root.resolve() == load_config(REAL_CONFIG).output_root.resolve():
        ap.error("--config points at the real output root; the test-run checks write under their own root")
    if args.command == "snapshot":
        return cmd_snapshot(cfg)
    if args.command == "resume":
        return cmd_resume(cfg, args.config)
    if args.command == "prepare-notebook":
        return cmd_prepare_notebook(cfg, args.config)
    return cmd_report(cfg)


if __name__ == "__main__":
    sys.exit(main())
