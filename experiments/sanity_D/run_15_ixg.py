"""
Step 3e: the Input × Gradient (IxG) tensors of the trained model and the 5 random models.

For the two Laura targets, then every target of `targets.target_list(cfg)` (138), from the
**stored** X and forcing of the main root (no fetch, no IG):
  - checks first, on the two Laura targets, before any target is stored:
      1. finite difference on CPU: the IxG of the eager trained checkpoint in float64 against
         (f(x + εX_F) − f(x − εX_F)) / 2ε in float64, for F = the whole tensor and each of the
         top-3 fields by IxG field share (identity entry left out on both sides);
      2. the eager float64 IxG against the TorchScript re-export's float32 IxG on CPU;
      3. the configured device's TorchScript IxG against the TorchScript CPU float32 IxG.
    The float64 check uses the eager model because the TorchScript trace holds its weights as
    float32 constants, so `.double()` cannot cast it. Every link calls `ixg.ixg_tensor`. A
    failed check writes `ixg_checks.txt` (overall FAIL) and no target file, and stops.
    The checks run whenever a target still lacks `done_ixg`, even if the Laura ones are done.
  - per target: the 6 IxG tensors on the configured device, through `ixg.write_ixg`.

Resume per target on `done_ixg`; an interrupted target has its IxG files removed and is redone.
A target without IG `done` is an error. A rerun config is refused: IxG has no step count and
lives in the main root only.

Writes under <output_root>/attributions/:
  <target_id>/ixg_*.npy, rankings_ixg.npz, done_ixg    through sanity_d.ixg
  ixg_checks.txt     the check numbers
  timing_ixg.csv     one row per computed target: target_id, device, seconds_load,
                     seconds_ixg_total, seconds_per_model (= seconds_ixg_total / 6). A redone
                     target replaces its row.
The IG files and timing.csv are never opened for writing.

Run (from the repo root; not in parallel with any other GPU job):
    conda run -n cute_GNNs python experiments/sanity_D/run_15_ixg.py [--config <yaml>] [--limit N] [--dry-run]
"""

import argparse
import copy
import csv
import os
import subprocess
import sys
import time
from pathlib import Path

from sanity_d import env_setup  # noqa: F401  (must come before services imports)

import numpy as np
import torch

from sanity_d import ixg
from sanity_d import models as M
from sanity_d import store
from sanity_d.attribute import MODEL_NAMES
from sanity_d.config import DEFAULT_CONFIG_PATH, load_config, resolve_device
from sanity_d.forcing_guard import check_forcing
from sanity_d.targets import laura_targets, target_list

CHECKS_FILE = "ixg_checks.txt"
TIMING_FILE = "timing_ixg.csv"
TIMING_COLUMNS = ("target_id", "device", "seconds_load", "seconds_ixg_total", "seconds_per_model")
FD_EPS = 1e-3
FD_RTOL = 1e-3
LINK_TOL = 1e-3     # x max|IxG| of the reference


def git_info() -> dict:
    run = lambda *a: subprocess.run(["git", *a], cwd=M.REPO_ROOT, capture_output=True,  # noqa: E731
                                    text=True, check=True).stdout.strip()
    return {"git_hash": run("rev-parse", "HEAD"), "git_dirty": bool(run("status", "--porcelain"))}


def write_text_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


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


def load_inputs(attr_dir: Path, target_id: str) -> tuple[np.ndarray, np.ndarray]:
    a = store.load_target(attr_dir, target_id, names=("input", "forcing"))
    check_forcing(a["forcing"])
    return a["input"], a["forcing"]


# ── checks ────────────────────────────────────────────────────────────────────

def run_checks(cfg, attr_dir: Path, laura, device: str, trained_device) -> tuple[bool, list[str]]:
    """The three checks on the Laura targets. Returns (all passed, lines for the checks file)."""
    jit_cpu = M.load_model(cfg, "trained", "cpu")
    # Deep copies: load_checkpoint caches the eager model by path, and .double() is in place.
    eager_cpu = copy.deepcopy(M.load_trained_eager(cfg)).eval()
    eager_f64 = copy.deepcopy(eager_cpu).double().eval()
    ok, lines = True, []
    for t in laura:
        x, forcing = load_inputs(attr_dir, t.target_id)
        args = (t.node, t.component)
        lines += [f"== {t.target_id}  (node {t.node}, {t.component})"]

        f_eager = ixg.forward_value(eager_cpu, x, forcing, *args, "cpu", torch.float32)
        f_jit = ixg.forward_value(jit_cpu, x, forcing, *args, "cpu", torch.float32)
        lines.append(f"  forward f(x), CPU float32: eager checkpoint {f_eager:.9g}, TorchScript re-export "
                     f"{f_jit:.9g}, |diff| = {abs(f_eager - f_jit):.3g}  (justifies the eager model in check 1)")

        ixg_f64 = ixg.ixg_tensor(eager_f64, x.astype(np.float64), forcing.astype(np.float64), *args,
                                 "cpu", torch.float64)
        rows = ixg.finite_difference_check(eager_f64, x, forcing, *args, ixg_f64, "cpu", torch.float64,
                                           FD_EPS, FD_RTOL)
        lines.append(f"  check 1, finite difference: model = eager checkpoint, CPU, float64; eps = {FD_EPS:g}, "
                     f"rtol = {FD_RTOL:g}, rel err = |sum IxG over F - cd| / max(|cd|, 1e-3 |cd whole|)")
        for r in rows:
            ok &= r["pass"]
            lines.append(f"    {'PASS' if r['pass'] else 'FAIL'}  {r['F']:<48s} n={r['n_entries']:>9,}  "
                         f"sum IxG {r['sum_ixg']:+.9e}  cd {r['central_difference']:+.9e}  "
                         f"rel err {r['rel_err']:.3e}")

        ixg_jit_cpu = ixg.ixg_tensor(jit_cpu, x, forcing, *args, "cpu", torch.float32)
        link = ixg.link_check(ixg_f64, ixg_jit_cpu, LINK_TOL)
        ok &= link["pass"]
        lines.append(f"  check 2, model link: eager checkpoint CPU float64 vs TorchScript re-export CPU float32: "
                     f"max|diff| {link['max_diff']:.3e}, max|IxG| {link['max_ref']:.3e}, rel {link['rel']:.3e} "
                     f"(tol {LINK_TOL:g})  {'PASS' if link['pass'] else 'FAIL'}")

        ixg_dev = ixg.ixg_tensor(trained_device, x, forcing, *args, device, torch.float32)
        link = ixg.link_check(ixg_dev, ixg_jit_cpu, LINK_TOL)
        ok &= link["pass"]
        lines.append(f"  check 3, device link: TorchScript re-export {device} float32 vs CPU float32: "
                     f"max|diff| {link['max_diff']:.3e}, max|IxG| {link['max_ref']:.3e}, rel {link['rel']:.3e} "
                     f"(tol {LINK_TOL:g})  {'PASS' if link['pass'] else 'FAIL'}")
        del ixg_f64, ixg_jit_cpu, ixg_dev
    return bool(ok), lines


# ── main ──────────────────────────────────────────────────────────────────────

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=DEFAULT_CONFIG_PATH)
    ap.add_argument("--limit", type=int, default=None,
                    help="stop after computing N targets (skipped done targets don't count)")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the ordered target ids and which are done, then exit")
    args = ap.parse_args()
    if args.limit is not None and args.limit < 1:
        ap.error("--limit must be a positive int")
    cfg = load_config(args.config)
    if cfg.is_rerun:
        print(f"[ixg] refusing a rerun config ({args.config}): IxG has no step count and is computed "
              "in the main root only", file=sys.stderr)
        return 2
    attr_dir = cfg.attributions_dir

    laura = laura_targets(cfg)
    seen = {t.target_id for t in laura}
    targets = laura + [t for t in target_list(cfg) if t.target_id not in seen]
    no_ig = [t.target_id for t in targets if not store.is_done(attr_dir, t.target_id)]
    if no_ig:
        raise RuntimeError(f"{len(no_ig)} target(s) have no IG `done` under {attr_dir}, e.g. {no_ig[:3]}")
    done = {t.target_id for t in targets if ixg.is_done_ixg(attr_dir, t.target_id)}
    print(f"[ixg] output_root={cfg.output_root}  {len(targets)} targets, {len(done)} done")
    if args.dry_run:
        for i, t in enumerate(targets, 1):
            state = "done" if t.target_id in done else "todo"
            print(f"{i:4d}  {state}  {t.target_id}  sets={','.join(t.sets)}")
        return 0

    todo = [t for t in targets if t.target_id not in done]
    if args.limit is not None:
        todo = todo[:args.limit]
    if not todo:
        print(f"[ixg] nothing to compute: checks not rerun, {CHECKS_FILE} kept")
        return 0

    device = resolve_device(cfg["device"])
    print(f"[ixg] device={device}  loading {len(MODEL_NAMES)} models from {cfg.models_dir}")
    models = {name: M.load_model(cfg, name, device) for name in MODEL_NAMES}

    print("[ixg] checks on the Laura targets (CPU, then device)")
    t0 = time.perf_counter()
    ok, lines = run_checks(cfg, attr_dir, laura, device, models["trained"])
    header = [f"IxG checks. device={device}, torch {torch.__version__}, "
              f"seconds {time.perf_counter() - t0:.1f}, overall: {'PASS' if ok else 'FAIL'}", ""]
    write_text_atomic(attr_dir / CHECKS_FILE, "\n".join(header + lines) + "\n")
    print("\n".join(lines))
    if not ok:
        print(f"FAIL: an IxG check failed; no target written. See {attr_dir / CHECKS_FILE}", file=sys.stderr)
        return 1

    common = {"method": "ixg", "device": device, **git_info(), "torch_version": torch.__version__}
    for i, t in enumerate(todo, 1):
        print(f"[ixg] {i}/{len(todo)}  {t.target_id}  sets={','.join(t.sets)}")
        try:
            removed = ixg.clear_partial_ixg(attr_dir, t.target_id)
            if removed:
                print(f"[ixg]   interrupted target: removed {removed}")
            t1 = time.perf_counter()
            x, forcing = load_inputs(attr_dir, t.target_id)
            t2 = time.perf_counter()
            tensors = {name: ixg.ixg_tensor(models[name], x, forcing, t.node, t.component, device)
                       for name in MODEL_NAMES}
            t3 = time.perf_counter()
            seconds_load, seconds_ixg = t2 - t1, t3 - t2
            meta = {"target_id": t.target_id, "component": t.component, "node": t.node, **common,
                    "seconds": seconds_ixg, "seconds_load": seconds_load}
            ixg.write_ixg(attr_dir, t.target_id, tensors, meta)
        except Exception as e:
            print(f"[ixg] FAILED on target {t.target_id}: {type(e).__name__}: {e}", file=sys.stderr)
            raise
        write_timing_row(attr_dir, {
            "target_id": t.target_id, "device": device, "seconds_load": f"{seconds_load:.3f}",
            "seconds_ixg_total": f"{seconds_ixg:.3f}",
            "seconds_per_model": f"{seconds_ixg / len(MODEL_NAMES):.3f}"})
        print(f"[ixg]   done: load {seconds_load:.1f} s, IxG {seconds_ixg:.1f} s")
        del tensors, x, forcing
        if device == "mps":
            torch.mps.empty_cache()

    print(f"[ixg] computed {len(todo)} targets")
    return 0


if __name__ == "__main__":
    sys.exit(main())
