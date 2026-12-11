"""
Steps 1b-1c: the two Laura targets. Attributions, the two-link Fig. 3 check, every metric
variant and the concentration figures.

For each Laura target (temperature@925 and total_precipitation_6hr, 2020-08-27T12, node 21619):
  - X, forcing and the IG tensors of the re-exported trained model and the 5 random models,
    from the local zarr, on the configured device;
  - check link 1: the reference graphcast_scripted.pt on CPU, through the new IG entry point,
    against the golden Fig. 3 snapshot (within 1e-5 x max|IG|, same top-10 rows in order);
  - check link 2: the re-export's IG against link 1's (within 1e-3 x max|IG|, same top-10).
Both targets are attributed and checked before anything is written; a failed check writes
nothing to attributions/ and stops with the numbers.

Writes under <output_root>/:
  attributions/<target_id>/...        through sanity_d.store
  metrics/laura_metrics.csv           every metric variant, 189 rows per target
  metrics/laura_concentration.csv     entries holding 50% / 90% of |IG|, 12 rows
  metrics/laura_checks.txt            both check links, with the numbers

Targets already done are skipped (and their checks not rerun) unless --force is given.
Metrics, concentration and the summary are always recomputed from the stored tensors.

Under a rerun config (`source_root` set) the Laura tensors come from
`run_06_attribute.py --from-stored`: --force is refused, both targets must already be done in the
rerun root, and only the metrics and concentration CSVs are written (no zarr, no check links).

Run (from the repo root):
    conda run -n cute_GNNs python experiments/sanity_D/run_02_laura.py [--config <yaml>] [--force]
"""

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

from sanity_d import env_setup  # noqa: F401  (must come before services imports)

import numpy as np
import torch

from sanity_d import metrics as MX
from sanity_d import models as M
from sanity_d import store
from sanity_d.attribute import MODEL_NAMES, attribute_target, rankings_for
from sanity_d.config import DEFAULT_CONFIG_PATH, load_config, resolve_device
from sanity_d.forcing_guard import check_forcing, check_forcing_environment

EXPECTED_NODE = 21619
TOL_LINK1 = 1e-5          # x max|IG| of the golden array
TOL_LINK2 = 1e-3          # x max|IG| of link 1's array
TOP_N_CHECK = 10
STEP_LABELS = ("t-6h", "t-12h")
GRADIENT_CONCENTRATION = {0.5: 28, 0.9: 6689}   # design, Facts: plain gradient, random inputs
METRICS_COLUMNS = ("target_id", "comparison", "member", "metric", "mode", "k", "value", "device")
CONC_COLUMNS = ("target_id", "tensor", "n_50", "n_90", "n_entries", "device")
ROWS_PER_TARGET = 189


# ── helpers ───────────────────────────────────────────────────────────────────

def git_info() -> dict:
    run = lambda *a: subprocess.run(["git", *a], cwd=M.REPO_ROOT, capture_output=True,  # noqa: E731
                                    text=True, check=True).stdout.strip()
    return {"git_hash": run("rev-parse", "HEAD"), "git_dirty": bool(run("status", "--porcelain"))}


def grid_latlon():
    from services.inference import load_grid  # noqa: PLC0415
    g = load_grid()
    return np.asarray(g["lat"], dtype=np.float64), np.asarray(g["lon"], dtype=np.float64)


def nearest_node(lat, lon, at_lat, at_lon) -> int:
    """Same formula as notebooks/figure3_builder.node_index."""
    return int(np.argmin((lat - at_lat) ** 2 + (((lon - at_lon + 180) % 360) - 180) ** 2))


def laura_inputs(cfg):
    """(prev, prev_prev, forcing) for the Laura time from the local zarr, CPU, batch 1."""
    from services import inference as inf  # noqa: PLC0415

    toa_norm = inf._load_toa_normalization(Path(inf.TOA_NORM_PATH))
    check_forcing_environment(toa_norm)
    cache = inf.preload_era5_tensors(
        cfg["paths"]["laura_zarr"], device="cpu", toa_norm_path=inf.TOA_NORM_PATH, lazy=False)
    prev, prev_prev, forcing = inf.get_era5_step_inputs(cache, cfg["laura"]["time"])
    check_forcing(forcing.numpy())
    return prev, prev_prev, forcing


def top_rows(shares, n=TOP_N_CHECK) -> list[tuple[str, str]]:
    """The top-n ranking rows as (component, step), highest share first."""
    cols = MX._column_names()
    order = np.argsort(-np.asarray(shares), kind="stable")[:n]
    return [(cols[r % MX.N_COMPONENTS], STEP_LABELS[r // MX.N_COMPONENTS]) for r in order]


def share_of(shares, component: str, step: str) -> float:
    r = STEP_LABELS.index(step) * MX.N_COMPONENTS + MX.component_index(component)
    return float(shares[r])


def compare_link(name, got, ref, tol, got_top, ref_top) -> dict:
    max_ref = float(np.abs(ref).max())
    diff = float(np.abs(got.astype(np.float64) - ref.astype(np.float64)).max())
    return {"link": name, "max_abs_diff": diff, "max_abs_ref": max_ref, "tol_rel": tol,
            "rel_diff": diff / max_ref, "values_ok": diff <= tol * max_ref,
            "top10_ok": got_top == ref_top, "got_top": got_top, "ref_top": ref_top}


def format_link(c: dict, share_lines: list[str]) -> list[str]:
    ok = c["values_ok"] and c["top10_ok"]
    lines = [f"  {c['link']}: {'PASS' if ok else 'FAIL'}",
             f"    max|diff| = {c['max_abs_diff']:.3e}, max|IG| ref = {c['max_abs_ref']:.6g}, "
             f"rel = {c['rel_diff']:.3e} (tol {c['tol_rel']:.0e}) -> {'ok' if c['values_ok'] else 'FAIL'}",
             f"    top-{TOP_N_CHECK} rows, in order: {'same' if c['top10_ok'] else 'DIFFERENT'}"]
    for i, (g, r) in enumerate(zip(c["got_top"], c["ref_top"]), start=1):
        mark = "" if g == r else "   <-- differs"
        lines.append(f"      {i:2d}. {r[0]:<26} {r[1]:<6}  got {g[0]} {g[1]}{mark}")
    return lines + share_lines


# ── attribution and checks ────────────────────────────────────────────────────

def attribute_and_check(cfg, device, todo, lat, lon, node):
    """Attribute every target in `todo` and run both check links. Returns (results, check_lines, ok)."""
    from services.integrated_gradients import integrated_gradients_from_inputs  # noqa: PLC0415

    prev, prev_prev, forcing = laura_inputs(cfg)

    print(f"[laura] loading the 6 exported models on {device}")
    models = {name: M.load_model(cfg, name, device) for name in MODEL_NAMES}
    results = {}
    for tid, comp in todo:
        print(f"[laura] {tid}: IG for {len(models)} models on {device}")
        results[tid] = attribute_target(models, prev, prev_prev, forcing, node, comp, cfg)
    del models
    if device == "mps":
        torch.mps.empty_cache()

    ref_model = M.load_reference(cfg, "cpu")
    with open(Path(cfg.reference_dir) / "fig3_golden_rankings.json") as f:
        golden_rankings = json.load(f)["rankings"]

    all_ok, lines, link_meta = True, [], {}
    for tid, comp in todo:
        print(f"[laura] {tid}: check link 1 (reference model, CPU)")
        golden = np.load(Path(cfg.reference_dir) / f"fig3_golden_{tid}.npy")
        golden_rows = [(r["feature"], r["step"]) for r in golden_rankings[tid][:TOP_N_CHECK]]
        ig_ref = integrated_gradients_from_inputs(
            ref_model, prev, prev_prev, forcing, target_idx=MX.component_index(comp),
            target_node=node, steps=cfg["ig"]["steps"], batch_size=cfg["ig"]["batch_size"],
            device="cpu")
        ref_shares = MX.ranking_shares(ig_ref)
        c1 = compare_link("link 1: reference model (CPU) vs golden Fig. 3 snapshot",
                          ig_ref, golden, TOL_LINK1, top_rows(ref_shares), golden_rows)
        shares1 = ["    shares vs golden ranking (information only, percentage points):"]
        for r in golden_rankings[tid][:TOP_N_CHECK]:
            got = 100 * share_of(ref_shares, r["feature"], r["step"])
            shares1.append(f"      {r['feature']:<26} {r['step']:<6} golden {r['pct']:7.3f}  "
                           f"got {got:7.3f}  diff {got - r['pct']:+.4f}")

        trained = results[tid]["trained"]
        c2 = compare_link(f"link 2: re-export ({device}) vs link 1", trained, ig_ref, TOL_LINK2,
                          top_rows(MX.ranking_shares(trained)), top_rows(ref_shares))

        lines += [f"{tid}  (node {node}, {lat[node]:.2f}N {lon[node]:.2f}E)"]
        lines += format_link(c1, shares1) + format_link(c2, []) + [""]
        for c in (c1, c2):
            all_ok &= c["values_ok"] and c["top10_ok"]
        link_meta[tid] = {"link1_max_abs_diff": c1["max_abs_diff"], "link1_rel_diff": c1["rel_diff"],
                          "link1_top10_same": c1["top10_ok"],
                          "link2_max_abs_diff": c2["max_abs_diff"], "link2_rel_diff": c2["rel_diff"],
                          "link2_top10_same": c2["top10_ok"]}
    return results, lines, all_ok, link_meta


# ── metrics ───────────────────────────────────────────────────────────────────

def target_metrics(tid, tensors, node, comp, lat, lon, cfg, device) -> list[dict]:
    m = cfg["metrics"]
    crop_km, k_default = m["crop_km"], m["topk_k"]
    rows = []

    def add(recs, keep_tau):
        for r in recs:
            if r["metric"] == "tau" and not keep_tau:
                continue
            rows.append({"target_id": tid, **r, "device": device})

    for mode in MX.MODES:
        add(MX.compare_target(tensors, node, comp, lat, lon, "spearman", mode, crop_km, k_default), True)
        add(MX.compare_target(tensors, node, comp, lat, lon, "pearson", mode, crop_km, k_default), False)
    for k in m["laura_topk_ks"]:
        add(MX.compare_target(tensors, node, comp, lat, lon, "topk", "full", crop_km, k), False)

    keys = [(r["target_id"], r["comparison"], r["member"], r["metric"], r["mode"], r["k"]) for r in rows]
    if len(rows) != ROWS_PER_TARGET:
        raise RuntimeError(f"{tid}: {len(rows)} metric rows, expected {ROWS_PER_TARGET}")
    if len(set(keys)) != len(keys):
        raise RuntimeError(f"{tid}: duplicate metric keys")
    bad = [k for k, r in zip(keys, rows) if not np.isfinite(r["value"])]
    if bad:
        raise RuntimeError(f"{tid}: {len(bad)} non-finite metric values, e.g. {bad[:3]}")
    return rows


def write_csv(path: Path, columns, rows) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        for r in rows:
            w.writerow({c: ("" if r[c] is None else r[c]) for c in columns})


def print_summary(conc_rows, metric_rows, ks) -> None:
    print("\n=== Summary (information only, not a pass/fail) ===")
    print(f"Concentration: entries holding 50% / 90% of |IG| "
          f"(design's plain-gradient figures: {GRADIENT_CONCENTRATION[0.5]} / {GRADIENT_CONCENTRATION[0.9]:,})")
    for r in conc_rows:
        print(f"  {r['target_id']:<46} {r['tensor']:<10} {r['n_50']:>9,} {r['n_90']:>11,}")
    print("\nTop-k overlap: trained-vs-random mean vs random-vs-random mean, per k")
    for tid in sorted({r["target_id"] for r in metric_rows}):
        print(f"  {tid}")
        for k in ks:
            vals = lambda c: [r["value"] for r in metric_rows  # noqa: E731
                              if r["target_id"] == tid and r["metric"] == "topk" and r["k"] == k
                              and r["comparison"] == c]
            tr, rr = np.mean(vals("trained_vs_random")), np.mean(vals("random_vs_random"))
            print(f"    k = {k:>6,}: trained-vs-random {tr:.4f}   random-vs-random {rr:.4f}   "
                  f"diff {tr - rr:+.4f}")


# ── main ──────────────────────────────────────────────────────────────────────

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=DEFAULT_CONFIG_PATH)
    ap.add_argument("--force", action="store_true", help="recompute and overwrite done targets")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if cfg.is_rerun and args.force:
        print(f"[laura] refusing --force under a rerun config ({cfg.source}): its Laura tensors come from "
              f"python experiments/sanity_D/run_06_attribute.py --config {cfg.source} --from-stored",
              file=sys.stderr)
        return 2
    if args.force:
        print("[laura] WARNING --force: overwriting a done target clears its whole folder, which also "
              "DELETES its IxG files (ixg_*.npy, rankings_ixg.npz, done_ixg); rerun run_15_ixg.py afterwards")
    device = resolve_device(cfg["device"])
    attr_dir, metrics_dir = cfg.attributions_dir, cfg.metrics_dir

    lat, lon = grid_latlon()
    node = nearest_node(lat, lon, cfg["laura"]["lat"], cfg["laura"]["lon"])
    assert node == EXPECTED_NODE, f"Laura node {node} != {EXPECTED_NODE}"
    targets = [(store.make_target_id(cfg["laura"]["time"], node, c), c) for c in cfg["laura"]["components"]]
    todo = [(tid, c) for tid, c in targets if args.force or not store.is_done(attr_dir, tid)]
    if cfg.is_rerun and todo:
        print(f"[laura] under a rerun config both Laura targets must be done in {attr_dir}; missing: "
              f"{[tid for tid, _ in todo]}. Create them with: python experiments/sanity_D/run_06_attribute.py "
              f"--config {cfg.source} --from-stored", file=sys.stderr)
        return 2
    print(f"[laura] device={device}  output_root={cfg.output_root}  node={node}")
    for tid, _ in targets:
        print(f"[laura]   {tid}: {'compute' if (tid, _) in todo else 'skipped (done)'}")

    metrics_dir.mkdir(parents=True, exist_ok=True)
    checks_path = metrics_dir / "laura_checks.txt"
    if todo:
        results, lines, ok, link_meta = attribute_and_check(cfg, device, todo, lat, lon, node)
        header = [f"Laura check links. device={device}, IG steps={cfg['ig']['steps']}, "
                  f"batch={cfg['ig']['batch_size']}, overall: {'PASS' if ok else 'FAIL'}", ""]
        skipped = [f"{tid}  skipped (done): checks not rerun" for tid, _ in targets if (tid, _) not in todo]
        checks_path.write_text("\n".join(header + lines + skipped) + "\n")
        print("\n".join(lines))
        if not ok:
            print(f"FAIL: a check link failed; nothing written to {attr_dir}. See {checks_path}",
                  file=sys.stderr)
            return 1

        common = {"device": device, "ig_steps": cfg["ig"]["steps"], "ig_batch_size": cfg["ig"]["batch_size"],
                  **git_info(), "torch_version": torch.__version__, "data_source": "local_zarr",
                  "data_path": str(cfg["paths"]["laura_zarr"].relative_to(M.REPO_ROOT)),
                  "node": node, "node_lat": float(lat[node]), "node_lon": float(lon[node])}
        for tid, comp in todo:
            tensors = results.pop(tid)
            meta = {"target_id": tid, "component": comp, **common, "checks": link_meta[tid]}
            store.write_target(attr_dir, tid, tensors, rankings_for(tensors), meta, overwrite=args.force)
            print(f"[laura] wrote {attr_dir / tid}")
    else:
        print(f"[laura] all targets done: checks not rerun, {checks_path.name} kept")

    metric_rows, conc_rows = [], []
    for tid, comp in targets:
        t_device = json.loads((attr_dir / tid / store.DONE).read_text())["device"]
        tensors = store.load_target(attr_dir, tid, names=store.TENSOR_NAMES)
        print(f"[laura] {tid}: metrics")
        metric_rows += target_metrics(tid, tensors, node, comp, lat, lon, cfg, t_device)
        for name in MODEL_NAMES:
            c = MX.concentration(tensors[name])
            conc_rows.append({"target_id": tid, "tensor": name, "n_50": c[0.5], "n_90": c[0.9],
                              "n_entries": tensors[name].size, "device": t_device})
        del tensors

    write_csv(metrics_dir / "laura_metrics.csv", METRICS_COLUMNS, metric_rows)
    write_csv(metrics_dir / "laura_concentration.csv", CONC_COLUMNS, conc_rows)
    print(f"[laura] wrote {metrics_dir / 'laura_metrics.csv'} ({len(metric_rows)} rows), "
          f"laura_concentration.csv ({len(conc_rows)} rows)")
    print_summary(conc_rows, metric_rows, cfg["metrics"]["laura_topk_ks"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
