"""
Fig. 3 golden snapshot: the IG output of the unmodified IG code, at Fig. 3's exact settings.

Fig. 3 never saved its IG tensors. This script runs the IG path once through
`figure3_builder.attribution()` (CPU, reference model, 16 steps, batch 4, local zarr,
both Laura targets) and writes, into experiments/sanity_D/reference/:

  fig3_golden_<target_id>.npy   float32 (2, 29040, 83); [0] = t-6h, [1] = t-12h,
                                components in _era5_column_names order
  fig3_golden_rankings.json     the 166-row rank_rows() ranking per target, each row
                                plus a `step` field ("t-6h" / "t-12h")

It then checks each target's top 10 against the published figure's panels e-f,
by (feature, step), in order, with the printed percentages within +-0.05.

It must run before services/integrated_gradients.py is edited, so it refuses to run
while that file has uncommitted changes, and refuses to overwrite an existing snapshot.

Run (from any directory):
    conda run -n cute_GNNs python experiments/sanity_D/run_00_golden_snapshot.py
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
REF_DIR = ROOT / "experiments" / "sanity_D" / "reference"
IG_SRC = "backend/src/services/integrated_gradients.py"

# figure3_builder sets DATA_ROOT / NEURAL_LAM_PATH and backend/src on sys.path itself.
sys.path.insert(0, str(ROOT / "notebooks"))
import figure3_builder as f3  # noqa: E402

SETTINGS = dict(
    DATASET="small_2020-08-27T00:00_for_10_steps.zarr",
    MODEL="graphcast",
    METHOD="ig",
    IG_STEPS=16,
    PRED_TIME="2020-08-27T12:00:00",
    NODE_LATLON=(31.5, -93.0),
    RANK_TIME_AGG=False,
    RANK_LEVEL_AGG=False,
)
EXPECTED_NODE = 21619
EXPECTED_BATCH = 4          # hard-coded in figure3_builder.attribution()
PCT_TOL = 0.05              # the figure prints one decimal

# (variable, level) of each Laura target, and its state column name.
TARGETS = {
    "temperature@925": ("temperature", 925),
    "total_precipitation_6hr": ("total_precipitation_6hr", None),
}

# Top 10 per panel, read from
# notebooks/figure3_paper_final_temp925-precip_20200827T1200_31.5N93.0W.png.
# Bar colour gives the step: orange = t-6h, teal = t-12h.
PUBLISHED_TOP10 = {
    "temperature@925": [            # panel e
        ("temperature@925", "t-6h", 15.4),
        ("temperature@700", "t-6h", 3.6),
        ("specific_humidity@925", "t-6h", 3.5),
        ("geopotential@850", "t-6h", 3.0),
        ("2m_temperature", "t-6h", 2.7),
        ("geopotential@700", "t-6h", 2.7),
        ("temperature@925", "t-12h", 2.4),
        ("specific_humidity@1000", "t-6h", 2.4),
        ("temperature@600", "t-6h", 2.3),
        ("temperature@500", "t-6h", 2.2),
    ],
    "total_precipitation_6hr": [    # panel f
        ("geopotential@700", "t-6h", 4.3),
        ("geopotential@600", "t-6h", 3.5),
        ("temperature@400", "t-6h", 3.0),
        ("temperature@500", "t-6h", 2.9),
        ("geopotential@500", "t-6h", 2.9),
        ("temperature@850", "t-6h", 2.8),
        ("geopotential@100", "t-6h", 2.6),
        ("specific_humidity@850", "t-6h", 2.6),
        ("specific_humidity@700", "t-6h", 2.1),
        ("geopotential@400", "t-6h", 2.1),
    ],
}


def target_id(pred_time: str, node: int, component: str) -> str:
    """<pred_time>_<node>_<component>, pred_time as YYYY-MM-DDTHH (task 01's format)."""
    return f"{pred_time[:13]}_{node}_{component}"


def column_names() -> list[str]:
    """The d_state column order of task 01's layout."""
    sys.path.insert(0, str(ROOT / "scripts"))
    from precompute_timeline import _era5_column_names  # noqa: PLC0415
    return _era5_column_names()


def ig_source_is_clean() -> bool:
    r = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", IG_SRC], cwd=ROOT)
    return r.returncode == 0


def with_step(rows: list[dict]) -> list[dict]:
    """rank_rows() rows plus `step`: exactly one of t6 / t12 is non-zero per row."""
    out = []
    for r in rows:
        if (r["t6"] != 0.0) == (r["t12"] != 0.0):
            raise ValueError(f"cannot tell the step of row {r}")
        out.append({**r, "step": "t-6h" if r["t6"] != 0.0 else "t-12h"})
    return out


def check_published(component: str, rows: list[dict]) -> list[str]:
    """Mismatches between the golden top 10 and the published panel; empty if none."""
    errs = []
    for i, (exp, got) in enumerate(zip(PUBLISHED_TOP10[component], rows[:10]), start=1):
        feat, step, pct = exp
        if (got["feature"], got["step"]) != (feat, step):
            errs.append(f"rank {i}: expected {feat} {step}, got {got['feature']} {got['step']}")
        elif abs(got["pct"] - pct) > PCT_TOL:
            errs.append(f"rank {i}: {feat} {step} expected {pct}%, got {got['pct']:.3f}%")
    return errs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.parse_args()

    if not ig_source_is_clean():
        print(f"error: {IG_SRC} has uncommitted changes; the golden snapshot must come "
              f"from the unmodified IG code", file=sys.stderr)
        return 1

    REF_DIR.mkdir(parents=True, exist_ok=True)
    rankings_path = REF_DIR / "fig3_golden_rankings.json"
    if rankings_path.exists():
        print(f"error: {rankings_path} already exists; the snapshot is never overwritten. "
              f"Delete the reference files by hand to retake it.", file=sys.stderr)
        return 1

    f3.configure(**SETTINGS)
    f3.load()
    assert f3.DEV == "cpu" and f3.IG.DEVICE == "cpu", "snapshot must run on CPU"
    assert f3.MODEL_PATH.name == "graphcast_scripted.pt", f3.MODEL_PATH
    node = f3.node_index(SETTINGS["NODE_LATLON"])
    assert node == EXPECTED_NODE, f"node {node} != {EXPECTED_NODE}"

    cols = column_names()
    cache_cols = [f3.key_of(v, lv) for v, lv in f3.IG._all_features(f3.cache)]
    assert cache_cols == cols, "cache feature order differs from _era5_column_names"

    # Record the arguments attribution() passes to the IG function, so batch 4 and
    # sources=None are checked rather than assumed. The wrapper does not alter the call.
    calls = []
    ig_fn = f3.IG.compute_integrated_gradients

    def recording(*args, **kw):
        calls.append(kw)
        return ig_fn(*args, **kw)

    f3.IG.compute_integrated_gradients = recording

    rankings, failures = {}, []
    for component, (var, level) in TARGETS.items():
        a = f3.attribution(var, level, node=node)
        kw = calls[-1]
        assert kw.get("batch_size") == EXPECTED_BATCH, kw
        assert kw.get("steps") == SETTINGS["IG_STEPS"] and not kw.get("sources"), kw
        tensor = np.stack([
            np.stack([np.asarray(a["maps_t6h"][c]) for c in cols], axis=-1),
            np.stack([np.asarray(a["maps_t12h"][c]) for c in cols], axis=-1),
        ]).astype(np.float32)
        assert tensor.shape == (2, 29040, 83), tensor.shape

        tid = target_id(SETTINGS["PRED_TIME"], node, component)
        np.save(REF_DIR / f"fig3_golden_{tid}.npy", tensor)
        rows = with_step(f3.rank_rows(a["ranking"]))
        assert len(rows) == 166, len(rows)
        rankings[tid] = rows
        print(f"{tid}: max|IG| = {np.abs(tensor).max():.6g}")
        for r in rows[:10]:
            print(f"    {r['feature']:<26} {r['step']:<6} {r['pct']:6.3f}%")

        errs = check_published(component, rows)
        failures += [f"{tid} {e}" for e in errs]

    meta = dict(settings={**SETTINGS, "NODE_LATLON": list(SETTINGS["NODE_LATLON"])},
                node=node, ig_batch_size=EXPECTED_BATCH, device="cpu",
                model=str(f3.MODEL_PATH.relative_to(ROOT)),
                git_hash=subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                        capture_output=True, text=True).stdout.strip())
    rankings_path.write_text(json.dumps(dict(meta=meta, rankings=rankings), indent=1,
                                        ensure_ascii=False))
    print(f"wrote {REF_DIR.relative_to(ROOT)}/")

    if failures:
        print("FAIL: golden top 10 does not match the published Fig. 3:", file=sys.stderr)
        for e in failures:
            print("  " + e, file=sys.stderr)
        return 1
    print("OK: both top-10 rankings match the published Fig. 3 panels e-f")
    return 0


if __name__ == "__main__":
    sys.exit(main())
