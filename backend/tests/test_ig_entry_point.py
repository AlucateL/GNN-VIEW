"""
Regression test for the IG entry point that takes input tensors directly
(services.integrated_gradients.integrated_gradients_from_inputs).

The golden arrays in experiments/sanity_D/reference/ were written by
experiments/sanity_D/run_00_golden_snapshot.py from the IG code as it was before the
entry point existed, at Fig. 3's settings (CPU, graphcast_scripted.pt, 16 steps,
batch 4, the local 2020-08-27 zarr, node 21619). This pins two things:

  1. the new entry point reproduces the golden arrays for both Laura targets, and
  2. compute_integrated_gradients(..., sources=None), which now delegates to it,
     still returns the same dict.

Both within 1e-6 x max|IG|. Skips when the golden files or the model/data are missing.
Each IG pass takes ~30 s on CPU.

Runnable in two ways:
    pytest backend/tests/test_ig_entry_point.py
    python3 backend/tests/test_ig_entry_point.py
"""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("DATA_ROOT", str(ROOT / "backend" / "data"))
os.environ.setdefault("NEURAL_LAM_PATH", str(ROOT / "backend" / "neural-lam"))
sys.path.insert(0, str(ROOT / "backend" / "src"))

from services import inference as inf  # noqa: E402
from services import integrated_gradients as IG  # noqa: E402

REF_DIR = ROOT / "experiments" / "sanity_D" / "reference"
ZARR = ROOT / "backend" / "data" / "era5_datasets" / "small_2020-08-27T00:00_for_10_steps.zarr"
MODEL = ROOT / "backend" / "data" / "paper_checkpoints" / "graphcast_scripted.pt"
PRED_TIME = "2020-08-27T12:00:00"
NODE = 21619
STEPS, BATCH = 16, 4
REL_TOL = 1e-6

TARGETS = {
    "temperature@925": ("temperature", 925),
    "total_precipitation_6hr": ("total_precipitation_6hr", None),
}


def _golden_path(component: str) -> Path:
    return REF_DIR / f"fig3_golden_{PRED_TIME[:13]}_{NODE}_{component}.npy"


def _skip_if_missing():
    missing = [p for p in [*map(_golden_path, TARGETS), MODEL, ZARR] if not p.exists()]
    if missing:
        pytest.skip("missing golden snapshot or model/data: "
                    + ", ".join(str(p.relative_to(ROOT)) for p in missing)
                    + " — run experiments/sanity_D/run_00_golden_snapshot.py on the "
                      "pre-refactor IG code to create the golden files")


@pytest.fixture(scope="module")
def setup():
    _skip_if_missing()
    # TorchScript constants are baked on CPU; autograd needs everything on one device.
    inf.DEVICE = IG.DEVICE = "cpu"
    model = inf.load_torchscript(MODEL, device="cpu")
    cache = inf.preload_era5_tensors(ZARR, device="cpu", lazy=True)
    return model, cache


def _assert_close(got: np.ndarray, golden: np.ndarray, what: str):
    assert got.shape == golden.shape, f"{what}: shape {got.shape} != {golden.shape}"
    tol = REL_TOL * float(np.abs(golden).max())
    diff = float(np.abs(got.astype(np.float64) - golden).max())
    assert diff <= tol, f"{what}: max abs diff {diff:.3g} > {tol:.3g} (1e-6 x max|IG|)"


@pytest.mark.parametrize("component", list(TARGETS))
def test_entry_point_matches_golden(setup, component):
    model, cache = setup
    var, level = TARGETS[component]
    prev, prev_prev, forcing = inf.get_era5_step_inputs(
        era5_cache=cache, pred_time=PRED_TIME, device="cpu")
    ig = IG.integrated_gradients_from_inputs(
        model, prev, prev_prev, forcing,
        target_idx=IG._resolve_target(cache, var, level), target_node=NODE,
        steps=STEPS, batch_size=BATCH, device="cpu")
    assert ig.dtype == np.float32
    _assert_close(ig, np.load(_golden_path(component)), f"entry point, {component}")


@pytest.mark.parametrize("component", list(TARGETS))
def test_dict_path_matches_golden(setup, component):
    model, cache = setup
    var, level = TARGETS[component]
    out = IG.compute_integrated_gradients(
        model, cache, PRED_TIME, var, level, target_node=NODE, sources=None,
        steps=STEPS, batch_size=BATCH, device="cpu")

    keys = [IG._feature_key(v, lv) for v, lv in IG._all_features(cache)]
    assert [m["key"] for m in out["sources"]] == keys
    assert list(out["attributions_prev"]) == keys == list(out["attributions_prev_prev"])
    assert out["n_nodes"] == 29040 and out["steps"] == STEPS and out["batch_size"] == BATCH
    assert out["target"] == {"variable": var, "level": level,
                             "feature_index": IG._resolve_target(cache, var, level),
                             "node": NODE}
    assert out["pred_time"] == PRED_TIME

    got = np.stack([
        np.stack([out["attributions_prev"][k] for k in keys], axis=-1),
        np.stack([out["attributions_prev_prev"][k] for k in keys], axis=-1),
    ])
    _assert_close(got, np.load(_golden_path(component)), f"dict path, {component}")


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
