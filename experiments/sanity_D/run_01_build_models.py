"""
Step 1a: re-export the trained GraphCast and build the 5 random-weight models.

Writes into `paths.models_dir`:
  graphcast_trained_reexport.pt, graphcast_random_s{seed}.pt   (gitignored)
  models.json                                                   (committed)

Every model is traced on CPU through export_torchscript.trace_model, then checked on the
configured device:
  - re-export vs the reference graphcast_scripted.pt on the Laura timestep, < 1e-4;
  - batch 4 vs batch 1, every model, < 1e-4 (IG runs in batches of 4);
  - random models: every parameter tensor differs from the trained one, and the prediction
    differs from the trained prediction by more than 1e-3.
All six are built in a temporary folder and moved into place, with models.json, only if
every check passed; a failure leaves the previous outputs untouched.

Run (from the repo root):
    conda run -n cute_GNNs python experiments/sanity_D/run_01_build_models.py [--config <yaml>]
"""

import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path

from sanity_d import env_setup  # noqa: F401  (must come before services imports)

import torch

from sanity_d import models as M
from sanity_d.config import DEFAULT_CONFIG_PATH, load_config, resolve_device
from sanity_d.forcing_guard import check_forcing, check_forcing_environment

TOL_REFERENCE = 1e-4
TOL_BATCH = 1e-4
MIN_PRED_DIFF = 1e-3
BATCH_ALPHAS = (1 / 8, 3 / 8, 5 / 8, 7 / 8)   # IG-like scalings of the real inputs


def laura_inputs(cfg):
    """(prev, prev_prev, forcing) for the Laura timestep from the local zarr, on CPU, batch 1."""
    from services import inference as inf  # noqa: PLC0415

    toa_norm = inf._load_toa_normalization(Path(inf.TOA_NORM_PATH))
    check_forcing_environment(toa_norm)
    cache = inf.preload_era5_tensors(
        cfg["paths"]["laura_zarr"], device="cpu", toa_norm_path=inf.TOA_NORM_PATH, lazy=False)
    prev, prev_prev, forcing = inf.get_era5_step_inputs(cache, cfg["laura"]["time"])
    check_forcing(forcing.numpy())
    return prev, prev_prev, forcing


def predict(model, inputs):
    with torch.no_grad():
        return model(*inputs)


def max_abs(a, b) -> float:
    return (a - b).abs().max().item()


def batch_check(model, inputs) -> float:
    """Max abs diff between each row of one batch-4 call and its own batch-1 call."""
    prev, prev_prev, forcing = inputs
    rows = [(a * prev, a * prev_prev, forcing) for a in BATCH_ALPHAS]
    batched = predict(model, tuple(torch.cat(x, dim=0) for x in zip(*rows)))
    return max(max_abs(batched[i:i + 1], predict(model, r)) for i, r in enumerate(rows))


def git_info() -> dict:
    run = lambda *a: subprocess.run(["git", *a], cwd=M.REPO_ROOT, capture_output=True,  # noqa: E731
                                    text=True, check=True).stdout.strip()
    return {"git_hash": run("rev-parse", "HEAD"), "git_dirty": bool(run("status", "--porcelain"))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=DEFAULT_CONFIG_PATH)
    cfg = load_config(ap.parse_args().config)
    device = resolve_device(cfg["device"])
    models_dir = Path(cfg.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    export = M.export_module()
    print(f"[models] device={device}  models_dir={models_dir}")

    trained = M.load_trained_eager(cfg)
    inputs_cpu = laura_inputs(cfg)
    inputs = tuple(x.to(device) for x in inputs_cpu)
    pred_ref = predict(M.load_reference(cfg, device), inputs)

    common = {"torch_version": torch.__version__, "device": device, **git_info(),
              "laura_time": cfg["laura"]["time"]}
    entries, pred_trained = [], None

    with tempfile.TemporaryDirectory(dir=models_dir, prefix=".build_") as tmp:
        tmp = Path(tmp)
        names = [(M.TRAINED, None)] + [(M.random_name(s), s) for s in cfg["seeds"]["models"]]
        for name, seed in names:
            print(f"\n[models] {name}")
            eager = trained if seed is None else M.make_random(trained, seed)
            traced = export.trace_model(eager)          # deep-copies; `eager` is unchanged
            path = tmp / M.model_filename(name)
            torch.jit.save(traced, str(path))
            del traced

            model = M._load_jit(path, device)
            pred = predict(model, inputs)
            entry = {
                "name": name, "file": M.model_filename(name), "seed": seed,
                "init_scheme": M.INIT_TRAINED if seed is None else M.INIT_RANDOM,
                "n_learnable_params": M.n_params(eager),
                "first_linear_weight_sha256": M.first_linear_sha256(eager),
                "layernorm_params_sha256": M.layernorm_sha256(eager),
                **common,
                "checks": {},
            }
            checks = entry["checks"]
            checks["batch4_vs_batch1_max_abs_diff"] = batch_check(model, inputs)
            if checks["batch4_vs_batch1_max_abs_diff"] > TOL_BATCH:
                raise RuntimeError(f"{name}: batch 4 vs batch 1 differ by "
                                   f"{checks['batch4_vs_batch1_max_abs_diff']:.2e} > {TOL_BATCH:.0e}")

            if seed is None:
                pred_trained = pred
                checks["vs_reference_max_abs_diff"] = max_abs(pred, pred_ref)
                if checks["vs_reference_max_abs_diff"] >= TOL_REFERENCE:
                    raise RuntimeError(f"re-export differs from the reference by "
                                       f"{checks['vs_reference_max_abs_diff']:.2e} >= {TOL_REFERENCE:.0e}")
            else:
                equal = M.params_equal_to(trained, eager)
                checks["n_params_equal_to_trained"] = len(equal)
                checks["all_params_differ_from_trained"] = not equal
                checks["vs_trained_pred_max_abs_diff"] = max_abs(pred, pred_trained)
                checks["n_buffers_identical_to_trained"] = M.check_buffers_identical(trained, eager)
                if equal:
                    raise RuntimeError(f"{name}: {len(equal)} parameters equal the trained ones, e.g. {equal[:3]}")
                if checks["vs_trained_pred_max_abs_diff"] <= MIN_PRED_DIFF:
                    raise RuntimeError(f"{name}: prediction differs from trained by only "
                                       f"{checks['vs_trained_pred_max_abs_diff']:.2e} <= {MIN_PRED_DIFF:.0e}")
            checks["passed"] = True
            print(f"[models] {name}: {json.dumps(checks)}")
            entries.append(entry)
            del model, eager

        # Nothing has touched models_dir so far: move all six, then models.json.
        for e in entries:
            os.replace(tmp / e["file"], models_dir / e["file"])
        manifest = {"tolerances": {"vs_reference": TOL_REFERENCE, "batch4_vs_batch1": TOL_BATCH,
                                   "min_pred_diff_vs_trained": MIN_PRED_DIFF},
                    "batch_check_alphas": list(BATCH_ALPHAS),
                    "models": entries}
        (tmp / "models.json").write_text(json.dumps(manifest, indent=2) + "\n")
        os.replace(tmp / "models.json", models_dir / "models.json")

    print(f"\n[models] wrote {len(entries)} models and models.json to {models_dir}")


if __name__ == "__main__":
    main()
