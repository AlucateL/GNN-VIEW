"""`run_06_attribute.py --from-stored` and the rerun guards (task 32).

Synthetic source and rerun roots under tmp_path, with small tensors (the store's shape
constants are patched) and IG monkeypatched. No test reads or writes the real main root.
"""

import copy
import hashlib
import json
import sys

import numpy as np
import pytest
import yaml

from sanity_d import completeness as C
from sanity_d import store
from sanity_d.config import REPO_ROOT, load_config
from sanity_d.metrics import N_COMPONENTS, ranking_shares
from sanity_d.targets import Target

SANITY_D = REPO_ROOT / "experiments/sanity_D"
N = 50                      # synthetic grid nodes
LAURA_NODE = 7
SHAPE, F_SHAPE = (2, N, N_COMPONENTS), (N, 15)
LONG_TID = "2020-03-01T06_3_temperature@850"
LAURA_TID = f"2020-08-27T12_{LAURA_NODE}_total_precipitation_6hr"


@pytest.fixture(autouse=True)
def small_store(monkeypatch):
    monkeypatch.setattr(store, "TENSOR_SHAPE", SHAPE)
    monkeypatch.setattr(store, "FORCING_SHAPE", F_SHAPE)
    monkeypatch.setattr(C, "TENSOR_SHAPE", SHAPE)


def _tensor(seed):
    return np.random.default_rng(seed).normal(size=SHAPE).astype(np.float32)


def _ig(x, seed):
    """A fake IG tensor: deterministic in the inputs and the model seed."""
    return (x * (1.0 + 0.1 * seed)).astype(np.float32)


def _source_target(root, tid, seed):
    arrays = {n: _tensor(seed + i) for i, n in enumerate(store.TENSOR_NAMES)}
    arrays["forcing"] = np.random.default_rng(seed).uniform(0.1, 1, size=F_SHAPE).astype(np.float32)
    store.write_target(root / "attributions", tid, arrays,
                       {n: ranking_shares(arrays[n]) for n in store.TENSOR_NAMES},
                       {"target_id": tid, "data_source": "gcs", "ig_steps": 16})
    return arrays


def _completeness(root, tid, tensor, m):
    C.start_target(root / "completeness", tid)
    C.write_ig(root / "completeness", tid, m, tensor)
    C.write_done(root / "completeness", tid, {"target_id": tid})


def _hash_tree(root):
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file()}


@pytest.fixture
def raw():
    r = yaml.safe_load((SANITY_D / "config.yaml").read_text())
    r["laura"]["components"] = ["total_precipitation_6hr"]
    return r


def _rerun_cfg(tmp_path, raw, m):
    src = tmp_path / "src"
    src.mkdir(exist_ok=True)
    r = copy.deepcopy(raw)
    r.update(output_root=str(tmp_path / f"m{m}"), source_root=str(src), name_suffix=f"_m{m}",
             device="cpu")
    r["ig"]["steps"] = m
    path = tmp_path / f"config_m{m}.yaml"
    path.write_text(yaml.safe_dump(r))
    return load_config(path)


def _runner(monkeypatch, cfg, args, ig_seen=None):
    import run_06_attribute as R

    long = Target(LONG_TID, "2020-03-01T06", 3, 0.0, 0.0, "temperature@850", ["S1"])
    grid_lat, grid_lon = np.full(N, 60.0), np.full(N, 10.0)
    grid_lat[LAURA_NODE], grid_lon[LAURA_NODE] = cfg["laura"]["lat"], cfg["laura"]["lon"]
    monkeypatch.setattr(R, "load_config", lambda path: cfg)
    monkeypatch.setattr(R, "grid_latlon", lambda: (grid_lat, grid_lon))
    monkeypatch.setattr(R, "target_list", lambda c: [long])
    monkeypatch.setattr(R, "git_info", lambda: {"git_hash": "x", "git_dirty": False})
    monkeypatch.setattr(R.M, "load_model", lambda c, name, device: R.MODEL_NAMES.index(name))

    def fake_attribute(models, prev, prev_prev, forcing, node, comp, c):
        if ig_seen is not None:
            ig_seen.append(c["ig"]["steps"])
        x = np.stack([prev, prev_prev]).astype(np.float32)
        out = {name: _ig(x, models[name]) for name in R.MODEL_NAMES}
        out["input"], out["forcing"] = x, np.asarray(forcing, np.float32)
        return out

    monkeypatch.setattr(R, "attribute_target", fake_attribute)
    monkeypatch.setattr(sys, "argv", ["run_06_attribute.py", *args])
    return R


def _sources(tmp_path, cfg, ref_scale=None):
    """Both targets in the source store; the Laura one gets a completeness tensor at ig.steps."""
    src = cfg.source_root
    laura = _source_target(src, LAURA_TID, 10)
    _source_target(src, LONG_TID, 20)
    if ref_scale is not None:
        ref = _ig(laura["input"], 0) * np.float32(ref_scale)
        _completeness(src, LAURA_TID, ref.astype(np.float32), cfg["ig"]["steps"])
    return src


# ── runner modes ──────────────────────────────────────────────────────────────

def test_from_stored_refuses_main_config(tmp_path, raw, monkeypatch):
    cfg = load_config()
    R = _runner(monkeypatch, cfg, ["--from-stored"])
    monkeypatch.setattr(R, "target_list", lambda c: pytest.fail("loaded targets"))
    monkeypatch.setattr(R, "grid_latlon", lambda: pytest.fail("loaded the grid"))
    assert R.main() == 2


def test_plain_runner_refuses_rerun_config(tmp_path, raw, monkeypatch):
    cfg = _rerun_cfg(tmp_path, raw, 4)
    R = _runner(monkeypatch, cfg, ["--dry-run"])
    monkeypatch.setattr(R, "target_list", lambda c: pytest.fail("loaded targets"))
    assert R.main() == 2


def test_rerun_at_m6_has_no_reference(tmp_path, raw, monkeypatch):
    cfg = _rerun_cfg(tmp_path, raw, 6)
    src = _sources(tmp_path, cfg)
    _completeness(src, LAURA_TID, _tensor(1), 4)      # a reference at another m is not looked at
    before = _hash_tree(src)
    seen = []
    R = _runner(monkeypatch, cfg, ["--from-stored"], ig_seen=seen)
    assert R.main() == 0
    assert seen == [6, 6]
    out = cfg.attributions_dir
    for tid in (LAURA_TID, LONG_TID):
        meta = json.loads((out / tid / store.DONE).read_text())
        assert meta["ig_steps"] == 6 and meta["inputs_from"] == "stored"
        assert meta["source_root"] == str(src) and meta["data_source"] == "gcs"
        assert meta["check"]["has_reference"] is False and meta["check"]["rel_diff"] is None
        for name in ("input", "forcing"):
            assert (out / tid / f"{name}.npy").read_bytes() == \
                (src / "attributions" / tid / f"{name}.npy").read_bytes()
    lines = (out / R.CHECKS_FILE).read_text().splitlines()
    assert "no reference: m = 6 is not in completeness.steps" in lines[0]
    assert len(lines) == 3 and lines[1].startswith(LAURA_TID)
    assert all("no reference" in ln for ln in lines[1:])
    assert _hash_tree(src) == before


def test_rerun_with_reference_passes_and_writes(tmp_path, raw, monkeypatch):
    cfg = _rerun_cfg(tmp_path, raw, 4)
    src = _sources(tmp_path, cfg, ref_scale=1.0)
    before = _hash_tree(src)
    R = _runner(monkeypatch, cfg, ["--from-stored"])
    assert R.main() == 0
    out = cfg.attributions_dir
    lines = (out / R.CHECKS_FILE).read_text().splitlines()
    assert "ig_m004.npy" in lines[0]
    assert "PASS" in lines[1] and "swaps: none" in lines[1]
    assert lines[2].startswith(LONG_TID) and "no reference (no completeness target)" in lines[2]
    meta = json.loads((out / LAURA_TID / store.DONE).read_text())
    assert meta["check"]["passed"] and meta["check"]["rel_diff"] == 0.0
    assert (out / "timing.csv").is_file()
    assert _hash_tree(src) == before
    # a rerun skips both and rebuilds the same checks file
    assert R.main() == 0
    assert (out / R.CHECKS_FILE).read_text().splitlines() == lines


def test_failing_target_gets_no_done(tmp_path, raw, monkeypatch):
    cfg = _rerun_cfg(tmp_path, raw, 4)
    src = _sources(tmp_path, cfg, ref_scale=1.01)        # 1 % off: above 1e-3
    before = _hash_tree(src)
    R = _runner(monkeypatch, cfg, ["--from-stored"])
    with pytest.raises(RuntimeError, match="rerun check failed"):
        R.main()
    out = cfg.attributions_dir
    assert not store.is_done(out, LAURA_TID) and not store.is_done(out, LONG_TID)
    lines = (out / R.CHECKS_FILE).read_text().splitlines()
    assert len(lines) == 2 and lines[1].startswith(LAURA_TID) and "FAIL" in lines[1]
    assert _hash_tree(src) == before


def test_laura_source_not_done_is_an_error(tmp_path, raw, monkeypatch):
    cfg = _rerun_cfg(tmp_path, raw, 4)
    _source_target(cfg.source_root, LONG_TID, 20)
    R = _runner(monkeypatch, cfg, ["--from-stored", "--dry-run"])
    with pytest.raises(FileNotFoundError, match="not done in the source store"):
        R.main()


# ── the check ─────────────────────────────────────────────────────────────────

def _shares(pp):
    """A 166-row share vector whose first rows are `pp` (percentage points); the rest share the remainder."""
    s = np.zeros(2 * N_COMPONENTS)
    s[:len(pp)] = np.asarray(pp) / 100
    s[len(pp):] = (1 - s.sum()) / (len(s) - len(pp))
    return s


BASE = [20, 15, 12, 10, 8, 6, 5, 4, 3.00, 2.00, 1.00]     # 11 leading rows; the rest ≈ 0.09 %


def test_check_passes_at_equality():
    import run_06_attribute as R

    x = _tensor(3)
    c = R.check_against_reference(x, x.copy())
    assert c["passed"] and c["rel_diff"] == 0 and c["swaps"] == [] and c["top10_set_same"]


def test_check_fails_above_tolerance():
    import run_06_attribute as R

    x = _tensor(3)
    c = R.check_against_reference(x * np.float32(1.002), x)
    assert not c["values_ok"] and not c["passed"]
    c = R.check_against_reference(x * np.float32(1.0005), x)
    assert c["values_ok"]


def test_swap_inside_top10_under_gap_is_recorded_but_passes():
    import run_06_attribute as R

    ref = _shares(BASE[:7] + [4.00, 3.99] + BASE[9:])
    new = _shares(BASE[:7] + [3.99, 4.00] + BASE[9:])
    c = R.compare_top_rows(new, ref)
    assert c["top10_ok"] and c["top10_set_same"] and len(c["swaps"]) == 1
    assert c["swaps"][0]["rows"] == [7, 8] and c["swaps"][0]["gap_pp"] == pytest.approx(0.01)


def test_swap_at_or_above_gap_fails():
    import run_06_attribute as R

    ref = _shares(BASE[:7] + [4.00, 3.90] + BASE[9:])
    new = _shares(BASE[:7] + [3.90, 4.00] + BASE[9:])
    c = R.compare_top_rows(new, ref)
    assert not c["top10_ok"] and c["swaps"][0]["gap_pp"] == pytest.approx(0.10)


def test_near_tie_across_rank_10_is_a_recorded_swap():
    import run_06_attribute as R

    ref = _shares(BASE[:9] + [2.00, 1.98])
    new = _shares(BASE[:9] + [1.98, 2.00])
    c = R.compare_top_rows(new, ref)
    assert not c["top10_set_same"] and c["top10_ok"]
    assert [s["rows"] for s in c["swaps"]] == [[9, 10]]


def test_different_set_with_a_large_gap_fails():
    import run_06_attribute as R

    ref = _shares(BASE)
    new = _shares(BASE[:9] + [0.50, 2.00])                 # row 9 drops far below row 10
    c = R.compare_top_rows(new, ref)
    assert not c["top10_set_same"] and not c["top10_ok"]


# ── run_02_laura under a rerun config ─────────────────────────────────────────

def _laura_runner(monkeypatch, cfg, args):
    import run_02_laura as R2

    monkeypatch.setattr(R2, "load_config", lambda path: cfg)
    monkeypatch.setattr(R2, "grid_latlon", lambda: (np.zeros(N), np.zeros(N)))
    monkeypatch.setattr(R2, "nearest_node", lambda *a: R2.EXPECTED_NODE)
    monkeypatch.setattr(R2, "laura_inputs", lambda c: pytest.fail("opened the zarr"))
    monkeypatch.setattr(R2, "attribute_and_check", lambda *a: pytest.fail("ran the golden checks"))
    monkeypatch.setattr(sys, "argv", ["run_02_laura.py", *args])
    return R2


def test_laura_refuses_force_under_rerun(tmp_path, raw, monkeypatch):
    R2 = _laura_runner(monkeypatch, _rerun_cfg(tmp_path, raw, 4), ["--force"])
    assert R2.main() == 2


def test_laura_refuses_when_not_done_under_rerun(tmp_path, raw, monkeypatch):
    cfg = _rerun_cfg(tmp_path, raw, 4)
    R2 = _laura_runner(monkeypatch, cfg, [])
    assert R2.main() == 2
    assert not (cfg.metrics_dir / "laura_checks.txt").exists()


# ── guards of the other runners ───────────────────────────────────────────────

@pytest.mark.parametrize("module, args", [
    ("run_04_scan", []),
    ("run_05_select", []),
    ("run_08_perturbation", []),
    ("run_08_perturbation", ["--extra-seeds"]),
    ("run_08_perturbation", ["--fields"]),
    ("run_08_perturbation", ["--laura"]),
])
def test_other_runners_refuse_rerun_config(tmp_path, raw, monkeypatch, module, args):
    import importlib

    R = importlib.import_module(module)
    cfg = _rerun_cfg(tmp_path, raw, 4)
    monkeypatch.setattr(R, "load_config", lambda path: cfg)
    monkeypatch.setattr(sys, "argv", [f"{module}.py", *args])
    if hasattr(R, "M"):
        monkeypatch.setattr(R.M, "load_model", lambda *a, **k: pytest.fail("loaded a model"))
    try:
        code = R.main()
    except SystemExit as e:
        code = e.code
    assert code not in (0, None)
    assert not (tmp_path / "src" / "scan").exists() and not (tmp_path / "m4").exists()
