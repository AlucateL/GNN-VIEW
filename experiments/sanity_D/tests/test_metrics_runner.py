"""run_07_metrics.py --ixg (task 33): the IxG tensors through the same runner, own file."""

import json
import sys

import numpy as np
import pytest

from sanity_d import metrics as MX
from sanity_d import store
from sanity_d.config import load_config
from sanity_d.targets import Target

NODE = 21619
COMP = "temperature@925"
TIME = "2020-08-27T12"
TIDS = [f"{TIME}_{NODE}_{COMP}", f"{TIME}_{NODE}_total_precipitation_6hr",
        f"{TIME}_{NODE}_2m_temperature"]
COMPS = [COMP, "total_precipitation_6hr", "2m_temperature"]
MODEL_NAMES = ("trained",) + MX.RANDOM_NAMES


def _tensors(seed):
    rng = np.random.default_rng(seed)
    return {n: rng.standard_normal(store.TENSOR_SHAPE).astype(np.float32)
            for n in MODEL_NAMES + ("input",)}


@pytest.fixture
def setup(tmp_path, monkeypatch):
    """Main config in tmp; targets 0 and 1 have `done` and `done_ixg`, target 2 only `done`.
    IG tensors and IxG tensors differ, so a mix-up would show in the values."""
    import run_07_metrics as R

    cfg = load_config("experiments/sanity_D/config.yaml")
    cfg.as_dict()["output_root"] = tmp_path
    attr = cfg.attributions_dir
    ig = {tid: _tensors(i) for i, tid in enumerate(TIDS)}
    ixg = {tid: _tensors(100 + i) for i, tid in enumerate(TIDS)}
    for i, tid in enumerate(TIDS):
        (attr / tid).mkdir(parents=True)
        (attr / tid / store.DONE).write_text(json.dumps({"device": "mps", "node": NODE}))
        if i < 2:
            (attr / tid / R.IXG.DONE_IXG).write_text(json.dumps({"device": "mps-ixg", "node": NODE}))
    ixg_done = set(TIDS[:2])
    targets = [Target(tid, TIME, NODE, 31.5, -93.0, c, ["rand"]) for tid, c in zip(TIDS, COMPS)]
    monkeypatch.setattr(R, "load_config", lambda path: cfg)
    monkeypatch.setattr(R, "target_list", lambda c: targets)
    monkeypatch.setattr(R, "grid_latlon", lambda: (np.zeros(store.N_NODES), np.zeros(store.N_NODES)))
    monkeypatch.setattr(R.IXG, "is_done_ixg", lambda root, tid: tid in ixg_done)

    def load_ixg(root, tid, names=None):
        assert tid in ixg_done
        return {n: ixg[tid][n] for n in MODEL_NAMES}

    monkeypatch.setattr(R.IXG, "load_ixg", load_ixg)
    monkeypatch.setattr(R.store, "load_target",
                        lambda root, tid, names=None: {n: ig[tid][n] for n in names})
    return R, cfg, ig, ixg, targets


def _main(R, monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["run_07_metrics.py", "--corr", "pearson", "--mode", "full", *args])
    return R.main()


def test_ixg_rows_equal_compare_target_and_ig_file_untouched(setup, monkeypatch, capsys):
    R, cfg, ig, ixg, targets = setup
    assert _main(R, monkeypatch) == 0                   # the IG file first
    ig_path = cfg.metrics_dir / "per_target_metrics_pearson-full.csv"
    ig_bytes = ig_path.read_bytes()
    capsys.readouterr()

    assert _main(R, monkeypatch, "--ixg") == 0
    err = capsys.readouterr().err
    assert "not done" in err and TIDS[2] in err          # no done_ixg: skipped with a warning
    assert ig_path.read_bytes() == ig_bytes
    path = cfg.metrics_dir / "per_target_metrics_ixg_pearson-full.csv"
    rows = R.read_rows(path)
    assert len(rows) == 2 * 42 and {r["target_id"] for r in rows} == set(TIDS[:2])
    assert {r["device"] for r in rows} == {"mps-ixg"}
    m = cfg["metrics"]
    for t in targets[:2]:
        lat = lon = np.zeros(store.N_NODES)
        expect = MX.compare_target({**{n: ixg[t.target_id][n] for n in MODEL_NAMES},
                                    "input": ig[t.target_id]["input"]},
                                   t.node, t.component, lat, lon, "pearson", "full",
                                   m["crop_km"], m["topk_k"])
        got = {tuple(r[c] for c in R.KEY_COLUMNS): r["value"] for r in rows
               if r["target_id"] == t.target_id}
        assert len(got) == len(expect) == 42
        for e in expect:
            key = tuple(R._cell(e[c]) for c in R.KEY_COLUMNS)
            assert got[key] == str(e["value"])

    first = path.read_bytes()                            # rerun: read back, nothing rewritten
    assert _main(R, monkeypatch, "--ixg") == 0
    assert path.read_bytes() == first and ig_path.read_bytes() == ig_bytes


def test_ixg_refused_under_rerun_config(monkeypatch):
    import run_07_metrics as R
    monkeypatch.setattr(sys, "argv", ["run_07_metrics.py", "--ixg", "--config",
                                      "experiments/sanity_D/config_m4.yaml"])
    with pytest.raises(SystemExit, match="refusing --ixg under a rerun config"):
        R.main()
