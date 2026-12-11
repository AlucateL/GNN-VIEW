import csv

import numpy as np
import pytest

from sanity_d import completeness as C
from sanity_d import completeness_metrics as CM
from sanity_d import metrics as MX
from sanity_d.store import TENSOR_SHAPE

NODE, COMP = 21619, "temperature@925"
TID = "2020-08-27T12_21619_temperature@925"
TID2 = "2020-08-27T12_21619_total_precipitation_6hr"
STEPS = [1, 2, 4]
CROP_KM, K = 2000.0, 100


def _tensor(seed):
    return np.random.default_rng(seed).standard_normal(TENSOR_SHAPE).astype(np.float32)


@pytest.fixture(scope="module")
def latlon():
    rng = np.random.default_rng(99)
    lat = np.degrees(np.arcsin(rng.uniform(-1, 1, TENSOR_SHAPE[1])))
    lon = rng.uniform(-180, 180, TENSOR_SHAPE[1])
    lat[NODE], lon[NODE] = 31.5, -93.0
    return lat, lon


def _rows(tensors, corr, mode, latlon, steps=STEPS):
    return CM.target_rows(lambda m: tensors[m], steps, NODE, COMP, *latlon, corr, mode, CROP_KM, K)


# ── pairs ─────────────────────────────────────────────────────────────────────

def test_pairs_successive_then_vs_max():
    assert CM.pairs([4, 1, 2, 8]) == [("successive", 1, 2), ("successive", 2, 4), ("successive", 4, 8),
                                      ("vs_max", 1, 8), ("vs_max", 2, 8), ("vs_max", 4, 8)]


def test_pairs_main_config_has_7_plus_7():
    p = CM.pairs([1, 2, 4, 8, 16, 32, 64, 128])
    assert sum(k == "successive" for k, _, _ in p) == 7
    assert sum(k == "vs_max" for k, _, _ in p) == 7


def test_pairs_rejects_short_or_repeated():
    with pytest.raises(ValueError):
        CM.pairs([16])
    with pytest.raises(ValueError):
        CM.pairs([1, 2, 2])


def test_rows_follow_pairs_order(latlon):
    t = {m: _tensor(m) for m in STEPS}
    rows = _rows(t, "pearson", "full", latlon)
    assert [(r["kind"], r["m_a"], r["m_b"]) for r in rows] == CM.pairs(STEPS)


# ── values ────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("corr,mode", [("pearson", "full"), ("pearson", "crop"), ("spearman", "full"),
                                       ("topk", "full"), ("topk", "crop")])
def test_identical_tensors_give_one(corr, mode, latlon):
    a = _tensor(1)
    rows = _rows({m: a for m in STEPS}, corr, mode, latlon)
    for r in rows:
        assert r["rho"] == pytest.approx(1.0)
        assert r["tau"] == pytest.approx(1.0)
        assert r["metric"] == corr and r["mode"] == mode
        assert r["k"] == (K if corr == "topk" else None)


@pytest.mark.parametrize("corr", ["pearson", "topk"])
def test_identity_entry_excluded_from_rho(corr, latlon):
    a, b = _tensor(1), _tensor(2)
    b_changed = b.copy()
    b_changed[0, NODE, MX.component_index(COMP)] = 1e6
    rho = _rows({1: a, 2: b}, corr, "full", latlon, steps=[1, 2])[0]["rho"]
    rho_changed = _rows({1: a, 2: b_changed}, corr, "full", latlon, steps=[1, 2])[0]["rho"]
    assert rho_changed == pytest.approx(rho, abs=1e-12)


@pytest.mark.parametrize("corr,mode", [("pearson", "full"), ("pearson", "crop"), ("spearman", "crop"),
                                       ("topk", "full"), ("topk", "crop")])
def test_matches_public_metric_functions(corr, mode, latlon):
    a, b = _tensor(1), _tensor(2)
    ident = MX.identity_mask(NODE, COMP)
    crop = MX.crop_node_mask(*latlon, NODE, CROP_KM)
    entry = ident if (corr == "topk" or mode == "full") else ident & crop[None, :, None]
    row = _rows({1: a, 2: b}, corr, mode, latlon, steps=[1, 2])[0]
    if corr == "pearson":
        expected = MX.pearson(a, b, entry)
    elif corr == "spearman":
        expected = MX.spearman(a, b, entry)
    else:
        expected = MX.topk_overlap(a, b, K, entry)
    assert row["rho"] == pytest.approx(expected, abs=1e-12)
    node_mask = crop if mode == "crop" else None
    tau = MX.kendall_tau(MX.ranking_shares(a, node_mask), MX.ranking_shares(b, node_mask))
    assert row["tau"] == pytest.approx(tau, abs=1e-12)


def test_each_tensor_loaded_once(latlon):
    t = {m: _tensor(m) for m in STEPS}
    calls = []
    CM.target_rows(lambda m: calls.append(m) or t[m], STEPS, NODE, COMP, *latlon,
                   "pearson", "full", CROP_KM, K)
    assert sorted(calls) == STEPS


# ── file and skipping ─────────────────────────────────────────────────────────

def _store(root, tid, comp, steps=STEPS, seed=0):
    C.start_target(root, tid)
    for m in steps:
        C.write_ig(root, tid, m, _tensor(seed + m))
    C.write_scalars(root, tid, {"target_id": tid, "component": comp, "node": NODE, "sets": ["laura"]})
    C.write_done(root, tid, {"m_list": list(steps)})


def _read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def test_run_appends_and_skips(tmp_path, latlon):
    root = tmp_path / "completeness"
    _store(root, TID, COMP)
    latlon_calls = []
    get_latlon = lambda: latlon_calls.append(1) or latlon  # noqa: E731

    computed, skipped = CM.run(root, STEPS, "pearson", "crop", CROP_KM, K, get_latlon)
    path = CM.csv_path(root, "pearson", "crop")
    assert path.name == "per_target_convergence_pearson-crop.csv"
    assert (computed, skipped) == ([TID], [])
    rows = _read(path)
    assert len(rows) == 4 and {r["target_id"] for r in rows} == {TID}
    assert [r["kind"] for r in rows] == ["successive", "successive", "vs_max", "vs_max"]
    first = path.read_bytes()

    computed, skipped = CM.run(root, STEPS, "pearson", "crop", CROP_KM, K, get_latlon)
    assert (computed, skipped) == ([], [TID])
    assert path.read_bytes() == first
    assert len(latlon_calls) == 1          # not called when nothing is computed

    _store(root, TID2, "total_precipitation_6hr", seed=10)
    computed, skipped = CM.run(root, STEPS, "pearson", "crop", CROP_KM, K, get_latlon)
    assert (computed, skipped) == ([TID2], [TID])
    rows = _read(path)
    assert len(rows) == 8
    assert path.read_bytes().startswith(first)   # existing rows kept byte for byte
    assert not list(root.glob("*.tmp"))


def test_topk_crop_file_name_and_mode_column(tmp_path, latlon):
    root = tmp_path / "completeness"
    _store(root, TID, COMP)
    CM.run(root, STEPS, "topk", "crop", CROP_KM, K, lambda: latlon)
    rows = _read(CM.csv_path(root, "topk", "crop"))
    assert CM.csv_path(root, "topk", "crop").name == "per_target_convergence_topk-crop.csv"
    assert {(r["metric"], r["mode"], r["k"]) for r in rows} == {("topk", "crop", str(K))}


def test_m_list_mismatch_raises(tmp_path, latlon):
    root = tmp_path / "completeness"
    _store(root, TID, COMP, steps=[1, 2])
    with pytest.raises(ValueError, match="m_list"):
        CM.run(root, STEPS, "pearson", "full", CROP_KM, K, lambda: latlon)
    assert not CM.csv_path(root, "pearson", "full").exists()


def test_empty_root_writes_nothing(tmp_path):
    root = tmp_path / "completeness"
    assert CM.run(root, STEPS, "pearson", "full", CROP_KM, K, lambda: None) == ([], [])
    assert not root.exists()
