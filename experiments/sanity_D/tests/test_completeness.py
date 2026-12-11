import csv
import json
import math

import numpy as np
import pytest

from sanity_d import completeness as C
from sanity_d.store import TENSOR_SHAPE
from sanity_d.targets import Target

TID = "2020-08-27T12_21619_temperature@925"
TID2 = "2020-08-27T12_21619_total_precipitation_6hr"


def _t(tid, sets):
    return Target(tid, "2020-08-27T12", 21619, 31.5, -93.0, tid.split("_", 2)[2], list(sets))


# ── gaps ──────────────────────────────────────────────────────────────────────

def test_gaps_values():
    g = C.gaps(1.1, 1.0, 0.5)
    assert g["abs_gap"] == pytest.approx(0.1)
    assert g["gap_pct"] == pytest.approx(10.0)
    assert g["gap_learned_pct"] == pytest.approx(20.0)


def test_gaps_negative_denominators_use_abs():
    g = C.gaps(-1.1, -1.0, -0.5)
    assert g["gap_pct"] == pytest.approx(10.0)
    assert g["gap_learned_pct"] == pytest.approx(20.0)


def test_gap_pct_nan_below_threshold():
    g = C.gaps(0.005, 0.009, 0.5)
    assert math.isnan(g["gap_pct"])
    assert g["abs_gap"] == pytest.approx(0.004)
    assert not math.isnan(g["gap_learned_pct"])
    assert not math.isnan(C.gaps(0.0, 0.01, 0.5)["gap_pct"])   # threshold itself is kept


def test_gap_learned_nan_below_threshold():
    g = C.gaps(1.0, 1.0, -0.0099)
    assert math.isnan(g["gap_learned_pct"])
    assert not math.isnan(g["gap_pct"])


def test_base_scalars():
    s = C.base_scalars(f_x=2.0, f_base=0.5, x_t=1.2)
    assert s["delta_f"] == pytest.approx(1.5)
    assert s["delta_delta"] == pytest.approx(0.3)


def test_sum_ig_float64():
    # 4M entries of float32 1e-4 plus one 1.0: a float32 accumulator drifts, float64 does not.
    t = np.full(4_000_000, 1e-4, dtype=np.float32)
    t[0] = 1.0
    expected = 1.0 + 3_999_999 * float(np.float32(1e-4))
    assert C.sum_ig(t) == pytest.approx(expected, rel=1e-12)
    assert isinstance(C.sum_ig(t), float)


# ── target order ──────────────────────────────────────────────────────────────

def test_merge_targets_order_and_dedup():
    laura = [_t(TID, ["laura"]), _t(TID2, ["laura"])]
    rand = [_t("2020-01-01T00_1_a", ["rand"]), _t(TID, ["rand"])]
    s2 = [_t(TID2, ["S2"]), _t("2020-01-01T00_1_a", ["S2"]), _t("2020-01-02T00_2_b", ["S2"])]
    out = C.merge_targets(laura, rand, s2)
    assert [t.target_id for t in out] == [TID, TID2, "2020-01-01T00_1_a", "2020-01-02T00_2_b"]
    assert [t.sets for t in out] == [["laura", "rand"], ["laura", "S2"], ["rand", "S2"], ["S2"]]
    assert laura[0].sets == ["laura"]   # inputs untouched


# ── writer ────────────────────────────────────────────────────────────────────

def test_start_target_clears_unfinished(tmp_path):
    folder = tmp_path / TID
    folder.mkdir()
    (folder / "stale.npy").write_text("x")
    C.start_target(tmp_path, TID)
    assert list(folder.iterdir()) == []


def test_start_target_refuses_done(tmp_path):
    C.start_target(tmp_path, TID)
    C.write_done(tmp_path, TID, {"a": 1})
    with pytest.raises(FileExistsError, match=TID):
        C.start_target(tmp_path, TID)
    C.start_target(tmp_path, TID, overwrite=True)
    assert not C.is_done(tmp_path, TID)


def test_done_written_through_temp(tmp_path):
    C.start_target(tmp_path, TID)
    C.write_ig(tmp_path, TID, 4, np.zeros(TENSOR_SHAPE, np.float32))
    assert not C.is_done(tmp_path, TID)
    with pytest.raises(FileNotFoundError):
        C.load_ig(tmp_path, TID, 4)
    C.write_scalars(tmp_path, TID, {"x": math.nan})
    C.write_done(tmp_path, TID, {"a": 1})
    assert C.is_done(tmp_path, TID)
    assert not (tmp_path / TID / "done.tmp").exists()
    assert json.loads((tmp_path / TID / "done").read_text()) == {"a": 1}
    assert C.load_ig(tmp_path, TID, 4).shape == TENSOR_SHAPE
    with pytest.raises(FileNotFoundError, match="m=8"):
        C.load_ig(tmp_path, TID, 8)
    assert math.isnan(C.load_scalars(tmp_path, TID)["x"])


def test_write_ig_rejects_wrong_dtype(tmp_path):
    C.start_target(tmp_path, TID)
    with pytest.raises(ValueError):
        C.write_ig(tmp_path, TID, 1, np.zeros(TENSOR_SHAPE, np.float64))


# ── consistency ───────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def ig_d():
    rng = np.random.default_rng(0)
    t = rng.standard_normal(TENSOR_SHAPE, dtype=np.float32)
    # Give the 166 rows clearly distinct totals, so the top-10 order is stable.
    t *= np.linspace(1.0, 3.0, TENSOR_SHAPE[0] * TENSOR_SHAPE[2], dtype=np.float32).reshape(2, 1, -1)
    return t


def test_consistency_pass(ig_d):
    ig_m = ig_d + np.float32(1e-4) * np.abs(ig_d).max()
    r = C.consistency(ig_m, ig_d)
    assert r["passed"] and r["top10_identical"]
    assert r["ratio"] == pytest.approx(1e-4, rel=1e-2)
    C.check_consistency(TID, r)


def test_consistency_fails_on_size(ig_d):
    ig_m = ig_d.copy()
    ig_m[1, 0, 0] += 2e-3 * np.abs(ig_d).max()
    r = C.consistency(ig_m, ig_d)
    assert r["top10_identical"] and not r["passed"]
    with pytest.raises(RuntimeError, match=TID):
        C.check_consistency(TID, r)


def test_consistency_fails_on_ranking(ig_d):
    ig_m = ig_d.copy()
    ig_m[0, :, 0] *= 100.0   # row 0 jumps into the top 10
    r = C.consistency(ig_m, ig_d)
    assert not r["top10_identical"] and not r["passed"]


# ── CSV rebuild ───────────────────────────────────────────────────────────────

def _done_target(root, tid, sets, delta_f):
    C.start_target(root, tid)
    s = {"target_id": tid, "component": "c", "node": 1, "sets": sets,
         **C.base_scalars(delta_f, 0.0, 0.2), "per_m": []}
    for m in (4, 1, 2):
        s["per_m"].append({"m": m, **C.gaps(delta_f + 0.1 / m, s["delta_f"], s["delta_delta"])})
    C.write_scalars(root, tid, s)
    C.write_done(root, tid, {})


def test_rebuild_csv(tmp_path):
    _done_target(tmp_path, "zz_other", ["rand"], 1.0)
    _done_target(tmp_path, TID2, ["laura", "S2"], 0.005)    # gap_pct NaN
    _done_target(tmp_path, TID, ["laura"], 1.0)
    C.start_target(tmp_path, "not_done")                    # ignored
    path = C.rebuild_csv(tmp_path, [TID, TID2])
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    assert tuple(rows[0]) == C.CSV_COLUMNS
    assert [(r["target_id"], r["m"]) for r in rows] == [
        (t, m) for t in (TID, TID2, "zz_other") for m in ("1", "2", "4")]
    assert rows[3]["sets"] == "laura;S2"
    assert rows[3]["gap_pct"] == "nan"
    assert float(rows[0]["gap_pct"]) == pytest.approx(10.0)


def test_timing_row_replaced(tmp_path):
    row = {"target_id": TID, "device": "cpu", "m_list": "1;2", "seconds_per_m": "1;2",
           "seconds_forward": "0.1", "seconds_total": "3"}
    C.write_timing_row(tmp_path, row)
    C.write_timing_row(tmp_path, {**row, "target_id": TID2})
    C.write_timing_row(tmp_path, {**row, "seconds_total": "9"})
    with open(tmp_path / C.TIMING_FILE, newline="") as f:
        rows = list(csv.DictReader(f))
    assert [(r["target_id"], r["seconds_total"]) for r in rows] == [(TID2, "3"), (TID, "9")]
