import json

import numpy as np
import pandas as pd
import pytest

import run_05_select
from sanity_d.config import load_config
from sanity_d.selection import (
    CANDIDATE_COLUMNS, EARTH_RADIUS_KM, SET_COLUMNS, family_of, great_circle_km, select_set,
)

T0 = np.datetime64("2020-08-27T12", "h")
TL = (24, 1000)
DEG_1000_KM = float(np.degrees(1000 / EARTH_RADIUS_KM))   # along a meridian
DEG_1001_KM = float(np.degrees(1001 / EARTH_RADIUS_KM))

FAMILY_COMPONENT = {"temperature": "temperature@925", "geopotential": "geopotential@500",
                    "total_precipitation_6hr": "total_precipitation_6hr"}


def _row(error, family="temperature", hours=0, lat=0.0, lon=0.0, node=0):
    return {"time": str(T0 + np.timedelta64(hours, "h")), "family": family, "node": node,
            "lat": lat, "lon": lon, "component": FAMILY_COMPONENT[family], "error": error,
            "land_ocean": "ocean"}


def _cands(*rows):
    return pd.DataFrame(list(rows), columns=list(CANDIDATE_COLUMNS))


def _random_candidates(n_times=60, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_times):
        for f in FAMILY_COMPONENT:
            rows.append(_row(float(rng.random()), f, hours=6 * i, lat=float(rng.uniform(-80, 80)),
                             lon=float(rng.uniform(-180, 180)), node=int(rng.integers(29040))))
    return _cands(*rows)


def _ids(df):
    return list(df["target_id"])


def test_great_circle_meridian():
    assert great_circle_km(0, 0, DEG_1000_KM, 0) == pytest.approx(1000)
    assert great_circle_km(0, 179.5, 0, -179.5) == pytest.approx(great_circle_km(0, 0, 0, 1))


def test_s1_is_plain_top_n():
    c = _random_candidates()
    out, _ = select_set(c, None, None, 50)
    top = c.sort_values("error", ascending=False).head(50)
    assert list(out["error"]) == list(top["error"])
    assert list(out["rank"]) == list(range(1, 51))
    assert list(out.columns) == list(SET_COLUMNS)


@pytest.mark.parametrize("tl", [None, TL])
def test_family_cap_never_exceeded(tl):
    c = _random_candidates()
    out, log = select_set(c, 10, tl, 25)
    assert len(out) == 25
    assert out["family"].value_counts().max() <= 10
    assert any("family cap" in line for line in log)


@pytest.mark.parametrize("cap", [None, 10])   # S4, S3
def test_time_location_limits_inclusive(cap):
    hi = _row(10.0)
    at_limit = _row(9.0, hours=24, lat=DEG_1000_KM, node=1)
    out, log = select_set(_cands(hi, at_limit), cap, TL, 50)
    assert len(out) == 1 and out["error"].iloc[0] == 10.0
    assert any("time-location" in line and "pick #1" in line for line in log)

    one_step_later = _row(9.0, hours=30, lat=DEG_1000_KM, node=1)
    farther = _row(9.0, hours=24, lat=DEG_1001_KM, node=1)
    for other in (one_step_later, farther):
        out, _ = select_set(_cands(hi, other), cap, TL, 50)
        assert len(out) == 2


def test_different_families_never_block():
    c = _cands(_row(10.0), _row(9.0, family="geopotential", node=1))
    for cap, tl in ((1, TL), (1, None), (None, TL)):
        out, _ = select_set(c, cap, tl, 50)
        assert len(out) == 2


def test_rule_uses_pick_order_not_time_order():
    later_higher = _row(10.0, hours=24, node=1)
    earlier_lower = _row(9.0, hours=0, node=2)
    out, log = select_set(_cands(earlier_lower, later_higher), None, TL, 50)
    assert list(out["node"]) == [1]
    assert any("pick #1" in line and "node 2" in line for line in log)


def test_only_picks_block_not_skipped_candidates():
    # b (~556 km from a) is skipped; c is ~556 km from b but ~1,112 km from a, so it is kept.
    a = _row(10.0, lat=40.0)
    b = _row(9.0, hours=6, lat=35.0, node=1)
    c = _row(8.0, hours=6, lat=30.0, node=2)
    out, _ = select_set(_cands(a, b, c), None, TL, 50)
    assert list(out["node"]) == [0, 2]


def test_tie_break_time_then_family():
    c = _cands(_row(5.0, "temperature", hours=6, node=1), _row(5.0, "geopotential", hours=6, node=2),
               _row(5.0, "temperature", hours=0, node=3))
    out, _ = select_set(c, None, None, 50)
    assert list(out["node"]) == [3, 2, 1]


def test_runs_out_logs_warning():
    out, log = select_set(_cands(_row(1.0)), None, None, 5)
    assert len(out) == 1
    assert any(line.startswith("WARNING") and "1 of 5" in line for line in log)
    assert log[-1] == "per-family count: temperature 1"


def test_output_ids_and_time_format():
    out, _ = select_set(_cands(_row(1.0, node=21619)), None, None, 5)
    assert out["time"].iloc[0] == "2020-08-27T12"
    assert out["target_id"].iloc[0] == "2020-08-27T12_21619_temperature@925"


def test_polar_candidate_fails():
    with pytest.raises(ValueError, match="polar"):
        select_set(_cands(_row(1.0), _row(0.5, lat=-85.1, node=1)), None, None, 5)


def test_family_of():
    assert family_of("temperature@925") == "temperature"
    assert family_of("2m_temperature") == "2m_temperature"


# ── run_05_select ─────────────────────────────────────────────────────────────

def _cfg(tmp_path, active_sets):
    cfg = load_config("experiments/sanity_D/config.yaml")
    cfg.as_dict()["output_root"] = tmp_path
    cfg.as_dict()["active_sets"] = active_sets
    return cfg


def _write_scan(tmp_path, complete=True):
    (tmp_path / "scan").mkdir(exist_ok=True)
    _random_candidates().to_csv(tmp_path / "scan" / "candidates.csv", index=False)
    (tmp_path / "scan" / "scan_state.json").write_text(json.dumps({"complete": complete}))


def _read_outputs(root):
    return {p.name: p.read_bytes() for p in sorted((root / "targets").iterdir())}


def test_run_twice_identical_files(tmp_path):
    _write_scan(tmp_path)
    cfg = _cfg(tmp_path, ["S1", "S2", "S3", "S4"])
    run_05_select.run(cfg)
    first = _read_outputs(tmp_path)
    run_05_select.run(cfg)
    assert _read_outputs(tmp_path) == first
    assert set(first) == {f"high_error_S{n}.csv" for n in range(1, 5)} | {"selection_log.txt"}
    log = first["selection_log.txt"].decode()
    for n in range(1, 5):
        assert f"== S{n}:" in log


def test_only_active_sets_written(tmp_path):
    _write_scan(tmp_path)
    run_05_select.run(_cfg(tmp_path, ["S2"]))
    assert set(_read_outputs(tmp_path)) == {"high_error_S2.csv", "selection_log.txt"}


@pytest.mark.parametrize("state", [None, False])
def test_run_refuses_incomplete_scan(tmp_path, state):
    _write_scan(tmp_path, complete=bool(state))
    if state is None:
        (tmp_path / "scan" / "scan_state.json").unlink()
    with pytest.raises(RuntimeError, match="scan_state.json"):
        run_05_select.run(_cfg(tmp_path, ["S2"]))
    assert not (tmp_path / "targets").exists()
