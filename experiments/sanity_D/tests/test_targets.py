import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

import make_dev_fixture
from sanity_d.config import REPO_ROOT, load_config
from sanity_d.selection import SET_COLUMNS
from sanity_d.store import make_target_id
from sanity_d.targets import laura_targets, target_list, targets_of_set

RANDOM_COLUMNS = make_dev_fixture.RANDOM_COLUMNS
LAURA_IDS = ["2020-08-27T12_21619_temperature@925", "2020-08-27T12_21619_total_precipitation_6hr"]
LAURA_EXTRA = [{"time": "2020-08-27T12:00", "lat": 31.5, "lon": -93.0, "component": c}
               for c in ("temperature@925", "total_precipitation_6hr")]


def _cfg(tmp_path, active_sets, extra=()):
    cfg = load_config("experiments/sanity_D/config.yaml")
    cfg.as_dict()["output_root"] = tmp_path
    cfg.as_dict()["active_sets"] = list(active_sets)
    cfg.as_dict()["extra_targets"] = list(extra)
    return cfg


def _rows(nodes, component="geopotential@500", hour="2020-03-01T06"):
    return [{"target_id": make_target_id(hour, n, component), "time": hour, "node": n,
             "lat": 10.0, "lon": 20.0, "component": component, "land_ocean": "ocean", "rank": r}
            for r, n in enumerate(nodes, start=1)]


def _write(tmp_path, rand_nodes, sets: dict, complete=True):
    (tmp_path / "scan").mkdir(exist_ok=True)
    (tmp_path / "targets").mkdir(exist_ok=True)
    rand = pd.DataFrame(_rows(rand_nodes)).assign(redrawn=False)
    rand["original_node"] = rand["node"]
    # Shuffled rows: order must come from `rank`, not file order.
    rand.iloc[::-1].loc[:, list(RANDOM_COLUMNS)].to_csv(
        tmp_path / "scan" / "random_targets_resolved.csv", index=False)
    for name, nodes in sets.items():
        df = pd.DataFrame(_rows(nodes)).assign(family="geopotential", error=1.0)
        df.loc[:, list(SET_COLUMNS)].to_csv(tmp_path / "targets" / f"high_error_{name}.csv", index=False)
    if complete is not None:
        (tmp_path / "scan" / "scan_state.json").write_text(json.dumps({"complete": complete}))


def _nodes(targets):
    return [t.node for t in targets]


def test_order_rand_s2_others_extra(tmp_path):
    _write(tmp_path, [1, 2], {"S1": [10, 11], "S2": [20, 21], "S3": [30], "S4": [40]})
    ts = target_list(_cfg(tmp_path, ["S4", "S3", "S1", "S2"], LAURA_EXTRA))
    assert _nodes(ts) == [1, 2, 20, 21, 10, 11, 30, 40, 21619, 21619]
    assert [t.sets for t in ts][:3] == [["rand"], ["rand"], ["S2"]]
    assert [t.target_id for t in ts[-2:]] == LAURA_IDS
    assert all(t.sets == ["extra"] for t in ts[-2:])


def test_duplicate_kept_once_with_all_sets(tmp_path):
    _write(tmp_path, [1, 2], {"S1": [2, 3], "S2": [3, 4]})
    ts = target_list(_cfg(tmp_path, ["S1", "S2"]))
    assert _nodes(ts) == [1, 2, 3, 4]
    assert {t.node: t.sets for t in ts} == {1: ["rand"], 2: ["rand", "S1"], 3: ["S2", "S1"], 4: ["S2"]}


def test_inactive_set_not_read(tmp_path):
    _write(tmp_path, [1], {"S2": [20]})
    (tmp_path / "targets" / "high_error_S1.csv").write_text("not,a,valid,file\n")
    assert _nodes(target_list(_cfg(tmp_path, ["S2"]))) == [1, 20]


def test_laura_extra_targets_convert(tmp_path):
    _write(tmp_path, [1], {"S2": [20]})
    ts = target_list(_cfg(tmp_path, ["S2"], LAURA_EXTRA))
    laura = ts[-2:]
    assert [t.target_id for t in laura] == LAURA_IDS
    assert (laura[0].lat, laura[0].lon, laura[0].time) == (31.5, -93.0, "2020-08-27T12")


def test_laura_targets_main_config():
    from sanity_d import sec_d1
    cfg = load_config("experiments/sanity_D/config.yaml")
    got = laura_targets(cfg)
    assert [t.target_id for t in got] == LAURA_IDS
    assert [t.component for t in got] == cfg["laura"]["components"]
    assert all(t.sets == ["laura"] and t.node == 21619 and t.time == "2020-08-27T12" for t in got)
    ref = sec_d1.laura_targets(cfg)
    assert [(t.target_id, t.node) for t in got] == [(r["target_id"], r["node"]) for r in ref]
    assert [(t.lat, t.lon) for t in got] == [r["latlon"] for r in ref]


def test_laura_targets_not_in_target_list(tmp_path):
    _write(tmp_path, [5, 6], {"S1": [7], "S2": [8]})
    ids = {t.target_id for t in target_list(_cfg(tmp_path, ["S1", "S2"]))}
    assert ids == {make_target_id("2020-03-01T06", n, "geopotential@500") for n in (5, 6, 7, 8)}
    assert not ids & set(LAURA_IDS)


def test_laura_targets_not_done_raises(tmp_path):
    cfg = _cfg(tmp_path, ["S2"])                     # empty attributions dir
    with pytest.raises(FileNotFoundError, match="missing or not done"):
        laura_targets(cfg)


def test_unknown_extra_component_raises(tmp_path):
    _write(tmp_path, [1], {"S2": [20]})
    bad = [{**LAURA_EXTRA[0], "component": "temperature@926"}]
    with pytest.raises(ValueError, match="temperature@926"):
        target_list(_cfg(tmp_path, ["S2"], bad))


@pytest.mark.parametrize("missing", ["scan/random_targets_resolved.csv", "targets/high_error_S2.csv"])
def test_missing_set_file_raises_with_name(tmp_path, missing):
    _write(tmp_path, [1], {"S2": [20]})
    (tmp_path / missing).unlink()
    with pytest.raises(FileNotFoundError, match=Path(missing).name):
        target_list(_cfg(tmp_path, ["S2"]))


@pytest.mark.parametrize("complete", [False, None])
def test_incomplete_scan_raises(tmp_path, complete):
    _write(tmp_path, [1], {"S2": [20]}, complete=complete)
    with pytest.raises(RuntimeError, match="scan_state.json"):
        target_list(_cfg(tmp_path, ["S2"]))
    with pytest.raises(RuntimeError, match="scan_state.json"):
        targets_of_set(_cfg(tmp_path, ["S2"]), "S2")


def test_mismatched_target_id_raises(tmp_path):
    _write(tmp_path, [1], {"S2": [20]})
    p = tmp_path / "targets" / "high_error_S2.csv"
    df = pd.read_csv(p)
    df.loc[0, "node"] = 21
    df.to_csv(p, index=False)
    with pytest.raises(ValueError, match="does not match"):
        target_list(_cfg(tmp_path, ["S2"]))


def test_targets_of_set(tmp_path):
    _write(tmp_path, [1, 2], {"S1": [2, 3], "S2": [3, 4]})
    cfg = _cfg(tmp_path, ["S1", "S2"])
    assert _nodes(targets_of_set(cfg, "rand")) == [1, 2]
    s1 = targets_of_set(cfg, "S1")
    assert _nodes(s1) == [2, 3] and all(t.sets == ["S1"] for t in s1)
    with pytest.raises(ValueError, match="not active"):
        targets_of_set(cfg, "S3")


# ── make_dev_fixture ──────────────────────────────────────────────────────────

SANITY_D = REPO_ROOT / "experiments" / "sanity_D"


@pytest.mark.parametrize("root", [SANITY_D, SANITY_D / "_testrun", SANITY_D / "attributions",
                                  REPO_ROOT / "experiments" / "sanity_D_dev", Path("/tmp/_dev")])
def test_dev_root_refused(root):
    with pytest.raises(SystemExit, match="refusing"):
        make_dev_fixture.check_dev_root(root)


@pytest.mark.parametrize("name", ["_dev", "_dev09"])
def test_dev_root_accepted(name):
    make_dev_fixture.check_dev_root(SANITY_D / name)


def test_dev_fixture_script_refuses_testrun_root(tmp_path):
    cfg_path = tmp_path / "config_bad.yaml"
    text = (SANITY_D / "config_dev.yaml").read_text()
    cfg_path.write_text(text.replace("output_root: experiments/sanity_D/_dev",
                                     "output_root: experiments/sanity_D/_testrun"))
    assert "_testrun" in cfg_path.read_text()
    res = subprocess.run([sys.executable, str(SANITY_D / "make_dev_fixture.py"), "--config", str(cfg_path)],
                         capture_output=True, text=True, cwd=REPO_ROOT)
    assert res.returncode != 0
    assert "refusing" in res.stderr


def test_dev_fixture_build_end_to_end(tmp_path, monkeypatch):
    # Fake sanity_D tree: fake Laura store folders (only `done` matters) and a stale _dev/.
    fake = tmp_path / "sanity_D"
    source = fake / "attributions"
    for tid in LAURA_IDS:
        (source / tid).mkdir(parents=True)
        (source / tid / "trained.npy").write_bytes(b"x")
        (source / tid / "done").write_text("{}")
    root = fake / "_dev"
    (root / "metrics").mkdir(parents=True)
    (root / "metrics" / "stale.csv").write_text("old")
    (root / "stale.txt").write_text("old")
    monkeypatch.setattr(make_dev_fixture, "SANITY_D", fake)
    monkeypatch.setattr(make_dev_fixture, "LAURA_SOURCE", source)

    cfg = load_config("experiments/sanity_D/config_dev.yaml")
    cfg.as_dict()["output_root"] = root
    make_dev_fixture.build(cfg)

    assert sorted(p.name for p in root.iterdir()) == ["attributions", "scan", "targets"]
    assert sorted(p.name for p in (root / "attributions").iterdir()) == sorted(LAURA_IDS)
    assert (root / "attributions" / LAURA_IDS[0] / "trained.npy").read_bytes() == b"x"
    assert list(pd.read_csv(root / "scan" / "random_targets_resolved.csv").columns) == list(RANDOM_COLUMNS)
    assert list(pd.read_csv(root / "targets" / "high_error_S2.csv").columns) == list(SET_COLUMNS)
    ts = target_list(cfg)
    assert [t.target_id for t in ts] == LAURA_IDS
    assert all(t.sets == ["rand", "S2"] for t in ts)
    assert [t.target_id for t in targets_of_set(cfg, "S2")] == LAURA_IDS


def test_dev_fixture_build_without_laura_fails_before_wiping(tmp_path, monkeypatch):
    fake = tmp_path / "sanity_D"
    root = fake / "_dev"
    root.mkdir(parents=True)
    (root / "keep.txt").write_text("old")
    monkeypatch.setattr(make_dev_fixture, "SANITY_D", fake)
    monkeypatch.setattr(make_dev_fixture, "LAURA_SOURCE", fake / "attributions")
    cfg = load_config("experiments/sanity_D/config_dev.yaml")
    cfg.as_dict()["output_root"] = root
    with pytest.raises(SystemExit, match="task 05"):
        make_dev_fixture.build(cfg)
    assert (root / "keep.txt").exists()
