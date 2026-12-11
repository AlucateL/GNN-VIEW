import json

import numpy as np
import pytest

from sanity_d import store
from sanity_d.store import (
    ARRAY_NAMES, FORCING_SHAPE, RANKING_SHAPE, TENSOR_NAMES, TENSOR_SHAPE,
    is_done, list_done, load_rankings, load_target, make_target_id, parse_target_id, write_target,
)

TID = "2020-08-27T12_21619_total_precipitation_6hr"
META = {"device": "cpu", "ig_steps": 16, "batch_size": 4, "model_seeds": [0, 1, 2, 3, 4],
        "sampling_seed": 42, "git_hash": "abc123", "torch_version": "x", "wall_time_s": 1.5}


def _payload(seed=0):
    rng = np.random.default_rng(seed)
    tensors = {n: rng.standard_normal(TENSOR_SHAPE, dtype=np.float32) for n in TENSOR_NAMES}
    # A value far below float16's range, which would round to 0 in float16.
    tensors["trained"][0, 0, 0] = 1e-30
    tensors["forcing"] = rng.random(FORCING_SHAPE, dtype=np.float32)
    rankings = {n: rng.random(RANKING_SHAPE) for n in TENSOR_NAMES}
    return tensors, rankings


def test_round_trip(tmp_path):
    tensors, rankings = _payload()
    write_target(tmp_path, TID, tensors, rankings, META)

    assert is_done(tmp_path, TID)
    got = load_target(tmp_path, TID)
    assert set(got) == set(ARRAY_NAMES)
    for n in ARRAY_NAMES:
        assert got[n].dtype == np.float32 and got[n].shape == tensors[n].shape
        np.testing.assert_array_equal(got[n], tensors[n])
    assert got["trained"][0, 0, 0] == np.float32(1e-30)

    r = load_rankings(tmp_path, TID)
    assert set(r) == set(TENSOR_NAMES)
    for n in TENSOR_NAMES:
        assert r[n].dtype == rankings[n].dtype and r[n].shape == RANKING_SHAPE
        np.testing.assert_array_equal(r[n], rankings[n])

    assert json.loads((tmp_path / TID / "done").read_text()) == META


def test_load_only_requested(tmp_path):
    tensors, rankings = _payload()
    write_target(tmp_path, TID, tensors, rankings, META)
    got = load_target(tmp_path, TID, names=["input", "forcing"])
    assert set(got) == {"input", "forcing"}
    with pytest.raises(KeyError):
        load_target(tmp_path, TID, names=["nope"])


def test_partial_folder_is_not_done_and_is_cleared(tmp_path):
    folder = tmp_path / TID
    folder.mkdir()
    (folder / "trained.npy").write_bytes(b"stale")
    (folder / "rankings.npz").write_bytes(b"stale")
    (folder / "leftover.txt").write_text("from an interrupted run")

    assert not is_done(tmp_path, TID)
    assert list_done(tmp_path) == []
    with pytest.raises(FileNotFoundError):
        load_target(tmp_path, TID)

    tensors, rankings = _payload()
    write_target(tmp_path, TID, tensors, rankings, META)
    assert is_done(tmp_path, TID)
    assert not (folder / "leftover.txt").exists()
    np.testing.assert_array_equal(load_target(tmp_path, TID, ["trained"])["trained"], tensors["trained"])


def test_done_target_is_not_overwritten_by_default(tmp_path):
    tensors, rankings = _payload()
    write_target(tmp_path, TID, tensors, rankings, META)
    with pytest.raises(FileExistsError):
        write_target(tmp_path, TID, tensors, rankings, META)
    np.testing.assert_array_equal(load_target(tmp_path, TID, ["trained"])["trained"], tensors["trained"])


def test_overwrite_replaces_arrays_and_meta(tmp_path):
    tensors, rankings = _payload(seed=0)
    write_target(tmp_path, TID, tensors, rankings, META)
    (tmp_path / TID / "leftover.txt").write_text("x")

    tensors2, rankings2 = _payload(seed=1)
    meta2 = dict(META, git_hash="def456")
    write_target(tmp_path, TID, tensors2, rankings2, meta2, overwrite=True)

    assert is_done(tmp_path, TID)
    got = load_target(tmp_path, TID)
    for n in ARRAY_NAMES:
        np.testing.assert_array_equal(got[n], tensors2[n])
    r = load_rankings(tmp_path, TID)
    for n in TENSOR_NAMES:
        np.testing.assert_array_equal(r[n], rankings2[n])
    assert json.loads((tmp_path / TID / "done").read_text()) == meta2
    assert not (tmp_path / TID / "leftover.txt").exists()


def test_interrupted_overwrite_is_not_done(tmp_path, monkeypatch):
    tensors, rankings = _payload()
    write_target(tmp_path, TID, tensors, rankings, META)

    def crash(*args, **kwargs):
        raise KeyboardInterrupt("simulated interrupt after `done` was removed")

    monkeypatch.setattr(store.shutil, "rmtree", crash)
    with pytest.raises(KeyboardInterrupt):
        write_target(tmp_path, TID, tensors, rankings, META, overwrite=True)
    monkeypatch.undo()

    assert (tmp_path / TID / "trained.npy").exists()   # old arrays still there...
    assert not is_done(tmp_path, TID)                   # ...but the target is not done
    assert list_done(tmp_path) == []
    write_target(tmp_path, TID, tensors, rankings, META)   # a plain write now succeeds
    assert is_done(tmp_path, TID)


def test_rejects_wrong_dtype_or_shape(tmp_path):
    tensors, rankings = _payload()
    bad = dict(tensors, trained=tensors["trained"].astype(np.float16))
    with pytest.raises(ValueError, match="float32"):
        write_target(tmp_path, TID, bad, rankings, META)
    bad = dict(tensors, forcing=tensors["forcing"][:, :5])
    with pytest.raises(ValueError, match="shape"):
        write_target(tmp_path, TID, bad, rankings, META)
    assert not (tmp_path / TID).exists()


def test_list_done_ignores_plain_files(tmp_path):
    tensors, rankings = _payload()
    write_target(tmp_path, TID, tensors, rankings, META)
    (tmp_path / "timing.csv").write_text("target_id,seconds\n")
    (tmp_path / "2020-01-01T06_5_2m_temperature").mkdir()   # no `done`
    assert list_done(tmp_path) == [TID]
    assert list_done(tmp_path / "missing") == []


@pytest.mark.parametrize("time, node, component, expected", [
    ("2020-08-27T12:00", 21619, "total_precipitation_6hr", "2020-08-27T12_21619_total_precipitation_6hr"),
    ("2020-08-27T12", 21619, "temperature@925", "2020-08-27T12_21619_temperature@925"),
    (np.datetime64("2020-01-01T06:00:00"), 7, "2m_temperature", "2020-01-01T06_7_2m_temperature"),
    ("2020-01-01T06", np.int64(0), "u_component_of_wind@50", "2020-01-01T06_0_u_component_of_wind@50"),
])
def test_target_id_round_trip(time, node, component, expected):
    tid = make_target_id(time, node, component)
    assert tid == expected
    t, n, c = parse_target_id(tid)
    assert t == np.datetime64(time, "h") and n == int(node) and c == component
    assert type(n) is int
    assert make_target_id(t, n, c) == tid


def test_target_id_rejects_bad_input():
    with pytest.raises(ValueError, match="minutes"):
        make_target_id("2020-08-27T12:30", 1, "temperature@925")
    with pytest.raises(ValueError):
        make_target_id("2020-08-27T12", -1, "temperature@925")
    with pytest.raises(ValueError):
        parse_target_id("2020-08-27T12_x_temperature@925")
    with pytest.raises(ValueError):
        parse_target_id("2020-08-27T12_5")
