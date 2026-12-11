import hashlib
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from sanity_d import perturbation as P
from sanity_d import store
from sanity_d.config import ConfigError, load_config
from sanity_d.metrics import ranking_shares
from sanity_d.metrics import component_index
from sanity_d.targets import Target

SANITY_D = Path(__file__).resolve().parents[1]
NODE = 21619
COMP = "temperature@925"
TID = f"2020-08-27T12_{NODE}_{COMP}"
KS = [5, 50, 500, "all"]
DRAWS = 3


FIELD_KS = [1, 2, 5, 10, 20, 50, 100, "all"]


def _cfg(tmp_path, ks=KS, draws=DRAWS, field_ks=FIELD_KS):
    cfg = load_config("experiments/sanity_D/config.yaml")
    cfg.as_dict()["output_root"] = tmp_path
    cfg.as_dict()["perturbation"] = {"ks": list(ks), "draws": draws, "field_ks": list(field_ks)}
    return cfg


def _tensors(seed=0):
    """Random T and R_0 whose largest |value| is the identity entry, so a ranking would pick it."""
    rng = np.random.default_rng(seed)
    t = {name: rng.standard_normal(store.TENSOR_SHAPE).astype(np.float32)
         for name in ("trained", "random_s0")}
    ident = P.identity_flat(NODE, COMP)
    for a in t.values():
        a.reshape(-1)[ident] = 1e6
    t["input"] = (rng.standard_normal(store.TENSOR_SHAPE) + 3).astype(np.float32)   # no zeros
    forcing = np.ones(store.FORCING_SHAPE, dtype=np.float32)
    t["forcing"] = forcing
    return t


class RecordingModel(torch.nn.Module):
    """pred = prev + mean(prev) + mean(prev_prev). Records, per batch row, which entries are 0."""

    def __init__(self, ident):
        super().__init__()
        self.ident = ident
        self.rows = []          # (n_zero, identity_value, forcing_ok)

    def forward(self, prev, prev_prev, forcing):
        x = torch.stack([prev, prev_prev], dim=1).reshape(prev.shape[0], -1)
        for row, f in zip(x, forcing):
            self.rows.append((int((row == 0).sum()), float(row[self.ident]), bool((f == 1).all())))
        return prev + prev.mean(dim=(1, 2), keepdim=True) + prev_prev.mean(dim=(1, 2), keepdim=True)


def test_identity_never_removed_and_exactly_k():
    tensors = _tensors()
    ident = P.identity_flat(NODE, COMP)
    sets = P.removal_sets(tensors, TID, NODE, COMP, KS, DRAWS, seed=43)
    assert len(sets) == 3 * 2 + 3 * DRAWS + 1
    for cond, draw, k, idx in sets:
        assert ident not in set(idx.tolist()), (cond, draw, k)
        assert len(np.unique(idx)) == len(idx)
        assert len(idx) == (P.N_ENTRIES - 1 if k == "all" else k)
        assert (draw is None) == (cond != "random_entries")
    assert [s[0] for s in sets].count("all") == 1


def test_forward_zeroes_exactly_the_set_and_never_the_identity(tmp_path):
    cfg = _cfg(tmp_path)
    tensors = _tensors()
    ident = P.identity_flat(NODE, COMP)
    model = RecordingModel(ident)
    target = Target(TID, "2020-08-27T12", NODE, 31.5, -93.0, COMP, ["rand"])
    rows = P.perturb_target(model, tensors, target, cfg, "cpu")

    assert len(rows) == P.rows_per_target(cfg) == 16
    rec = model.rows
    assert len(rec) % P.BATCH == 0                  # always full batches
    assert rec[0][0] == 0                           # f(x): nothing removed
    expected_zeros = [P.N_ENTRIES - 1 if r["k"] == "all" else r["k"] for r in rows]
    assert [n for n, _, _ in rec[1:1 + len(rows)]] == expected_zeros
    x_ident = float(tensors["input"].reshape(-1)[ident])
    assert all(v == pytest.approx(x_ident) for _, v, _ in rec)
    assert all(ok for _, _, ok in rec)              # forcing untouched
    all_row = [r for r in rows if r["condition"] == "all"]
    assert len(all_row) == 1 and all_row[0]["draw"] == "" and np.isfinite(all_row[0]["change"])


def test_ties_broken_by_flat_index():
    a = np.zeros(store.TENSOR_SHAPE, dtype=np.float32)
    flat = a.reshape(-1)
    ident = P.identity_flat(NODE, COMP)
    tied = np.array([7, 3, ident, 1_000_000, 42])
    flat[tied] = -2.0                               # same |value|, mixed with a sign
    flat[9] = 2.0
    order = P.removal_order(a, ident)
    assert order[:5].tolist() == [3, 7, 9, 42, 1_000_000]
    assert order[5:10].tolist() == [0, 1, 2, 4, 5]  # exact zeros, by flat index
    assert np.array_equal(order, P.removal_order(a.copy(), ident))


_DRAW_SNIPPET = """
import hashlib, sys
sys.path.insert(0, {root!r})
from sanity_d import perturbation as P
ident = P.identity_flat({node}, {comp!r})
h = hashlib.sha256()
for k in (5, 500, 50000):
    for d in range(3):
        h.update(P.random_draw(43, {tid!r}, k, d, ident).tobytes())
print(h.hexdigest())
"""


def _draws_in_subprocess(hashseed: str) -> str:
    env = {**os.environ, "PYTHONHASHSEED": hashseed}
    code = _DRAW_SNIPPET.format(root=str(SANITY_D), node=NODE, comp=COMP, tid=TID)
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True,
                         check=True, cwd=SANITY_D)
    return out.stdout.strip()


def test_draws_identical_across_processes():
    a, b = _draws_in_subprocess("0"), _draws_in_subprocess("12345")
    ident = P.identity_flat(NODE, COMP)
    h = hashlib.sha256()
    for k in (5, 500, 50000):
        for d in range(3):
            h.update(P.random_draw(43, TID, k, d, ident).tobytes())
    assert a == b == h.hexdigest()


def test_draws_differ_by_target_and_draw():
    ident = P.identity_flat(NODE, COMP)
    d0 = P.random_draw(43, TID, 500, 0, ident)
    assert not np.array_equal(d0, P.random_draw(43, TID, 500, 1, ident))
    assert not np.array_equal(d0, P.random_draw(43, TID + "x", 500, 0, ident))
    assert not np.array_equal(d0, P.random_draw(44, TID, 500, 0, ident))


def test_ks_must_end_in_all():
    with pytest.raises(ValueError, match="must end in 'all'"):
        P.finite_ks([5, 50])
    assert P.finite_ks([5, 50, "all"]) == [5, 50]


def test_run_appends_once_and_resumes(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path, ks=[5, "all"], draws=2)
    tensors = _tensors()
    other = f"2020-08-27T12_{NODE}_total_precipitation_6hr"
    missing = f"2020-08-27T12_{NODE}_2m_temperature"
    done = {TID, other}
    monkeypatch.setattr(P.store, "is_done", lambda root, tid: tid in done)
    monkeypatch.setattr(P.store, "load_target", lambda root, tid, names: {n: tensors[n] for n in names})
    targets = [Target(TID, "2020-08-27T12", NODE, 31.5, -93.0, COMP, ["rand", "S2"]),
               Target(other, "2020-08-27T12", NODE, 31.5, -93.0, "total_precipitation_6hr", ["rand", "S2"]),
               Target(missing, "2020-08-27T12", NODE, 31.5, -93.0, "2m_temperature", ["S2"])]
    model = RecordingModel(P.identity_flat(NODE, COMP))

    info = P.run(cfg, model, "cpu", targets, log=lambda *_: None)
    assert info["computed"] == [TID, other] and info["not_done"] == [missing]
    rows = P.read_curves(P.curves_path(cfg))
    assert len(rows) == 2 * P.rows_per_target(cfg) == 2 * (1 * 2 + 1 * 2 + 1)
    assert [r["target_id"] for r in rows] == [TID] * 5 + [other] * 5
    first = P.curves_path(cfg).read_text()

    info = P.run(cfg, model, "cpu", targets, log=lambda *_: None)
    assert info["computed"] == [] and info["skipped_present"] == [TID, other]
    assert P.curves_path(cfg).read_text() == first
    summary = (Path(cfg.perturbation_dir) / "summary.txt").read_text()
    assert "rand: " in summary and "S2: " in summary and missing in summary


def test_wrong_row_count_in_file_is_an_error(tmp_path):
    cfg = _cfg(tmp_path, ks=[5, "all"], draws=2)
    P.append_rows(P.curves_path(cfg), [{"target_id": TID, "condition": "all", "draw": "", "k": "all",
                                        "change": 0.5, "device": "cpu"}])
    with pytest.raises(ValueError, match="row count"):
        P.run(cfg, RecordingModel(0), "cpu", [], log=lambda *_: None)


def test_identity_flat_matches_layout():
    a = np.zeros(store.TENSOR_SHAPE, dtype=np.float32)
    a.reshape(-1)[P.identity_flat(NODE, COMP)] = 1
    assert a[0, NODE, component_index(COMP)] == 1 and a.sum() == 1


# ── seeds file (task 21) ──────────────────────────────────────────────────────

SEED_NAMES = ("random_s1", "random_s2", "random_s3", "random_s4")


def _seed_tensors(seed=0):
    t = _tensors(seed)
    rng = np.random.default_rng(seed + 100)
    ident = P.identity_flat(NODE, COMP)
    for name in SEED_NAMES:
        a = rng.standard_normal(store.TENSOR_SHAPE).astype(np.float32)
        a.reshape(-1)[ident] = 1e6
        t[name] = a
    return t


def _target(tid=TID, comp=COMP, sets=("rand", "S2")):
    return Target(tid, "2020-08-27T12", NODE, 31.5, -93.0, comp, list(sets))


def _main_file(cfg, model, targets, tensors, monkeypatch, done):
    monkeypatch.setattr(P.store, "is_done", lambda root, tid: tid in done)
    monkeypatch.setattr(P.store, "load_target", lambda root, tid, names: {n: tensors[n] for n in names})
    P.run(cfg, model, "cpu", targets, log=lambda *_: None)


def test_seed_conditions_from_config(tmp_path):
    cfg = _cfg(tmp_path)
    assert P.seed_conditions(cfg) == {f"random_ig_s{s}": f"random_s{s}" for s in (1, 2, 3, 4)}
    full = _cfg(tmp_path, ks=[5, 50, 500, 5000, 50000, 500000, "all"])
    assert P.rows_per_target_seeds(full) == 24
    cfg.as_dict()["seeds"] = {**cfg["seeds"], "models": [0, 7]}
    assert P.rows_per_target_seeds(cfg) == 1 * 3
    assert list(P.seed_conditions(cfg)) == ["random_ig_s7"]


def test_seed_sets_follow_the_seed0_logic():
    """random_ig_s<s> on R_s removes what random_ig_s0 would remove if R_s were R_0."""
    tensors = _seed_tensors()
    ident = P.identity_flat(NODE, COMP)
    finite = P.finite_ks(KS)
    seeds = P.ranked_sets(tensors, {f"random_ig_s{s}": f"random_s{s}" for s in (1, 2, 3, 4)},
                          finite, ident)
    assert len(seeds) == 4 * len(finite)
    for cond, draw, k, idx in seeds:
        name = "random_s" + cond.rsplit("_s", 1)[1]
        as_s0 = P.removal_sets({**tensors, "random_s0": tensors[name]}, TID, NODE, COMP, KS,
                               DRAWS, seed=43)
        ref = next(s[3] for s in as_s0 if s[0] == "random_ig_s0" and s[2] == k)
        assert draw is None and np.array_equal(idx, ref)
        assert ident not in set(idx.tolist()) and len(np.unique(idx)) == len(idx) == k


def test_seed_sets_ties_by_flat_index():
    a = np.zeros(store.TENSOR_SHAPE, dtype=np.float32)
    ident = P.identity_flat(NODE, COMP)
    a.reshape(-1)[[11, 4, ident, 900]] = 3.0
    (cond, _, k, idx), = P.ranked_sets({"random_s3": a}, {"random_ig_s3": "random_s3"}, [3], ident)
    assert (cond, k, idx.tolist()) == ("random_ig_s3", 3, [4, 11, 900])


def test_seed_run_writes_resumes_and_leaves_main_file(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path)
    tensors = _seed_tensors()
    other = f"2020-08-27T12_{NODE}_total_precipitation_6hr"
    missing = f"2020-08-27T12_{NODE}_2m_temperature"
    targets = [_target(), _target(other, "total_precipitation_6hr"),
               _target(missing, "2m_temperature", ("S2",))]
    model = RecordingModel(P.identity_flat(NODE, COMP))
    _main_file(cfg, model, targets, tensors, monkeypatch, {TID, other})
    main = P.curves_path(cfg)
    summary = Path(cfg.perturbation_dir) / "summary.txt"
    before = (main.read_bytes(), summary.read_bytes())

    info = P.run_seeds(cfg, model, "cpu", targets, log=lambda *_: None)
    assert info["computed"] == [TID, other] and info["not_done"] == [missing]
    rows = P.read_curves(P.seeds_curves_path(cfg))
    n = P.rows_per_target_seeds(cfg)
    assert n == 4 * 3 and len(rows) == 2 * n
    assert {r["condition"] for r in rows} == {f"random_ig_s{s}" for s in (1, 2, 3, 4)}
    assert all(r["draw"] == "" and r["k"] != "all" for r in rows)
    assert (main.read_bytes(), summary.read_bytes()) == before
    first = P.seeds_curves_path(cfg).read_text()
    text = (Path(cfg.perturbation_dir) / "summary_seeds.txt").read_text()
    assert f"({2 * n} rows, 2 targets, {n} rows per target)" in text
    assert "this run: largest |difference| 0 at" in text and missing in text

    info = P.run_seeds(cfg, model, "cpu", targets, log=lambda *_: None)
    assert info["computed"] == [] and info["skipped_present"] == [TID, other]
    assert P.seeds_curves_path(cfg).read_text() == first
    assert (main.read_bytes(), summary.read_bytes()) == before
    assert "this run: n/a" in (Path(cfg.perturbation_dir) / "summary_seeds.txt").read_text()


def test_seed_file_wrong_row_count_is_an_error(tmp_path):
    cfg = _cfg(tmp_path)
    P.append_rows(P.seeds_curves_path(cfg), [{"target_id": TID, "condition": "random_ig_s1",
                                              "draw": "", "k": 5, "change": 0.5, "device": "cpu"}])
    with pytest.raises(ValueError, match="row count"):
        P.run_seeds(cfg, RecordingModel(0), "cpu", [], log=lambda *_: None)


def _rewrite_main(cfg, fn):
    path = P.curves_path(cfg)
    rows = P.read_curves(path)
    path.unlink()
    P.append_rows(path, fn(rows))


def test_cross_run_check_fails_above_tolerance(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path)
    tensors = _seed_tensors()
    model = RecordingModel(P.identity_flat(NODE, COMP))
    _main_file(cfg, model, [_target()], tensors, monkeypatch, {TID})

    def shift(by):
        def fn(rows):
            return [{**r, "change": float(r["change"]) + (by if r["condition"] == "trained_ig"
                                                            and r["k"] == "50" else 0)}
                    for r in rows]
        return fn

    _rewrite_main(cfg, shift(5e-4))                  # within tolerance: passes, max recorded
    info = P.run_seeds(cfg, model, "cpu", [_target()], log=lambda *_: None)
    assert info["cross_run_max"][2] == 50 and info["cross_run_max"][0] == pytest.approx(5e-4, rel=1e-3)
    P.seeds_curves_path(cfg).unlink()
    _rewrite_main(cfg, shift(2e-3 - 5e-4))           # now 2e-3 off: fails, nothing written
    with pytest.raises(RuntimeError, match="cross-run check failed at k = 50"):
        P.run_seeds(cfg, model, "cpu", [_target()], log=lambda *_: None)
    assert not P.seeds_curves_path(cfg).is_file()


def test_cross_run_check_fails_on_target_missing_from_main(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path)
    tensors = _seed_tensors()
    model = RecordingModel(P.identity_flat(NODE, COMP))
    other = f"2020-08-27T12_{NODE}_total_precipitation_6hr"
    _main_file(cfg, model, [_target()], tensors, monkeypatch, {TID, other})
    with pytest.raises(ValueError, match="cannot cross-check"):
        P.run_seeds(cfg, model, "cpu", [_target(), _target(other, "total_precipitation_6hr")],
                    log=lambda *_: None)
    with pytest.raises(FileNotFoundError):
        P.run_seeds(_cfg(tmp_path / "empty"), model, "cpu", [_target()], log=lambda *_: None)



# ── fields file (task 25, D4_new) ─────────────────────────────────────────────

N_COMP = store.TENSOR_SHAPE[2]
ROW_ENTRIES = store.N_NODES


def _row(step, comp):
    return step * N_COMP + component_index(comp) if isinstance(comp, str) else step * N_COMP + comp


def _row_flat(r):
    """Every flat index of ranking row r, identity included."""
    a = np.zeros(store.TENSOR_SHAPE, dtype=bool)
    a[r // N_COMP, :, r % N_COMP] = True
    return np.flatnonzero(a.reshape(-1))


def test_field_shares_sum_order_and_identity():
    ident = P.identity_flat(NODE, COMP)
    rng = np.random.default_rng(1)
    t = rng.standard_normal(store.TENSOR_SHAPE).astype(np.float32)
    sh = P.field_shares(t, ident)
    assert sh.shape == (P.N_FIELDS,) == (166,) and sh.dtype == np.float64
    assert sh.sum() == pytest.approx(1.0, abs=1e-12)

    one = np.zeros(store.TENSOR_SHAPE, dtype=np.float32)
    one[1, 5, 7] = -2.0                              # t-12h, component 7 → row 83 + 7
    one[0, 9, 3] = 6.0                               # t-6h, component 3 → row 3
    sh = P.field_shares(one, ident)
    assert sh[90] == pytest.approx(0.25) and sh[3] == pytest.approx(0.75) and sh.sum() == pytest.approx(1)
    assert np.allclose(P.field_shares(one, ident), ranking_shares(one))   # same row order

    own = _row(0, COMP)
    t = np.abs(t)
    t.reshape(-1)[ident] = 1e6                       # identity holds almost all of its row
    kept = ranking_shares(t)
    excl = P.field_shares(t, ident)
    assert np.argmax(kept) == own and kept[own] > 0.2
    assert excl[own] < 0.01 and np.argmax(excl) != own


def test_field_shares_zero_total_is_an_error():
    ident = P.identity_flat(NODE, COMP)
    a = np.zeros(store.TENSOR_SHAPE, dtype=np.float32)
    a.reshape(-1)[ident] = 5.0                       # only the identity is non-zero
    with pytest.raises(ValueError, match="field shares undefined"):
        P.field_shares(a, ident)
    tensors = {**_tensors(), "trained": a}
    with pytest.raises(ValueError, match=f"{TID}, tensor 'trained'"):
        P.field_removal_sets(tensors, TID, NODE, COMP, FIELD_KS, DRAWS, 43)


def test_field_entries_whole_rows_minus_identity():
    ident = P.identity_flat(NODE, COMP)
    own = _row(0, COMP)
    other = _row(1, COMP)
    e = P.field_entries([other], ident)
    assert len(e) == ROW_ENTRIES and np.array_equal(e, _row_flat(other))
    e = P.field_entries([own], ident)
    assert len(e) == ROW_ENTRIES - 1 and ident not in set(e.tolist())
    assert set(e.tolist()) == set(_row_flat(own).tolist()) - {ident}


def _field_tensors():
    """trained shares: rows 10 > 20 = 5 (tie) > rest; input shares: row 0 largest."""
    t = _tensors()
    tr = np.full(store.TENSOR_SHAPE, 0.01, dtype=np.float32)
    for r, v in ((10, 3.0), (20, 2.0), (5, 2.0)):
        tr[r // N_COMP, :, r % N_COMP] = v
    t["trained"] = tr
    x = np.full(store.TENSOR_SHAPE, 1.0, dtype=np.float32)
    x[0, :, 0] = 9.0
    t["input"] = x
    return t


def test_field_sets_cumulative_in_share_order_ties_low_row():
    tensors = _field_tensors()
    ident = P.identity_flat(NODE, COMP)
    sets = P.field_removal_sets(tensors, TID, NODE, COMP, FIELD_KS, DRAWS, 43)
    trained = [(k, idx) for c, _, k, idx in sets if c == "field_trained"]
    order = P.field_order(P.field_shares(tensors["trained"], ident))
    assert order[:4].tolist() == [10, 5, 20, 0]      # tie 5 / 20 → lower row first
    prev = set()
    for k, idx in trained:
        cur = set(idx.tolist())
        assert prev < cur
        assert cur == set(P.field_entries(order[:k], ident).tolist())
        assert len(idx) == k * ROW_ENTRIES - (ident in cur)
        prev = cur
    assert set(trained[0][1].tolist()) == set(_row_flat(10).tolist())
    assert set(trained[1][1].tolist()) == set(_row_flat(10).tolist()) | set(_row_flat(5).tolist())
    inp = next(idx for c, _, k, idx in sets if c == "field_input" and k == 1)
    assert set(inp.tolist()) == set(_row_flat(0).tolist())
    for _, _, _, idx in sets:
        assert ident not in set(idx.tolist())


def test_field_all_is_d4_all_and_single_field_is_one_row():
    tensors = _tensors()
    ident = P.identity_flat(NODE, COMP)
    sets = P.field_removal_sets(tensors, TID, NODE, COMP, FIELD_KS, DRAWS, 43)
    d4_all = next(s[3] for s in P.removal_sets(tensors, TID, NODE, COMP, KS, DRAWS, 43)
                  if s[0] == "all")
    (_, d, k, idx), = [s for s in sets if s[0] == "field_all"]
    assert d is None and k == 166 and np.array_equal(idx, d4_all)
    singles = [s for s in sets if s[0] == "single_field"]
    assert [s[2] for s in singles] == list(range(166))
    for _, d, r, idx in singles:
        assert d is None
        expect = set(_row_flat(r).tolist()) - {ident}
        assert set(idx.tolist()) == expect


def test_random_field_orders():
    a = [P.random_field_order(43, TID, d) for d in range(3)]
    for o in a:
        assert sorted(o.tolist()) == list(range(166))
    assert not np.array_equal(a[0], a[1]) and not np.array_equal(a[1], a[2])
    other = TID + "x"
    b_other = P.random_field_order(43, other, 0)     # another target drawn first
    b = [P.random_field_order(43, TID, d) for d in (2, 1, 0)][::-1]
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    assert not np.array_equal(b_other, a[0])
    ss = np.random.SeedSequence([43, P.target_hash(TID), 0, 1])
    assert np.array_equal(a[1], np.random.default_rng(ss).permutation(166))


def test_d4_random_draw_unchanged():
    """Hash of D4's draws recorded before task 25 touched the module."""
    ident = P.identity_flat(NODE, COMP)
    h = hashlib.sha256()
    for k in (5, 500, 50000):
        for d in range(3):
            h.update(P.random_draw(43, TID, k, d, ident).astype("<i8").tobytes())
    assert h.hexdigest() == "a72394db8cd72a1c5a8f611c1381ec7d6395e0dc655ab148b8432fd1cad41e87"
    assert P.random_draw(43, TID, 5, 0, ident).tolist() == [393373, 1373602, 1904724, 2540033, 4244564]


def test_rows_per_target_fields_from_config(tmp_path):
    assert P.rows_per_target_fields(load_config("experiments/sanity_D/config.yaml")) == 202
    assert P.rows_per_target_fields(_cfg(tmp_path)) == 7 * (2 + DRAWS) + 1 + 166 == 202
    assert P.rows_per_target_fields(_cfg(tmp_path, draws=2, field_ks=[1, 3, "all"])) == 2 * 4 + 1 + 166


def test_field_rows_encoding(tmp_path):
    cfg = _cfg(tmp_path)
    tensors = _tensors()
    model = RecordingModel(P.identity_flat(NODE, COMP))
    rows = P.perturb_target_fields(model, tensors, _target(), cfg, "cpu")
    assert len(rows) == P.rows_per_target_fields(cfg) == 202
    finite = [1, 2, 5, 10, 20, 50, 100]
    by = lambda c: [(r["draw"], r["k"]) for r in rows if r["condition"] == c]
    assert by("field_trained") == [("", k) for k in finite]
    assert by("field_input") == [("", k) for k in finite]
    assert sorted(by("field_random")) == sorted((d, k) for k in finite for d in range(DRAWS))
    assert by("field_all") == [("", 166)]
    assert by("single_field") == [("", r) for r in range(166)]
    assert all(np.isfinite(r["change"]) and r["device"] == "cpu" for r in rows)
    assert len(model.rows) % P.BATCH == 0 and model.rows[0][0] == 0
    x_ident = float(tensors["input"].reshape(-1)[P.identity_flat(NODE, COMP)])
    assert all(v == pytest.approx(x_ident) and ok for _, v, ok in model.rows)


def _fields_setup(tmp_path, monkeypatch, field_ks=(1, 2, "all"), draws=2):
    cfg = _cfg(tmp_path, ks=[5, "all"], draws=draws, field_ks=list(field_ks))
    tensors = _seed_tensors()   # seed tensors too, so the seeds run can write its files
    other = f"2020-08-27T12_{NODE}_total_precipitation_6hr"
    missing = f"2020-08-27T12_{NODE}_2m_temperature"
    targets = [_target(), _target(other, "total_precipitation_6hr"),
               _target(missing, "2m_temperature", ("S2",))]
    model = RecordingModel(P.identity_flat(NODE, COMP))
    _main_file(cfg, model, targets, tensors, monkeypatch, {TID, other})
    return cfg, model, targets, (TID, other, missing)


def _other_files(cfg):
    d = Path(cfg.perturbation_dir)
    return {n: (d / n).read_bytes() for n in ("per_target_curves.csv", "summary.txt",
                                              "per_target_curves_seeds.csv", "summary_seeds.txt")
            if (d / n).is_file()}


def test_fields_run_writes_resumes_checks_and_leaves_other_files(tmp_path, monkeypatch):
    cfg, model, targets, (tid, other, missing) = _fields_setup(tmp_path, monkeypatch)
    P.run_seeds(cfg, model, "cpu", targets, log=lambda *_: None)   # seeds files exist too
    before = _other_files(cfg)
    assert len(before) == 4

    info = P.run_fields(cfg, model, "cpu", targets, log=lambda *_: None)
    assert info["computed"] == [tid, other] and info["not_done"] == [missing]
    n = P.rows_per_target_fields(cfg)
    rows = P.read_curves(P.fields_path(cfg))
    assert n == 2 * (2 + 2) + 1 + 166 and len(rows) == 2 * n
    assert info["all_check_max"][0] <= P.CROSS_RUN_TOL
    assert _other_files(cfg) == before
    text = (Path(cfg.perturbation_dir) / "summary_fields.txt").read_text()
    assert text.startswith("Run log of the D4_new field-deletion computation")
    assert f"({2 * n} rows, 2 targets, {n} rows per target)" in text
    assert "largest |difference|" in text and missing in text
    first = P.fields_path(cfg).read_text()

    info = P.run_fields(cfg, model, "cpu", targets, log=lambda *_: None)
    assert info["computed"] == [] and info["skipped_present"] == [tid, other]
    assert P.fields_path(cfg).read_text() == first and _other_files(cfg) == before


def test_fields_file_wrong_row_count_is_an_error(tmp_path, monkeypatch):
    cfg, model, targets, _ = _fields_setup(tmp_path, monkeypatch)
    P.append_rows(P.fields_path(cfg), [{"target_id": TID, "condition": "field_all", "draw": "",
                                        "k": 166, "change": 0.5, "device": "cpu"}])
    with pytest.raises(ValueError, match="row count"):
        P.run_fields(cfg, model, "cpu", targets, log=lambda *_: None)


def test_all_check_fails_above_tolerance(tmp_path, monkeypatch):
    cfg, model, targets, (tid, other, _) = _fields_setup(tmp_path, monkeypatch)

    def shift(by):
        return lambda rows: [{**r, "change": float(r["change"]) + (by if r["condition"] == "all"
                                                                    and r["target_id"] == other else 0)}
                             for r in rows]

    _rewrite_main(cfg, shift(5e-4))                  # within tolerance: passes
    info = P.run_fields(cfg, model, "cpu", targets, log=lambda *_: None)
    assert info["all_check_max"][1] == other
    assert info["all_check_max"][0] == pytest.approx(5e-4, rel=1e-3)
    P.fields_path(cfg).unlink()
    _rewrite_main(cfg, shift(2e-3 - 5e-4))           # now 2e-3 off: fails at `other`
    with pytest.raises(RuntimeError, match=f"{other}: 'all' check failed"):
        P.run_fields(cfg, model, "cpu", targets, log=lambda *_: None)
    written = {r["target_id"] for r in P.read_curves(P.fields_path(cfg))}
    assert written == {tid}                          # the failing target was not written


def test_all_check_missing_target_or_main_file(tmp_path, monkeypatch):
    cfg, model, targets, (tid, other, _) = _fields_setup(tmp_path, monkeypatch)
    _rewrite_main(cfg, lambda rows: [r for r in rows if r["target_id"] != other])
    with pytest.raises(ValueError, match=f"{other}: no 'all' row"):
        P.run_fields(cfg, model, "cpu", targets, log=lambda *_: None)
    with pytest.raises(FileNotFoundError, match="without --fields first"):
        P.run_fields(_cfg(tmp_path / "empty"), model, "cpu", targets, log=lambda *_: None)


# ── D4 pin and the `ranked` argument ──────────────────────────────────────────

# sha256 over removal_sets(_tensors(), TID, NODE, COMP, KS, DRAWS, seed=43), recorded before
# the `ranked` argument was added (task 27): the default call must not change.
REMOVAL_SETS_PIN = "a1dfb084a67b83eebd14b7f72306261a72135b81d1af79b883dfa7b2fb0bead1"
# sha256 over field_removal_sets(_tensors(), TID, NODE, COMP, FIELD_KS, DRAWS, 43), recorded
# from the code before the ranked-only run was added (task 33): the default call must not change.
FIELD_REMOVAL_SETS_PIN = "5c4f164d5b6974d189ed54791288da5606f531c677a6f65cb40fa00f8fd1318b"


def _sets_hash(sets):
    h = hashlib.sha256()
    for cond, d, k, idx in sets:
        h.update(f"{cond}|{d}|{k}|".encode())
        h.update(np.asarray(idx, dtype=np.int64).tobytes())
    return h.hexdigest()


def test_removal_sets_default_unchanged():
    sets = P.removal_sets(_tensors(), TID, NODE, COMP, KS, DRAWS, seed=43)
    assert len(sets) == 16 and _sets_hash(sets) == REMOVAL_SETS_PIN
    explicit = P.removal_sets(_tensors(), TID, NODE, COMP, KS, DRAWS, seed=43, ranked=P.RANKED)
    assert _sets_hash(explicit) == REMOVAL_SETS_PIN


def test_laura_ranked_sets():
    cfg = load_config("experiments/sanity_D/config.yaml")
    p, seed = cfg["perturbation"], cfg["seeds"]["perturbation"]
    tensors = _tensors()
    default = P.removal_sets(tensors, TID, NODE, COMP, p["ks"], p["draws"], seed)
    laura = P.removal_sets(tensors, TID, NODE, COMP, p["ks"], p["draws"], seed,
                           ranked={"trained_ig": "trained"})
    n = len(P.finite_ks(p["ks"]))
    assert len(laura) == n + n * p["draws"] + 1 == P.rows_per_target(cfg, P.LAURA_RANKED) == 25
    assert "random_ig_s0" not in {c for c, *_ in laura}
    key = lambda sets, cond: [(c, d, k, i.tolist()) for c, d, k, i in sets if c == cond]
    for cond in ("trained_ig", "random_entries", ALL_COND):
        assert key(laura, cond) == key(default, cond)
    assert [(c, d, k) for c, d, k, _ in laura] == [(c, d, k) for c, d, k, _ in default
                                                   if c != "random_ig_s0"]
    assert P.rows_per_target_fields(cfg) == 202


# ── Laura run (Step 7c) ───────────────────────────────────────────────────────

ALL_COND = P.ALL
LONG_RUN_FILES = ("per_target_curves.csv", "per_target_curves_seeds.csv", "per_target_fields.csv",
                  "summary.txt", "summary_seeds.txt", "summary_fields.txt")
LAURA_OTHER = f"2020-08-27T12_{NODE}_total_precipitation_6hr"


def _laura_setup(tmp_path, monkeypatch, done=(TID, LAURA_OTHER)):
    """Main config's ks, field_ks and draws; the six long-run files present with fixed bytes;
    append_rows records which file each write goes to."""
    main = load_config("experiments/sanity_D/config.yaml")["perturbation"]
    cfg = _cfg(tmp_path, ks=main["ks"], draws=main["draws"], field_ks=main["field_ks"])
    tensors = _tensors()
    monkeypatch.setattr(P.store, "is_done", lambda root, tid: tid in set(done))
    monkeypatch.setattr(P.store, "load_target",
                        lambda root, tid, names: {n: tensors[n] for n in names})
    writes = []
    real_append = P.append_rows
    monkeypatch.setattr(P, "append_rows",
                        lambda path, rows: writes.append(Path(path).name) or real_append(path, rows))
    d = Path(cfg.perturbation_dir)
    d.mkdir(parents=True, exist_ok=True)
    for name in LONG_RUN_FILES:
        (d / name).write_bytes(f"long-run {name}\n".encode())
    targets = [_target(sets=("laura",)), _target(LAURA_OTHER, "total_precipitation_6hr", ("laura",))]
    return cfg, RecordingModel(P.identity_flat(NODE, COMP)), targets, writes


def _long_run_bytes(cfg):
    return {n: (Path(cfg.perturbation_dir) / n).read_bytes() for n in LONG_RUN_FILES}


def _quiet(cfg, model, targets):
    return P.run_laura(cfg, model, "cpu", targets, log=lambda *_: None)


def test_laura_run_writes_in_order_resumes_and_leaves_long_run_files(tmp_path, monkeypatch):
    cfg, model, targets, writes = _laura_setup(tmp_path, monkeypatch)
    before = _long_run_bytes(cfg)
    n_curves, n_fields = P.rows_per_target(cfg, P.LAURA_RANKED), P.rows_per_target_fields(cfg)
    assert (n_curves, n_fields) == (25, 202)

    info = _quiet(cfg, model, targets)
    assert writes == ["laura_curves.csv", "laura_fields.csv"] * 2
    curves, fields = P.read_curves(P.laura_curves_path(cfg)), P.read_curves(P.laura_fields_path(cfg))
    assert len(curves) == 2 * n_curves and len(fields) == 2 * n_fields
    assert [r["target_id"] for r in curves[::n_curves]] == [TID, LAURA_OTHER]
    assert {r["condition"] for r in curves} == {"trained_ig", "random_entries", ALL_COND}
    assert info["all_check_max"][0] <= P.CROSS_RUN_TOL
    assert all(r["curves_seconds"] is not None and r["fields_seconds"] is not None
               for r in info["per_target"])
    assert _long_run_bytes(cfg) == before

    first = (P.laura_curves_path(cfg).read_bytes(), P.laura_fields_path(cfg).read_bytes())
    writes.clear()
    info = _quiet(cfg, model, targets)               # everything present: nothing written
    assert writes == [] and info["all_check_max"] is None
    assert (P.laura_curves_path(cfg).read_bytes(), P.laura_fields_path(cfg).read_bytes()) == first

    P.laura_fields_path(cfg).unlink()                # per-file resume: fields only
    info = _quiet(cfg, model, targets)
    assert writes == ["laura_fields.csv"] * 2
    assert P.laura_curves_path(cfg).read_bytes() == first[0]
    assert P.laura_fields_path(cfg).read_bytes() == first[1]
    assert _long_run_bytes(cfg) == before


def test_laura_wrong_row_count_is_an_error(tmp_path, monkeypatch):
    cfg, model, targets, _ = _laura_setup(tmp_path, monkeypatch)
    for path in (P.laura_curves_path(cfg), P.laura_fields_path(cfg)):
        P.append_rows(path, [{"target_id": TID, "condition": "all", "draw": "", "k": "all",
                              "change": 0.5, "device": "cpu"}])
        with pytest.raises(ValueError, match="row count"):
            _quiet(cfg, model, targets)
        path.unlink()


def test_laura_target_not_done_is_an_error(tmp_path, monkeypatch):
    cfg, model, targets, writes = _laura_setup(tmp_path, monkeypatch, done=(TID,))
    with pytest.raises(FileNotFoundError, match=LAURA_OTHER):
        _quiet(cfg, model, targets)
    assert writes == [] and not P.laura_curves_path(cfg).exists()


def test_laura_fields_without_curves_is_an_error(tmp_path, monkeypatch):
    cfg, model, targets, writes = _laura_setup(tmp_path, monkeypatch)
    _quiet(cfg, model, targets)
    keep = [r for r in P.read_curves(P.laura_curves_path(cfg)) if r["target_id"] != LAURA_OTHER]
    P.laura_curves_path(cfg).unlink()
    P.append_rows(P.laura_curves_path(cfg), keep)
    writes.clear()
    with pytest.raises(ValueError, match=f"{LAURA_OTHER}: in .*laura_fields.csv but not in"):
        _quiet(cfg, model, targets)
    assert writes == []


def _rewrite_laura_curves(cfg, fn):
    rows = fn(P.read_curves(P.laura_curves_path(cfg)))
    P.laura_curves_path(cfg).unlink()
    P.append_rows(P.laura_curves_path(cfg), rows)


def test_laura_all_check(tmp_path, monkeypatch):
    cfg, model, targets, _ = _laura_setup(tmp_path, monkeypatch)
    _quiet(cfg, model, targets)

    def shift(by):
        return lambda rows: [{**r, "change": float(r["change"]) + (by if r["condition"] == ALL_COND
                                                                    and r["target_id"] == LAURA_OTHER else 0)}
                             for r in rows]

    P.laura_fields_path(cfg).unlink()
    _rewrite_laura_curves(cfg, shift(5e-4))          # within tolerance: passes
    info = _quiet(cfg, model, targets)
    assert info["all_check_max"][1] == LAURA_OTHER
    assert info["all_check_max"][0] == pytest.approx(5e-4, rel=1e-3)

    P.laura_fields_path(cfg).unlink()
    _rewrite_laura_curves(cfg, shift(2e-3 - 5e-4))   # now 2e-3 off: fails at LAURA_OTHER
    with pytest.raises(RuntimeError, match=f"{LAURA_OTHER}: 'all' check failed"):
        _quiet(cfg, model, targets)
    assert {r["target_id"] for r in P.read_curves(P.laura_fields_path(cfg))} == {TID}

    P.laura_fields_path(cfg).unlink()                # `all` row relabelled: count right, row missing
    _rewrite_laura_curves(cfg, lambda rows: [{**r, "condition": "random_entries"}
                                             if r["condition"] == ALL_COND and r["target_id"] == LAURA_OTHER
                                             else r for r in rows])
    with pytest.raises(ValueError, match=f"{LAURA_OTHER}: no 'all' row.*--laura"):
        _quiet(cfg, model, targets)
    assert {r["target_id"] for r in P.read_curves(P.laura_fields_path(cfg))} == {TID}


# ── config: perturbation.field_ks ─────────────────────────────────────────────

def _write_config(tmp_path, field_ks):
    import yaml
    raw = yaml.safe_load((SANITY_D / "config.yaml").read_text())
    if field_ks is None:
        del raw["perturbation"]["field_ks"]
    else:
        raw["perturbation"]["field_ks"] = field_ks
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw))
    return path


@pytest.mark.parametrize("field_ks, match", [
    (None, "missing key: perturbation.field_ks"),
    ([1, 5, 2, "all"], "not strictly increasing"),
    ([1, 2, 2, "all"], "not strictly increasing"),
    ([1, 166, "all"], "not an int in 1..165"),
    ([0, 5, "all"], "not an int in 1..165"),
    ([1, 2, 5], "expected a list ending in 'all'"),
    (["all", 5], "expected a list ending in 'all'"),
])
def test_field_ks_validation(tmp_path, field_ks, match):
    with pytest.raises(ConfigError, match=match):
        load_config(_write_config(tmp_path, field_ks))


@pytest.mark.parametrize("name", ["config", "config_dev", "config_dev09", "config_testrun"])
def test_all_yamls_have_field_ks(name):
    cfg = load_config(f"experiments/sanity_D/{name}.yaml")
    assert cfg["perturbation"]["field_ks"] == [1, 2, 5, 10, 20, 50, 100, "all"]
    assert P.rows_per_target_fields(cfg) == 202


# ── runner ────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("flags", [["--laura", "--fields"], ["--laura", "--extra-seeds"],
                                   ["--fields", "--laura", "--extra-seeds"]])
def test_runner_rejects_laura_with_other_modes(flags):
    out = subprocess.run([sys.executable, str(SANITY_D / "run_08_perturbation.py"), *flags,
                          "--config", "does/not/exist.yaml"],
                         capture_output=True, text=True, cwd=SANITY_D)
    assert out.returncode == 2 and ("--laura cannot be used" in out.stderr
                                    or "--fields and --extra-seeds" in out.stderr)


def test_runner_rejects_fields_with_extra_seeds():
    out = subprocess.run([sys.executable, str(SANITY_D / "run_08_perturbation.py"),
                          "--fields", "--extra-seeds", "--config", "does/not/exist.yaml"],
                         capture_output=True, text=True, cwd=SANITY_D)
    assert out.returncode == 2 and "--fields and --extra-seeds" in out.stderr


@pytest.mark.parametrize("argv, called", [([], "run"), (["--fields"], "run_fields"),
                                          (["--extra-seeds"], "run_seeds"), (["--laura"], "run_laura")])
def test_runner_dispatch(monkeypatch, argv, called):
    import run_08_perturbation as R
    calls = []
    info = {"computed": [], "skipped_present": [], "not_done": [], "seconds_per_target": [],
            "total_seconds": 0.0, "cross_run_max": None, "all_check_max": None, "per_target": []}
    for name in ("run", "run_fields", "run_seeds", "run_laura"):
        monkeypatch.setattr(R.P, name, lambda *a, _n=name, **k: calls.append(_n) or info)
    monkeypatch.setattr(R.M, "load_model", lambda *a, **k: None)
    monkeypatch.setattr(R, "resolve_device", lambda d: "cpu")
    monkeypatch.setattr(R, "target_list", lambda cfg: calls.append("target_list") or [])
    monkeypatch.setattr(R, "laura_targets", lambda cfg: calls.append("laura_targets") or [])
    monkeypatch.setattr(sys, "argv", ["run_08_perturbation.py", *argv])
    assert R.main() == 0
    lister = "laura_targets" if called == "run_laura" else "target_list"
    assert calls == [lister, called]


# ── ranked-only deletion (Step 7d, IxG) ───────────────────────────────────────

IXG_FILES = ("ixg_curves.csv", "ixg_fields.csv", "summary_ixg.txt")


def _ixg_ranking():
    rng = np.random.default_rng(7)
    a = rng.standard_normal(store.TENSOR_SHAPE).astype(np.float32)
    a.reshape(-1)[P.identity_flat(NODE, COMP)] = 1e6
    return a


def _ixg_setup(tmp_path, monkeypatch, ixg_done=None):
    """Main config's ks / field_ks / draws; per_target_curves.csv written by `run` for TID and
    `other`; `missing` has no `done`. `ixg_done` (default: every done target) have `done_ixg`."""
    main = load_config("experiments/sanity_D/config.yaml")["perturbation"]
    cfg = _cfg(tmp_path, ks=main["ks"], draws=main["draws"], field_ks=main["field_ks"])
    tensors = _tensors()
    other = f"2020-08-27T12_{NODE}_total_precipitation_6hr"
    missing = f"2020-08-27T12_{NODE}_2m_temperature"
    targets = [_target(), _target(other, "total_precipitation_6hr"),
               _target(missing, "2m_temperature", ("S2",))]
    model = RecordingModel(P.identity_flat(NODE, COMP))
    _main_file(cfg, model, targets, tensors, monkeypatch, {TID, other})
    from sanity_d import ixg
    ready = {TID, other} if ixg_done is None else set(ixg_done)
    ranking = _ixg_ranking()
    monkeypatch.setattr(ixg, "is_done_ixg", lambda root, tid: tid in ready)
    monkeypatch.setattr(ixg, "load_ixg", lambda root, tid, names: {n: ranking for n in names})
    writes = []
    real_append = P.append_rows
    monkeypatch.setattr(P, "append_rows",
                        lambda path, rows: writes.append(Path(path).name) or real_append(path, rows))
    return cfg, model, targets, (TID, other, missing), ranking, writes


def _existing_bytes(cfg):
    d = Path(cfg.perturbation_dir)
    return {p.name: p.read_bytes() for p in sorted(d.iterdir()) if p.name not in IXG_FILES}


def _ixg_quiet(cfg, model, targets):
    return P.run_ranked(cfg, model, "cpu", targets, P.ixg_run(cfg), log=lambda *_: None)


def test_ixg_spec_and_row_counts_from_config(tmp_path):
    main = load_config("experiments/sanity_D/config.yaml")["perturbation"]
    cfg = _cfg(tmp_path, ks=main["ks"], draws=main["draws"], field_ks=main["field_ks"])
    assert P.rows_per_target_ranked(cfg) == (len(P.finite_ks(main["ks"])) + 1,
                                             len(P.finite_field_ks(main["field_ks"]))) == (7, 7)
    small = _cfg(tmp_path, ks=[5, "all"], field_ks=[1, 2, "all"])
    assert P.rows_per_target_ranked(small) == (2, 2)
    spec = P.ixg_run(cfg)
    assert (spec.entries_condition, spec.check_condition, spec.fields_condition) == \
        ("trained_ixg", "all_check", "field_trained_ixg")
    assert spec.curves_path == Path(cfg.perturbation_dir) / "ixg_curves.csv"
    assert spec.fields_path == Path(cfg.perturbation_dir) / "ixg_fields.csv"
    assert spec.summary_path == Path(cfg.perturbation_dir) / "summary_ixg.txt"
    assert spec.reference_path == Path(cfg.read_root) / "perturbation" / "per_target_curves.csv"
    assert spec.reference_rows == P.rows_per_target(cfg)


def test_ranked_only_sets_equal_removal_order_and_field_order(tmp_path):
    main = load_config("experiments/sanity_D/config.yaml")["perturbation"]
    cfg = _cfg(tmp_path, ks=main["ks"], draws=main["draws"], field_ks=main["field_ks"])
    spec = P.ixg_run(cfg)
    ranking = _ixg_ranking()
    ident = P.identity_flat(NODE, COMP)
    sets = P.ranked_only_sets(ranking, NODE, COMP, main["ks"], main["field_ks"], spec)
    order = P.removal_order(ranking, ident)
    forder = P.field_order(P.field_shares(ranking, ident))
    entries = [s for s in sets if s[0] == "trained_ixg"]
    fields = [s for s in sets if s[0] == "field_trained_ixg"]
    (check,) = [s for s in sets if s[0] == "all_check"]
    assert [s[0] for s in sets] == ["trained_ixg"] * 6 + ["all_check"] + ["field_trained_ixg"] * 7
    assert [k for _, _, k, _ in entries] == P.finite_ks(main["ks"])
    for _, d, k, idx in entries:
        assert d is None and np.array_equal(idx, order[:k]) and ident not in set(idx.tolist())
    assert check[1] is None and check[2] == "all" and np.array_equal(check[3], P.all_entries(ident))
    assert [k for _, _, k, _ in fields] == P.finite_field_ks(main["field_ks"])
    for _, d, k, idx in fields:
        assert d is None and np.array_equal(idx, P.field_entries(forder[:k], ident))
    # the same tensor under D4 / D4_new's own builders gives the same sets
    d4 = P.removal_sets({"trained": ranking}, TID, NODE, COMP, main["ks"], 0, 43,
                        ranked={"trained_ig": "trained"})
    assert all(np.array_equal(a[3], b[3]) for a, b in zip(entries, d4))
    d4_all = next(s[3] for s in d4 if s[0] == "all")
    assert np.array_equal(check[3], d4_all)
    only_check = P.ranked_only_sets(ranking, NODE, COMP, main["ks"], main["field_ks"], spec,
                                    curves=False, fields=False)
    assert [s[0] for s in only_check] == ["all_check"]


def test_ixg_run_writes_resumes_per_file_and_leaves_existing_files(tmp_path, monkeypatch):
    cfg, model, targets, (tid, other, missing), _, writes = _ixg_setup(tmp_path, monkeypatch)
    before = _existing_bytes(cfg)
    assert set(before) == {"per_target_curves.csv", "summary.txt"}

    info = _ixg_quiet(cfg, model, targets)
    assert info["computed"] == [tid, other] and info["not_done"] == [missing]
    assert writes == ["ixg_curves.csv", "ixg_fields.csv"] * 2
    curves, fields = P.read_curves(P.ixg_curves_path(cfg)), P.read_curves(P.ixg_fields_path(cfg))
    assert len(curves) == 2 * 7 and len(fields) == 2 * 7
    assert [r["condition"] for r in curves[:7]] == ["trained_ixg"] * 6 + ["all_check"]
    assert curves[6]["k"] == "all" and all(r["draw"] == "" for r in curves + fields)
    assert {r["condition"] for r in fields} == {"field_trained_ixg"}
    assert {r["device"] for r in curves + fields} == {"cpu"}
    assert info["all_check_max"][0] <= P.CROSS_RUN_TOL
    assert _existing_bytes(cfg) == before
    text = P.ixg_summary_path(cfg).read_text()
    assert "(14 rows, 2 targets, 7 rows per target" in text and missing in text
    assert "largest |difference|" in text
    first = (P.ixg_curves_path(cfg).read_bytes(), P.ixg_fields_path(cfg).read_bytes())

    writes.clear()
    info = _ixg_quiet(cfg, model, targets)          # everything present: nothing written
    assert writes == [] and info["skipped_present"] == [tid, other] and info["computed"] == []

    P.ixg_fields_path(cfg).unlink()                 # per-file resume: fields only
    info = _ixg_quiet(cfg, model, targets)
    assert writes == ["ixg_fields.csv"] * 2 and info["all_check_max"] is not None
    assert (P.ixg_curves_path(cfg).read_bytes(), P.ixg_fields_path(cfg).read_bytes()) == first

    writes.clear()
    P.ixg_curves_path(cfg).unlink()                 # per-file resume: curves only
    _ixg_quiet(cfg, model, targets)
    assert writes == ["ixg_curves.csv"] * 2
    assert (P.ixg_curves_path(cfg).read_bytes(), P.ixg_fields_path(cfg).read_bytes()) == first
    assert _existing_bytes(cfg) == before


def test_ixg_run_skips_target_without_done_ixg(tmp_path, monkeypatch):
    cfg, model, targets, (tid, other, missing), _, writes = _ixg_setup(tmp_path, monkeypatch,
                                                                       ixg_done={TID})
    info = _ixg_quiet(cfg, model, targets)
    assert info["computed"] == [tid] and info["not_done"] == [other, missing]
    assert "skipped as not done: 2" in P.ixg_summary_path(cfg).read_text()


def test_ixg_wrong_row_count_is_an_error(tmp_path, monkeypatch):
    cfg, model, targets, *_ = _ixg_setup(tmp_path, monkeypatch)
    for path in (P.ixg_curves_path(cfg), P.ixg_fields_path(cfg)):
        P.append_rows(path, [{"target_id": TID, "condition": "all_check", "draw": "", "k": "all",
                              "change": 0.5, "device": "cpu"}])
        with pytest.raises(ValueError, match="row count"):
            _ixg_quiet(cfg, model, targets)
        path.unlink()


def test_ixg_all_check(tmp_path, monkeypatch):
    cfg, model, targets, (tid, other, _), _, writes = _ixg_setup(tmp_path, monkeypatch)

    def shift(by):
        return lambda rows: [{**r, "change": float(r["change"]) + (by if r["condition"] == ALL_COND
                                                                    and r["target_id"] == other else 0)}
                             for r in rows]

    _rewrite_main(cfg, shift(5e-4))                  # within tolerance: passes
    info = _ixg_quiet(cfg, model, targets)
    assert info["all_check_max"][1] == other
    assert info["all_check_max"][0] == pytest.approx(5e-4, rel=1e-3)
    for p in (P.ixg_curves_path(cfg), P.ixg_fields_path(cfg)):
        p.unlink()
    _rewrite_main(cfg, shift(2e-3 - 5e-4))           # now 2e-3 off: fails at `other`
    with pytest.raises(RuntimeError, match=f"{other}: 'all' check failed: all_check change"):
        _ixg_quiet(cfg, model, targets)
    for p in (P.ixg_curves_path(cfg), P.ixg_fields_path(cfg)):
        assert {r["target_id"] for r in P.read_curves(p)} == {tid}   # nothing for `other`


def test_ixg_all_check_missing_reference_row_or_file(tmp_path, monkeypatch):
    cfg, model, targets, (tid, other, _), _, writes = _ixg_setup(tmp_path, monkeypatch)
    _rewrite_main(cfg, lambda rows: [{**r, "condition": "random_entries"}
                                     if r["condition"] == ALL_COND and r["target_id"] == other
                                     else r for r in rows])
    with pytest.raises(ValueError, match=f"{other}: no 'all' row.*the IxG run cannot check"):
        _ixg_quiet(cfg, model, targets)
    model.rows.clear()
    writes.clear()
    P.curves_path(cfg).unlink()
    with pytest.raises(FileNotFoundError, match="per_target_curves.csv is missing.*run_08_perturbation.py --config"):
        _ixg_quiet(cfg, model, targets)
    assert model.rows == [] and writes == []        # failed before any forward pass


def test_field_removal_sets_default_unchanged():
    sets = P.field_removal_sets(_tensors(), TID, NODE, COMP, FIELD_KS, DRAWS, 43)
    assert _sets_hash(sets) == FIELD_REMOVAL_SETS_PIN


@pytest.mark.parametrize("flags", [["--ixg", "--fields"], ["--ixg", "--extra-seeds"],
                                   ["--ixg", "--laura"]])
def test_runner_rejects_ixg_with_other_modes(flags):
    out = subprocess.run([sys.executable, str(SANITY_D / "run_08_perturbation.py"), *flags,
                          "--config", "does/not/exist.yaml"],
                         capture_output=True, text=True, cwd=SANITY_D)
    assert out.returncode == 2 and "--ixg cannot be used" in out.stderr


def test_runner_ixg_dispatch_and_rerun_refused(monkeypatch):
    import run_08_perturbation as R
    calls = []
    info = {"computed": [], "skipped_present": [], "not_done": [], "seconds_per_target": [],
            "total_seconds": 0.0, "all_check_max": None}
    monkeypatch.setattr(R.P, "run_ranked", lambda cfg, m, d, t, spec, **k:
                        calls.append(("run_ranked", spec.entries_condition)) or info)
    for name in ("run", "run_fields", "run_seeds", "run_laura"):
        monkeypatch.setattr(R.P, name, lambda *a, _n=name, **k: calls.append(_n) or info)
    monkeypatch.setattr(R.M, "load_model", lambda *a, **k: None)
    monkeypatch.setattr(R, "resolve_device", lambda d: "cpu")
    monkeypatch.setattr(R, "target_list", lambda cfg: calls.append("target_list") or [])
    monkeypatch.setattr(sys, "argv", ["run_08_perturbation.py", "--ixg"])
    assert R.main() == 0
    assert calls == ["target_list", ("run_ranked", "trained_ixg")]
    monkeypatch.setattr(sys, "argv", ["run_08_perturbation.py", "--ixg", "--config",
                                      "experiments/sanity_D/config_m4.yaml"])
    with pytest.raises(SystemExit, match="refusing a rerun config"):
        R.main()


# ── rerun at m = N: ranked-only IG run and the merged rows (task 34) ──────────

RANKED_FILES = ("ranked_curves.csv", "ranked_fields.csv", "summary_ranked.txt")


def _rerun_cfg(tmp_path):
    """config_m4.yaml with output_root tmp_path/m4 and source_root tmp_path/main; the main
    config's ks, field_ks and draws."""
    cfg = load_config("experiments/sanity_D/config_m4.yaml")
    main = load_config("experiments/sanity_D/config.yaml")["perturbation"]
    raw = cfg.as_dict()
    raw["output_root"], raw["source_root"] = tmp_path / "m4", tmp_path / "main"
    raw["perturbation"] = {"ks": main["ks"], "draws": main["draws"], "field_ks": main["field_ks"]}
    return cfg


def _ranked_setup(tmp_path, monkeypatch):
    """Reference `per_target_curves.csv` in tmp_path/main written by `run` for TID and `other`
    (`missing` has no `done`), from the same tensors the rerun store serves."""
    cfg = _rerun_cfg(tmp_path)
    main = _cfg(tmp_path / "main", ks=cfg["perturbation"]["ks"], draws=cfg["perturbation"]["draws"],
                field_ks=cfg["perturbation"]["field_ks"])
    tensors = _tensors()
    other = f"2020-08-27T12_{NODE}_total_precipitation_6hr"
    missing = f"2020-08-27T12_{NODE}_2m_temperature"
    targets = [_target(), _target(other, "total_precipitation_6hr"),
               _target(missing, "2m_temperature", ("S2",))]
    model = RecordingModel(P.identity_flat(NODE, COMP))
    _main_file(main, model, targets, tensors, monkeypatch, {TID, other})
    loads = []
    monkeypatch.setattr(P.store, "load_target", lambda root, tid, names: loads.append(
        (Path(root), tuple(names))) or {n: tensors[n] for n in names})
    return cfg, main, model, targets, (TID, other, missing), loads


def _ranked_quiet(cfg, model, targets, laura=False):
    return P.run_ranked(cfg, model, "cpu", targets, P.rerun_ranked_run(cfg, laura=laura),
                        log=lambda *_: None)


def _main_bytes(main):
    d = Path(main.perturbation_dir)
    return {p.name: p.read_bytes() for p in sorted(d.iterdir())}


def test_rerun_ranked_spec_from_config(tmp_path):
    cfg = _rerun_cfg(tmp_path)
    spec = P.rerun_ranked_run(cfg)
    out, ref = tmp_path / "m4" / "perturbation", tmp_path / "main" / "perturbation"
    assert spec.label == f"IG m = {cfg['ig']['steps']}"
    assert (spec.entries_condition, spec.check_condition, spec.fields_condition) == \
        ("trained_ig", "all_check", "field_trained")
    assert (spec.curves_path, spec.fields_path, spec.summary_path) == \
        (out / "ranked_curves.csv", out / "ranked_fields.csv", out / "summary_ranked.txt")
    assert spec.reference_path == ref / "per_target_curves.csv"
    assert spec.reference_rows == P.rows_per_target(cfg) == 31
    assert spec.attributions == tmp_path / "m4" / "attributions"
    laura = P.rerun_ranked_run(cfg, laura=True)
    assert (laura.curves_path, laura.fields_path, laura.summary_path) == \
        (out / "laura_ranked_curves.csv", out / "laura_ranked_fields.csv", None)
    assert laura.reference_path == ref / "laura_curves.csv"
    assert laura.reference_rows == P.rows_per_target(cfg, P.LAURA_RANKED) == 25
    with pytest.raises(ValueError, match="needs a rerun config"):
        P.rerun_ranked_run(_cfg(tmp_path))


def test_rerun_ranked_run_writes_7_plus_7_rows_and_leaves_the_read_root(tmp_path, monkeypatch):
    cfg, main, model, targets, (tid, other, missing), loads = _ranked_setup(tmp_path, monkeypatch)
    before = _main_bytes(main)
    info = _ranked_quiet(cfg, model, targets)
    assert info["computed"] == [tid, other] and info["not_done"] == [missing]
    curves = P.read_curves(P.ranked_curves_path(cfg))
    fields = P.read_curves(P.ranked_fields_path(cfg))
    assert len(curves) == 2 * 7 and len(fields) == 2 * 7
    assert [r["condition"] for r in curves[:7]] == ["trained_ig"] * 6 + ["all_check"]
    assert {r["condition"] for r in fields} == {"field_trained"}
    assert info["all_check_max"][0] <= P.CROSS_RUN_TOL
    # inputs and the ranking from the output root's store only
    assert {root for root, _ in loads} == {tmp_path / "m4" / "attributions"}
    assert set(n for _, names in loads for n in names) == {"input", "forcing", "trained"}
    # the same trained_ig changes as D4's run on the same tensor
    ref = {(r["target_id"], r["k"]): float(r["change"]) for r in P.read_curves(P.curves_path(main))
           if r["condition"] == "trained_ig"}
    for r in curves:
        if r["condition"] == "trained_ig":
            assert float(r["change"]) == pytest.approx(ref[(r["target_id"], r["k"])], abs=1e-9)
    assert _main_bytes(main) == before
    assert sorted(p.name for p in Path(cfg.perturbation_dir).iterdir()) == sorted(RANKED_FILES)
    text = P.ranked_summary_path(cfg).read_text()
    assert "IG m = 4 ranked-only" in text and "(14 rows, 2 targets, 7 rows per target" in text


def test_rerun_ranked_all_check(tmp_path, monkeypatch):
    cfg, main, model, targets, (tid, other, _), _ = _ranked_setup(tmp_path, monkeypatch)

    def shift(by):
        return lambda rows: [{**r, "change": float(r["change"]) + (by if r["condition"] == ALL_COND
                                                                    and r["target_id"] == other else 0)}
                             for r in rows]

    _rewrite_main(main, shift(5e-4))                 # within tolerance: passes
    info = _ranked_quiet(cfg, model, targets)
    assert info["all_check_max"][1] == other
    for p in (P.ranked_curves_path(cfg), P.ranked_fields_path(cfg)):
        p.unlink()
    _rewrite_main(main, shift(2e-3 - 5e-4))          # now 2e-3 off: fails at `other`
    with pytest.raises(RuntimeError, match=f"{other}: 'all' check failed: all_check change"):
        _ranked_quiet(cfg, model, targets)
    for p in (P.ranked_curves_path(cfg), P.ranked_fields_path(cfg)):
        assert {r["target_id"] for r in P.read_curves(p)} == {tid}
    _rewrite_main(main, lambda rows: [{**r, "condition": "random_entries"}
                                      if r["condition"] == ALL_COND and r["target_id"] == other
                                      else r for r in rows])
    with pytest.raises(ValueError, match=f"{other}: no 'all' row.*the IG m = 4 run cannot check"):
        _ranked_quiet(cfg, model, targets)


def _ref_rows(cfg, tid, laura=False):
    """A reference curves file's rows of one target, in the layout of `run` / `run_laura`."""
    p = cfg["perturbation"]
    finite = P.finite_ks(p["ks"])
    rows = []
    for cond in (("trained_ig",) if laura else ("trained_ig", "random_ig_s0")):
        rows += [dict(target_id=tid, condition=cond, draw="", k=k, change=1.0, device="cpu")
                 for k in finite]
    for k in finite:
        rows += [dict(target_id=tid, condition="random_entries", draw=d, k=k, change=0.5,
                      device="cpu") for d in range(p["draws"])]
    return rows + [dict(target_id=tid, condition="all", draw="", k="all", change=9.0, device="cpu")]


def _ref_field_rows(cfg, tid):
    p = cfg["perturbation"]
    finite = P.finite_field_ks(p["field_ks"])
    rows = []
    for cond in ("field_trained", "field_input"):
        rows += [dict(target_id=tid, condition=cond, draw="", k=k, change=1.0, device="cpu")
                 for k in finite]
    for k in finite:
        rows += [dict(target_id=tid, condition="field_random", draw=d, k=k, change=0.5,
                      device="cpu") for d in range(p["draws"])]
    rows.append(dict(target_id=tid, condition="field_all", draw="", k=P.N_FIELDS, change=9.0,
                     device="cpu"))
    return rows + [dict(target_id=tid, condition="single_field", draw="", k=r, change=0.1,
                        device="cpu") for r in range(P.N_FIELDS)]


def _ranked_rows(cfg, tid):
    p = cfg["perturbation"]
    curves = [dict(target_id=tid, condition="trained_ig", draw="", k=k, change=2.0, device="mps")
              for k in P.finite_ks(p["ks"])]
    curves.append(dict(target_id=tid, condition="all_check", draw="", k="all", change=9.0,
                       device="mps"))
    fields = [dict(target_id=tid, condition="field_trained", draw="", k=k, change=2.0, device="mps")
              for k in P.finite_field_ks(p["field_ks"])]
    return curves, fields


def _merge_files(cfg, laura=False, ref_ids=(TID, LAURA_OTHER), ranked_ids=(TID, LAURA_OTHER)):
    for tid in ref_ids:
        P.append_rows(P.reference_curves_path(cfg, laura), _ref_rows(cfg, tid, laura))
        P.append_rows(P.reference_fields_path(cfg, laura), _ref_field_rows(cfg, tid))
    for tid in ranked_ids:
        curves, fields = _ranked_rows(cfg, tid)
        P.append_rows(P.ranked_curves_path(cfg, laura), curves)
        P.append_rows(P.ranked_fields_path(cfg, laura), fields)


@pytest.mark.parametrize("laura", [False, True])
def test_merged_rows_main_config_are_the_files(tmp_path, laura):
    cfg = _cfg(tmp_path, *[load_config("experiments/sanity_D/config.yaml")["perturbation"][k]
                           for k in ("ks", "draws", "field_ks")])
    _merge_files(cfg, laura)                         # ranked files under the main root: ignored
    curves, fields = P.merged_rows(cfg, laura)
    paths = (P.laura_curves_path, P.laura_fields_path) if laura else (P.curves_path, P.fields_path)
    assert curves == P.read_curves(paths[0](cfg)) and fields == P.read_curves(paths[1](cfg))
    assert P.merged_rows_per_target(cfg, laura) == (31 - 6 * laura, 202)


@pytest.mark.parametrize("laura", [False, True])
def test_merged_rows_rerun_config(tmp_path, laura):
    cfg = _rerun_cfg(tmp_path)
    _merge_files(cfg, laura)
    curves, fields = P.merged_rows(cfg, laura)
    n_c, n_f = P.merged_rows_per_target(cfg, laura)
    assert (n_c, n_f) == (25, 202)
    assert P.present_targets(curves, n_c, Path("c")) == P.present_targets(fields, n_f, Path("f")) \
        == {TID, LAURA_OTHER}
    conds = {r["condition"] for r in curves}
    assert "random_ig_s0" not in conds and "all_check" not in conds
    assert {float(r["change"]) for r in curves if r["condition"] == "trained_ig"} == {2.0}
    assert {float(r["change"]) for r in fields if r["condition"] == "field_trained"} == {2.0}
    assert {r["device"] for r in curves + fields
            if r["condition"] in ("trained_ig", "field_trained")} == {"mps"}
    # every reference row that is not IG-ranked is there, unchanged
    for path, merged in ((P.reference_curves_path(cfg, laura), curves),
                         (P.reference_fields_path(cfg, laura), fields)):
        kept = [r for r in P.read_curves(path) if r["condition"] not in P.IG_RANKED_CONDITIONS]
        assert kept == [r for r in merged if r["device"] == "cpu"]


@pytest.mark.parametrize("laura", [False, True])
def test_merged_rows_target_in_one_file_only(tmp_path, laura):
    cfg = _rerun_cfg(tmp_path)
    _merge_files(cfg, laura, ranked_ids=(TID,))
    with pytest.raises(ValueError, match=rf"ranked file .* covers 1 of 2 targets .*{LAURA_OTHER}.*"
                                         rf"finish it with run_08_perturbation\.py --config "
                                         rf"experiments/sanity_D/config_m4\.yaml --ranked"
                                         + (" --laura" if laura else "")):
        P.merged_rows(cfg, laura)
    for p in Path(cfg.perturbation_dir).iterdir():
        p.unlink()
    for p in (P.reference_curves_path(cfg, laura), P.reference_fields_path(cfg, laura)):
        p.unlink()
    _merge_files(cfg, laura, ref_ids=(TID,))
    with pytest.raises(ValueError, match=rf"{LAURA_OTHER}: rows in .* but none in"):
        P.merged_rows(cfg, laura)


def test_merged_rows_missing_file_names_its_command(tmp_path):
    cfg = _rerun_cfg(tmp_path)
    _merge_files(cfg)
    P.ranked_fields_path(cfg).unlink()
    with pytest.raises(FileNotFoundError, match="ranked_fields.csv is missing; run "
                                                "run_08_perturbation.py --config .* --ranked"):
        P.merged_rows(cfg)


@pytest.mark.parametrize("flags", [["--ranked", "--fields"], ["--ranked", "--extra-seeds"],
                                   ["--ranked", "--ixg"]])
def test_runner_rejects_ranked_with_other_modes(flags):
    out = subprocess.run([sys.executable, str(SANITY_D / "run_08_perturbation.py"), *flags,
                          "--config", "does/not/exist.yaml"],
                         capture_output=True, text=True, cwd=SANITY_D)
    assert out.returncode == 2 and "--ranked cannot be used" in out.stderr


def test_runner_ranked_dispatch_and_main_config_refused(monkeypatch):
    import run_08_perturbation as R
    calls = []
    info = {"computed": [], "skipped_present": [], "not_done": [], "seconds_per_target": [],
            "total_seconds": 0.0, "all_check_max": None}
    monkeypatch.setattr(R.P, "run_ranked", lambda cfg, m, d, t, spec, **k:
                        calls.append(("run_ranked", spec.curves_path.name)) or info)
    for name in ("run", "run_fields", "run_seeds", "run_laura"):
        monkeypatch.setattr(R.P, name, lambda *a, _n=name, **k: calls.append(_n) or info)
    monkeypatch.setattr(R.M, "load_model", lambda *a, **k: None)
    monkeypatch.setattr(R, "resolve_device", lambda d: "cpu")
    monkeypatch.setattr(R, "target_list", lambda cfg: calls.append("target_list") or [])
    monkeypatch.setattr(R, "laura_targets", lambda cfg: calls.append("laura_targets") or [])
    m4 = ["--config", "experiments/sanity_D/config_m4.yaml"]
    monkeypatch.setattr(sys, "argv", ["run_08_perturbation.py", "--ranked", *m4])
    assert R.main() == 0
    monkeypatch.setattr(sys, "argv", ["run_08_perturbation.py", "--ranked", "--laura", *m4])
    assert R.main() == 0
    assert calls == ["target_list", ("run_ranked", "ranked_curves.csv"),
                     "laura_targets", ("run_ranked", "laura_ranked_curves.csv")]
    for argv in (["--ranked"], ["--ranked", "--laura"]):
        monkeypatch.setattr(sys, "argv", ["run_08_perturbation.py", *argv])
        with pytest.raises(SystemExit, match="--ranked needs a rerun config"):
            R.main()
    monkeypatch.setattr(sys, "argv", ["run_08_perturbation.py", "--laura", *m4])
    with pytest.raises(SystemExit, match="refusing a rerun config"):
        R.main()


# ── input-magnitude single-entry deletion (task 45) ───────────────────────────

INPUT_FILES = ("input_curves.csv", "laura_input_curves.csv", "summary_input.txt")


def _input_setup(tmp_path, monkeypatch):
    """`_ixg_setup`'s per_target_curves.csv, plus a laura_curves.csv holding the same rows minus
    random_ig_s0 for TID and `other`."""
    cfg, model, targets, ids, _, writes = _ixg_setup(tmp_path, monkeypatch)
    laura = [r for r in P.read_curves(P.curves_path(cfg)) if r["condition"] != "random_ig_s0"]
    P.append_rows(P.laura_curves_path(cfg), laura)
    writes.clear()
    return cfg, model, targets, ids, writes


def _input_bytes(cfg):
    d = Path(cfg.perturbation_dir)
    return {p.name: p.read_bytes() for p in sorted(d.iterdir()) if p.name not in INPUT_FILES}


def _input_quiet(cfg, model, targets, laura=False):
    return P.run_ranked(cfg, model, "cpu", targets, P.input_run(cfg, laura=laura), log=lambda *_: None)


def test_input_spec_from_config(tmp_path):
    main = load_config("experiments/sanity_D/config.yaml")["perturbation"]
    cfg = _cfg(tmp_path, ks=main["ks"], draws=main["draws"], field_ks=main["field_ks"])
    spec = P.input_run(cfg)
    assert (spec.entries_condition, spec.check_condition, spec.fields_condition, spec.fields_path) == \
        ("input_entries", "all_check", None, None)
    assert not spec.has_fields
    d = Path(cfg.perturbation_dir)
    assert (spec.curves_path, spec.summary_path) == (d / "input_curves.csv", d / "summary_input.txt")
    assert spec.reference_path == d / "per_target_curves.csv"
    assert spec.reference_rows == P.rows_per_target(cfg, P.RANKED)
    laura = P.input_run(cfg, laura=True)
    assert (laura.curves_path, laura.summary_path, laura.fields_path) == \
        (d / "laura_input_curves.csv", None, None)
    assert laura.reference_path == d / "laura_curves.csv"
    assert laura.reference_rows == P.rows_per_target(cfg, P.LAURA_RANKED)
    assert P.ixg_run(cfg).has_fields


def test_ranked_run_fields_condition_and_path_go_together(tmp_path):
    spec = P.input_run(_cfg(tmp_path))
    from dataclasses import replace
    with pytest.raises(ValueError, match="both be set or both None"):
        replace(spec, fields_condition="field_input_entries")
    with pytest.raises(ValueError, match="both be set or both None"):
        replace(spec, fields_path=Path(tmp_path) / "x.csv")


def test_input_order_is_removal_order_of_abs_x(tmp_path, monkeypatch):
    cfg, model, targets, (tid, other, _), writes = _input_setup(tmp_path, monkeypatch)
    x = _tensors()["input"]
    ident = P.identity_flat(NODE, COMP)
    seen = []
    real = P.target_predictions
    monkeypatch.setattr(P, "target_predictions",
                        lambda m, xx, f, removals, *a, **k: seen.append(removals) or real(m, xx, f, removals, *a, **k))
    _input_quiet(cfg, model, targets[:1])
    order = P.removal_order(np.abs(x), ident)
    finite = P.finite_ks(cfg["perturbation"]["ks"])
    (removals,) = seen
    assert len(removals) == len(finite) + 1
    for k, idx in zip(finite, removals):
        assert np.array_equal(idx, order[:k]) and ident not in set(idx.tolist())
    assert np.array_equal(removals[-1], P.all_entries(ident))
    # signed X, identity entry the largest |X|: the sets follow |X| and never hold the identity
    signed = x.copy()
    signed.reshape(-1)[::7] *= -1
    signed.reshape(-1)[ident] = -1e6
    sets = P.ranked_only_sets(signed, NODE, COMP, cfg["perturbation"]["ks"],
                              cfg["perturbation"]["field_ks"], P.input_run(cfg), fields=False)
    assert [s[0] for s in sets] == ["input_entries"] * len(finite) + ["all_check"]
    order = P.removal_order(np.abs(signed), ident)
    for (_, _, k, idx), d4 in zip(sets, P.ranked_sets({"input": signed}, {"input_entries": "input"},
                                                      finite, ident)):
        assert np.array_equal(idx, order[:k]) and np.array_equal(idx, d4[3])


def test_input_run_entries_only_writes_resumes_and_leaves_existing_files(tmp_path, monkeypatch):
    cfg, model, targets, (tid, other, missing), writes = _input_setup(tmp_path, monkeypatch)
    before = _input_bytes(cfg)
    info = _input_quiet(cfg, model, targets)
    assert info["computed"] == [tid, other] and info["not_done"] == [missing]
    assert writes == ["input_curves.csv"] * 2
    rows = P.read_curves(P.input_curves_path(cfg))
    assert len(rows) == 2 * 7
    assert [r["condition"] for r in rows[:7]] == ["input_entries"] * 6 + ["all_check"]
    assert rows[6]["k"] == "all" and all(r["draw"] == "" for r in rows)
    assert info["all_check_max"][0] <= P.CROSS_RUN_TOL
    names = {p.name for p in Path(cfg.perturbation_dir).iterdir()}
    assert not any("field" in n and "input" in n for n in names)
    assert _input_bytes(cfg) == before
    text = P.input_summary_path(cfg).read_text()
    assert "(14 rows, 2 targets, 7 rows per target" in text and "fields: none (entries only)" in text
    assert missing in text and "field ks" not in text
    first = P.input_curves_path(cfg).read_bytes()

    writes.clear()
    info = _input_quiet(cfg, model, targets)
    assert writes == [] and info["skipped_present"] == [tid, other]
    assert P.input_curves_path(cfg).read_bytes() == first and _input_bytes(cfg) == before


def test_input_run_laura(tmp_path, monkeypatch):
    cfg, model, targets, (tid, other, _), writes = _input_setup(tmp_path, monkeypatch)
    before = _input_bytes(cfg)
    info = _input_quiet(cfg, model, targets[:2], laura=True)
    assert info["computed"] == [tid, other] and writes == ["laura_input_curves.csv"] * 2
    assert len(P.read_curves(P.input_curves_path(cfg, laura=True))) == 2 * 7
    assert not P.input_summary_path(cfg).exists() and not P.input_curves_path(cfg).exists()
    assert _input_bytes(cfg) == before


def test_input_all_check_fails_above_tolerance(tmp_path, monkeypatch):
    cfg, model, targets, (tid, other, _), writes = _input_setup(tmp_path, monkeypatch)
    _rewrite_main(cfg, lambda rows: [{**r, "change": float(r["change"]) + 2e-3}
                                     if r["condition"] == ALL_COND and r["target_id"] == other
                                     else r for r in rows])
    with pytest.raises(RuntimeError, match=f"{other}: 'all' check failed: all_check change"):
        _input_quiet(cfg, model, targets)
    assert {r["target_id"] for r in P.read_curves(P.input_curves_path(cfg))} == {tid}


def test_input_run_refuses_rerun_config():
    with pytest.raises(ValueError, match="main config only"):
        P.input_run(load_config("experiments/sanity_D/config_m4.yaml"))


@pytest.mark.parametrize("flags", [["--input-entries", "--fields"], ["--input-entries", "--extra-seeds"],
                                   ["--input-entries", "--ixg"], ["--input-entries", "--ranked"]])
def test_runner_rejects_input_entries_with_other_modes(flags):
    out = subprocess.run([sys.executable, str(SANITY_D / "run_08_perturbation.py"), *flags,
                          "--config", "does/not/exist.yaml"],
                         capture_output=True, text=True, cwd=SANITY_D)
    assert out.returncode == 2 and "--input-entries cannot be used" in out.stderr


def test_runner_input_entries_dispatch_and_rerun_refused(monkeypatch):
    import run_08_perturbation as R
    calls = []
    info = {"computed": [], "skipped_present": [], "not_done": [], "seconds_per_target": [],
            "total_seconds": 0.0, "all_check_max": None}
    monkeypatch.setattr(R.P, "run_ranked", lambda cfg, m, d, t, spec, **k:
                        calls.append(("run_ranked", spec.curves_path.name)) or info)
    for name in ("run", "run_fields", "run_seeds", "run_laura"):
        monkeypatch.setattr(R.P, name, lambda *a, _n=name, **k: calls.append(_n) or info)
    monkeypatch.setattr(R.M, "load_model", lambda *a, **k: None)
    monkeypatch.setattr(R, "resolve_device", lambda d: "cpu")
    monkeypatch.setattr(R, "target_list", lambda cfg: calls.append("target_list") or [])
    monkeypatch.setattr(R, "laura_targets", lambda cfg: calls.append("laura_targets") or [])
    for argv in (["--input-entries"], ["--input-entries", "--laura"]):
        monkeypatch.setattr(sys, "argv", ["run_08_perturbation.py", *argv])
        assert R.main() == 0
    assert calls == ["target_list", ("run_ranked", "input_curves.csv"),
                     "laura_targets", ("run_ranked", "laura_input_curves.csv")]
    for argv in (["--input-entries"], ["--input-entries", "--laura"]):
        monkeypatch.setattr(sys, "argv", ["run_08_perturbation.py", *argv, "--config",
                                          "experiments/sanity_D/config_m4.yaml"])
        with pytest.raises(SystemExit, match="refusing a rerun config"):
            R.main()
