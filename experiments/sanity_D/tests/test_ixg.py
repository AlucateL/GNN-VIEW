"""IxG (task 31): definition, layout, files next to the IG files, finite-difference check, runner guards."""

import hashlib
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from sanity_d import ixg, store
from sanity_d.metrics import component_index
from sanity_d.perturbation import identity_flat
from sanity_d.targets import Target

COMP = "temperature@925"
N_SMALL = 40
TID = "2020-08-27T12_21619_total_precipitation_6hr"


class Toy(torch.nn.Module):
    """The model's call signature: (prev, prev_prev, forcing) -> (B, N, 83). Linear unless `nonlinear`;
    the pooled term couples every node and component to every output."""

    def __init__(self, n_nodes, d=83, d_forcing=15, nonlinear=False, prev_prev=True, seed=0, dtype=torch.float32):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        r = lambda *s: torch.randn(*s, generator=g, dtype=dtype)  # noqa: E731
        self.a, self.b, self.c = r(n_nodes, d), r(n_nodes, d) * float(prev_prev), r(n_nodes, d)
        self.w = r(d_forcing, d)
        self.nonlinear = nonlinear

    def forward(self, prev, prev_prev, forcing):
        pooled = ((prev + prev_prev) * self.c).mean(dim=(1, 2), keepdim=True)
        z = prev * self.a + prev_prev * self.b + pooled + forcing @ self.w
        return torch.tanh(z) * 3 if self.nonlinear else z


def _inputs(n, seed=1, dtype=np.float32):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((2, n, 83)).astype(dtype), rng.random((n, 15)).astype(dtype)


def _ig(model, x, forcing, node, steps):
    from services.integrated_gradients import integrated_gradients_from_inputs

    t = torch.from_numpy
    return integrated_gradients_from_inputs(model, t(x[0:1]), t(x[1:2]), t(forcing)[None],
                                            target_idx=component_index(COMP), target_node=node,
                                            steps=steps, batch_size=steps, device="cpu")


# ── definition and layout ─────────────────────────────────────────────────────

@pytest.mark.parametrize("steps", [1, 4, 16])
def test_ixg_equals_ig_on_linear_function(steps):
    model, (x, f) = Toy(N_SMALL), _inputs(N_SMALL)
    a = ixg.ixg_tensor(model, x, f, 7, COMP, "cpu")
    np.testing.assert_allclose(a, _ig(model, x, f, 7, steps), rtol=1e-5, atol=1e-7)


def test_ixg_is_at_x_not_at_half_x():
    model, (x, f) = Toy(N_SMALL, nonlinear=True), _inputs(N_SMALL)
    a = ixg.ixg_tensor(model, x, f, 7, COMP, "cpu")
    b = _ig(model, x, f, 7, steps=1)
    assert np.max(np.abs(a - b)) > 1e-2 * np.max(np.abs(a))
    # At x itself: autograd on the toy directly, entry by entry at the target.
    xt = torch.from_numpy(x).requires_grad_(True)
    out = model(xt[0:1], xt[1:2], torch.from_numpy(f)[None])[0, 7, component_index(COMP)]
    (g,) = torch.autograd.grad(out, [xt])
    np.testing.assert_allclose(a, x * g.numpy(), rtol=1e-6, atol=1e-8)


def test_shape_dtype_and_layout():
    model, (x, f) = Toy(N_SMALL, prev_prev=False), _inputs(N_SMALL)
    model.c.zero_()   # output depends on prev (t-6h) only, and only at its own node
    a = ixg.ixg_tensor(model, x, f, 7, COMP, "cpu")
    assert a.shape == (2, N_SMALL, 83) and a.dtype == np.float32
    assert np.all(a[1] == 0)                                   # [1] = t-12h has no influence
    idx = component_index(COMP)
    assert a[0, 7, idx] != 0 and np.count_nonzero(a[0]) == 1   # [0] = t-6h, target entry only


def test_float64_path_returns_float64():
    model, (x, f) = Toy(N_SMALL, nonlinear=True, dtype=torch.float64), _inputs(N_SMALL, dtype=np.float64)
    a = ixg.ixg_tensor(model, x, f, 3, COMP, "cpu", torch.float64)
    assert a.dtype == np.float64


# ── finite-difference and link checks ─────────────────────────────────────────

@pytest.fixture(scope="module")
def full_toy():
    model = Toy(store.N_NODES, nonlinear=True, dtype=torch.float64)
    x, f = _inputs(store.N_NODES, dtype=np.float64)
    x *= 0.3
    a = ixg.ixg_tensor(model, x, f, 21619, COMP, "cpu", torch.float64)
    return model, x, f, a


def test_finite_difference_check_passes_on_toy(full_toy):
    model, x, f, a = full_toy
    rows = ixg.finite_difference_check(model, x, f, 21619, COMP, a, "cpu", torch.float64, 1e-3, 1e-3)
    assert [r["F"].split(":")[0] for r in rows] == ["whole tensor", "field #1", "field #2", "field #3"]
    assert all(r["pass"] for r in rows), rows
    identity = identity_flat(21619, COMP)
    assert all(identity not in idx for _, idx in ixg.check_sets(a, identity))


def test_finite_difference_check_fails_on_wrong_gradient(full_toy):
    model, x, f, a = full_toy
    rows = ixg.finite_difference_check(model, x, f, 21619, COMP, a * 1.1, "cpu", torch.float64, 1e-3, 1e-3)
    assert not any(r["pass"] for r in rows)


def test_link_check():
    ref = np.array([1.0, -2.0, 0.5])
    assert ixg.link_check(ref + 1e-4, ref)["pass"]
    assert not ixg.link_check(ref + 1e-2, ref)["pass"]


# ── files ─────────────────────────────────────────────────────────────────────

def _ig_target(root, seed=0):
    rng = np.random.default_rng(seed)
    tensors = {n: rng.standard_normal(store.TENSOR_SHAPE, dtype=np.float32) for n in store.TENSOR_NAMES}
    tensors["forcing"] = rng.random(store.FORCING_SHAPE, dtype=np.float32)
    rankings = {n: rng.random(store.RANKING_SHAPE) for n in store.TENSOR_NAMES}
    store.write_target(root, TID, tensors, rankings, {"device": "cpu"})


def _ixg_payload(seed=5):
    rng = np.random.default_rng(seed)
    return {n: rng.standard_normal(store.TENSOR_SHAPE, dtype=np.float32) for n in ixg.MODEL_NAMES}


def _hashes(folder, names):
    return {n: hashlib.sha256((folder / n).read_bytes()).hexdigest() for n in names}


IG_FILES = [f"{n}.npy" for n in store.ARRAY_NAMES] + [store.RANKINGS, store.DONE]


def test_round_trip_and_ig_files_untouched(tmp_path):
    _ig_target(tmp_path)
    before = _hashes(tmp_path / TID, IG_FILES)
    payload = _ixg_payload()
    meta = {"method": "ixg", "device": "cpu"}
    ixg.write_ixg(tmp_path, TID, payload, meta)

    assert ixg.is_done_ixg(tmp_path, TID) and ixg.list_done_ixg(tmp_path) == [TID]
    got = ixg.load_ixg(tmp_path, TID)
    assert list(got) == list(ixg.MODEL_NAMES)
    for n in ixg.MODEL_NAMES:
        np.testing.assert_array_equal(got[n], payload[n])
    r = ixg.load_rankings_ixg(tmp_path, TID)
    np.testing.assert_allclose(r["trained"].sum(), 1.0)
    assert ixg.load_ixg(tmp_path, TID, names=["trained"]).keys() == {"trained"}
    assert _hashes(tmp_path / TID, IG_FILES) == before
    assert store.is_done(tmp_path, TID)
    with pytest.raises(FileExistsError):
        ixg.write_ixg(tmp_path, TID, payload, meta)


def test_done_ixg_written_last_and_interrupted_target_redone(tmp_path, monkeypatch):
    _ig_target(tmp_path)
    before = _hashes(tmp_path / TID, IG_FILES)

    def boom(*a, **k):
        raise OSError("interrupted")

    monkeypatch.setattr(ixg.np, "savez", boom)
    with pytest.raises(OSError):
        ixg.write_ixg(tmp_path, TID, _ixg_payload(), {"method": "ixg"})
    monkeypatch.undo()
    assert not ixg.is_done_ixg(tmp_path, TID)
    assert (tmp_path / TID / "ixg_trained.npy").exists()       # partial files left behind
    with pytest.raises(FileNotFoundError):
        ixg.load_ixg(tmp_path, TID)

    removed = ixg.clear_partial_ixg(tmp_path, TID)
    assert set(removed) == {ixg.ixg_filename(n) for n in ixg.MODEL_NAMES}
    payload = _ixg_payload(seed=9)
    ixg.write_ixg(tmp_path, TID, payload, {"method": "ixg"})
    np.testing.assert_array_equal(ixg.load_ixg(tmp_path, TID)["random_s4"], payload["random_s4"])
    assert _hashes(tmp_path / TID, IG_FILES) == before


def test_write_refuses_target_without_ig_done(tmp_path):
    (tmp_path / TID).mkdir()
    with pytest.raises(FileNotFoundError):
        ixg.write_ixg(tmp_path, TID, _ixg_payload(), {})


# ── runner guards ─────────────────────────────────────────────────────────────

def _run(monkeypatch, cfg, args=("--dry-run",)):
    import run_15_ixg as R

    monkeypatch.setattr(R, "load_config", lambda path: cfg)
    monkeypatch.setattr(sys, "argv", ["run_15_ixg.py", *args])
    return R


def test_runner_refuses_rerun_config(monkeypatch):
    class Cfg:
        is_rerun = True

        @property
        def attributions_dir(self):
            raise AssertionError("loaded something before refusing")

    R = _run(monkeypatch, Cfg())
    monkeypatch.setattr(R, "laura_targets", lambda cfg: pytest.fail("targets read"))
    assert R.main() != 0


def test_runner_errors_on_target_without_ig_done(tmp_path, monkeypatch):
    cfg = SimpleNamespace(is_rerun=False, attributions_dir=tmp_path, output_root=tmp_path)
    R = _run(monkeypatch, cfg)
    t = Target(TID, "2020-08-27T12", 21619, 0.0, 0.0, "total_precipitation_6hr", ["laura"])
    monkeypatch.setattr(R, "laura_targets", lambda cfg: [t])
    monkeypatch.setattr(R, "target_list", lambda cfg: [])
    with pytest.raises(RuntimeError, match="no IG `done`"):
        R.main()
