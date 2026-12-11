"""Tests for sanity_d.metrics (task 04)."""

import time

import numpy as np
import pytest
from scipy.stats import spearmanr

from sanity_d import metrics as M

LAURA_NODE = 21619
T925 = "temperature@925"
PRECIP = "total_precipitation_6hr"


@pytest.fixture(scope="module")
def grid():
    import sanity_d.env_setup  # noqa: F401
    from services.inference import load_grid
    g = load_grid()
    return g["lat"], g["lon"]


def _tensor(seed):
    """Full-size heavy-tailed signed tensor, float32."""
    rng = np.random.default_rng(seed)
    mag = rng.lognormal(mean=0.0, sigma=2.0, size=M.TENSOR_SHAPE)
    return (mag * rng.choice([-1.0, 1.0], size=M.TENSOR_SHAPE)).astype(np.float32)


@pytest.fixture(scope="module")
def pair():
    return _tensor(0), _tensor(1)


# ── crop ──────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("node, lat, lon, expected", [
    (21619, 31.5, -93.0, 167),
    (60, 0.0, 0.0, 137),
    (14580, 0.0, -180.0, 137),
    (947, 60.0, 10.5, 291),
    (14550, -45.0, -180.0, 201),
    (7270, -75.0, 90.0, 581),
])
def test_crop_node_counts(grid, node, lat, lon, expected):
    glat, glon = grid
    assert glat[node] == pytest.approx(lat) and glon[node] == pytest.approx(lon)
    mask = M.crop_node_mask(glat, glon, node, 2000)
    assert mask.shape == (M.N_NODES,) and mask.dtype == bool
    assert mask[node]
    assert mask.sum() == expected


def test_crop_works_at_pole(grid):
    glat, glon = grid
    pole = int(np.argmax(glat))
    mask = M.crop_node_mask(glat, glon, pole, 2000)
    assert mask[pole] and 0 < mask.sum() < M.N_NODES


# ── sign flip and identity entry ──────────────────────────────────────────────

def test_sign_flip_is_identical(pair, grid):
    a, _ = pair
    b = -a
    ident = M.identity_mask(LAURA_NODE, T925)
    assert M.spearman(a, b, ident) == pytest.approx(1.0)
    assert M.pearson(a, b, ident) == pytest.approx(1.0)
    assert M.topk_overlap(a, b, 1000, ident) == 1.0
    assert M.kendall_tau(M.ranking_shares(a), M.ranking_shares(b)) == pytest.approx(1.0)
    crop = M.crop_node_mask(*grid, LAURA_NODE, 2000)
    assert M.kendall_tau(M.ranking_shares(a, crop), M.ranking_shares(b, crop)) == pytest.approx(1.0)


def test_identity_entry_changes_only_rankings(pair, grid):
    a, c = pair
    ci = M.component_index(T925)
    b = a.copy()
    b[0, LAURA_NODE, ci] = 1e9  # dominates every row total
    ident = M.identity_mask(LAURA_NODE, T925)
    crop = M.crop_node_mask(*grid, LAURA_NODE, 2000)
    ident_crop = ident & crop[None, :, None]

    for fn, mask in [(M.spearman, ident), (M.spearman, ident_crop),
                     (M.pearson, ident), (M.pearson, ident_crop)]:
        assert fn(a, c, mask) == fn(b, c, mask)
    assert M.topk_overlap(a, c, 1000, ident) == M.topk_overlap(b, c, 1000, ident)

    assert not np.allclose(M.ranking_shares(a), M.ranking_shares(b))
    assert M.kendall_tau(M.ranking_shares(a), M.ranking_shares(c)) != \
        M.kendall_tau(M.ranking_shares(b), M.ranking_shares(c))
    assert M.kendall_tau(M.ranking_shares(a, crop), M.ranking_shares(c, crop)) != \
        M.kendall_tau(M.ranking_shares(b, crop), M.ranking_shares(c, crop))


def test_identity_mask_layout():
    mask = M.identity_mask(LAURA_NODE, PRECIP)
    assert mask.shape == M.TENSOR_SHAPE
    assert (~mask).sum() == 1
    assert not mask[0, LAURA_NODE, M.component_index(PRECIP)]
    assert M.component_index(T925) == 37 and M.component_index(PRECIP) == 82
    with pytest.raises(ValueError):
        M.identity_mask(LAURA_NODE, "no_such_component")


# ── agreement with reference implementations ─────────────────────────────────

def test_spearman_matches_scipy():
    rng = np.random.default_rng(3)
    a = rng.integers(-5, 6, size=(2, 50, 4)).astype(np.float32)  # many ties
    b = a + rng.normal(scale=2.0, size=a.shape).astype(np.float32)
    mask = rng.random(a.shape) > 0.2
    expected = spearmanr(np.abs(a[mask]), np.abs(b[mask])).statistic
    assert M.spearman(a, b, mask) == pytest.approx(expected, abs=1e-12)
    assert M.spearman(a, b) == pytest.approx(spearmanr(np.abs(a).ravel(), np.abs(b).ravel()).statistic, abs=1e-12)


def test_pearson_matches_corrcoef():
    rng = np.random.default_rng(4)
    a = rng.normal(size=(2, 50, 4))
    b = a + rng.normal(size=a.shape)
    mask = rng.random(a.shape) > 0.2
    expected = np.corrcoef(np.abs(a[mask]), np.abs(b[mask]))[0, 1]
    assert M.pearson(a, b, mask) == pytest.approx(expected, abs=1e-12)


def test_topk_overlap_small():
    a = np.array([10.0, -9, 8, 1, 0, 0])
    b = np.array([10.0, 1, 0, -9, 8, 0])
    assert M.topk_overlap(a, b, 3) == pytest.approx(1 / 3)
    assert M.topk_overlap(a, b, 1) == 1.0
    # Masking out the shared largest entry removes it before the top k are picked:
    # the top 1 is then 9 at index 1 in a, 9 at index 3 in b.
    mask = np.array([False, True, True, True, True, True])
    assert M.topk_overlap(a, b, 1, mask) == 0.0
    assert M.topk_overlap(a, b, 2, mask) == 0.0
    assert M.topk_overlap(a, b, 5, mask) == 1.0


def test_spearman_full_size_is_fast(pair):
    a, b = pair
    ident = M.identity_mask(LAURA_NODE, T925)
    t0 = time.perf_counter()
    M.spearman(a, b, ident)
    assert time.perf_counter() - t0 < 20.0


# ── degenerate inputs ─────────────────────────────────────────────────────────

def test_degenerate_inputs_give_nan():
    z = np.zeros(M.TENSOR_SHAPE, dtype=np.float32)
    a = _tensor(5)
    assert np.isnan(M.spearman(a, z))
    assert np.isnan(M.pearson(z, a))
    assert np.isnan(M.ranking_shares(z)).all()
    assert np.isnan(M.kendall_tau(M.ranking_shares(z), M.ranking_shares(a)))
    assert np.isnan(M.kendall_tau(np.ones(166), M.ranking_shares(a)))


# ── rankings, per-slice, concentration ────────────────────────────────────────

def test_ranking_shares_layout():
    t = np.zeros(M.TENSOR_SHAPE, dtype=np.float32)
    t[0, 10, 5] = -3.0   # t-6h, component 5  → row 5
    t[1, 20, 7] = 1.0    # t-12h, component 7 → row 83 + 7
    s = M.ranking_shares(t)
    assert s.shape == (166,)
    assert s[5] == pytest.approx(0.75) and s[83 + 7] == pytest.approx(0.25)
    node_mask = np.zeros(M.N_NODES, dtype=bool)
    node_mask[20] = True
    assert M.ranking_shares(t, node_mask)[83 + 7] == pytest.approx(1.0)


def test_per_slice_pearson_excludes_identity(pair, grid):
    a, c = pair
    ci = M.component_index(T925)
    b = a.copy()
    b[0, LAURA_NODE, ci] = 1e9
    crop = M.crop_node_mask(*grid, LAURA_NODE, 2000)
    args = (0, T925, crop, LAURA_NODE, T925)
    assert M.per_slice_pearson(a, c, *args) == M.per_slice_pearson(b, c, *args)
    nodes = crop.copy()
    nodes[LAURA_NODE] = False
    assert M.per_slice_pearson(a, c, *args) == pytest.approx(M.pearson(a[0, :, ci], c[0, :, ci], nodes))
    # Other slices keep the target node.
    assert M.per_slice_pearson(a, c, 1, T925, crop, LAURA_NODE, T925) == \
        pytest.approx(M.pearson(a[1, :, ci], c[1, :, ci], crop))


def test_concentration_known_vector():
    v = np.array([1.0, -4.0, 2.0, 3.0, 0.0])  # sorted |v|: 4, 3, 2, 1, 0; total 10
    assert M.concentration(v) == {0.5: 2, 0.9: 3}
    assert M.concentration(v, fractions=(0.4, 1.0)) == {0.4: 1, 1.0: 4}


# ── compare_target ────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def tensors():
    base = _tensor(10)
    out = {"trained": base, "input": _tensor(11)}
    for s in range(5):
        out[f"random_s{s}"] = (0.5 * base + _tensor(20 + s)).astype(np.float32)
    return out


@pytest.mark.parametrize("metric, mode", [
    ("spearman", "full"), ("spearman", "crop"), ("pearson", "crop"), ("topk", "crop"),
])
def test_compare_target_records(tensors, grid, metric, mode):
    recs = M.compare_target(tensors, LAURA_NODE, PRECIP, *grid, metric=metric, mode=mode,
                            crop_km=2000, k=1000)
    assert len(recs) == 42
    for m in (metric, "tau"):
        sub = [r for r in recs if r["metric"] == m]
        assert len(sub) == 21
        counts = {c: sum(r["comparison"] == c for r in sub)
                  for c in ("trained_vs_random", "random_vs_random", "trained_vs_input", "random_vs_input")}
        assert counts == {"trained_vs_random": 5, "random_vs_random": 10,
                          "trained_vs_input": 1, "random_vs_input": 5}
    for r in recs:
        assert set(r) == {"comparison", "member", "metric", "mode", "k", "value"}
        assert isinstance(r["value"], float) and np.isfinite(r["value"])
        assert r["k"] == (1000 if r["metric"] == "topk" else None)
        if r["metric"] == "topk":
            assert r["mode"] == "full"
        else:
            assert r["mode"] == mode
    members = [r["member"] for r in recs if r["metric"] == "tau"]
    assert members[:5] == ["s0", "s1", "s2", "s3", "s4"]
    assert members[5:15] == ["s0-s1", "s0-s2", "s0-s3", "s0-s4", "s1-s2",
                             "s1-s3", "s1-s4", "s2-s3", "s2-s4", "s3-s4"]
    assert members[15] == ""


def test_compare_target_matches_public_functions(tensors, grid):
    crop = M.crop_node_mask(*grid, LAURA_NODE, 2000)
    entry = M.identity_mask(LAURA_NODE, PRECIP) & crop[None, :, None]
    recs = M.compare_target(tensors, LAURA_NODE, PRECIP, *grid, metric="spearman", mode="crop",
                            crop_km=2000, k=1000)
    r = next(r for r in recs if r["metric"] == "spearman" and r["member"] == "s1-s3")
    assert r["value"] == pytest.approx(M.spearman(tensors["random_s1"], tensors["random_s3"], entry), abs=1e-12)
    t = next(r for r in recs if r["metric"] == "tau" and r["comparison"] == "trained_vs_input")
    assert t["value"] == pytest.approx(M.kendall_tau(M.ranking_shares(tensors["trained"], crop),
                                                     M.ranking_shares(tensors["input"], crop)))


def test_compare_target_validation(tensors, grid):
    kw = dict(lat=grid[0], lon=grid[1], crop_km=2000, k=1000)
    with pytest.raises(ValueError, match="missing"):
        M.compare_target({k: v for k, v in tensors.items() if k != "random_s2"},
                         LAURA_NODE, PRECIP, metric="pearson", mode="full", **kw)
    with pytest.raises(ValueError, match="metric"):
        M.compare_target(tensors, LAURA_NODE, PRECIP, metric="kendall", mode="full", **kw)
    with pytest.raises(ValueError, match="mode"):
        M.compare_target(tensors, LAURA_NODE, PRECIP, metric="pearson", mode="half", **kw)
    with pytest.raises(ValueError, match="target_component"):
        M.compare_target(tensors, LAURA_NODE, "precip", metric="pearson", mode="full", **kw)
