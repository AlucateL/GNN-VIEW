"""Metrics that compare attribution tensors. Pure functions: no file I/O.

Tensors use the store layout `(2, 29040, 83)`: axis 0 the input step (0 = t-6h, 1 = t-12h),
axis 1 the grid node, axis 2 the state component in `_era5_column_names` order. Rankings are
166-row share vectors: t-6h components 0..82, then t-12h components 0..82.

Every metric compares absolute values, so a map and its sign-flipped copy are identical.
The identity entry (t-6h, target node, target component) is excluded from Spearman, Pearson
and top-k, and kept in the rankings and τ.

Methods:
- Spearman: Pearson correlation of `scipy.stats.rankdata(|x|, method="average")` ranks (ties
  get their average rank), accumulated in float64. One rankdata over 4.82M entries takes about
  a second. `compare_target` ranks each tensor once per mask and reuses the ranks across the
  21 comparisons; the public `spearman` ranks on each call.
- Pearson: float64 accumulation.
- Top-k: `np.argpartition` on the masked entries; ties at the k-th value are broken
  arbitrarily. Masked-out entries (the identity entry) are removed before the k are picked.
- τ: `scipy.stats.kendalltau` with its default variant (tau-b).
- Degenerate inputs (a constant tensor, a zero total) give NaN, never an error or a
  substitute value.
"""

from __future__ import annotations

import functools
import warnings
from itertools import combinations

import numpy as np
from scipy.stats import kendalltau, rankdata

N_STEPS = 2
N_NODES = 29040
N_COMPONENTS = 83
TENSOR_SHAPE = (N_STEPS, N_NODES, N_COMPONENTS)

EARTH_RADIUS_KM = 6371.0
N_SEEDS = 5
RANDOM_NAMES = tuple(f"random_s{s}" for s in range(N_SEEDS))
REQUIRED_TENSORS = ("trained",) + RANDOM_NAMES + ("input",)
METRICS = ("spearman", "pearson", "topk")
MODES = ("full", "crop")


# ── component names ───────────────────────────────────────────────────────────

@functools.lru_cache(maxsize=1)
def _column_names() -> tuple[str, ...]:
    from sanity_d import env_setup  # noqa: F401, PLC0415  (puts scripts/ on sys.path)
    from precompute_timeline import _era5_column_names  # noqa: PLC0415
    return tuple(_era5_column_names())


def component_index(name: str) -> int:
    """Column index of a state component name such as `temperature@925`."""
    names = _column_names()
    if name not in names:
        raise ValueError(f"unknown target_component {name!r}")
    return names.index(name)


# ── masks ─────────────────────────────────────────────────────────────────────

def identity_mask(target_node: int, target_component: str) -> np.ndarray:
    """Bool `(2, 29040, 83)`: True everywhere except (t-6h, target node, target component)."""
    if not 0 <= int(target_node) < N_NODES:
        raise ValueError(f"target_node {target_node} outside 0..{N_NODES - 1}")
    mask = np.ones(TENSOR_SHAPE, dtype=bool)
    mask[0, int(target_node), component_index(target_component)] = False
    return mask


def crop_node_mask(lat, lon, center_node: int, crop_km: float) -> np.ndarray:
    """Bool `(N,)`: nodes inside the square of side `crop_km` centred on `center_node`.

    The square lives in a local azimuthal-equidistant projection centred on the node, on a
    sphere of radius 6,371 km: keep |x| ≤ crop_km/2 and |y| ≤ crop_km/2.
    """
    phi = np.radians(np.asarray(lat, dtype=np.float64))
    lam = np.radians(np.asarray(lon, dtype=np.float64))
    phi0, lam0 = phi[center_node], lam[center_node]
    dlam = lam - lam0
    cos_c = np.clip(np.sin(phi0) * np.sin(phi) + np.cos(phi0) * np.cos(phi) * np.cos(dlam), -1.0, 1.0)
    c = np.arccos(cos_c)
    sin_c = np.sin(c)
    with np.errstate(divide="ignore", invalid="ignore"):
        # c / sin(c) → 1 at the centre; it diverges at the antipode, which is never inside.
        scale = np.where(c < 1e-12, 1.0, c / sin_c)
        x = EARTH_RADIUS_KM * scale * np.cos(phi) * np.sin(dlam)
        y = EARTH_RADIUS_KM * scale * (np.cos(phi0) * np.sin(phi) - np.sin(phi0) * np.cos(phi) * np.cos(dlam))
        half = crop_km / 2.0
        return (np.abs(x) <= half) & (np.abs(y) <= half)


def _entry_mask(a: np.ndarray, entry_mask) -> np.ndarray:
    if entry_mask is None:
        return np.ones(a.shape, dtype=bool)
    return np.broadcast_to(np.asarray(entry_mask, dtype=bool), a.shape)


def _masked_abs(a: np.ndarray, entry_mask) -> np.ndarray:
    a = np.asarray(a)
    return np.abs(a[_entry_mask(a, entry_mask)]).astype(np.float64, copy=False)


# ── correlations ──────────────────────────────────────────────────────────────

def _standardize(x: np.ndarray) -> np.ndarray | None:
    """Centred, unit-norm float64 copy of x, or None if x is constant (or empty)."""
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return None
    z = x - x.mean()
    norm = np.sqrt(np.dot(z, z))
    if not np.isfinite(norm) or norm == 0.0:
        return None
    return z / norm


def _corr(za: np.ndarray | None, zb: np.ndarray | None) -> float:
    if za is None or zb is None:
        return float("nan")
    return float(np.clip(np.dot(za, zb), -1.0, 1.0))


def _ranks(a: np.ndarray, entry_mask) -> np.ndarray:
    return rankdata(_masked_abs(a, entry_mask), method="average")


def spearman(a, b, entry_mask=None) -> float:
    """Spearman correlation of |a| and |b| over the entries where `entry_mask` is True."""
    return _corr(_standardize(_ranks(a, entry_mask)), _standardize(_ranks(b, entry_mask)))


def pearson(a, b, entry_mask=None) -> float:
    """Pearson correlation of |a| and |b| over the entries where `entry_mask` is True."""
    return _corr(_standardize(_masked_abs(a, entry_mask)), _standardize(_masked_abs(b, entry_mask)))


def _topk_indices(a, k: int, entry_mask) -> np.ndarray:
    v = _masked_abs(a, entry_mask)
    if not 0 < k <= v.size:
        raise ValueError(f"k = {k} outside 1..{v.size}")
    return np.argpartition(-v, k - 1)[:k]


def topk_overlap(a, b, k: int, entry_mask=None) -> float:
    """|top_k(|a|) ∩ top_k(|b|)| / k over the entries where `entry_mask` is True."""
    ia, ib = _topk_indices(a, k, entry_mask), _topk_indices(b, k, entry_mask)
    return np.intersect1d(ia, ib, assume_unique=True).size / k


def kendall_tau(rank_a, rank_b) -> float:
    """Kendall τ (tau-b) between two 166-row share vectors. NaN if either is constant or NaN."""
    rank_a, rank_b = np.asarray(rank_a, dtype=np.float64), np.asarray(rank_b, dtype=np.float64)
    if np.isnan(rank_a).any() or np.isnan(rank_b).any():
        return float("nan")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(kendalltau(rank_a, rank_b).statistic)


def per_slice_pearson(a, b, step: int, component: str, node_mask,
                      target_node: int, target_component: str) -> float:
    """Pearson on |a| and |b| over one (component, step) slice, restricted to `node_mask`,
    with the identity entry excluded."""
    ci = component_index(component)
    nodes = np.ones(N_NODES, dtype=bool) if node_mask is None else np.array(node_mask, dtype=bool)
    if step == 0 and ci == component_index(target_component):
        nodes[int(target_node)] = False
    sa = np.asarray(a)[step, :, ci]
    sb = np.asarray(b)[step, :, ci]
    return pearson(sa, sb, nodes)


# ── rankings and concentration ────────────────────────────────────────────────

def ranking_shares(tensor, node_mask=None) -> np.ndarray:
    """(166,) share of the total |value| per (step, component) row, summed over `node_mask`
    nodes (all if None). Identity entry kept. NaN if the total is zero."""
    t = np.abs(np.asarray(tensor))
    if node_mask is not None:
        t = t[:, np.asarray(node_mask, dtype=bool), :]
    sums = t.sum(axis=1, dtype=np.float64).reshape(-1)
    total = sums.sum()
    if not total > 0:
        return np.full(sums.shape, np.nan)
    return sums / total


def concentration(tensor, fractions=(0.5, 0.9)) -> dict:
    """{fraction: smallest number of entries whose |value| sum ≥ fraction × total}."""
    v = np.sort(np.abs(np.asarray(tensor, dtype=np.float64)).ravel())[::-1]
    cum = np.cumsum(v)
    total = cum[-1] if cum.size else 0.0
    out = {}
    for f in fractions:
        n = int(np.searchsorted(cum, f * total, side="left")) + 1 if total > 0 else 0
        out[f] = min(n, v.size)
    return out


# ── the 4 comparisons for one target ──────────────────────────────────────────

def _pairs():
    """(comparison, member, name_a, name_b) for the 21 comparisons of the design."""
    out = [("trained_vs_random", f"s{s}", "trained", f"random_s{s}") for s in range(N_SEEDS)]
    out += [("random_vs_random", f"s{i}-s{j}", f"random_s{i}", f"random_s{j}")
            for i, j in combinations(range(N_SEEDS), 2)]
    out += [("trained_vs_input", "", "trained", "input")]
    out += [("random_vs_input", f"s{s}", f"random_s{s}", "input") for s in range(N_SEEDS)]
    return out


def compare_target(tensors: dict, target_node: int, target_component: str, lat, lon,
                   metric: str, mode: str, crop_km: float, k: int) -> list[dict]:
    """Run the 4 comparisons for one target: the selected `metric` in `mode` (top-k is always
    full) plus τ in `mode`. Returns 21 + 21 records with fields
    comparison, member, metric, mode, k, value. Callers add `target_id`."""
    missing = [n for n in REQUIRED_TENSORS if n not in tensors]
    if missing:
        raise ValueError(f"tensors missing {missing}")
    if metric not in METRICS:
        raise ValueError(f"metric {metric!r} not in {METRICS}")
    if mode not in MODES:
        raise ValueError(f"mode {mode!r} not in {MODES}")
    for name in REQUIRED_TENSORS:
        if np.shape(tensors[name]) != TENSOR_SHAPE:
            raise ValueError(f"tensor {name!r}: shape {np.shape(tensors[name])}, expected {TENSOR_SHAPE}")

    ident = identity_mask(target_node, target_component)  # also validates the component
    crop = crop_node_mask(lat, lon, target_node, crop_km) if mode == "crop" else None

    metric_mode = "full" if metric == "topk" else mode
    entry = ident if metric_mode == "full" else ident & crop[None, :, None]

    # One pass per tensor, reused by every comparison it takes part in.
    if metric == "spearman":
        prep = {n: _standardize(_ranks(tensors[n], entry)) for n in REQUIRED_TENSORS}
        score = lambda x, y: _corr(prep[x], prep[y])  # noqa: E731
    elif metric == "pearson":
        prep = {n: _standardize(_masked_abs(tensors[n], entry)) for n in REQUIRED_TENSORS}
        score = lambda x, y: _corr(prep[x], prep[y])  # noqa: E731
    else:
        prep = {n: _topk_indices(tensors[n], k, entry) for n in REQUIRED_TENSORS}
        score = lambda x, y: np.intersect1d(prep[x], prep[y], assume_unique=True).size / k  # noqa: E731
    shares = {n: ranking_shares(tensors[n], crop) for n in REQUIRED_TENSORS}

    pairs = _pairs()
    records = [
        {"comparison": c, "member": m, "metric": metric, "mode": metric_mode,
         "k": int(k) if metric == "topk" else None, "value": score(a, b)}
        for c, m, a, b in pairs
    ]
    records += [
        {"comparison": c, "member": m, "metric": "tau", "mode": mode,
         "k": None, "value": kendall_tau(shares[a], shares[b])}
        for c, m, a, b in pairs
    ]
    return records
