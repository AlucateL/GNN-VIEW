"""Projected maps (task 17): view extent, equal aspect, target cell at the origin, no
artefacts at Laura, 80° S and 179° E, and agreement with the metric crop's frame.

The maps need figure3_builder's grid, coastline and colour map, so the module loads the
builder once (model on CPU, lazy ERA5 cache). Nothing is written to disk.
"""

import io

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from matplotlib.collections import LineCollection, PolyCollection  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402

from sanity_d import figures  # noqa: E402
from sanity_d import metrics as MX  # noqa: E402
from sanity_d import plot_common as P  # noqa: E402

TARGETS = {"laura": (31.5, -93.0), "80S": (-80.0, 30.0), "179E": (45.0, 179.0)}
W_IN, H_IN = 1.09, 0.72          # about a D1 map panel


@pytest.fixture(scope="module")
def f3():
    figures.reset()
    yield figures.builder()
    figures.reset()


def _node(f3, latlon):
    node = f3.node_index(latlon)
    return node, (float(f3.LAT[node]), float(f3.LON[node]))


def _draw(f3, latlon):
    node, ll = _node(f3, latlon)
    rng = np.random.default_rng(0)
    tensor = rng.standard_normal((2, len(f3.LAT), MX.N_COMPONENTS)).astype(np.float32)
    fig = plt.figure(figsize=(3.0, 2.0))
    ax = P.axes_at(fig, 0.5, 0.6, W_IN, H_IN)
    v = P.draw_map_panel(ax, tensor, 0, "temperature@925", node, ll, W_IN, H_IN, "title")
    return fig, ax, v


@pytest.mark.parametrize("where", TARGETS)
def test_projected_map(f3, where):
    fig, ax, v = _draw(f3, TARGETS[where])
    try:
        assert v > 0
        h_km = figures.opts["map_extent_km"]
        w_km = h_km * W_IN / H_IN
        x0, x1 = ax.get_xlim()
        y0, y1 = ax.get_ylim()
        assert x1 - x0 == pytest.approx(w_km) and y1 - y0 == pytest.approx(h_km)
        assert (x0 + x1) / 2 == pytest.approx(0, abs=1e-9)
        assert (y0 + y1) / 2 == pytest.approx(0, abs=1e-9)
        assert ax.get_aspect() == 1.0

        outline = [p for p in ax.patches if isinstance(p, Polygon)]
        assert len(outline) == 1
        xy = outline[0].get_xy()
        cx = (xy[:, 0].min() + xy[:, 0].max()) / 2
        cy = (xy[:, 1].min() + xy[:, 1].max()) / 2
        assert abs(cx) < 5 and abs(cy) < 5                     # km; the cell is ~167 km tall

        fig.savefig(io.BytesIO(), format="pdf")                # draws without error

        diag = np.hypot(w_km, h_km)
        cells = [c for c in ax.collections if isinstance(c, PolyCollection)]
        coast = [c for c in ax.collections if isinstance(c, LineCollection)]
        assert len(cells) == 1 and len(coast) == 1
        verts = [p.vertices for p in cells[0].get_paths()]
        verts += [np.asarray(s) for s in coast[0].get_segments()]
        assert verts and coast[0].get_segments()
        pts = np.concatenate(verts)
        assert np.all(np.isfinite(pts))
        assert np.all(np.abs(pts[:, 0]) <= w_km / 2 + diag)
        assert np.all(np.abs(pts[:, 1]) <= h_km / 2 + diag)
    finally:
        plt.close(fig)


@pytest.mark.parametrize("where", ["laura", "80S"])
def test_projection_matches_metric_crop(f3, where):
    node, ll = _node(f3, TARGETS[where])
    crop_km = figures.cfg["metrics"]["crop_km"]
    x, y, _ = P.project_aeqd(f3.LAT, f3.LON, ll)
    inside = (np.abs(x) <= crop_km / 2) & (np.abs(y) <= crop_km / 2)
    expected = MX.crop_node_mask(f3.LAT, f3.LON, node, crop_km)
    assert inside.sum() > 0
    np.testing.assert_array_equal(inside, expected)


@pytest.mark.parametrize("bad", [0, -100, "3600", True, None])
def test_map_extent_km_must_be_positive(bad):
    figures.reset()
    try:
        with pytest.raises(ValueError, match="map_extent_km"):
            figures.configure(map_extent_km=bad)
        assert figures.opts["map_extent_km"] == 3600
    finally:
        figures.reset()


# ── task 22: metric labels, title breaks and panel letters ───────────────────

@pytest.mark.parametrize("corr, want", [("pearson", "Pearson ρ"), ("spearman", "Spearman ρ"),
                                        ("topk", "Top-k overlap")])
def test_metric_ylabel_is_the_name_only(corr, want):
    assert P.metric_ylabel(corr) == want
    assert "(full)" not in want and "(crop)" not in want
    assert P.TAU_YLABEL == "Kendall τ"
    assert (P.RHO_TITLE, P.TAU_TITLE) == ("Attribution similarity", "Ranking agreement")


def test_letter_safe_title_only_adds_breaks(f3):
    assert P.letter_safe_title("IG attribution | trained", 3.0, 0) == "IG attribution | trained"
    got = P.letter_safe_title("Ranked input fields | random s3\nτ 0.41", 1.0, 5)
    assert got == "Ranked input fields\nrandom s3\nτ 0.41"          # task 23: "|" dropped
    assert P.letter_safe_title("Random IG, seed s4", 1.0, 3) == "Random IG,\nseed s4"
    got = P.letter_safe_title("Input fields ranked by magnitude", 1.0, 13)
    assert got.count("\n") == 1 and got.replace("\n", " ") == "Input fields ranked by magnitude"


def test_letters_in_reading_order(f3):
    fig = plt.figure(figsize=(4.0, 3.0))
    try:
        # drawn out of order: bottom-right, top-left, bottom-left, top-right
        rects = [(2.2, 0.3), (0.3, 1.7), (0.3, 0.3), (2.2, 1.7)]
        axes = [P.axes_at(fig, x, y, 1.5, 1.0) for x, y in rects]
        letters = P.draw_letters(fig, axes)
        assert [t.get_text() for t in letters] == ["(a)", "(b)", "(c)", "(d)"]
        owner = {t.get_text(): ax for ax in axes for t in ax.texts}
        assert [owner[c] for c in ("(a)", "(b)", "(c)", "(d)")] == [axes[1], axes[3], axes[2], axes[0]]
        assert all(t.get_fontweight() == "bold" for t in letters)
        assert not f3.PANEL_LETTERS                      # the override is put back
    finally:
        plt.close(fig)
