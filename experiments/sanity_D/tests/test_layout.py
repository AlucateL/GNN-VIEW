"""D1 and D2 panel geometry (task 18), in both ranking orientations, on the dev fixture.

The dev config's output root is moved to tmp_path: scan, set files and metrics are copied in,
the Laura metrics come from the main root (the dev root has none), and the attribution store
is linked read-only. Figures are written under tmp_path only.

Panels are found by the gid the renderers give them: "<kind>:r<row>:c<col>" for metric, map
and ranking axes ("c1-c2" for a D2 metric panel that spans two columns), "cbar" for colorbars,
"step_legend", "header" (D1) and "rowtitle" (D2) for the texts the legend must clear.
D1 has no figure-level step legend (task 22): one framed key sits in every ranking panel
("step_legend_panel"). Task 22 also checks titles, y-labels and the panel letters here.
"""

import os
import re
import shutil
from pathlib import Path

import matplotlib
import numpy as np
import pytest

from sanity_d import figures, sec_d1, sec_d2_d3
from sanity_d import plot_common as P

DEV = "experiments/sanity_D/config_dev.yaml"
MAIN = "experiments/sanity_D/config.yaml"
TOL_IN = 0.01
TOL_W = 0.005

matplotlib.use("Agg")


@pytest.fixture(autouse=True)
def _reset():
    figures.reset()
    yield
    figures.reset()


@pytest.fixture
def root(tmp_path):
    laura = figures.cfg.metrics_dir / "laura_metrics.csv"          # main root
    figures.configure(config=DEV)
    cfg = figures.cfg
    dev = Path(cfg.output_root)
    if not (dev / "attributions").is_dir() or not laura.is_file():
        pytest.skip("dev fixture or Laura metrics not built")
    cfg.as_dict()["output_root"] = tmp_path
    for d in ("scan", "targets", "metrics"):
        shutil.copytree(dev / d, tmp_path / d)
    shutil.copy(laura, tmp_path / "metrics")
    os.symlink((dev / "attributions").resolve(), tmp_path / "attributions")
    return cfg


def _boxes(fig):
    """{gid: bbox in inches} of the tagged axes, plus the list of colorbar boxes."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    axes, cbars = {}, []
    for ax in fig.axes:
        gid = ax.get_gid()
        b = ax.get_position().transformed(fig.transFigure)
        b = b.transformed(fig.dpi_scale_trans.inverted())
        if gid == "cbar":
            cbars.append(b)
        elif gid:
            axes[gid] = b
    return axes, cbars, r


def _parse(gid):
    kind, row, cols = re.fullmatch(r"(\w+):r(\d):(c\d(?:-c\d)?)", gid).groups()
    cols = [int(c) for c in re.findall(r"\d", cols)]
    return kind, int(row), cols


def _inches(fig, bbox):
    return bbox.transformed(fig.dpi_scale_trans.inverted())


def _check(fig, spans_d2: bool):
    """Panel geometry; the step legend is checked by the D1 / D2 tests themselves."""
    axes, cbars, renderer = _boxes(fig)
    parsed = {g: _parse(g) for g in axes}

    # column extents from the single-column panels
    cols: dict = {}
    for g, (kind, row, cs) in parsed.items():
        if len(cs) == 1:
            cols.setdefault(cs[0], []).append(axes[g])
    assert sorted(cols) == [1, 2, 3, 4]
    for c, boxes in cols.items():
        for b in boxes:
            assert abs(b.x0 - boxes[0].x0) < TOL_IN, f"c{c}: left edges differ"
            assert abs(b.x1 - boxes[0].x1) < TOL_IN, f"c{c}: right edges differ"
    widths = [cols[c][0].width for c in (1, 2, 3, 4)]
    assert max(widths) - min(widths) <= TOL_W * max(widths), f"column widths {widths}"

    # each figure row: every ranking has the map's top and bottom
    rows = {row for kind, row, _ in parsed.values() if kind == "map"}
    for row in rows:
        maps = [axes[g] for g, (k, r, _) in parsed.items() if k == "map" and r == row]
        ranks = [axes[g] for g, (k, r, _) in parsed.items() if k == "rank" and r == row]
        assert ranks
        for b in ranks:
            assert abs(b.y0 - maps[0].y0) < TOL_IN and abs(b.y1 - maps[0].y1) < TOL_IN

    if spans_d2:
        for g, (kind, row, cs) in parsed.items():
            if kind == "metric":
                lo, hi = cs
                assert abs(axes[g].x0 - cols[lo][0].x0) < TOL_IN
                assert abs(axes[g].x1 - cols[hi][0].x1) < TOL_IN

    # ranking row labels clear every colorbar and stay inside the figure
    fw, fh = fig.get_size_inches()
    for ax in fig.axes:
        gid = ax.get_gid() or ""
        if not gid.startswith("rank:"):
            continue
        (x0, x1), (y0, y1) = sorted(ax.get_xlim()), sorted(ax.get_ylim())
        labels = ([(t, t.get_position()[0], x0, x1) for t in ax.get_xticklabels()]
                  + [(t, t.get_position()[1], y0, y1) for t in ax.get_yticklabels()])
        for t, pos, lo, hi in labels:
            # a tick outside the view interval is never drawn
            if not t.get_text() or not t.get_visible() or not lo - 1e-9 <= pos <= hi + 1e-9:
                continue
            b = _inches(fig, t.get_window_extent(renderer))
            assert b.x0 >= -1e-6 and b.y0 >= -1e-6 and b.x1 <= fw + 1e-6 and b.y1 <= fh + 1e-6, \
                f"{gid}: label {t.get_text()!r} outside the figure"
            for cb in cbars:
                assert not b.overlaps(cb), f"{gid}: label {t.get_text()!r} on a colorbar"



def _check_figure_step_legend(fig):
    """D2: one step legend outside every axes, clear of the header / row-title texts."""
    axes, cbars, renderer = _boxes(fig)
    legs = [a for a in fig.legends if a.get_gid() == "step_legend"]
    assert len(legs) == 1
    lb = _inches(fig, legs[0].get_window_extent(renderer))
    for b in [*axes.values(), *cbars]:
        assert not lb.overlaps(b), "step legend overlaps an axes"
    texts = [t for t in fig.texts if t.get_gid() in ("header", "rowtitle")]
    assert texts
    for t in texts:
        assert not lb.overlaps(_inches(fig, t.get_window_extent(renderer))), \
            f"step legend overlaps {t.get_text()[:30]!r}"
    assert not any(ax.get_legend() for ax in fig.axes), "an in-axes legend is drawn"


def _letters(fig):
    """[(letter text, its axes)] in letter order."""
    out = [(t.get_text(), ax) for ax in fig.axes for t in ax.texts if t.get_gid() == "panel_letter"]
    return sorted(out, key=lambda x: x[0])


def check_letters(fig, n):
    """n letters (a)…, one per lettered axes, in reading order of the axes positions: rows by
    top edge from the top, left to right within a row."""
    got = _letters(fig)
    assert [t for t, _ in got] == [f"({c})" for c in "abcdefghijklmnopqrstuvwxyz"[:n]]
    assert len({id(ax) for _, ax in got}) == n
    fh = fig.get_size_inches()[1]
    keys = [(-round(ax.get_position().y1 * fh, 2), ax.get_position().x0) for _, ax in got]
    assert keys == sorted(keys)
    for t in (t for ax in fig.axes for t in ax.texts if t.get_gid() == "panel_letter"):
        assert t.get_fontweight() == "bold"


def _titles_clear_letters(fig):
    """Every line of a lettered panel's title clears its letter horizontally: the lines are
    centred on the title's own position and stack straight over the letter."""
    from matplotlib.text import Text  # noqa: PLC0415

    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    for ax in fig.axes:
        for t in (t for t in ax.texts if t.get_gid() == "panel_letter"):
            lb = t.get_window_extent(r)
            tb = ax.title.get_window_extent(r)
            xc = (tb.x0 + tb.x1) / 2
            for line in ax.get_title().split("\n"):
                probe = Text(0, 0, line, fontproperties=ax.title.get_fontproperties(), figure=fig)
                w = probe.get_window_extent(r).width
                assert lb.x1 < xc - w / 2, f"letter {t.get_text()} on title line {line!r}"


def _titles_no_bar_ends(fig):
    """Task 23: a title line never starts or ends with "|"; a break at " | " drops the bar."""
    for ax in fig.axes:
        for line in ax.get_title().split("\n"):
            assert not line.strip().startswith("|") and not line.strip().endswith("|"), line


def _check_main_title(title: str, design: str) -> None:
    """The title's lines (minus a ρ/τ line) are the design string, broken at " | " with the
    bar dropped, or, without a bar, at a word."""
    lines = [ln for ln in title.split("\n") if not ln.startswith(("ρ ", "τ "))]
    if " | " in design and len(lines) > 1:
        assert lines == design.split(" | "), (title, design)
    elif " | " in design:
        assert lines == [design]
    else:
        assert " ".join(lines) == design, (title, design)


def test_d1_title_breaks_drop_the_bar(root):
    fig = sec_d1.render_d1()
    _titles_no_bar_ends(fig)
    by_gid = {ax.get_gid(): ax for ax in fig.axes}
    seeds = {}
    for c in (1, 3):                       # the random seed shown, from the row-3 ranking title
        lines = by_gid[f"rank:r3:c{c + 1}"].get_title().split("\n")
        seeds[c] = next(ln for ln in lines if ln.startswith("random ")).split()[-1]
    for row, (map_t, rank_t, _) in enumerate(sec_d1.ROW_LABELS):
        for c in (1, 3):
            _check_main_title(by_gid[f"map:r{row + 2}:c{c}"].get_title(),
                              map_t.format(seed=seeds[c]))
            _check_main_title(by_gid[f"rank:r{row + 2}:c{c + 1}"].get_title(),
                              rank_t.format(seed=seeds[c]))
    _titles_clear_letters(fig)


def test_d2_title_breaks_drop_the_bar(root):
    fig = sec_d2_d3.render_d2_rand()
    _titles_no_bar_ends(fig)
    for ax in fig.axes:
        gid = ax.get_gid() or ""
        if gid.startswith("rank:"):
            lines = ax.get_title().split("\n")
            _check_main_title(ax.get_title(), "Ranked input fields | " + " ".join(lines[1:])
                              if len(lines) > 1 else lines[0])
            assert lines[0] == "Ranked input fields"
    _titles_clear_letters(fig)


def _metric_axes(fig):
    return {ax.get_gid(): ax for ax in fig.axes if (ax.get_gid() or "").startswith("metric:")}


@pytest.mark.parametrize("orient", ["vertical", "horizontal"])
def test_d1_geometry(root, orient):
    figures.configure(rank_orient=orient)
    fig = sec_d1.render_d1()
    assert fig is not None
    _check(fig, spans_d2=False)
    assert not fig.legends, "D1 has no figure-level step legend"
    check_letters(fig, 16)
    if orient == "vertical":         # the rendered layout; the horizontal option is too tight
        _titles_clear_letters(fig)


def test_d1_labels_and_legends(root):
    fig = sec_d1.render_d1()
    metric = _metric_axes(fig)
    assert sorted(metric) == [f"metric:r1:c{c}" for c in (1, 2, 3, 4)]
    corr = figures.opts["corr"]
    for gid, ax in metric.items():
        rho = gid[-1] in "13"
        assert ax.get_title() == (P.RHO_TITLE if rho else P.TAU_TITLE)
        assert ax.get_ylabel() == (P.metric_ylabel(corr) if rho else "Kendall τ")
        assert "(full)" not in ax.get_ylabel() and "(crop)" not in ax.get_ylabel()
        lo, hi = ax.get_ylim()
        bars = [b.get_height() for b in ax.patches]
        if min(bars) >= 0 and lo == 0:
            assert (lo, hi) == (0, 1)
            assert not [ln for ln in ax.get_lines() if ln.get_gid() == "zero_line"]
        else:
            assert lo < 0
    legs = {}
    for ax in fig.axes:
        leg = ax.get_legend()
        if leg is not None:
            assert leg.get_gid() == "step_legend_panel"
            legs[ax.get_gid()] = (leg, ax)
    assert sorted(legs) == sorted(f"rank:r{r}:c{c}" for r in (2, 3, 4) for c in (2, 4))
    fig.canvas.draw()
    rnd = fig.canvas.get_renderer()
    for gid, (leg, ax) in legs.items():
        assert leg._ncols == 1 and leg.get_frame_on()
        assert [t.get_text() for t in leg.get_texts()] == ["t−12h", "t−6h"]
        lb, ab = leg.get_window_extent(rnd), ax.get_window_extent(rnd)
        assert lb.x1 > (ab.x0 + ab.x1) / 2                                # right half
        upper = (lb.y0 + lb.y1) / 2 > (ab.y0 + ab.y1) / 2
        assert upper == (gid[6] in "23"), gid                             # rows 2–3 up, 4 down
    for gid, ax in ((g, a) for a in fig.axes if (g := a.get_gid() or "").startswith("rank:")):
        want = P.INPUT_RANK_YLABEL if gid.startswith("rank:r4") else P.RANK_YLABEL
        assert ax.get_ylabel() == want == ("share of total |x| (%)" if gid.startswith("rank:r4")
                                           else "attribution share (%)")


def test_d1_ylim_from_zero():
    assert P.metric_ylim([0.1, 0.5, np.nan], floor=P.D1_METRIC_AXIS_LO) == (0.0, 1.0, False)
    assert P.metric_ylim([0.0], floor=0.0) == (0.0, 1.0, False)
    assert P.metric_ylim([-0.03, 0.4], floor=0.0) == (-0.1, 1.0, True)
    assert P.metric_ylim([-0.1]) == (-0.2, 1.0, False)               # D2 unchanged


@pytest.mark.parametrize("orient", ["vertical", "horizontal"])
def test_d2_geometry(root, orient):
    figures.configure(rank_orient=orient)
    fig = sec_d2_d3.render_d2_rand()
    assert fig is not None
    _check(fig, spans_d2=True)
    _check_figure_step_legend(fig)
    check_letters(fig, 10)
    if orient == "vertical":         # the rendered layout; the horizontal option is too tight
        _titles_clear_letters(fig)


def test_d2_row1_labels(root):
    fig = sec_d2_d3.render_d2_rand()
    metric = _metric_axes(fig)
    corr = figures.opts["corr"]
    rho, tau = metric["metric:r1:c1-c2"], metric["metric:r1:c3-c4"]
    n = int(rho.get_title().split("| ")[1].split()[0])
    assert n > 0
    assert rho.get_title() == f"Attribution similarity | {n} random points"
    assert tau.get_title() == f"Ranking agreement | {n} random points"
    assert rho.get_ylabel() == P.metric_ylabel(corr) and tau.get_ylabel() == "Kendall τ"
    assert sec_d2_d3.points_suffix("S2", 50) == "| 50 worst points"
    assert sec_d2_d3.points_suffix("S1", 7) == "| 7 worst points"
