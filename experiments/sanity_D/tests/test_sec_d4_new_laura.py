"""D4_new_laura section (task 28): per-target bands and AOPC, faithfulness correlation,
the three figure versions, summary file, waiting and errors.

Each render test points the dev config at its own tmp_path output root and writes synthetic
Laura curves and fields files there. The Laura targets, their tensors and Fig. 3's shares are
synthetic too, so nothing under `_dev/` or the main root is read or touched.
"""

import re

import numpy as np
import pytest
from matplotlib.transforms import Bbox

from sanity_d import figures, sec_d4_new as SN, sec_d4_new_laura as S
from sanity_d import perturbation as PT
from sanity_d import store
from sanity_d import targets as TG

DEV = "experiments/sanity_D/config_dev.yaml"
KS = [5, 50, 500, 5000, 50000, 500000]
FKS = [1, 2, 5, 10, 20, 50, 100]
NODE = 100
COMPONENTS = ("temperature@925", "total_precipitation_6hr")
FIELD_LABEL = re.compile(r"^[a-z0-9_]+(@\d+)?,[ \n]t−(6|12)h$")   # \n: broken to fit the panel


@pytest.fixture(autouse=True)
def _reset():
    figures.reset()
    yield
    figures.reset()


def _targets():
    return [TG.Target(store.make_target_id("2020-08-27T12", NODE, c), "2020-08-27T12", NODE,
                      31.5, -93.0, c, [TG.LAURA]) for c in COMPONENTS]


def _tensors(tid):
    """Random tensors whose identity entry dominates its row, so the identity-excluded shares
    and the rankings.npz-style shares disagree."""
    t = next(t for t in _targets() if t.target_id == tid)
    rng = np.random.default_rng(PT.target_hash(tid))
    out = {k: rng.random(store.TENSOR_SHAPE) for k in ("trained", "input")}
    out["trained"].reshape(-1)[PT.identity_flat(t.node, t.component)] = 1e5
    return out


def _with_identity(tensor):
    a = np.abs(tensor)
    return a.sum(axis=1).reshape(-1) / a.sum()


@pytest.fixture
def root(tmp_path, monkeypatch):
    figures.configure(config=DEV)
    cfg = figures.cfg
    cfg.as_dict()["output_root"] = tmp_path
    monkeypatch.setattr(TG, "laura_targets", lambda cfg: _targets())
    monkeypatch.setattr(S, "_load_tensors", lambda cfg, tid: _tensors(tid))
    monkeypatch.setattr(S, "_load_fig3_shares", lambda cfg, tid: _with_identity(_tensors(tid)["trained"]))
    return cfg


def _curve_rows(tid, scale=1.0):
    rows = [dict(target_id=tid, condition="trained_ig", draw="", k=k, change=scale * (j + 2),
                 device="cpu") for j, k in enumerate(KS)]
    for j, k in enumerate(KS):
        rows += [dict(target_id=tid, condition="random_entries", draw=d, k=k,
                      change=scale * (j + 1) * (d + 1) / 10, device="cpu") for d in range(3)]
    rows.append(dict(target_id=tid, condition="all", draw="", k="all", change=scale * 1000,
                     device="cpu"))
    return rows


def _input_rows(tid, scale=1.0):
    """The Step 7e Laura file's rows for one target: input_entries per finite k, then all_check."""
    return ([dict(target_id=tid, condition="input_entries", draw="", k=k,
                  change=scale * (j + 1.5) / 2, device="mps") for j, k in enumerate(KS)]
            + [dict(target_id=tid, condition="all_check", draw="", k="all", change=scale * 1000,
                    device="mps")])


def _field_rows(tid, singles, scale=1.0):
    rows = []
    for cond, base in (("field_trained", 3), ("field_input", 2)):
        rows += [dict(target_id=tid, condition=cond, draw="", k=k, change=scale * (base + j),
                      device="cpu") for j, k in enumerate(FKS)]
    for j, k in enumerate(FKS):
        rows += [dict(target_id=tid, condition="field_random", draw=d, k=k,
                      change=scale * (j + 1) * (d + 2) / 4, device="cpu") for d in range(3)]
    rows.append(dict(target_id=tid, condition="field_all", draw="", k=PT.N_FIELDS,
                     change=scale * 1000, device="cpu"))
    rows += [dict(target_id=tid, condition="single_field", draw="", k=r, change=float(v),
                  device="cpu") for r, v in enumerate(singles)]
    return rows


def _shares(t, key="trained"):
    return PT.field_shares(_tensors(t.target_id)[key], PT.identity_flat(t.node, t.component))


def _write(cfg, singles=None):
    """Both Laura files. By default the single-field changes are the identity-excluded trained
    shares plus a little structure, so trained IG correlates strongly."""
    for i, t in enumerate(_targets()):
        PT.append_rows(PT.laura_curves_path(cfg), _curve_rows(t.target_id, 1 + i))
        PT.append_rows(SN.input_entries_path(cfg, laura=True), _input_rows(t.target_id, 1 + i))
        s = _shares(t) + .001 * (np.arange(PT.N_FIELDS) % 7) if singles is None else singles(t)
        PT.append_rows(PT.laura_fields_path(cfg), _field_rows(t.target_id, s, 1 + i))


def _notes(cfg, version):
    name = figures.paper_name(f"D4_new_laura_{version}", "perturbation")
    return (cfg.figures_dir / "perturbation" / f"{name}_caption_notes.txt").read_text()


def _letters(fig):
    return [t.get_text() for ax in fig.axes for t in ax.texts if t.get_gid() == "panel_letter"]


# ── band and AOPC ─────────────────────────────────────────────────────────────

def test_random_line_is_draw_mean_and_band_is_draw_min_max(root):
    _write(root)
    figs = S.render_d4_new_laura()
    want = np.array([[(j + 1) * (d + 1) / 10 for j in range(len(KS))] for d in range(3)])
    ax = figs["bar"].axes[0]
    line = next(ln for ln in ax.get_lines() if ln.get_gid() == "random_entries")
    assert np.allclose(line.get_ydata()[1:-1], want.mean(axis=0))
    assert line.get_ydata()[0] == 0                           # k = 0 drawn at 0
    band = next(c for c in ax.collections if c.get_gid() == "band_random_entries")
    verts = band.get_paths()[0].vertices[:, 1]
    for j in range(len(KS)):
        assert np.isclose(want[:, j].min(), verts).any() and np.isclose(want[:, j].max(), verts).any()
    # the ranked orders get no band
    assert not [c for c in ax.collections if c.get_gid() == "band_trained_ig"]


def test_input_entries_line_one_line_no_band(root):
    """Task 46: every single-entry panel (columns 1 and 3) has 3 lines, the input-magnitude one
    the target's own values from laura_input_curves.csv, with no band."""
    _write(root)
    figs = S.render_d4_new_laura()
    for fig in figs.values():
        for i, c in enumerate((0, 2)):
            ax = fig.axes[c]
            gids = {ln.get_gid() for ln in ax.get_lines()} & set(SN.KEY_ORDER)
            assert gids == {"trained_ig", "input_entries", "random_entries"}
            line = next(ln for ln in ax.get_lines() if ln.get_gid() == "input_entries")
            assert line.get_color() == S.INPUT_COLOUR
            want = [(1 + i) * (j + 1.5) / 2 for j in range(len(KS))]
            assert np.allclose(line.get_ydata(), [0, *want, (1 + i) * 1000])
            assert not [c for c in ax.collections if c.get_gid() == "band_input_entries"]
            texts = [t.get_text() for t in ax.get_legend().get_texts()]
            assert texts[1] == f"AOPC {S._fmt2(np.mean(want))}σ"
    s = S.summary_path().read_text()
    assert s.count("single entries, input magnitude") == 2
    assert "laura_input_curves.csv (single-entry deletion: input_entries, Step 7e" in s


def test_legend_random_aopc_is_mean_of_per_draw_aopcs_and_summary_min_max(root):
    _write(root)
    figs = S.render_d4_new_laura()
    per_draw = np.array([np.mean([(j + 1) * (d + 1) / 10 for j in range(len(KS))]) for d in range(3)])
    ax = figs["bar"].axes[0]
    texts = [t.get_text() for t in ax.get_legend().get_texts()]
    assert texts[2].endswith(f"AOPC {S._fmt2(per_draw.mean())}σ")   # key order: trained, input, random
    # mean of the per-draw AOPCs = AOPC of the draw-averaged curve
    by_key = S.index_draws(PT.read_curves(PT.laura_curves_path(root))
                           + PT.read_curves(SN.input_entries_path(root, laura=True)))
    m = S.draw_matrices(by_key, _targets()[0].target_id, S.ENTRY_CURVES, KS, S.ENTRY_ALL, 3)
    st = S.aopc_stats(m["random_entries"])
    assert np.allclose(st["per_draw"], per_draw)
    assert np.isclose(st["mean"], S.aopc(m["random_entries"].mean(axis=0)[None])[0])
    block = S.summary_path().read_text().split("== temperature@925")[1].split("\n== ")[0]
    row = re.search(r"single entries, at random \(mean of 3 draws\) +(\S+) +(\S+) +(\S+)", block)
    assert row.groups() == tuple(S._g(v) for v in (per_draw.mean(), per_draw.min(), per_draw.max()))


def test_aopc_excludes_k0_and_all():
    m = np.array([[1., 2., 3., 1e6]])                         # last column = "all"
    assert S.aopc_stats(m)["mean"] == 2.0
    by_key = S.index_draws([{**r, "k": str(r["k"]), "draw": str(r["draw"])}
                            for r in _curve_rows("a") + _input_rows("a")])
    m = S.draw_matrices(by_key, "a", S.ENTRY_CURVES, KS, S.ENTRY_ALL, 3)
    assert m["trained_ig"].shape == (1, len(KS) + 1) and m["random_entries"].shape == (3, len(KS) + 1)
    assert np.isclose(S.aopc_stats(m["trained_ig"])["mean"], np.mean(np.arange(len(KS)) + 2))


def test_missing_draw_raises():
    rows = [r for r in _curve_rows("a") + _input_rows("a") if not (r["condition"] == "random_entries"
                                               and r["k"] == 50 and r["draw"] == 2)]
    by_key = S.index_draws([{**r, "k": str(r["k"]), "draw": str(r["draw"])} for r in rows])
    with pytest.raises(ValueError, match="random_entries"):
        S.draw_matrices(by_key, "a", S.ENTRY_CURVES, KS, S.ENTRY_ALL, 3)


# ── correlation ───────────────────────────────────────────────────────────────

def test_correlation_uses_field_shares_not_rankings(root):
    _write(root, singles=_shares)                             # changes = identity-excluded shares
    figs = S.render_d4_new_laura()
    text = S.summary_path().read_text()
    assert len(re.findall(r"^  trained IG +\+1\.000 +\+1\.000$", text, re.M)) == 2
    t = _targets()[0]
    assert not np.isclose(S.correlation(_shares(t), _with_identity(_tensors(t.target_id)["trained"]))[0], 1)
    assert "+1.000" in figs["scatter-lin"].axes[4].texts[0].get_text()


def test_panel_text_equals_summary(root):
    _write(root)
    figs = S.render_d4_new_laura()
    text = S.summary_path().read_text()
    for version in ("scatter-lin", "scatter-log"):
        row2 = figs[version].axes[4:]
        for i, comp in enumerate(COMPONENTS):
            block = text.split(f"== {comp}")[1].split("\n== ")[0]
            for j, label in enumerate(("trained IG", "input-only")):
                pe, sp = re.search(rf"^  {label} +(\S+) +(\S+)$", block, re.M).groups()
                got = next(t.get_text() for t in row2[2 * i + j].texts if t.get_gid() == "corr_text")
                assert got == f"Pearson ρ {pe}\nSpearman {sp}"
    bars = [t.get_text() for ax in figs["bar"].axes[4:] for t in ax.texts
            if str(t.get_gid()).startswith("bar_value")]
    assert all(re.fullmatch(r"[+-]\d\.\d\d", b) for b in bars) and len(bars) == 4


# ── scatter ───────────────────────────────────────────────────────────────────

def _fit_line(ax, key):
    return next(ln for ln in ax.get_lines() if ln.get_gid() == f"fit_{key}")


def test_log_fit_is_the_linear_fit_drawn_where_positive_and_masks_counted(root):
    def singles(t):
        s = _shares(t)
        y = np.exp(3 * (s - s.mean()) / s.std())              # convex: the fit is < 0 at low x
        y[3] = 0.0                                            # one change ≤ 0: masked on log axes
        return y
    _write(root, singles=singles)
    figs = S.render_d4_new_laura()
    for i in range(2):
        lin, log = figs["scatter-lin"].axes[4 + 2 * i], figs["scatter-log"].axes[4 + 2 * i]
        xl, yl = _fit_line(lin, "trained").get_data()
        slope, intercept = np.polyfit(xl, yl, 1)
        t = _targets()[i]
        want = np.polyfit(100 * _shares(t), singles(t), 1)
        assert np.allclose((slope, intercept), want)
        xg, yg = (np.asarray(a, float) for a in _fit_line(log, "trained").get_data())
        fin = np.isfinite(yg)
        assert np.allclose(yg[fin], slope * xg[fin] + intercept)   # same line, not a log fit
        assert (yg[fin] > 0).all() and (slope * xg[~fin] + intercept <= 0).all()
        assert (~fin).any()
        dots = next(c for c in log.collections if c.get_gid() == "scatter_trained")
        assert len(dots.get_offsets()) == PT.N_FIELDS - 1
        assert log.get_xscale() == log.get_yscale() == "log"
    notes = _notes(root, "scatter-log")
    assert "temperature@925 trained IG: 1" in notes
    assert "total_precipitation_6hr input-only: 1" in notes
    assert "not refitted on log values" in notes
    assert "least-squares" in _notes(root, "scatter-lin") and "least-squares" not in _notes(root, "bar")


def test_top3_labels_from_field_shares_and_only_trained_panels(root):
    _write(root)
    figs = S.render_d4_new_laura()
    for version in ("scatter-lin", "scatter-log"):
        row2 = figs[version].axes[4:]
        for i, t in enumerate(_targets()):
            labels = [a.get_text() for a in row2[2 * i].texts if a.get_gid() == "field_label"]
            want = [S.field_name(int(r)) for r in PT.field_order(_shares(t))[:3]]
            assert sorted(lab.replace(",\n", ", ") for lab in labels) == sorted(want)
            assert all(FIELD_LABEL.match(lab) for lab in labels)
            # rankings.npz-style shares put the identity row first; field_shares do not
            own = S.field_name(PT.identity_flat(t.node, t.component) % 83)
            assert own not in [lab.replace(",\n", ", ") for lab in labels]
            assert not [a for a in row2[2 * i + 1].texts if a.get_gid() == "field_label"]
    assert S.field_name(83 + 5).endswith(", t−12h")


def _label_box(ax, ann, renderer):
    """The label text alone (an Annotation's own extent also covers its leader line): its
    lower-left anchor in axes fraction plus the size of the same text."""
    probe = ax.text(0, 0, ann.get_text(), fontsize=ann.get_fontsize(), transform=None)
    w, h = probe.get_window_extent(renderer).size
    probe.remove()
    x0, y0 = ax.transAxes.transform(ann.xyann)
    return Bbox.from_bounds(x0, y0, w, h)


def test_field_labels_in_free_space_with_leader_lines(root):
    _write(root)
    figs = S.render_d4_new_laura()
    for version in ("scatter-lin", "scatter-log"):
        fig = figs[version]
        renderer = fig.canvas.get_renderer()
        for ax in (fig.axes[4], fig.axes[6]):
            labels = [t for t in ax.texts if t.get_gid() == "field_label"]
            assert len(labels) == 3
            boxes = [_label_box(ax, t, renderer) for t in labels]
            stats = next(t for t in ax.texts if t.get_gid() == "corr_text").get_window_extent(renderer)
            panel = ax.get_window_extent(renderer)
            for i, b in enumerate(boxes):
                assert labels[i].arrow_patch is not None                 # leader line to its dot
                assert panel.x0 <= b.x0 and b.x1 <= panel.x1 and panel.y0 <= b.y0 and b.y1 <= panel.y1
                assert not b.overlaps(stats)
                assert not any(b.overlaps(o) for o in boxes[i + 1:])


def test_fmt2_keeps_two_significant_digits():
    assert [S._fmt2(v) for v in (1.99, 0.4234, 0.021345, 0.0997, 12.6, 0.0, 9.96, 0.017)] == \
        ["2.0", "0.42", "0.021", "0.10", "13", "0", "10", "0.017"]


# ── figure ────────────────────────────────────────────────────────────────────

def test_axes_letters_row1_identical_and_linear(root):
    _write(root)
    figures.configure(d4_log="on")                            # no effect on this figure
    figs = S.render_d4_new_laura()
    assert len(figs["bar"].axes) == 6 and _letters(figs["bar"]) == [f"({c})" for c in "abcdef"]
    for i, ax in enumerate(figs["bar"].axes[4:]):
        rho = [float(t.get_text()) for t in ax.texts if str(t.get_gid()).startswith("bar_value_")]
        assert ax.get_ylim() == S.bar_ylim(rho)
    for v in ("scatter-lin", "scatter-log"):
        assert len(figs[v].axes) == 8 and _letters(figs[v]) == [f"({c})" for c in "abcdefgh"]

    def row1(fig):
        return [[(ln.get_gid(), tuple(ln.get_xdata()), tuple(ln.get_ydata())) for ln in ax.get_lines()]
                + [ax.get_ylim(), ax.get_yscale(), ax.get_title(),
                   tuple(t.get_text() for t in ax.get_legend().get_texts())]
                for ax in fig.axes[:4]]
    ref = row1(figs["bar"])
    assert row1(figs["scatter-lin"]) == ref == row1(figs["scatter-log"])
    for j, ax in enumerate(figs["bar"].axes[:4]):
        assert ax.get_yscale() == "linear"
        texts = [t.get_text() for t in ax.get_legend().get_texts()]
        assert len(texts) == 3
        assert all(re.fullmatch(r"AOPC [0-9.]+σ", t) for t in texts)
        assert texts == _key_order_labels(ax)
        assert ax.get_legend().get_title().get_text() == ""
        assert not legend_covers_a_point(ax)
        if j % 2:                                             # field panel: "100" tick unlabelled
            ticks = dict(zip(ax.get_xticks(), (t.get_text() for t in ax.get_xticklabels())))
            assert ticks[100.0] == "" and ticks[float(PT.N_FIELDS)] == "all" and ticks[50.0] == "50"
    for fig in figs.values():
        keys = [leg for leg in fig.legends if leg.get_gid() == "condition_key"]
        assert len(keys) == 1
        assert keys[0].get_title().get_text() == "Top-k removed, ranked by:"
        assert [t.get_text() for t in keys[0].get_texts()] == [
            "trained model IG", "input magnitude", "at random (mean of 3 draws)"]
        assert not keys[0].get_frame_on()
        # below row 1 (clear of its x-labels), above row 2 (clear of its titles and letters)
        renderer = fig.canvas.get_renderer()
        kb = keys[0].get_window_extent(renderer)
        assert kb.y1 < min(ax.get_tightbbox(renderer).y0 for ax in fig.axes[:4])
        assert kb.y0 > max(ax.get_tightbbox(renderer).y1 for ax in fig.axes[4:])


def _key_order_labels(ax):
    lines = {ln.get_gid(): ln.get_label() for ln in ax.get_lines() if ln.get_gid() in SN.KEY_ORDER}
    return [lines[c] for c in SN.KEY_ORDER if c in lines]


def legend_covers_a_point(ax) -> bool:
    """True if a drawn point of the panel's curves lies inside its legend's bounding box."""
    b = ax.get_legend().get_window_extent(ax.figure.canvas.get_renderer())
    for ln in ax.get_lines():
        if ln.get_gid() not in SN.KEY_ORDER:
            continue
        pts = np.column_stack([ln.get_xdata(), ln.get_ydata()]).astype(float)
        px = ax.transData.transform(pts[np.isfinite(pts).all(axis=1)])
        if np.any((px[:, 0] >= b.x0) & (px[:, 0] <= b.x1) & (px[:, 1] >= b.y0) & (px[:, 1] <= b.y1)):
            return True
    return False


def test_titles_drop_the_target_halves_no_separator_bold(root):
    _write(root)
    figs = S.render_d4_new_laura()
    names = ("temperature", "precip", "Temp.", "Precip.", "21619", "2020")
    for fig in figs.values():
        titles = [ax.get_title().replace("\n", " ") for ax in fig.axes]
        assert not any(n.lower() in t.lower() for t in titles for n in names), titles
        supers = [t.get_text() for t in fig.texts if t.get_gid() == "half_title"]
        assert supers == ["Temperature at 925 hPa", "Precipitation, 6 h total"]
        # task 39: no separator in any file, bold supertitles
        assert not [a for a in fig.artists + fig.lines if a.get_gid() == "half_separator"]
        assert not [a for a in fig.findobj() if "separator" in str(a.get_gid())]
        assert all(t.get_fontweight() == "bold" for t in fig.texts if t.get_gid() == "half_title")
        # no median / band style entries: the band here is the min–max of 3 draws
        assert not [leg for leg in fig.legends if leg.get_gid() == "condition_key_style"]
        keys = [leg for leg in fig.legends if leg.get_gid() == "condition_key"]
        assert len(keys) == 1 and len(keys[0].get_texts()) == 3
    titles = [ax.get_title().replace("\n", " ") for ax in figs["scatter-lin"].axes]
    assert titles[:4] == ["Deletion of single entries", "Deletion of whole fields"] * 2
    assert titles[4:] == ["Trained model IG", "Input magnitude"] * 2
    assert [ax.get_title().replace("\n", " ") for ax in figs["bar"].axes[4:]] == [
        "Faithfulness correlation"] * 2


def test_row1_titles_one_line_letters_moved_left_clear_of_text(root):
    """Task 47: row 1's titles on one line, its letters moved left of them; no letter
    overlaps a title, a supertitle, a y-label or a drawn tick label, and all lie inside the
    figure."""
    _write(root)
    for fig in S.render_d4_new_laura().values():
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        letters = [t for ax in fig.axes for t in ax.texts if t.get_gid() == "panel_letter"]
        for ax, letter in zip(fig.axes[:4], letters[:4]):
            assert "\n" not in ax.get_title()
            assert letter.get_window_extent(r).x1 < ax.title.get_window_extent(r).x0
        others = [t for t in fig.texts if t.get_text()]
        for ax in fig.axes:
            others += [ax.title, ax.yaxis.label]
            for axis, (lo, hi) in ((ax.xaxis, sorted(ax.get_xlim())),
                                   (ax.yaxis, sorted(ax.get_ylim()))):
                others += [lab for tick, lab in zip(axis.get_ticklocs(), axis.get_ticklabels())
                           if lab.get_text() and lo <= tick <= hi]     # drawn ones only
        for letter in letters:
            b = letter.get_window_extent(r)
            assert 0 <= b.x0 and b.x1 <= fig.bbox.width and 0 <= b.y0 and b.y1 <= fig.bbox.height
            assert not [o.get_text() for o in others
                        if o.get_text() and b.overlaps(o.get_window_extent(r))]


def test_row_heights(root):
    _write(root)
    figs = S.render_d4_new_laura()
    h = figures.opts["d4nl_panel_h"]
    # rtol: an interactive backend (macosx) snaps the figure to whole pixels at DISPLAY_DPI
    # (740.85 → 740 px) while the axes keep their figure fractions, so every row shrinks by up
    # to 1 px / figure height (≈ 0.14 %); under Agg the heights are exact.
    for v, fig in figs.items():
        hs = [ax.get_position().height * fig.get_figheight() for ax in fig.axes]
        assert np.allclose(hs[:4], h * S.ROW1_SCALE, rtol=5e-3)
        assert all(.90 <= x / (h * 1.4 / 1.5) <= .95 for x in hs[:4])   # task 43: vs task 29's
        assert np.allclose(hs[4:], h * S.BAR_ROW_SCALE if v == "bar" else h, rtol=5e-3)
    assert S.BAR_ROW_SCALE < 1


def _bar_axes(corr):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    S._draw_bars(ax, figures.builder(), dict(corr={"trained": (corr[0], np.nan),
                                                    "input": (corr[1], np.nan)}))
    return fig, ax


def _zero_lines(ax):
    return [ln for ln in ax.get_lines() if ln.get_gid() == "zero_line"]


def test_bar_axis_from_zero_for_positive_rho(root):
    import matplotlib.pyplot as plt
    fig, ax = _bar_axes((.69, .08))
    assert ax.get_ylim() == (0, 1)
    assert list(ax.get_yticks()) == [0, .5, 1]
    assert not _zero_lines(ax)
    plt.close(fig)


def test_bar_axis_extends_below_zero_for_negative_rho(root):
    import matplotlib.pyplot as plt
    fig, ax = _bar_axes((.6, -.3))
    lo, hi = ax.get_ylim()
    assert lo < -.3 and hi == 1 and lo % .5 == 0
    assert lo <= -.3 - S.BAR_VALUE_ROOM
    assert len(_zero_lines(ax)) == 1 and _zero_lines(ax)[0].get_linestyle() == "--"
    assert S.bar_ylim([.6, np.nan]) == (0, 1)
    plt.close(fig)


def test_caption_notes(root):
    _write(root)
    S.render_d4_new_laura()
    for v in S.VERSIONS:
        notes = _notes(root, v)
        for phrase in ("Deletion test", "faithfulness correlation", "by construction",
                       "never removed", "training mean", "unlike Bhatt", "weak contrast",
                       "Hooker et al. 2019", "own y-axis", "min–max over those 3 draws",
                       "not a spread over targets", "D4_new_laura_summary.txt",
                       "2020-08-27T12", f"node {NODE}", "Fig. 3's sidebar", "falls from",
                       "key below row 1", "The left half of the figure is temperature@925, "
                       "the right half total_precipitation_6hr."):
            assert phrase in notes, (v, phrase)
        assert S._contrast_note(_corr_data(*_summary_pearsons(root))) in notes
        assert notes.rstrip("\n").endswith("\n\n" + figures.steps_line())
    assert S.summary_path().read_text().endswith("\n\n" + figures.steps_line() + "\n")


def _summary_pearsons(cfg):
    text = S.summary_path().read_text()
    out = []
    for comp in COMPONENTS:
        block = text.split(f"== {comp}")[1].split("\n== ")[0]
        out.append(tuple(float(re.search(rf"^  {lab} +(\S+)", block, re.M).group(1))
                         for lab in ("trained IG", "input-only")))
    return out


def _corr_data(*pairs):
    return [dict(target=t, corr={"trained": (tr, np.nan), "input": (inp, np.nan)})
            for t, (tr, inp) in zip(_targets(), pairs)]


def test_contrast_note_follows_the_data():
    assert S._contrast_note(_corr_data((.7, .1), (.6, .2))).endswith(
        "It is positive, but below that of trained IG for both targets.")
    note = S._contrast_note(_corr_data((.7, .1), (.2, .3)))
    assert "for both targets" not in note
    assert "total_precipitation_6hr: positive, not below that of trained IG" in note
    assert "temperature@925: positive, below that of trained IG" in note
    assert not re.search(r"\d\.\d", note)                       # no numbers


# ── stems, waiting, errors, summary ───────────────────────────────────────────

def test_writes_exactly_the_seven_files(root):
    _write(root)
    S.render_d4_new_laura()
    got = sorted(p.name for p in (root.figures_dir / "perturbation").iterdir())
    want = sorted([f"D4_new_laura_{v}{ext}" for v in ("scatter-lin", "scatter-log")
                   for ext in (".pdf", "_caption_notes.txt")]
                  + ["Fig_sanity_del_1_D4_new_laura_bar.pdf",
                     "Fig_sanity_del_1_D4_new_laura_bar_caption_notes.txt",
                     "D4_new_laura_summary.txt"])
    assert got == want
    assert sorted(p.name for p in root.figures_dir.iterdir()) == ["perturbation"]


@pytest.mark.parametrize("which", ["curves", "fields", "input"])
def test_waits_for_a_missing_laura_csv(root, capsys, which):
    _write(root)
    path = {"curves": PT.laura_curves_path(root), "fields": PT.laura_fields_path(root),
            "input": SN.input_entries_path(root, laura=True)}[which]
    path.unlink()
    assert S.render_d4_new_laura() is None
    out = capsys.readouterr().out.splitlines()
    cmd = ("Step 7c, run_08_perturbation.py --laura" if which != "input" else
           f"run_08_perturbation.py --input-entries --laura under the main config (output_root "
           f"{SN._repo_rel(root.read_root)})")
    assert out == [f"D4_new_laura: waiting for perturbation/{path.name} ({cmd})"]
    assert not root.figures_dir.exists()


def test_missing_target_raises(root):
    _write(root)
    path = PT.laura_fields_path(root)
    keep = [r for r in PT.read_curves(path) if r["target_id"] != _targets()[1].target_id]
    path.unlink()
    PT.append_rows(path, keep)
    with pytest.raises(ValueError, match="missing from perturbation/laura_fields.csv"):
        S.render_d4_new_laura()


def test_wrong_row_count_raises(root):
    _write(root)
    path = PT.laura_curves_path(root)
    rows = PT.read_curves(path)[:-1]
    path.unlink()
    PT.append_rows(path, rows)
    with pytest.raises(ValueError, match="row count"):
        S.render_d4_new_laura()


def test_summary_has_no_p_values_and_rerun_is_byte_identical(root):
    _write(root)
    S.render_d4_new_laura()
    path = S.summary_path()
    assert path == root.figures_dir / "perturbation" / "D4_new_laura_summary.txt"
    text = path.read_bytes()
    s = text.decode()
    assert not re.search(r"\bp(_adj)? [0-9n]|Wilcoxon|Bonferroni", s)
    assert "config_dev.yaml" in s and "laura_curves.csv" in s and "laura_fields.csv" in s
    assert "trained.npy, input.npy" in s and "Change at all (σ): 1000" in s
    figures.configure(d4_log="on")
    S.render_d4_new_laura()
    assert path.read_bytes() == text


# ── merged rows under a rerun config (task 34) ────────────────────────────────

# sha256 of the caption notes and summary written under the main config before task 34
# (`_texts`); the merged reader must not change them. Re-pinned by task 46 (input-magnitude
# single-entry line: laura_input_curves.csv input line, the new AOPC rows, the row-1 note,
# "Device: cpu, mps" from the fixture's input rows).
MAIN_TEXTS_PIN = "dc10616dbb58537ba7a9242db9625a3a01ba9cafb454c8eed34b0a36522bdf5b"


def _texts(cfg, tmp_path) -> str:
    import hashlib
    import json
    d = cfg.figures_dir / "perturbation"
    texts = {p.name: p.read_text().replace(str(tmp_path), "<tmp>") for p in sorted(d.glob("*.txt"))}
    return hashlib.sha256(json.dumps(texts, sort_keys=True).encode()).hexdigest()


def test_main_config_texts_unchanged(root, tmp_path):
    _write(root)
    S.render_d4_new_laura()
    assert _texts(root, tmp_path) == MAIN_TEXTS_PIN


@pytest.fixture
def rerun(tmp_path, monkeypatch):
    """Dev config as a rerun at m = 4: read root tmp_path/main (the Laura files), output root
    tmp_path/m4 (the Laura ranked files, figures)."""
    figures.configure(config=DEV)
    raw = figures.cfg.as_dict()
    raw["output_root"], raw["source_root"] = tmp_path / "m4", tmp_path / "main"
    raw["name_suffix"], raw["ig"]["steps"] = "_m4", 4
    monkeypatch.setattr(TG, "laura_targets", lambda cfg: _targets())
    monkeypatch.setattr(S, "_load_tensors", lambda cfg, tid: _tensors(tid))
    monkeypatch.setattr(S, "_load_fig3_shares", lambda cfg, tid: _with_identity(_tensors(tid)["trained"]))
    return figures.cfg


RANKED_SHIFT = 100


def _write_rerun(cfg, ranked=True):
    for i, t in enumerate(_targets()):
        curves = _curve_rows(t.target_id, 1 + i)
        fields = _field_rows(t.target_id, _shares(t) + .001 * (np.arange(PT.N_FIELDS) % 7), 1 + i)
        PT.append_rows(PT.reference_curves_path(cfg, laura=True), curves)
        PT.append_rows(SN.input_entries_path(cfg, laura=True), _input_rows(t.target_id, 1 + i))
        PT.append_rows(PT.reference_fields_path(cfg, laura=True), fields)
        if not ranked:
            continue
        all_row = next(r for r in curves if r["condition"] == "all")
        PT.append_rows(PT.ranked_curves_path(cfg, laura=True),
                       [{**r, "change": r["change"] + RANKED_SHIFT, "device": "mps"}
                        for r in curves if r["condition"] == "trained_ig"]
                       + [{**all_row, "condition": "all_check", "device": "mps"}])
        PT.append_rows(PT.ranked_fields_path(cfg, laura=True),
                       [{**r, "change": r["change"] + RANKED_SHIFT, "device": "mps"}
                        for r in fields if r["condition"] == "field_trained"])


def test_rerun_renders_from_the_merged_rows(rerun):
    _write_rerun(rerun)
    figs = S.render_d4_new_laura()
    out = rerun.output_root / "figures" / "perturbation"
    text = (out / "D4_new_laura_summary_m4.txt").read_text()
    assert text.rstrip("\n").endswith("IG: m = 4 steps, midpoint rule.")
    stems = sorted(f"{figures.paper_name(f'D4_new_laura_{v}', 'perturbation')}_m4" for v in S.VERSIONS)
    assert sorted(p.stem for p in out.glob("*.pdf")) == stems
    for stem in stems:
        notes = (out / f"{stem}_caption_notes.txt").read_text()
        assert notes.rstrip("\n").endswith("IG: m = 4 steps, midpoint rule.")
    ax = figs["bar"].axes[0]
    trained = next(ln for ln in ax.get_lines() if ln.get_gid() == "trained_ig")
    assert np.allclose(trained.get_ydata()[1:-1], [RANKED_SHIFT + j + 2 for j in range(len(KS))])
    random = next(ln for ln in ax.get_lines() if ln.get_gid() == "random_entries")
    assert np.all(random.get_ydata()[1:-1] < 2)
    for name in ("main/perturbation/laura_curves.csv", "m4/perturbation/laura_ranked_curves.csv",
                 "main/perturbation/laura_fields.csv", "m4/perturbation/laura_ranked_fields.csv"):
        assert name in text
    assert not (rerun.read_root / "figures").exists()


def test_rerun_waits_for_the_ranked_files(rerun, capsys):
    _write_rerun(rerun, ranked=False)
    assert S.render_d4_new_laura() is None
    out = capsys.readouterr().out.splitlines()
    assert len(out) == 1, out
    assert re.fullmatch(r"D4_new_laura: waiting for perturbation/laura_ranked_curves\.csv, "
                        r"perturbation/laura_ranked_fields\.csv \(run_08_perturbation\.py --config "
                        r"experiments/sanity_D/config_dev\.yaml --ranked --laura\)", out[0])
