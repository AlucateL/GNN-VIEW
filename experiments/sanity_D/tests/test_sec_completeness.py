"""C1 and C2 sections (tasks 04, 05 and 07 of neurips_review_IG_completeness): tick positions
and labels, the log scales' dropped points, shared y-ranges and C1's `_ylog` extent, the dashed
lines, titles and letters, the waiting lines, the C2 statistics and 1/m² guide, and the C_s
summary file.

Render tests point the dev config at their own tmp_path output root and write synthetic
completeness folders and a synthetic convergence CSV there, so nothing under `_dev/` or the
main root is read or touched.
"""

import math

import numpy as np
import pandas as pd
import pytest

from sanity_d import completeness as CO
from sanity_d import completeness_metrics as CM
from sanity_d import figures, sec_completeness as S
from sanity_d import store

DEV = "experiments/sanity_D/config_dev.yaml"
STEPS = [1, 2, 4, 8, 16]
NODE = 100
COMPONENTS = ("temperature@925", "total_precipitation_6hr")


@pytest.fixture(autouse=True)
def _reset():
    figures.reset()
    yield
    figures.reset()


# ── labels and scales ─────────────────────────────────────────────────────────

@pytest.mark.parametrize("v, out", [(9.888, "9.9 %"), (91.39, "91 %"), (0.0061916, "0.0062 %"),
                                    (0.0013618, "0.0014 %"), (0.002009, "0.0020 %"),
                                    (9.96, "10 %"), (0.0, "0 %"), (math.nan, "–"), (None, "–")])
def test_fmt_gap(v, out):
    assert S.fmt_gap(v) == out


def test_tick_positions_skip_last_m():
    # each successive point sits at the smaller m of its pair (2026-10-11)
    assert S.tick_positions([1, 2, 4, 8, 16, 32, 64, 128]) == [1, 2, 4, 8, 16, 32, 64]
    assert S.tick_positions([16, 1, 4, 2, 8]) == [1, 2, 4, 8]


def test_pair_suffix():
    assert S.pair_suffix([1, 2, 4, 8]) == " (m vs 2m)"
    assert S.pair_suffix([1, 3, 9]) == " (m vs next m)"


def test_tick_labels_one_line_with_nan():
    ticks = [2, 4, 8]
    gaps = {1: 50.0, 2: 0.89, 4: math.nan}          # 8 has no entry: NaN too
    assert S.tick_labels(ticks, gaps) == ["2 (0.89 %)", "4 (–)", "8 (–)"]
    assert S.tick_labels([4], {4: 0.5835}) == ["4 (0.58 %)"]


def test_tick_labels_m_only():
    assert S.tick_labels([2, 4], None) == ["2", "4"]
    assert S.xlabel(False) == "IG steps m (log scale)"
    assert S.xlabel(True) == "IG steps (completeness gap)"


def test_log1m_drops_and_counts_nonpositive():
    values = [0.9, 1.0, 1.0 + 1e-12, 0.999, math.nan]
    keep, y, dropped = S.to_yscale(values, "log1m")
    assert keep.tolist() == [True, False, False, True, False]
    assert dropped == 3
    np.testing.assert_allclose(y[keep], [0.1, 0.001])


def test_log_drops_and_counts_nonpositive_but_draws_one():
    keep, y, dropped = S.to_yscale([0.9, 1.0, 0.0, -0.2, math.nan], "log")
    assert keep.tolist() == [True, True, False, False, False] and dropped == 3
    np.testing.assert_allclose(y[keep], [0.9, 1.0])


@pytest.mark.parametrize("values, lo", [
    ([0.86, 0.99, 1.0], 0.85),                     # all at or above 0.85: the fixed extent
    ([0.85, 1.0], 0.85),
    ([0.90, 0.849, 1.0], 0.80),                    # below 0.85: min rounded down to 0.05
    ([0.70, 1.0], 0.70),                           # exactly on 0.05 stays
    ([0.6123, -0.5, 0.0, math.nan], 0.60),         # ≤ 0 and NaN are not drawn: not counted
    ([0.03, 1.0], 0.015),                          # rounding gives 0: half the minimum
])
def test_rho_log_ylim(values, lo):
    got = S.rho_log_ylim(values)
    assert got[1] == 1.0 and got[0] == pytest.approx(lo)


def test_rho_log_ticks_every_005_as_plain_decimals():
    assert S.rho_log_ticks(0.85) == pytest.approx([0.85, 0.90, 0.95, 1.00])
    assert S.rho_log_ticks(0.70) == pytest.approx([0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00])
    assert S.rho_log_ticks(0.015)[0] == pytest.approx(0.05)


def test_shared_ylim_log_is_one_extent():
    assert S.shared_ylim([[0.95, 1.0], [0.83, 1.0], [0.99], [1.0]], "log") == \
        pytest.approx((0.80, 1.0))


def test_lin_keeps_one():
    keep, y, dropped = S.to_yscale([0.9, 1.0, math.nan], "lin")
    assert keep.tolist() == [True, True, False] and dropped == 1


def test_ylims():
    assert S.lin_ylim([0.939, 0.998, 1.0]) == (0.9, 1.0)
    assert S.lin_ylim([0.8, 1.0]) == (0.8, 1.0)          # exactly 0.8 stays 0.8
    assert S.lin_ylim([1.0, 1.0]) == (0.9, 1.0)
    assert S.log_ylim([1e-2, 1e-6, 0.0, math.nan]) == (5e-7, 2e-2)


def test_shared_ylim_covers_every_panel():
    a, b = [0.95, 0.99, 1.0], [0.85, 0.999, 1.0]
    assert S.shared_ylim([a, b], "lin") == (0.8, 1.0)
    lo, hi = S.shared_ylim([a, b], "log1m")
    assert lo == pytest.approx(0.001 / 2) and hi == pytest.approx(0.15 * 2)


# ── render ────────────────────────────────────────────────────────────────────

def _targets():
    return [dict(target_id=store.make_target_id("2020-08-27T12", NODE, c), component=c,
                 node=NODE, latlon=(31.5, -93.0)) for c in COMPONENTS]


def _write_target(root, t, j):
    tid = t["target_id"]
    (root / tid).mkdir(parents=True)
    rng = np.random.default_rng(j)
    np.save(root / tid / CO.ig_filename(16),
            rng.standard_normal(store.TENSOR_SHAPE).astype(np.float32))
    per_m = [dict(m=m, sum_ig=1.0, abs_gap=0.1 / m ** 2, gap_pct=(math.nan if m == 4 else 10 / m ** 2),
                  gap_learned_pct=10 / m ** 2) for m in STEPS]
    CO.write_scalars(root, tid, dict(target_id=tid, component=t["component"], node=NODE,
                                     sets=["laura"], f_x=1.0, f_base=0.0, delta_f=1.0, x_t=0.5,
                                     delta_delta=0.5, per_m=per_m,
                                     consistency=dict(passed=True, ratio=1e-7,
                                                      top10_identical=True)))
    CO.write_done(root, tid, {"m_list": STEPS, "ig_steps": 16})


def _write_csv(root, corr="pearson", mode="full"):
    rows = []
    for j, t in enumerate(_targets()):
        rho = [0.90 + 0.05 * j, 0.99, 0.9999, 1.0]       # the last: 1 − ρ = 0 → dropped
        tau = [0.70, 0.95, 1.0, 1.0]
        for (a, b), r, k in zip(zip(STEPS[:-1], STEPS[1:]), rho, tau):
            rows.append(dict(target_id=t["target_id"], kind="successive", m_a=a, m_b=b,
                             metric=corr, mode=mode, k="", rho=r, tau=k))
        rows += [dict(target_id=t["target_id"], kind="vs_max", m_a=a, m_b=16, metric=corr,
                      mode=mode, k="", rho=0.9, tau=0.9) for a in STEPS[:-1]]
    pd.DataFrame(rows).to_csv(CM.csv_path(root, corr, mode), index=False)


@pytest.fixture
def root(tmp_path, monkeypatch):
    figures.configure(config=DEV, corr="pearson", mode="full")
    cfg = figures.cfg
    cfg.as_dict()["output_root"] = tmp_path
    monkeypatch.setattr(S, "_laura_targets", lambda cfg: _targets())
    comp = cfg.completeness_dir
    for j, t in enumerate(_targets()):
        _write_target(comp, t, j)
    _write_csv(comp)
    return cfg


def _conv_axes(fig):
    return {ax.get_gid(): ax for ax in fig.axes if (ax.get_gid() or "").startswith("conv:")}


G10 = ("Fig. 3 uses m = 4 (rebuilt 2026-10-10); the D experiments and the consistency check "
       "use m = 16.")


def _mlines(ax):
    return sorted(int(line.get_gid().split(":")[1]) for line in ax.get_lines()
                  if (line.get_gid() or "").startswith("mline:"))


def test_render_c1_writes_three_files_with_shared_ranges(root):
    figs = S.render_c1()
    assert list(figs) == ["lin", "log1m", "log"]
    out = root.figures_dir / "completeness" / "pearson-full"
    for ys in ("lin", "log1m", "log"):
        assert (out / f"C1_m16_pearson-full_y{ys}.pdf").is_file()
        notes = (out / f"C1_m16_pearson-full_y{ys}_caption_notes.txt").read_text()
        assert G10 in notes
        assert "Dashed line: m = 4 (labelled GNN-VIEW: the m of Fig. 3)." in notes
    for ys, fig in figs.items():
        ax = _conv_axes(fig)
        assert len(ax) == 4
        assert ax["conv:r2:c1"].get_ylim() == ax["conv:r2:c3"].get_ylim()     # ρ panels
        assert ax["conv:r2:c2"].get_ylim() == ax["conv:r2:c4"].get_ylim()     # τ panels
        assert [t.get_text() for t in ax["conv:r2:c1"].get_xticklabels()] == [
            "1 (10 %)", "2 (2.5 %)", "4 (–)", "8 (0.16 %)"]
        assert list(ax["conv:r2:c1"].get_xticks()) == [1, 2, 4, 8]
        assert ax["conv:r2:c1"].get_ylabel().endswith(" (m vs 2m)")
        for a in ax.values():
            assert a.get_xlabel() == "IG steps (completeness gap)"
            assert _mlines(a) == [4]                           # fig3_steps only
            label = next(t for t in a.texts if t.get_gid() == "fig3_label")
            assert label.xy[1] == pytest.approx(.02) and label.get_va() == "bottom"
        assert [ax[f"conv:r2:c{c}"].get_title() for c in (1, 2, 3, 4)] == [
            "Attribution convergence", "Ranking convergence"] * 2
    lin = _conv_axes(figs["lin"])
    assert lin["conv:r2:c1"].get_ylim() == pytest.approx(S.lin_margin((0.9, 1.0)))
    assert lin["conv:r2:c2"].get_ylim() == pytest.approx(S.lin_margin((0.7, 1.0)))
    log_notes = (out / "C1_m16_pearson-full_ylog1m_caption_notes.txt").read_text()
    assert "temperature@925 ρ: 1; temperature@925 τ: 2" in log_notes
    # the map title has no completeness line
    titles = [ax.get_title().replace("\n", " ") for ax in figs["lin"].axes
              if (ax.get_gid() or "").startswith("map:")]
    assert titles and all(t in ("IG attribution m = 16", "IG attribution | m = 16") for t in titles)


def test_render_c1_log_file_one_extent(root):
    figs = S.render_c1()
    ax = _conv_axes(figs["log"])
    lims = {a.get_ylim() for a in ax.values()}
    assert len(lims) == 1                                  # all four row-2 panels
    lo, hi = lims.pop()
    assert lo == pytest.approx(0.70) and hi == 1.0        # the fixture's τ starts at 0.70
    for a in ax.values():
        assert a.get_yscale() == "log" and a.get_ylabel() in ("Pearson ρ (m vs 2m)", "Kendall τ (m vs 2m)")
        # the regular ticks every 0.05, less any dropped next to the bold Fig. 3 value tick
        labels = a.get_yticklabels()
        regular = [t.get_text() for t in labels if t.get_fontweight() != "bold"]
        grid = ["0.70", "0.75", "0.80", "0.85", "0.90", "0.95", "1.00"]
        assert regular == [g for g in grid if g in regular] and len(regular) >= len(grid) - 1
        assert len(labels) - len(regular) <= 1
        assert not a.yaxis.get_minor_ticks() or not any(
            t.label1.get_text() for t in a.yaxis.get_minor_ticks())
        label = next(t for t in a.texts if t.get_gid() == "fig3_label")
        assert label.xy[1] == pytest.approx(.02) and label.get_va() == "bottom"
    notes = (root.figures_dir / "completeness" / "pearson-full"
             / "C1_m16_pearson-full_ylog_caption_notes.txt").read_text()
    assert "from 0.70 to 1: a drawn value is below 0.85" in notes
    assert "temperature@925 ρ: 0; temperature@925 τ: 0" in notes


def test_render_c1_log_file_leaves_out_nonpositive(root):
    conv = CM.csv_path(root.completeness_dir, "pearson", "full")
    df = pd.read_csv(conv)
    tid = _targets()[0]["target_id"]
    df.loc[(df["target_id"] == tid) & (df["kind"] == "successive") & (df["m_b"] == 2),
           "tau"] = -0.1
    df.to_csv(conv, index=False)
    figs = S.render_c1()
    assert _conv_axes(figs["log"])["conv:r2:c2"].get_ylim()[0] == pytest.approx(0.70)   # target 2
    notes = (root.figures_dir / "completeness" / "pearson-full"
             / "C1_m16_pearson-full_ylog_caption_notes.txt").read_text()
    assert "temperature@925 τ: 1" in notes


def test_render_c1_extent_085_when_all_values_above(root):
    conv = CM.csv_path(root.completeness_dir, "pearson", "full")
    df = pd.read_csv(conv)
    df[["rho", "tau"]] = df[["rho", "tau"]].clip(lower=0.9)
    df.to_csv(conv, index=False)
    figs = S.render_c1()
    assert {a.get_ylim() for a in _conv_axes(figs["log"]).values()} == {(0.85, 1.0)}


def test_render_c1_no_line_at_ig_steps(root):
    root.as_dict()["ig"]["steps"] = 8                      # distinct from fig3 (4) and c1 (16)
    figs = S.render_c1()
    for fig in figs.values():
        for a in _conv_axes(fig).values():
            assert _mlines(a) == [4]


def test_render_c1_letters_clear_one_line_titles(root):
    from sanity_d import plot_common as P

    figs = S.render_c1()
    fig = figs["lin"]
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    for a in _conv_axes(fig).values():
        letter = next(t for t in a.texts if t.get_gid() == "panel_letter")
        lb, tb = letter.get_window_extent(r), a.title.get_window_extent(r)
        assert lb.x1 + P.LETTER_GAP_PT * fig.dpi / 72 <= tb.x0 + 0.5
        assert letter.xyann[0] <= P.LETTER_SETTINGS["PANEL_LETTER_PAD"][0]


def test_render_c1_waits_for_missing_csv(root, capsys):
    out = root.figures_dir
    figures.configure(corr="spearman")
    assert S.render_c1() is None
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 1 and lines[0].startswith("C1: waiting for")
    assert "per_target_convergence_spearman-full.csv" in lines[0]
    assert not out.exists() or not any(out.rglob("*"))


def test_render_c1_waits_for_missing_target(root, capsys):
    tid = _targets()[1]["target_id"]
    (root.completeness_dir / tid / CO.DONE).unlink()
    assert S.render_c1() is None
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 1 and f"completeness/{tid}/done" in lines[0]
    assert "run_13_completeness.py --only laura" in lines[0]


# ── C2 and C_s: statistics ────────────────────────────────────────────────────

def test_gap_stats_leave_out_nan_and_zero_and_count_them():
    v = np.array([[1.0, 0.0], [3.0, 2.0], [math.nan, 4.0], [5.0, 0.0], [9.0, 8.0]])
    st = S.gap_stats(v)
    assert st["n"].tolist() == [4, 3] and st["n_nan"].tolist() == [1, 0]
    assert st["n_zero"].tolist() == [0, 2]
    np.testing.assert_allclose(st["median"], [np.median([1, 3, 5, 9]), 4.0])
    np.testing.assert_allclose(st["p25"], [np.percentile([1, 3, 5, 9], 25), np.percentile([2, 4, 8], 25)])
    np.testing.assert_allclose(st["p75"], [np.percentile([1, 3, 5, 9], 75), np.percentile([2, 4, 8], 75)])


def test_column_stats_keeps_zeros_unless_asked_and_empty_column_is_nan():
    v = np.array([[0.0, math.nan], [2.0, math.nan]])
    st = S.column_stats(v)
    assert st["n"].tolist() == [2, 0] and st["n_zero"].tolist() == [1, 0]
    assert st["median"][0] == 1.0 and math.isnan(st["median"][1]) and math.isnan(st["p75"][1])


def test_conv_stats_log1m_leaves_out_exact_agreement():
    v = np.array([[0.9, 1.0], [0.99, 0.999], [0.999, math.nan]])
    lin = S.conv_stats(v, "lin")
    assert lin["n"].tolist() == [3, 2] and lin["n_nan"].tolist() == [0, 1]
    log = S.conv_stats(v, "log1m")
    assert log["n"].tolist() == [3, 1] and log["n_nan"].tolist() == [0, 2]
    np.testing.assert_allclose(log["median"], [0.01, 0.001], rtol=1e-9)


def test_guide_passes_through_the_median_at_ig_steps():
    steps = [1, 2, 4, 8, 16, 32]
    g = S.guide(steps, 16, 0.073)
    assert g[steps.index(16)] == pytest.approx(0.073)
    np.testing.assert_allclose(g[:-1] / g[1:], 4.0)          # ∝ 1/m²
    assert S.guide(steps, 16, math.nan) is None and S.guide(steps, 16, 0.0) is None


# ── C2 and C_s: render ────────────────────────────────────────────────────────

@pytest.fixture
def c2_root(root, monkeypatch):
    """`root` plus per_target_completeness.csv, and both completeness sets listing the two
    Laura ids."""
    from types import SimpleNamespace

    from sanity_d import targets as TG

    CO.rebuild_csv(root.completeness_dir)
    listed = {s: [SimpleNamespace(target_id=t["target_id"]) for t in _targets()]
              for s in root["completeness"]["sets"]}
    monkeypatch.setattr(TG, "targets_of_set", lambda cfg, s: listed[s])
    return root, listed


def test_render_c2_writes_both_files_and_c_s(c2_root):
    root, _ = c2_root
    figs = S.render_c2()
    assert list(figs) == ["lin", "log1m", "lin_gaplin"]
    out = root.figures_dir / "completeness" / "pearson-full"
    for ys in ("lin", "log1m"):
        assert (out / f"C2_rand-S2_pearson-full_y{ys}.pdf").is_file()
        assert (out / f"C2_rand-S2_pearson-full_y{ys}_caption_notes.txt").is_file()
    assert (out / "Fig_complet_2_C2_rand-S2_pearson-full_ylin_gaplin.pdf").is_file()
    assert (out / "Fig_complet_2_C2_rand-S2_pearson-full_ylin_gaplin_caption_notes.txt").is_file()
    assert not (out / "C2_rand-S2_pearson-full_ylin_gaplin.pdf").exists()
    assert sorted(p.name for p in (root.figures_dir / "completeness").iterdir()) == [
        "C_s_summary.txt", "pearson-full"]
    for fig in figs.values():
        ax = {a.get_gid(): a for a in fig.axes if a.get_gid()}
        assert ax["conv:r1:c1"].get_ylim() == ax["conv:r2:c1"].get_ylim()
        assert ax["conv:r1:c2"].get_ylim() == ax["conv:r2:c2"].get_ylim()
        assert ax["gap:r1:c3"].get_ylim() == ax["gap:r2:c3"].get_ylim()
        assert list(ax["gap:r1:c3"].get_xticks()) == STEPS
        assert [t.get_text() for t in ax["conv:r1:c1"].get_xticklabels()] == ["1", "2", "4", "8"]
        assert "2 random points" in ax["conv:r1:c1"].get_title()
        assert "2 worst points" in ax["gap:r2:c3"].get_title()
    for ys in ("lin", "log1m"):
        gap = next(a for a in figs[ys].axes if a.get_gid() == "gap:r1:c3")
        assert gap.get_yscale() == "log"
        assert not [x for x in gap.lines if x.get_gid() == "gap_bar"]
    notes = (out / "C2_rand-S2_pearson-full_ylog1m_caption_notes.txt").read_text()
    assert "rand: m = 4: 2 NaN, 0 zero" in notes        # the fixture's gap at m = 4 is NaN
    assert G10 in notes
    assert "Dashed vertical line: m = 4 (labelled GNN-VIEW: the m of Fig. 3)." in notes
    for k, fig in figs.items():
        for a in fig.axes:
            if (a.get_gid() or "").startswith(("conv:", "gap:")):
                top = k == "lin_gaplin" and a.get_gid().startswith("gap:")
                assert _mlines(a) == [4]
                assert a.get_xlabel() == "IG steps m (log scale)"
                label = next(t for t in a.texts if t.get_gid() == "fig3_label")
                top = k == "lin_gaplin" and a.get_gid().startswith("gap:")   # crowded near 0
                assert label.xy[1] == pytest.approx(.98 if top else .02)
                assert label.get_va() == ("top" if top else "bottom")
    cs = (root.figures_dir / "completeness" / "C_s_summary.txt").read_text()
    assert "Set rand (2 random points): n = 2 of 2" in cs and "not computed yet" not in cs
    assert G10 in cs.split("\n\nColumns:")[0] and "C1 shows m = 16." in cs
    _check_cs_one_minus(cs)


def _hexes(artist) -> set[str]:
    """Every colour an artist draws with (line, marker, face, edge), as #rrggbb, alpha dropped."""
    from matplotlib.colors import to_hex  # noqa: PLC0415

    out = set()
    for getter in ("get_color", "get_markerfacecolor", "get_markeredgecolor",
                   "get_facecolor", "get_edgecolor"):
        try:
            c = getattr(artist, getter)()
        except (AttributeError, TypeError, ValueError):
            continue
        cs = c if np.ndim(c) == 2 else [c]
        for v in cs:
            if isinstance(v, str) and v.lower() in ("none", "auto"):
                continue
            try:
                out.add(to_hex(v, keep_alpha=False).lower())
            except (TypeError, ValueError):
                continue
    return out


def test_c1_c2_drawn_in_purple_not_green(c2_root):
    """Task 41: no artist in C1 or C2 uses the deletion figures' green; the convergence
    lines, the median and the 25–75 % band (and so the legend handles) use purple."""
    assert S.CONV_COLOUR == "#762A83"
    figs = list(S.render_c1().values()) + list(S.render_c2().values())
    for fig in figs:
        used = set().union(*(_hexes(a) for a in fig.findobj()))
        assert "#1b7837" not in used
        assert "#762a83" in used
    c1_lines = [x for fig in figs for a in fig.axes for x in a.lines
                if x.get_gid() == "convergence"]
    assert c1_lines and all(_hexes(x) == {"#762a83"} for x in c1_lines)
    for fig in figs[3:]:
        medians = [x for a in fig.axes for x in a.lines if x.get_gid() == "median"]
        bands = [c for a in fig.axes for c in a.collections if c.get_gid() == "band"]
        assert medians and bands
        assert all(_hexes(x) == {"#762a83"} for x in medians)
        assert all("#762a83" in _hexes(c) for c in bands)
        handles = [h for a in fig.axes if a.get_legend()
                   for h in a.get_legend().legend_handles]
        assert handles and any("#762a83" in _hexes(h) for h in handles)


def _check_cs_one_minus(cs: str):
    """ρ and τ columns print 1 − value in scientific notation, exact 0 as '0', '–' where not
    applicable; set statistics are taken on 1 − value, values ≤ 0 counted as zeros."""
    lines = cs.splitlines()
    head = next(x for x in lines if x.lstrip().startswith("m ") and "1−ρ succ" in x)
    assert head.split()[-10:] == ["1−ρ", "succ", "1−τ", "succ", "1−ρ", "vs", "max", "1−τ", "vs", "max"]
    assert "1−ρ vs max, 1−τ vs max" in cs
    i = lines.index(head)                                  # first Laura target (j = 0)
    rows = {int(x.split()[0]): x.split() for x in lines[i + 1:i + 1 + len(STEPS)]}
    # succ and vs max both sit at the smaller m of their pair (2026-10-11)
    assert rows[1][4:] == ["1.00e-01", "3.00e-01", "1.00e-01", "1.00e-01"]
    assert rows[8][4:6] == ["0", "0"]
    assert rows[16][4:] == ["–", "–", "–", "–"]
    j = lines.index("  1−ρ succ")                          # first set table
    stats = {int(x.split()[0]): x.split() for x in lines[j + 2:j + 2 + len(STEPS)]}
    assert stats[1][1:3] == ["7.50e-02", "6.25e-02–8.75e-02"]     # 0.10 and 0.05, linear interp.
    assert stats[8] == ["8", "0", "0–0", "2", "0", "2"]          # two exact agreements


@pytest.mark.parametrize("v, kind, out", [(2e-7, "corr", "2.00e-07"), (0.0, "corr", "0"),
                                          (-1.2e-7, "corr", "-1.20e-07"), (math.nan, "corr", "NaN"),
                                          (None, "corr", "–"), (0.0953, "gap", "0.0953")])
def test_cs_number_format(v, kind, out):
    assert S._fmt_num(v, kind) == out


def test_render_c2_empty_set_waits_but_writes_c_s(c2_root, capsys):
    root, listed = c2_root
    listed["S2"] = [type(listed["S2"][0])(target_id="2020-01-01T00_1_temperature@925")]
    assert S.render_c2() is None
    lines = capsys.readouterr().out.strip().splitlines()
    waits = [x for x in lines if "waiting" in x]
    assert len(waits) == 1 and waits[0].startswith("C2: waiting for") and "S2 (0 of 1" in waits[0]
    assert not (root.figures_dir / "completeness" / "pearson-full").exists()
    cs = (root.figures_dir / "completeness" / "C_s_summary.txt").read_text()
    assert "Set S2 (1 worst points): n = 0 of 1 listed targets (1 not done in completeness/)" in cs
    assert "not computed yet" in cs


def test_c_s_skipped_while_laura_input_missing(c2_root, capsys):
    root, _ = c2_root
    conv = CM.csv_path(root.completeness_dir, "pearson", "full")
    df = pd.read_csv(conv)
    tid = _targets()[1]["target_id"]
    drop = (df["target_id"] == tid) & (df["kind"] == "vs_max") & (df["m_a"] == 1)
    df[~drop].to_csv(conv, index=False)                  # one vs_max row missing
    S.render_c2()
    lines = capsys.readouterr().out.strip().splitlines()
    cs_wait = [x for x in lines if x.startswith("C_s: waiting for")]
    assert len(cs_wait) == 1 and tid in cs_wait[0] and conv.name in cs_wait[0]
    assert not any((root.figures_dir / "completeness").glob("C_s_summary*"))
    # the partial target is left out of both sets; C2 still draws the other one
    assert not any(x.startswith("C2: waiting for") for x in lines)
    notes = (root.figures_dir / "completeness" / "pearson-full"
             / "C2_rand-S2_pearson-full_ylin_caption_notes.txt").read_text()
    assert f"rand: n = 1 of 2 listed targets (1 not in {conv.name})" in notes


def test_c_s_file_name_follows_the_metric(c2_root):
    root, _ = c2_root
    _write_csv(root.completeness_dir, corr="spearman", mode="full")
    figures.configure(corr="spearman")
    S.render_c2()
    names = sorted(p.name for p in (root.figures_dir / "completeness").glob("C_s_summary*"))
    assert names == ["C_s_summary_spearman-full.txt"]


def test_render_c2_gaplin_file(c2_root):
    """`_ylin_gaplin` is `_ylin` with the gap column on a linear axis from 0 (plus the margin),
    a 5 % line when 5 % is in range, and the same 1/m² guide; columns 1–2 as in `_ylin`."""
    root, _ = c2_root
    figs = S.render_c2()
    lin, gl = ({a.get_gid(): a for a in figs[k].axes if a.get_gid()} for k in ("lin", "lin_gaplin"))
    for key in ("conv:r1:c1", "conv:r1:c2", "conv:r2:c1", "conv:r2:c2"):
        assert gl[key].get_ylim() == lin[key].get_ylim()
    gap = gl["gap:r1:c3"]
    assert gap.get_yscale() == "linear"
    lo, hi = gap.get_ylim()
    assert lo < 0 < hi and gap.get_ylim() == gl["gap:r2:c3"].get_ylim()
    assert hi <= S.lin_margin((0, S.GAP_LIN_TOP))[1]
    assert list(gap.get_xticks()) == STEPS
    bars = [x for x in gap.lines if x.get_gid() == "gap_bar"]
    assert len(bars) == (1 if hi >= S.GAP_BAR else 0)
    assert _mlines(gap) == [4]                           # no m = c1_steps line in this column
    # the fixture's gap at m = 4 (fig3_steps) is NaN in every target: nothing to read off
    assert "fig3_median" not in [t.get_gid() for t in gap.texts]
    assert gap.get_legend() is not None and "guide_label" not in [t.get_gid() for t in gap.texts]
    notes = (root.figures_dir / "completeness" / "pearson-full"
             / "Fig_complet_2_C2_rand-S2_pearson-full_ylin_gaplin_caption_notes.txt").read_text()
    assert "linear y-axis, from 0" in notes and "Column 3 is on a log axis in _ylin and _ylog1m." in notes


def test_lin_margin_and_gap_lin_ylim():
    assert S.lin_margin((0.9, 1.0)) == pytest.approx((0.896, 1.004))
    st = {"median": np.array([3.0, np.nan]), "p75": np.array([7.5, 1.0])}
    assert S.gap_lin_ylim([st]) == (0.0, 7.5)
    big = {"median": np.array([51.0, 3.0]), "p75": np.array([109.0, 7.5])}
    assert S.gap_lin_ylim([big]) == (0.0, S.GAP_LIN_TOP)
    assert S.gap_lin_cut([("S2", big, [1, 2])], 75.0) == ["S2 m = 1: 75th percentile 109 %"]
    assert S.gap_lin_ylim([{"median": np.array([0.0]), "p75": np.array([np.nan])}]) == (0.0, 1.0)


def test_finish_gap_lin_reads_off_the_fig3_median():
    import matplotlib.pyplot as plt

    figures.configure(corr="pearson", mode="full")
    fig, ax = plt.subplots()
    ax.set_xscale("log", base=2)
    ax.set_xlim(0.7, 181)
    ax.set_ylim(*S.lin_margin((0.0, 75.0)))
    ax.annotate("Fig. 3", xy=(4, .02), xycoords=ax.get_xaxis_transform(), gid="fig3_label")
    S._finish_gap_lin(ax, 4, (0.0, 75.0), 2.3)
    assert [x for x in ax.lines if x.get_gid() == "gap_bar"]
    texts = {t.get_gid(): t for t in ax.texts}
    assert texts["fig3_median"].get_text() == "2.3 %"
    assert texts["fig3_median"].get_fontweight() == "bold"
    assert texts["fig3_median"].xy == (4, 2.3)                       # the line ends at the point
    assert texts["fig3_median"].xyann == pytest.approx((32, 30.0))   # the value: m = 32, 40 % up
    assert list(ax.get_yticks()) == [0, 5, 25, 50, 75]
    bold = [t.get_text() for t in ax.get_yticklabels() if t.get_fontweight() == "bold"]
    assert bold == ["5"]
    assert texts["fig3_label"].xy[1] == pytest.approx(.98)
    plt.close(fig)


@pytest.mark.parametrize("yscale, value, text", [("lin", 0.9985, "0.999"), ("log1m", 1.5e-3, "1.5e-03")])
def test_fig3_ytick_reads_off_the_median(yscale, value, text):
    import matplotlib.pyplot as plt

    figures.configure(corr="pearson", mode="full")
    fig, ax = plt.subplots()
    ax.set_xscale("log", base=2)
    ax.set_xlim(1.4, 181)
    if yscale == "lin":
        ax.set_ylim(*S.lin_margin((0.8, 1.0)))
    else:
        ax.set_yscale("log")
        ax.set_ylim(1e-6, 1e-1)
    S._fig3_ytick(ax, 4, value, yscale)
    ticks = list(ax.get_yticks())
    assert value in ticks
    bold = [t.get_text() for t in ax.get_yticklabels() if t.get_fontweight() == "bold"]
    assert bold == [text]
    frac = lambda y: ax.transAxes.inverted().transform(ax.transData.transform((4, y)))[1]
    assert all(abs(frac(t) - frac(value)) >= S.FIG3_TICK_MIN_GAP for t in ticks if t != value)
    line = next(x for x in ax.lines if x.get_gid() == "fig3_tick_line")
    assert list(line.get_ydata()) == [value, value] and line.get_xdata()[1] == 4
    plt.close(fig)


def test_fig3_ytick_skips_nan():
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    ax.set_ylim(0.8, 1.0)
    before = list(ax.get_yticks())
    S._fig3_ytick(ax, 4, math.nan, "lin")
    assert list(ax.get_yticks()) == before and not ax.lines
    plt.close(fig)


def test_render_c1_marks_the_fig3_value(root):
    figs = S.render_c1()
    for ys, fig in figs.items():
        for a in _conv_axes(fig).values():
            bold = [t.get_text() for t in a.get_yticklabels() if t.get_fontweight() == "bold"]
            lines = [x for x in a.lines if x.get_gid() == "fig3_tick_line"]
            assert len(bold) == len(lines) <= 1
            if lines:
                assert lines[0].get_xdata()[1] == 4                    # fig3_steps
                assert lines[0].get_ydata()[0] in list(a.get_yticks())


def test_value_at():
    assert S._value_at([2, 4, 8], [0.9, 0.99, 1.0], 4, "lin") == 0.99
    assert S._value_at([2, 4, 8], [0.9, 0.99, 1.0], 4, "log1m") == pytest.approx(0.01)
    assert math.isnan(S._value_at([2, 4, 8], [0.9, 1.0, 1.0], 4, "log1m"))   # 1 − 1 = 0
    assert math.isnan(S._value_at([2, 8], [0.9, 1.0], 4, "lin"))


def test_c2_legends(c2_root):
    """Columns 1–2: median and 25–75 %, bottom right on the linear axis, top right on log1m.
    Gap column: median, 25–75 %, then ∝ 1/m² (and "5 % gap" in _ylin_gaplin), top right."""
    figs = S.render_c2()
    for k, fig in figs.items():
        ax = {a.get_gid(): a for a in fig.axes if a.get_gid()}
        conv = ax["conv:r1:c1"].get_legend()
        assert [t.get_text() for t in conv.get_texts()] == ["median", "25–75 %"]
        assert conv._loc == (4 if k in ("lin", "lin_gaplin") else 1)      # lower / upper right
        gap = [t.get_text() for t in ax["gap:r1:c3"].get_legend().get_texts()]
        assert gap[:2] == ["median", "25–75 %"]
        assert gap[2:] in ([S.GUIDE_LABEL], [S.GUIDE_LABEL, "5 % gap"], [], ["5 % gap"])
        if k != "lin_gaplin":
            assert "5 % gap" not in gap


def test_render_c1_highlights_both_steps_and_places_the_separator(root):
    figs = S.render_c1()
    fig = figs["lin"]
    rank = next(a for a in fig.axes if a.get_gid() == "rank:r1:c2")
    labels = rank.get_xticklabels() + rank.get_yticklabels()
    bold = {t.get_text() for t in labels if t.get_fontweight() == "bold"}
    # the target field is bold at both steps: no row with a bold label's text stays regular
    assert all(t.get_fontweight() == "bold" for t in labels if t.get_text() in bold)
    renderer = fig.canvas.get_renderer()
    sep = next(a for a in fig.artists if getattr(a, "get_xdata", None))
    x = sep.get_xdata()[0] * fig.bbox.width
    left = max(a.get_tightbbox(renderer).x1 for a in fig.axes
               if a.get_gid() in ("rank:r1:c2", "conv:r2:c2"))
    right = min(a.get_tightbbox(renderer).x0 for a in fig.axes
                if a.get_gid() in ("map:r1:c3", "conv:r2:c3"))
    assert left <= x <= right


@pytest.mark.parametrize("v, out", [(0.984, "0.984"), (0.99990, "0.9999"), (0.99953, "0.9995"),
                                    (1.0, "1.000"), (0.9999996, "1.000000")])
def test_fmt_near_one(v, out):
    assert S.fmt_near_one(v) == out


# ── rerun roots (task 37 of neurips_review_D_XAI_sanity_checks) ──────────────

import hashlib  # noqa: E402
import json  # noqa: E402

import yaml  # noqa: E402

# sha256 of the main-config texts as written before task 37 (dev config, the synthetic fixture
# above with ig_steps 16 in `done`): the main config must stay byte-identical.
MAIN_TEXT_SHA = {
    "C_s_summary.txt": "c78c17012c2630490be5291d7113b2d4f44aefcbee5fe8d2e56d45473d5f0160",
    "pearson-full/C1_m16_pearson-full_ylin_caption_notes.txt":
        "0983edb5bd35937523311e1294a95f7722ec29ea529ff7e3dcf6878325dddbcf",
    "pearson-full/C1_m16_pearson-full_ylog1m_caption_notes.txt":
        "34471ba8241a03ee12e7480fe4d2c539e8b694d3693b475130bd3c4af13a54df",
    "pearson-full/C1_m16_pearson-full_ylog_caption_notes.txt":
        "77a5369ac7a253766bc20c91611bf925640181d3e3edc315f241dcf69ce586f8",
    "pearson-full/C2_rand-S2_pearson-full_ylin_caption_notes.txt":
        "af791dfd3f97ae380066ab15892dba3c782c7522867da5eaaff6ec5b37084a7d",
    "pearson-full/C2_rand-S2_pearson-full_ylog1m_caption_notes.txt":
        "5e0ae0891d63566219b92c2c50a552d5e2078b4692c8ce1af95a456d63f5f6ac",
    "pearson-full/Fig_complet_2_C2_rand-S2_pearson-full_ylin_gaplin_caption_notes.txt":
        "e11545bfdd8466936f93a1873f5393bdcc80bd622623479618d8efbda4d8297c",
}


def _tree_sha(root):
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file()}


def test_main_config_texts_and_guide_unchanged(c2_root):
    root, _ = c2_root
    c1, c2 = S.render_c1(), S.render_c2()
    out = root.figures_dir / "completeness"
    assert {k: v for k, v in _tree_sha(out).items() if k.endswith(".txt")} == MAIN_TEXT_SHA
    for figs in (c1, c2):
        for fig in figs.values():
            for a in fig.axes:
                if (a.get_gid() or "").startswith(("conv:", "gap:")):
                    assert [x.get_gid() for x in a.lines if x.get_gid().startswith("mline:")] == ["mline:4"]
    for fig in c2.values():
        for gid in ("gap:r1:c3", "gap:r2:c3"):
            ax = next(a for a in fig.axes if a.get_gid() == gid)
            g = next(x for x in ax.lines if x.get_gid() == "guide")
            assert list(g.get_xdata()) == STEPS                          # anchored, every m
            np.testing.assert_allclose(g.get_ydata(), 10 / 16 ** 2 * (16 / np.array(STEPS)) ** 2)


def _rerun_cfg(tmp_path, monkeypatch, n, done_steps=None):
    """A two-root dev config at ig.steps `n`: synthetic completeness data under
    tmp_path/main (the read root), output under tmp_path/m<n>. `done_steps` overrides the
    ig_steps written to each target's `done` ({target index: value or None to drop it})."""
    from types import SimpleNamespace

    from sanity_d import targets as TG

    main = tmp_path / "main"
    comp = main / "completeness"
    for j, t in enumerate(_targets()):
        _write_target(comp, t, j)
        if done_steps and j in done_steps:
            meta = json.loads((comp / t["target_id"] / CO.DONE).read_text())
            if done_steps[j] is None:
                del meta["ig_steps"]
            else:
                meta["ig_steps"] = done_steps[j]
            (comp / t["target_id"] / CO.DONE).write_text(json.dumps(meta))
    _write_csv(comp)
    CO.rebuild_csv(comp)
    raw = yaml.safe_load((figures.REPO_ROOT / DEV).read_text())
    raw.update(output_root=str(tmp_path / f"m{n}"), source_root=str(main), name_suffix=f"_m{n}")
    raw["ig"]["steps"] = n
    path = tmp_path / f"config_m{n}.yaml"
    path.write_text(yaml.safe_dump(raw))
    figures.configure(config=str(path), corr="pearson", mode="full")
    monkeypatch.setattr(S, "_laura_targets", lambda cfg: _targets())
    listed = {s: [SimpleNamespace(target_id=t["target_id"]) for t in _targets()]
              for s in figures.cfg["completeness"]["sets"]}
    monkeypatch.setattr(TG, "targets_of_set", lambda cfg, s: listed[s])
    return figures.cfg, main


def _axes(fig):
    return {a.get_gid(): a for a in fig.axes if (a.get_gid() or "").startswith(("conv:", "gap:"))}


def _rerun_sentence(n, m_check=16):
    return (f"The sanity checks in this run use m = {n}; Fig. 3 uses m = 4 (rebuilt 2026-10-10); "
            f"the consistency check against the D tensors used m = {m_check}.")


def test_rerun_at_8_moves_the_marker_and_rewords(tmp_path, monkeypatch):
    cfg, main = _rerun_cfg(tmp_path, monkeypatch, 8)
    before = _tree_sha(main)
    c1, c2 = S.render_c1(), S.render_c2()
    assert _tree_sha(main) == before                          # the read root is only read
    out = cfg.figures_dir / "completeness"
    names = sorted(_tree_sha(out))
    assert "C_s_summary_m8.txt" in names
    assert all(n.removesuffix("_caption_notes.txt").removesuffix(".pdf").removesuffix(".txt")
               .endswith("_m8") for n in names)
    assert "pearson-full/C1_m16_pearson-full_ylin_m8.pdf" in names
    assert "pearson-full/Fig_complet_2_C2_rand-S2_pearson-full_ylin_gaplin_m8.pdf" in names

    for figs in (c1, c2):
        for fig in figs.values():
            for a in _axes(fig).values():
                assert _mlines(a) == [8]
                assert next(t for t in a.texts if t.get_gid() == "fig3_label").xy[0] == 8
    for fig in c1.values():                                    # C1 row 2's own-value tick at 8
        for a in _axes(fig).values():
            for x in a.lines:
                if x.get_gid() == "fig3_tick_line":
                    assert x.get_xdata()[-1] == 8
    for fig in (c2["lin"], c2["lin_gaplin"]):   # C2 columns 1–2: median at (8, 16); 1 − ρ = 0 on log1m
        for gid in ("conv:r1:c1", "conv:r2:c2"):
            tick = [x for x in _axes(fig)[gid].lines if x.get_gid() == "fig3_tick_line"]
            assert tick and tick[0].get_xdata()[-1] == 8
    gap = _axes(c2["lin_gaplin"])["gap:r1:c3"]
    label = next(t for t in gap.texts if t.get_gid() == "fig3_median")
    assert label.xy == (8, pytest.approx(10 / 64)) and label.get_text() == S.fmt_gap(10 / 64)

    sentence = _rerun_sentence(8)
    dashed = "m = 8 (labelled GNN-VIEW: the m the sanity checks in this run use)."
    texts = {k: (out / k).read_text() for k in names if k.endswith(".txt")}
    for k, txt in texts.items():
        assert str(tmp_path) not in txt and "/Users/" not in txt
        assert sentence in txt and "Fig. 3)" not in txt and "Fig. 3;" not in txt
        if "caption_notes" in k:
            assert dashed in txt
    c1_notes = texts["pearson-full/C1_m16_pearson-full_ylin_m8_caption_notes.txt"]
    assert "(at the dashed line: m = 8 vs 16)" in c1_notes
    assert "is the target's value at m = 8 (m = 8 vs 16)" in c1_notes
    assert "Consistency check (m = 16 tensor" in c1_notes
    c2_notes = texts["pearson-full/C2_rand-S2_pearson-full_ylog1m_m8_caption_notes.txt"]
    assert "median at m = 8 (m = 8 vs 16)" in c2_notes
    assert ("Median completeness gap (25th–75th percentile): rand: m = 8: 0.16 % "
            "(0.16 %–0.16 %, n = 2); S2: m = 8:") in c2_notes
    guide_line = ("rand: 1/m² guide: slope fixed at −2, height fitted in log space (relative "
                  "error) on the median gaps at m = 8, 16; measured exponent p = 2.00, CI n/a "
                  "(2 points); left out: m = 4, NaN")
    assert guide_line in c2_notes and "through" not in c2_notes
    gaplin = texts["pearson-full/Fig_complet_2_C2_rand-S2_pearson-full_ylin_gaplin_m8_caption_notes.txt"]
    assert "the median gap at m = 8. Gaps" in gaplin
    cs = texts["C_s_summary_m8.txt"]
    assert "  1/m² guide fit (C2)" in cs and "C = 10 % · m² (guide C / m²)" in cs
    assert "measured exponent p = 2.000 (gap ∝ m^−p, slope free), CI n/a (2 points)" in cs
    assert cs.count("left out: m = 4, NaN") == 2

    curves = []                                                # one fitted curve, every file
    for fig in c2.values():
        for gid in ("gap:r1:c3", "gap:r2:c3"):
            g = next(x for x in _axes(fig)[gid].lines if x.get_gid() == "guide")
            curves.append((tuple(g.get_xdata()), tuple(g.get_ydata())))
            assert g.get_xdata()[0] == pytest.approx(8) and g.get_xdata()[-1] == pytest.approx(16)
    assert len(set(curves)) == 1
    np.testing.assert_allclose(np.array(curves[0][1]), 10 / np.array(curves[0][0]) ** 2)


def test_rerun_at_4_keeps_the_line_at_4_with_rerun_texts(tmp_path, monkeypatch):
    cfg, _ = _rerun_cfg(tmp_path, monkeypatch, 4)
    c1, c2 = S.render_c1(), S.render_c2()
    for figs in (c1, c2):
        for fig in figs.values():
            assert all(_mlines(a) == [4] for a in _axes(fig).values())
    out = cfg.figures_dir / "completeness"
    notes = (out / "pearson-full" / "C2_rand-S2_pearson-full_ylin_m4_caption_notes.txt").read_text()
    assert _rerun_sentence(4) in notes
    assert "m = 4 (labelled GNN-VIEW: the m the sanity checks in this run use)." in notes
    assert "median at m = 4 (m = 4 vs 8)" in notes
    assert _rerun_sentence(4) in (out / "C_s_summary_m4.txt").read_text()


@pytest.mark.parametrize("n, why", [
    (6, "is not in completeness.steps"),
    (16, "is the largest m in completeness.steps (no next m to compare it with)"),
])
def test_rerun_skips_when_the_marker_cannot_be_drawn(tmp_path, monkeypatch, capsys, n, why):
    cfg, main = _rerun_cfg(tmp_path, monkeypatch, n)
    before = _tree_sha(main)
    capsys.readouterr()
    assert S.render_c1() is None and S.render_c2() is None
    assert capsys.readouterr().out.splitlines() == [
        f"C1: not rendered in the m{n} run: m = {n} {why}",
        f"C2: not rendered in the m{n} run: m = {n} {why}"]
    assert not cfg.output_root.exists() and _tree_sha(main) == before


def test_rerun_consistency_m_is_read_from_done(tmp_path, monkeypatch):
    cfg, _ = _rerun_cfg(tmp_path, monkeypatch, 8, done_steps={0: 32, 1: 32})
    S.render_c1()
    S.render_c2()
    out = cfg.figures_dir / "completeness"
    assert "used m = 32." in (out / "C_s_summary_m8.txt").read_text()
    c1 = (out / "pearson-full" / "C1_m16_pearson-full_ylog_m8_caption_notes.txt").read_text()
    assert "used m = 32." in c1 and "Consistency check (m = 32 tensor" in c1


@pytest.mark.parametrize("done_steps, match", [
    ({1: 32}, "disagree on ig_steps"),
    ({1: None}, "without ig_steps"),
])
def test_consistency_m_must_be_in_done_and_agree(tmp_path, monkeypatch, done_steps, match):
    _rerun_cfg(tmp_path, monkeypatch, 8, done_steps=done_steps)
    tid = _targets()[1]["target_id"]
    with pytest.raises(ValueError, match=match) as e:
        S.render_c1()
    assert tid in str(e.value)
    with pytest.raises(ValueError, match=match):
        S.render_c2()


def test_consistency_m_missing_raises_under_the_main_config_too(root):
    tid = _targets()[0]["target_id"]
    d = root.completeness_dir / tid / CO.DONE
    meta = json.loads(d.read_text())
    del meta["ig_steps"]
    d.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match=f"without ig_steps: {tid}"):
        S.render_c1()


def test_marker_m_follows_the_config(tmp_path, monkeypatch):
    figures.configure(config=DEV)
    assert S.marker_m(figures.cfg) == 4 and not S.rerun_skip(figures.cfg, "C1")
    cfg, _ = _rerun_cfg(tmp_path, monkeypatch, 8)
    assert S.marker_m(cfg) == 8 and S.next_m(cfg["completeness"]["steps"], 8) == 16


# ── the fitted 1/m² guide ─────────────────────────────────────────────────────

def test_fit_guide_exact_power_law():
    ms = [16, 32, 64, 128]
    f = S.fit_guide(ms, [7.0 / m ** 2 for m in ms])
    assert f["C"] == pytest.approx(7.0) and f["p"] == pytest.approx(2.0)
    assert f["ci"][0] == pytest.approx(2.0) and f["ci"][1] == pytest.approx(2.0)
    assert f["used"] == ms and f["left_out"] == []
    m, v = S.guide_curve(f)
    assert m[0] == 16 and m[-1] == pytest.approx(128) and len(m) == S.GUIDE_POINTS
    np.testing.assert_allclose(v, 7.0 / m ** 2)


def test_fit_guide_leaves_out_nan_and_zero():
    f = S.fit_guide([16, 32, 64, 128], [0.03, math.nan, 0.0, 0.03 / 64])
    assert f["used"] == [16, 128] and f["left_out"] == [(32, "NaN"), (64, "zero")]
    assert f["p"] == pytest.approx(2.0) and f["C"] == pytest.approx(0.03 * 256) and f["ci"] is None
    line = S.fit_guide_line("rand", f, [16, 32, 64, 128])
    assert line == ("rand: 1/m² guide: slope fixed at −2, height fitted in log space (relative "
                    "error) on the median gaps at m = 16, 128; measured exponent p = 2.00, CI n/a "
                    "(2 points); left out: m = 32, NaN, m = 64, zero")


def test_fit_guide_fewer_than_two_points_gives_no_guide():
    f = S.fit_guide([16, 32, 64], [math.nan, 0.0, 0.01])
    assert f["C"] is None and f["p"] is None and S.guide_curve(f) is None
    assert S.fit_guide_line("S2", f, [16, 32, 64]) == (
        "S2: no guide (fewer than 2 valid medians in m = 16, 32, 64; left out: m = 16, NaN, "
        "m = 32, zero)")


def test_fit_guide_ci_matches_a_t_based_reference():
    from scipy import stats as sps

    ms = [16, 32, 64, 128, 256]
    med = [0.5, 0.11, 0.035, 0.0072, 0.0021]
    f = S.fit_guide(ms, med)
    ref = sps.linregress(np.log10(ms), np.log10(med))
    h = sps.t.ppf(.975, len(ms) - 2) * ref.stderr
    assert f["p"] == pytest.approx(-ref.slope)
    assert f["ci"] == (pytest.approx(-ref.slope - h), pytest.approx(-ref.slope + h))
    assert f["C"] == pytest.approx(10 ** np.mean(np.log10(med) + 2 * np.log10(ms)))
