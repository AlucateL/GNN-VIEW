"""D2 row-1 marks of the worst cases (task 19) and the row-1-only companion (task 20), on the
dev fixture.

The dev config's output root is moved to tmp_path: scan, set files and metrics are copied in
and the attribution store is linked read-only, as in test_layout.py. Figures are written under
tmp_path only.
"""

import os
import re
import shutil
from pathlib import Path

import matplotlib
import numpy as np
import pytest

from sanity_d import figures, sec_d2_d3
from sanity_d import plot_common as P

DEV = "experiments/sanity_D/config_dev.yaml"

matplotlib.use("Agg")


@pytest.fixture(autouse=True)
def _reset():
    figures.reset()
    yield
    figures.reset()


@pytest.fixture
def root(tmp_path):
    figures.configure(config=DEV)
    cfg = figures.cfg
    dev = Path(cfg.output_root)
    if not (dev / "attributions").is_dir() or not (dev / "metrics").is_dir():
        pytest.skip("dev fixture or its metrics not built")
    cfg.as_dict()["output_root"] = tmp_path
    for d in ("scan", "targets", "metrics"):
        shutil.copytree(dev / d, tmp_path / d)
    os.symlink((dev / "attributions").resolve(), tmp_path / "attributions")
    return cfg


def _expected(cfg):
    """{panel key: [(ring x, ring y, label)], seed (x, y)} from the same records and rules."""
    o = figures.opts
    rho, tau = P.load_metric_records(sec_d2_d3._metrics_path(cfg, o["corr"], o["mode"]),
                                     o["corr"], o["mode"], cfg["metrics"]["topk_k"])
    rows = sec_d2_d3._load_set(cfg, "rand", rho, tau)
    nt = len(rows)
    offsets = np.linspace(-sec_d2_d3.JITTER, sec_d2_d3.JITTER, nt) if nt > 1 else np.zeros(1)
    out = {}
    for key, rec in (("rho", rho), ("tau", tau)):
        rings, seed = [], None
        for k, comp in enumerate(("trained_vs_random", "trained_vs_input")):
            r, member = sec_d2_d3._worst(rho, rows, comp)
            idx = rows.index(r)
            x = P.COMPARISONS.index(comp) + offsets[idx]
            rings.append((x, r[key][comp][0], str(k + 2)))
            if k == 0:
                seed = (x, P.record_value(rec, r["target"].target_id, comp, member))
        out[key] = (rings, seed)
    return out


def _gid(ax, gid):
    return [c for c in ax.collections if c.get_gid() == gid]


def test_worst_marks(root):
    fig = sec_d2_d3.render_d2_rand()
    assert fig is not None
    want = _expected(root)
    panels = {ax.get_gid(): ax for ax in fig.axes}
    for key, gid in (("rho", "metric:r1:c1-c2"), ("tau", "metric:r1:c3-c4")):
        ax = panels[gid]
        rings, seeds = _gid(ax, "worst_ring"), _gid(ax, "worst_seed")
        assert len(rings) == 2 and len(seeds) == 1
        exp_rings, exp_seed = want[key]
        got = [tuple(c.get_offsets()[0]) for c in rings]
        for (x, y, _), (gx, gy) in zip(exp_rings, got):
            assert abs(gx - x) < 1e-6 and abs(gy - y) < 1e-6
        sx, sy = seeds[0].get_offsets()[0]
        assert abs(sx - exp_seed[0]) < 1e-6 and abs(sy - exp_seed[1]) < 1e-6
        labels = sorted(t.get_text() for t in ax.texts if t.get_gid() == "worst_label")
        assert labels == ["2", "3"]

        # labels stay inside the panel and clear of the title and the other columns' boxes
        r = fig.canvas.get_renderer()
        panel, title = ax.get_window_extent(r), ax.title.get_window_extent(r)
        for t in ax.texts:
            if t.get_gid() != "worst_label":
                continue
            b = t.get_window_extent(r)
            assert panel.x0 <= b.x0 and b.x1 <= panel.x1 and b.y1 <= panel.y1
            assert not b.overlaps(title)
            col = round(t.get_position()[0])
            for i in range(len(P.COMPARISONS)):
                if i == col:
                    continue
                lo = ax.transData.transform((i - sec_d2_d3.BOX_W / 2, 0))[0]
                hi = ax.transData.transform((i + sec_d2_d3.BOX_W / 2, 0))[0]
                assert b.x1 < lo or b.x0 > hi, f"label {t.get_text()} over column {i}'s box"

    notes = (root.figures_dir / figures.subdir("D2_rand")
             / f"{figures.stem('D2_rand')}_caption_notes.txt").read_text()
    assert "Black open rings in row 1 mark the targets shown in rows 2" in notes
    assert "the row 2 seed's own value" in notes
    assert notes.rstrip("\n").endswith("\n\n" + figures.steps_line())      # the last paragraph


def _paragraphs(path) -> list[str]:
    return [p.strip() for p in path.read_text().split("\n\n") if p.strip()]


@pytest.mark.parametrize("mode", ["full", "crop"])
def test_row1_companion(root, mode):
    figures.configure(mode=mode)
    if not sec_d2_d3._metrics_path(root, figures.opts["corr"], mode).is_file():
        pytest.skip(f"dev metrics for {mode} not built")
    fig, companion = sec_d2_d3._render_d2("D2_rand", "rand")
    sub = root.figures_dir / figures.subdir("D2_rand")
    assert sub.name == f"{figures.opts['corr']}-{mode}"
    name, name1 = figures.stem("D2_rand"), figures.stem("D2_rand", row1=True)
    assert name1 == name + "_row1"
    for n in (name, name1):
        assert (sub / f"{n}.pdf").is_file() and (sub / f"{n}_caption_notes.txt").is_file()
    assert not list(root.figures_dir.glob("*.*"))              # nothing at the top level

    # exactly the ρ and τ panels of row 1, same size and y-axis, no marks, no step legend
    assert [ax.get_gid() for ax in companion.axes] == ["metric:r1:c1-c2", "metric:r1:c3-c4"]
    full = {ax.get_gid(): ax for ax in fig.axes}
    for ax in companion.axes:
        ref = full[ax.get_gid()]
        assert ax.get_ylim() == ref.get_ylim()
        assert ax.get_title() == ref.get_title()
        w, h = ax.get_window_extent().width, ax.get_window_extent().height
        rw, rh = ref.get_window_extent().width, ref.get_window_extent().height
        assert abs(w - rw) < 1e-6 and abs(h - rh) < 1e-6
        assert not [a for a in (*ax.collections, *ax.texts)
                    if a.get_gid() in ("worst_ring", "worst_seed", "worst_label")]
    assert companion.get_size_inches()[0] == fig.get_size_inches()[0]
    # task 22: letters a–b on the companion, a–j on the full figure; row-1 titles and labels
    for f, n in ((companion, 2), (fig, 10)):
        got = sorted((t.get_text(), ax.get_position().x0, -ax.get_position().y1)
                     for ax in f.axes for t in ax.texts if t.get_gid() == "panel_letter")
        assert [g[0] for g in got] == [f"({c})" for c in "abcdefghij"[:n]]
    a, b = companion.axes
    n = int(a.get_title().split("| ")[1].split()[0])
    assert a.get_title() == f"Attribution similarity | {n} random points"
    assert b.get_title() == f"Ranking agreement | {n} random points"
    assert a.get_ylabel() == P.metric_ylabel(figures.opts["corr"]) and b.get_ylabel() == "Kendall τ"
    assert not companion.legends and not [a for a in companion.findobj()
                                          if a.get_gid() in ("step_legend", "rowtitle")]

    # caption notes: a subset of the full figure's, nothing about rows 2–3, rings or rankings
    notes, full_notes = _paragraphs(sub / f"{name1}_caption_notes.txt"), _paragraphs(sub / f"{name}_caption_notes.txt")
    assert set(notes) <= set(full_notes) and len(notes) < len(full_notes)
    text = " ".join(notes)
    for banned in ("ring", "Row 2", "rows 2", "Row 3", "slice", "Maps:", "Rankings", "share axes"):
        assert banned not in text, banned
    for kept in ("Metric in use", "Row 1: one dot per target", "Device:"):
        assert kept in text


# ── task 23: combined strip + box figure, rand on row 1, the high-error set on row 2 ──

def test_combined_figure(root):
    fig = sec_d2_d3.render_d2_rand_top()
    assert fig is not None
    name, sub = figures.stem("D2_rand-top"), root.figures_dir / figures.subdir("D2_rand-top")
    assert name == figures.stem("D2_top", row1=True).replace("D2_top_", "D2_rand-top_")
    assert (sub / f"{name}.pdf").is_file() and (sub / f"{name}_caption_notes.txt").is_file()
    for n in (name, name + figures.ONELINE_SUFFIX):                  # step count, last paragraph
        assert _paragraphs(sub / f"{n}_caption_notes.txt")[-1] == figures.steps_line()

    axes = fig.axes
    assert [ax.get_gid() for ax in axes] == ["metric:r1:c1-c2", "metric:r1:c3-c4",
                                             "metric:r2:c1-c2", "metric:r2:c3-c4"]
    tops = sorted({round(ax.get_position().y1, 6) for ax in axes})
    assert len(tops) == 2                                         # 2 rows
    letters = {t.get_text(): ax for ax in axes for t in ax.texts if t.get_gid() == "panel_letter"}
    assert letters == dict(zip(["(a)", "(b)", "(c)", "(d)"], axes))   # reading order
    for ax in axes[:2]:
        assert "random points" in ax.get_title()
    for ax in axes[2:]:
        assert "worst points" in ax.get_title()
    assert axes[0].get_title().startswith("Attribution similarity |")
    assert axes[1].get_title().startswith("Ranking agreement |")
    assert axes[0].get_ylabel() == axes[2].get_ylabel() == P.metric_ylabel(figures.opts["corr"])
    assert axes[1].get_ylabel() == axes[3].get_ylabel() == "Kendall τ"
    assert len({ax.get_ylim() for ax in axes}) == 1
    assert not [a for ax in axes for a in (*ax.collections, *ax.texts)
                if a.get_gid() in ("worst_ring", "worst_seed", "worst_label")]

    # every row has room for its title and its x tick labels
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    for top, bot in zip(axes[:2], axes[2:]):
        ticks = [t.get_window_extent(r) for t in top.get_xticklabels() if t.get_text()]
        assert min(b.y0 for b in ticks) > bot.title.get_window_extent(r).y1
    notes = _paragraphs(sub / f"{name}_caption_notes.txt")
    assert any("row 1: random set" in p and "row 2: high-error set" in p for p in notes)
    assert any("share one y-axis range" in p for p in notes)


def test_combined_waits_for_one_set(root, capsys):
    (root.targets_dir / "high_error_S2.csv").unlink()
    assert sec_d2_d3.render_d2_rand_top() is None
    out = capsys.readouterr().out.splitlines()
    assert len(out) == 1 and out[0].startswith("D2_rand-top: waiting for ")
    assert "high_error_S2.csv" in out[0]


def test_combined_waits_for_one_sets_metrics(root, capsys):
    path = root.targets_dir / "high_error_S2.csv"
    lines = path.read_text().splitlines()
    path.write_text("\n".join([lines[0]] + [ln.replace("21619", "99999") for ln in lines[1:]])
                    + "\n")
    assert sec_d2_d3.render_d2_rand_top() is None
    out = capsys.readouterr().out.splitlines()
    assert len(out) == 1 and out[0].startswith("D2_rand-top: waiting for metrics rows of the S2")


# ── task 24: paired Wilcoxon brackets in the combined figure ──────────────────

def _brackets(ax):
    return [ln for ln in ax.lines if ln.get_gid() == "bracket"]


def test_combined_brackets_and_axes(root):
    fig = sec_d2_d3.render_d2_rand_top()
    axes = fig.axes
    heights = set()
    for ax in axes:
        br = _brackets(ax)
        assert len(br) == 2
        spans = sorted((min(b.get_xdata()), max(b.get_xdata())) for b in br)
        assert spans == [(0, 1), (2, 3)]
        tops = {max(b.get_ydata()) for b in br}
        assert len(tops) == 1
        heights |= tops
        labels = [t for t in ax.texts if t.get_gid() == "bracket_label"]
        assert len(labels) == 2 and all(t.get_text() == "ns" for t in labels)   # n = 2
    assert len(heights) == 1

    lims = {ax.get_ylim() for ax in axes}
    assert len(lims) == 1
    lo, hi = lims.pop()
    assert hi > 1 and max(heights) < hi
    for ax in axes:
        assert max(ax.get_yticks()) == 1.0
    o = figures.opts
    rho, tau = P.load_metric_records(sec_d2_d3._metrics_path(root, o["corr"], o["mode"]),
                                     o["corr"], o["mode"], root["metrics"]["topk_k"])
    rows = [r for s in ("rand", "S2") for r in sec_d2_d3._load_set(root, s, rho, tau)]
    assert lo == P.metric_ylim(sec_d2_d3._strip_lows(rows, o["seed_std"] == "on"))[0]

    # the [lo, 1] data scale keeps its physical size: d2_metric_h inches
    for ax in axes:
        h = ax.get_position().height * fig.get_size_inches()[1]
        assert abs(h * (1 - lo) / (hi - lo) - o["d2_metric_h"]) < 1e-9

    # labels inside the axes, clear of the title and the letter
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    for ax in axes:
        panel, title = ax.get_window_extent(r), ax.title.get_window_extent(r)
        letters = [t.get_window_extent(r) for t in ax.texts if t.get_gid() == "panel_letter"]
        for t in ax.texts:
            if t.get_gid() != "bracket_label":
                continue
            b = t.get_window_extent(r)
            assert b.y1 <= panel.y1 + 0.5 and not b.overlaps(title)
            assert not any(b.overlaps(L) for L in letters)


def test_stars_boundaries():
    s = sec_d2_d3.stars
    assert s(1.0) == "ns" and s(0.0500001) == "ns"
    assert s(0.05) == "*" and s(0.0100001) == "*"
    assert s(0.01) == "**" and s(0.0010001) == "**"
    assert s(0.001) == "***" and s(0.0001001) == "***"
    assert s(1e-4) == "****" and s(1e-20) == "****"
    assert s(float("nan")) == "n/a"


def test_paired_test_values():
    from scipy.stats import wilcoxon
    rng = np.random.default_rng(0)
    a = rng.normal(0.5, 0.1, 30)
    b = a - rng.normal(0.02, 0.05, 30)
    res = sec_d2_d3.paired_test(a, b)
    p = wilcoxon(a, b).pvalue
    assert res["n"] == 30 and res["p_adj"] == min(1.0, 2 * p)
    assert res["median"] == np.median(a - b) and res["n_greater"] == int(np.sum(a > b))

    hand = sec_d2_d3.paired_test([0.3, 0.5, 0.9, 0.2], [0.1, 0.6, 0.4, 0.2])
    assert hand["n"] == 4 and hand["n_greater"] == 2
    assert abs(hand["median"] - 0.1) < 1e-12            # diffs 0.2, −0.1, 0.5, 0 → 0.1

    a2, b2 = a.copy(), b.copy()
    a2[3], b2[7] = np.nan, np.inf
    res2 = sec_d2_d3.paired_test(a2, b2)
    keep = np.ones(30, bool)
    keep[[3, 7]] = False
    assert res2["n"] == 28
    assert res2["p_adj"] == min(1.0, 2 * wilcoxon(a[keep], b[keep]).pvalue)
    res3 = sec_d2_d3.paired_test(a[:5], np.r_[b[:4], np.nan])
    assert res3["n"] == 4

    empty = sec_d2_d3.paired_test([np.nan], [1.0])
    assert empty["n"] == 0 and empty["label"] == "n/a"


def test_combined_test_notes(root, monkeypatch):
    sec_d2_d3.render_d2_rand_top()
    name, sub = figures.stem("D2_rand-top"), root.figures_dir / figures.subdir("D2_rand-top")
    notes = _paragraphs(sub / f"{name}_caption_notes.txt")
    assert sum(p.startswith("Brackets: two-sided Wilcoxon signed-rank test") for p in notes) == 1
    lines = [p for p in notes if p.startswith("Row ") and "median paired difference" in p]
    assert len(lines) == 8
    o = figures.opts
    rho, tau = P.load_metric_records(sec_d2_d3._metrics_path(root, o["corr"], o["mode"]),
                                     o["corr"], o["mode"], root["metrics"]["topk_k"])
    sig = [p for p in notes if p.startswith("Significance is not size")]
    assert len(sig) == 1
    for s in ("rand", "S2"):
        rows = sec_d2_d3._load_set(root, s, rho, tau)
        res = sec_d2_d3._panel_tests([r["rho"] for r in rows])[1]
        assert sec_d2_d3._signed(res["median"]) in sig[0]
    assert not any("labelled n/a" in p for p in notes)

    # an n/a bracket gets its note
    real = sec_d2_d3._panel_tests

    def with_na(stats_list):
        out = real(stats_list)
        out[1] = dict(out[1], n=0, median=float("nan"), n_greater=0, p=float("nan"),
                      p_adj=float("nan"), label="n/a")
        return out
    monkeypatch.setattr(sec_d2_d3, "_panel_tests", with_na)
    sec_d2_d3.render_d2_rand_top()
    notes = _paragraphs(sub / f"{name}_caption_notes.txt")
    na = [p for p in notes if "labelled n/a" in p]
    assert len(na) == 1 and "no complete pairs" in na[0] and "T–X vs R–X" in na[0]


def test_brackets_only_on_combined(root):
    fig, companion = sec_d2_d3._render_d2("D2_top", "S2")
    for f in (fig, companion):
        for ax in f.axes:
            assert not [a for a in (*ax.lines, *ax.texts)
                        if a.get_gid() in ("bracket", "bracket_label")]
            if ax.get_gid() and ax.get_gid().startswith("metric"):
                assert ax.get_ylim()[1] == 1.0


# ── task 30: the step count as the D3_t table's first line ──

def test_d3_t_table_starts_with_the_step_count(root):
    text = sec_d2_d3.render_d3_t()
    assert text.split("\n")[0] == "% IG: m = 16 steps, midpoint rule"
    path = root.tables_dir / figures.subdir("D3_t") / f"{figures.stem('D3_t')}.tex"
    assert path.read_text() == text


# ── task 35: D2_IxG, the `_oneline` panels for IG (row 1) and IxG (row 2), rerun roots only ──

def fig_signature(fig) -> str:
    """sha256 of what a figure draws: axes positions, limits, titles, labels, tick labels, dot
    offsets, line data, texts, figure size and figure texts."""
    import hashlib
    import json

    def r(a):
        return np.round(np.asarray(a, dtype=float), 6).tolist()
    sig = []
    for ax in fig.axes:
        sig.append(dict(pos=r(ax.get_position().bounds), ylim=r(ax.get_ylim()), xlim=r(ax.get_xlim()),
                        title=ax.get_title(), ylabel=ax.get_ylabel(),
                        xt=[t.get_text() for t in ax.get_xticklabels()],
                        coll=[r(c.get_offsets()) for c in ax.collections],
                        lines=[r(ln.get_xydata()) for ln in ax.lines],
                        texts=[(t.get_text(), r(t.get_position())) for t in ax.texts]))
    sig.append(dict(size=r(fig.get_size_inches()),
                    ftexts=[(t.get_text(), r(t.get_position())) for t in fig.texts]))
    return hashlib.sha256(json.dumps(sig).encode()).hexdigest()


# Taken from the code before task 35 (dev fixture, dev config): the combined figure and its
# `_oneline` companion, notes and drawing; D2_IxG must leave them byte-identical.
COMBINED_NOTES_PIN = "ff360dfec9168fa0aa22f7d187a299f5993fc1b45515ed66b70c8cac4f91bbdc"
COMBINED_FIG_PINS = ["2acd6e90ed8d51326c3405becddf23a365c00648467bfe8c8abcdf971e1855e2",
                     "f9c29be5023798771dca784db87a33d3a872c382ce7ae2361de3ab808a2d4d9a"]
IXG_SHIFT = 1.5           # synthetic IxG T–R values: the IG ones minus this, so row 2 goes lower


def test_combined_and_oneline_unchanged(root, monkeypatch):
    import hashlib
    import json
    figs = []
    draw = sec_d2_d3._draw_combined

    def keep(*a, **k):
        out = draw(*a, **k)
        figs.append(out[0])
        return out
    monkeypatch.setattr(sec_d2_d3, "_draw_combined", keep)
    sec_d2_d3.render_d2_rand_top()
    sub = root.figures_dir / figures.subdir(figures.D2_COMBINED)
    texts = {p.name: p.read_text() for p in sorted(sub.glob("*_caption_notes.txt"))}
    assert len(texts) == 2
    assert hashlib.sha256(json.dumps(texts, sort_keys=True).encode()).hexdigest() == COMBINED_NOTES_PIN
    assert [fig_signature(f) for f in figs] == COMBINED_FIG_PINS


def _write_ixg_metrics(cfg, src):
    """The read root's IxG metrics file: the IG rows of `src`, T–R values minus IXG_SHIFT."""
    import pandas as pd
    o = figures.opts
    df = pd.read_csv(src)
    df.loc[df["comparison"] == "trained_vs_random", "value"] -= IXG_SHIFT
    out = sec_d2_d3._ixg_metrics_path(cfg, o["corr"], o["mode"])
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return out


@pytest.fixture
def rerun(tmp_path):
    """The dev config as a rerun at m = 4: read root tmp_path/main (scan, set files, IxG metrics),
    output root tmp_path/m4 (IG metrics at m = 4: the dev metrics)."""
    figures.configure(config=DEV)
    cfg = figures.cfg
    dev = Path(cfg.output_root)
    if not (dev / "metrics").is_dir():
        pytest.skip("dev fixture or its metrics not built")
    raw = cfg.as_dict()
    raw["output_root"], raw["source_root"] = tmp_path / "m4", tmp_path / "main"
    raw["name_suffix"], raw["ig"]["steps"] = "_m4", 4
    for d in ("scan", "targets"):
        shutil.copytree(dev / d, tmp_path / "main" / d)
    shutil.copytree(dev / "metrics", tmp_path / "m4" / "metrics")
    o = figures.opts
    _write_ixg_metrics(cfg, sec_d2_d3._metrics_path(cfg, o["corr"], o["mode"]))
    return cfg


def _ixg_name(suffix):
    return figures.stem(figures.D2_IXG) + suffix


def test_d2_ixg_main_config_one_line(root, capsys):
    assert sec_d2_d3.render_d2_ixg() is None
    assert capsys.readouterr().out == "D2_IxG: rendered only in a rerun (m<N>) root\n"
    assert not list(root.figures_dir.rglob("*IxG*"))


def test_d2_ixg_figure(rerun):
    fig = sec_d2_d3.render_d2_ixg()
    sub = rerun.figures_dir / figures.subdir(figures.D2_IXG)
    name = _ixg_name("_m4")
    assert name.endswith("_row1_oneline_with_IxG_m4")
    assert (sub / f"{name}.pdf").is_file()
    axes = fig.axes
    assert len(axes) == 8
    letters = [t.get_text() for ax in axes for t in ax.texts if t.get_gid() == "panel_letter"]
    assert letters == [f"({c})" for c in "abcdefgh"]
    # task 44: D4_new_IG-IxG's header layout. Rotated bold method labels left of the rows …
    headers = [t for t in fig.texts if t.get_gid() == "row_header"]
    assert [t.get_text() for t in headers] == list(sec_d2_d3.ROW_HEADERS)
    assert all(t.get_rotation() == 90 and t.get_fontweight() == "bold" for t in headers)
    assert headers[0].get_position()[1] > headers[1].get_position()[1]
    assert all(t.get_position()[0] < min(ax.get_position().x0 for ax in axes) for t in headers)
    assert len({round(ax.get_position().y1, 6) for ax in axes}) == 2
    # … bold set supertitles with the real n over columns 1–2 and 3–4 …
    supers = [t for t in fig.texts if t.get_gid() == "half_title"]
    o = figures.opts
    rho, tau = P.load_metric_records(sec_d2_d3._metrics_path(rerun, o["corr"], o["mode"]),
                                     o["corr"], o["mode"], rerun["metrics"]["topk_k"])
    n = [len(sec_d2_d3._load_set(rerun, s, rho, tau)) for s in ("rand", "S2")]
    assert [t.get_text() for t in supers] == [f"{n[0]} random points", f"{n[1]} worst points"]
    assert all(t.get_fontweight() == "bold" for t in supers)
    for t, (c1, c2) in zip(supers, ((0, 1), (2, 3))):
        x0, x1 = axes[c1].get_position().x0, axes[c2].get_position().x1
        assert t.get_position()[0] == pytest.approx((x0 + x1) / 2)
        assert t.get_position()[1] > max(ax.get_position().y1 for ax in axes)
    # … and one-line panel titles without the points line
    for r in range(2):
        row = axes[4 * r: 4 * r + 4]
        assert [ax.get_gid() for ax in row] == [f"metric:r{r + 1}:c{c}" for c in range(1, 5)]
        assert [ax.get_title() for ax in row] == [P.RHO_TITLE, P.TAU_TITLE] * 2
    # one y-range over all 8, from the dots of both rows and both sets
    lims = {ax.get_ylim() for ax in axes}
    assert len(lims) == 1
    lows = []
    for csv in (sec_d2_d3._metrics_path(rerun, o["corr"], o["mode"]),
                sec_d2_d3._ixg_metrics_path(rerun, o["corr"], o["mode"])):
        rho, tau = P.load_metric_records(csv, o["corr"], o["mode"], rerun["metrics"]["topk_k"])
        for s in ("rand", "S2"):
            lows += sec_d2_d3._strip_lows(sec_d2_d3._load_set(rerun, s, rho, tau), False)
    lo = lims.pop()[0]
    assert lo == P.metric_ylim(lows)[0] and lo < -0.2           # IxG row pulls it down
    for ax in axes:
        assert len(_brackets(ax)) == 2
    notes = _paragraphs(sub / f"{name}_caption_notes.txt")
    assert notes[-2:] == ["IG: m = 4 steps, midpoint rule.", "IxG: one gradient at x."]
    assert notes[0].startswith("Layout: row 1 (a)–(d) Integrated Gradients (IG) at m = 4")
    assert any("All eight panels share one y-axis range" in p for p in notes)
    assert any(p.startswith("IxG (Input × Gradient) = X ⊙ ∂f/∂x") for p in notes)
    bracket_lines = [p for p in notes if re.match(r"(IG|IxG) \([a-h]\), ", p)]
    assert len(bracket_lines) == 16
    assert {p.split(",")[0] for p in bracket_lines} == {
        f"{m} ({c})" for m, cs in (("IG", "abcd"), ("IxG", "efgh")) for c in cs}
    assert not any("row 1: random set" in p for p in notes)
    assert not (rerun.read_root / "figures").exists()


def test_d2_ixg_m6_name(rerun):
    raw = rerun.as_dict()
    raw["output_root"], raw["name_suffix"], raw["ig"]["steps"] = (
        Path(raw["output_root"]).parent / "m6", "_m6", 6)
    shutil.copytree(Path(raw["output_root"]).parent / "m4" / "metrics", rerun.metrics_dir)
    sec_d2_d3.render_d2_ixg()
    sub = rerun.figures_dir / figures.subdir(figures.D2_IXG)
    assert (sub / f"{_ixg_name('_m6')}.pdf").is_file()
    assert _paragraphs(sub / f"{_ixg_name('_m6')}_caption_notes.txt")[-2] == \
        "IG: m = 6 steps, midpoint rule."


def test_d2_ixg_waits_for_the_ixg_metrics(rerun, capsys):
    o = figures.opts
    sec_d2_d3._ixg_metrics_path(rerun, o["corr"], o["mode"]).unlink()
    assert sec_d2_d3.render_d2_ixg() is None
    out = capsys.readouterr().out.splitlines()
    assert len(out) == 1
    assert out[0].startswith("D2_IxG: waiting for ") and "per_target_metrics_ixg_" in out[0]
    assert "run_07_metrics.py --ixg" in out[0]
    assert not list(rerun.output_root.rglob("*IxG*"))
    # the combined figure and `_oneline` do not wait for it
    assert sec_d2_d3.render_d2_rand_top() is not None
    sub = rerun.figures_dir / figures.subdir(figures.D2_COMBINED)
    name = figures.stem(figures.D2_COMBINED)
    assert len(list(sub.glob(f"*{name}_m4.pdf"))) == 1
    assert len(list(sub.glob(f"*{name}_oneline_m4.pdf"))) == 1
