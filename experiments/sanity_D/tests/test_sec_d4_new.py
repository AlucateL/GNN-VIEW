"""D4_new section (task 26): AOPC, faithfulness correlation, summary file, figure, waiting.

Each render test points the dev config at its own tmp_path output root, with the dev
fixture's scan and set files copied in, synthetic curves and fields files, and synthetic
tensors in place of the stored ones, so nothing under `_dev/` is touched.
"""

import re
import shutil
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from sanity_d import figures, sec_d4, sec_d4_new as S
from sanity_d.sec_d2_d3 import stars
from sanity_d import perturbation as PT
from sanity_d import store
from sanity_d import targets as TG

DEV = "experiments/sanity_D/config_dev.yaml"
KS = [5, 50, 500, 5000, 50000, 500000]
FKS = [1, 2, 5, 10, 20, 50, 100]


@pytest.fixture(autouse=True)
def _reset():
    figures.reset()
    yield
    figures.reset()


@pytest.fixture
def root(tmp_path, monkeypatch):
    """Dev config with its output root moved to tmp_path; scan and set files copied in; the
    stored tensors replaced by synthetic ones (seeded per target)."""
    figures.configure(config=DEV)
    cfg = figures.cfg
    dev_scan, dev_targets = cfg.scan_dir, cfg.targets_dir
    cfg.as_dict()["output_root"] = tmp_path
    shutil.copytree(dev_scan, cfg.scan_dir)
    shutil.copytree(dev_targets, cfg.targets_dir)
    monkeypatch.setattr(S, "_load_tensors", lambda cfg, tid: _tensors(tid))
    return cfg


def _tensors(tid):
    rng = np.random.default_rng(PT.target_hash(tid))
    return {k: rng.random(store.TENSOR_SHAPE, dtype=np.float32) for k in ("trained", "input")}


def _members(cfg):
    return {t.target_id: t for s in (TG.RANDOM, "S2") for t in TG.targets_of_set(cfg, s)}


def _curve_rows(tid, scale=1.0):
    rows = []
    for j, k in enumerate(KS):
        rows.append(dict(target_id=tid, condition="trained_ig", draw="", k=k,
                         change=scale * (j + 2), device="cpu"))
        rows.append(dict(target_id=tid, condition="random_ig_s0", draw="", k=k,
                         change=scale * 50, device="cpu"))
    for j, k in enumerate(KS):
        rows += [dict(target_id=tid, condition="random_entries", draw=d, k=k,
                      change=scale * (j + 1) * (d + 1) / 10, device="cpu") for d in range(3)]
    rows.append(dict(target_id=tid, condition="all", draw="", k="all", change=scale * 10,
                     device="cpu"))
    return rows


def _input_rows(tid, scale=1.0):
    """The Step 7e file's rows for one target: input_entries per finite k, then all_check."""
    return ([dict(target_id=tid, condition="input_entries", draw="", k=k,
                  change=scale * (j + 1.5) / 2, device="mps") for j, k in enumerate(KS)]
            + [dict(target_id=tid, condition="all_check", draw="", k="all", change=scale * 10,
                    device="mps")])


def _field_rows(tid, singles, scale=1.0):
    rows = []
    for cond, base in (("field_trained", 3), ("field_input", 2)):
        rows += [dict(target_id=tid, condition=cond, draw="", k=k, change=scale * (base + j),
                      device="cpu") for j, k in enumerate(FKS)]
    for j, k in enumerate(FKS):
        rows += [dict(target_id=tid, condition="field_random", draw=d, k=k,
                      change=scale * (j + d) / 4, device="cpu") for d in range(3)]
    rows.append(dict(target_id=tid, condition="field_all", draw="", k=PT.N_FIELDS,
                     change=scale * 10, device="cpu"))
    rows += [dict(target_id=tid, condition="single_field", draw="", k=r, change=float(v),
                  device="cpu") for r, v in enumerate(singles)]
    return rows


def _write(cfg, constant=()):
    """Curves and fields files for every member of rand and S2. A target in `constant` gets
    166 equal single-field changes."""
    for i, (tid, t) in enumerate(_members(cfg).items()):
        PT.append_rows(PT.curves_path(cfg), _curve_rows(tid, 1 + i))
        PT.append_rows(S.input_entries_path(cfg), _input_rows(tid, 1 + i))
        shares = PT.field_shares(_tensors(tid)["trained"], PT.identity_flat(t.node, t.component))
        singles = np.full(PT.N_FIELDS, .5) if tid in constant else shares + .01 * np.arange(PT.N_FIELDS) % 7
        PT.append_rows(PT.fields_path(cfg), _field_rows(tid, singles, 1 + i))


def _index(rows):
    return S.index_rows([{**r, "k": str(r["k"]), "draw": str(r["draw"])} for r in rows])


# ── AOPC ──────────────────────────────────────────────────────────────────────

def test_aopc_is_the_mean_over_the_finite_k_only():
    m = np.array([[1., 2., 3., 1000.], [2., 4., 6., -5.]])   # last column = "all"
    assert np.allclose(S.aopc(m), [2., 4.])


def test_random_aopc_is_mean_over_k_of_the_draw_averaged_change():
    by_key = _index(_curve_rows("a") + _input_rows("a"))
    m = S.curve_matrices(by_key, ["a"], S.ENTRY_CURVES, KS, S.ENTRY_ALL, 3)
    draw_mean = [np.mean([(j + 1) * (d + 1) / 10 for d in range(3)]) for j in range(len(KS))]
    assert np.allclose(m["random_entries"][0, :-1], draw_mean)
    assert np.isclose(S.aopc(m["random_entries"])[0], np.mean(draw_mean))
    assert m["random_entries"][0, -1] == 10            # the shared "all" row, not in AOPC


def test_wrong_number_of_draws_raises():
    rows = [r for r in _curve_rows("a") + _input_rows("a") if not (r["condition"] == "random_entries"
                                               and r["k"] == 50 and r["draw"] == 2)]
    with pytest.raises(ValueError, match="random_entries"):
        S.curve_matrices(_index(rows), ["a"], S.ENTRY_CURVES, KS, S.ENTRY_ALL, 3)


def test_legend_is_median_of_aopcs_not_aopc_of_median_curve():
    import matplotlib.pyplot as plt
    f3 = figures.builder()
    # 3 targets, 2 finite k + all. Per-target AOPCs: 5, 1, 2 -> median 2.
    # Median curve: (1, 2) -> AOPC 1.5.
    m = np.array([[0., 10., 9.], [1., 1., 9.], [2., 2., 9.]])
    curves = (S.ENTRY_CURVES[0],)
    fig, ax = plt.subplots()
    x = np.array([sec_d4.K0_X, 5., 50., 4e6])
    S._draw_curves(ax, f3, "rand", curves, {"trained_ig": m}, {"trained_ig": S.aopc(m)},
                   x, ["0", "5", "50", "all"], False, 1.5, 1.5, fields=False)
    text = ax.get_legend().get_texts()[0].get_text()
    assert np.isclose(np.median(S.aopc(m)), 2.0)
    assert np.isclose(S.aopc(np.median(m, axis=0)[None]), 1.5)
    assert text == "AOPC 2σ"
    plt.close(fig)


def test_fmt2_two_significant_digits():
    assert [S._fmt2(v) for v in (0.4234, 0.021345, 1.7234, 12.6, 0.0)] == \
        ["0.42", "0.021", "1.7", "13", "0"]


# ── correlation ───────────────────────────────────────────────────────────────

def test_correlation_uses_field_shares_not_rankings_shares():
    rng = np.random.default_rng(0)
    trained = rng.random(store.TENSOR_SHAPE)
    identity = PT.identity_flat(100, "temperature@925")
    trained.reshape(-1)[identity] = 1e5          # the identity entry dominates its row
    shares = PT.field_shares(trained, identity)
    # rankings.npz-style shares: identity entry included
    a = np.abs(trained)
    with_identity = (a.sum(axis=1).reshape(-1)) / a.sum()
    changes = shares.copy()                      # changes follow the identity-excluded shares
    got = S.target_correlations({"trained": trained, "input": trained}, identity, changes)
    assert np.isclose(got["trained"][0], 1.0)
    assert np.isclose(got["trained"][1], 1.0)
    assert not np.isclose(S.correlation(changes, with_identity)[0], 1.0)


def test_constant_changes_or_shares_give_nan():
    assert all(np.isnan(S.correlation(np.full(166, .3), np.arange(166.))))
    assert all(np.isnan(S.correlation(np.arange(166.), np.full(166, 1 / 166))))
    p, s = S.correlation(np.arange(166.), np.arange(166.) ** 2)
    assert np.isclose(p, stats.pearsonr(np.arange(166.), np.arange(166.) ** 2).statistic)
    assert np.isclose(s, 1.0)


# ── paired statistics ─────────────────────────────────────────────────────────

def test_wilcoxon_matches_scipy_and_bonferroni():
    rng = np.random.default_rng(1)
    a, b = rng.random(30), rng.random(30)
    b[:3] = a[:3]                                # 3 ties
    t = S.paired(a, b)
    assert t["p"] == stats.wilcoxon(a, b).pvalue
    assert t["p_adj"] == min(1.0, S.M_TESTS * t["p"])
    assert t["ties"] == 3
    assert t["greater"] == int(np.sum(a > b))    # strict: ties are not "greater"
    assert S.bonferroni(0.5) == 1.0 and S.M_TESTS == 6


def test_paired_skips_nan_and_all_ties_is_nan():
    t = S.paired([1., np.nan, 3.], [0., 1., 1.])
    assert t["n"] == 2
    t = S.paired([1., 2.], [1., 2.])
    assert np.isnan(t["p"]) and np.isnan(t["p_adj"]) and t["ties"] == 2 and t["greater"] == 0


# ── render: summary, figure, waiting, errors ──────────────────────────────────

def test_summary_file(root):
    _write(root)
    S.render_d4_new()
    path = S.summary_path()
    assert path == root.figures_dir / "perturbation" / "D4_new_rand-S2_summary.txt"
    text = path.read_text()
    assert "m = 6" in text and "p_adj = min(1, 6·p)" in text
    assert "single entries, input magnitude" in text
    assert text.count("AOPC single entries, trained − input-only: n ") == 2
    assert "summary_fields.txt" in text and "config_dev.yaml" in text
    assert text.endswith("\n\n" + figures.steps_line() + "\n")              # the last paragraph
    assert not re.search(r"\b(pass|fail)(ed|es)?\b", text.replace("No pass or fail threshold", ""))
    # every printed p_adj is min(1, 6 p) of its p, to the printed precision
    pairs = re.findall(r"p (\S+), p_adj (\S+)", text)
    assert len(pairs) == 2 * S.M_TESTS
    for p, padj in pairs:
        if p != "n/a":
            assert np.isclose(float(padj), min(1., 6 * float(p)), rtol=1e-2)
    # the same bytes on a rerun, and in the other y-scale
    figures.configure(d4_log="on")
    S.render_d4_new()
    assert path.read_text() == text


def test_summary_p_values_match_scipy(root):
    _write(root)
    S.render_d4_new()
    text = S.summary_path().read_text()
    rand = TG.targets_of_set(root, TG.RANDOM)
    # rebuild the rand entries test from the files themselves
    by_key = S.index_rows(PT.read_curves(PT.curves_path(root))
                          + PT.read_curves(S.input_entries_path(root)))
    e = S.curve_matrices(by_key, [t.target_id for t in rand], S.ENTRY_CURVES, KS, S.ENTRY_ALL, 3)
    a, b = S.aopc(e["trained_ig"]), S.aopc(e["random_entries"])
    want = stats.wilcoxon(a, b).pvalue
    got = re.search(r"== rand.*?AOPC single entries, trained − random: .*? p (\S+),", text, re.S)
    assert got and got.group(1) == f"{want:.2e}"


def test_figure_axes_letters_legends_and_k0(root):
    _write(root)
    fig = S.render_d4_new()
    assert len(fig.axes) == 6
    letters = [t.get_text() for ax in fig.axes for t in ax.texts if t.get_gid() == "panel_letter"]
    assert letters == [f"({c})" for c in "abcdef"]
    for r in range(2):
        e, f, c = fig.axes[3 * r: 3 * r + 3]
        assert c.get_ylim()[0] == -1 and c.get_ylim()[1] > 1
        assert c.get_legend() is None
        for ax, n in ((e, 3), (f, 3)):
            leg = ax.get_legend()
            texts = [t.get_text() for t in leg.get_texts()]
            assert len(texts) == n
            assert all(re.fullmatch(r"AOPC [0-9.]+σ", t) for t in texts)
            assert leg.get_title().get_text() == ""
            assert not any("random model" in t for t in texts)
            lines = [ln for ln in ax.get_lines() if ln.get_gid() in dict(
                (c[0], 1) for c in S.ENTRY_CURVES + S.FIELD_CURVES)]
            assert len(lines) == n
            assert not any(str(ln.get_gid()).startswith("random_ig") for ln in ax.get_lines())
        assert e.get_lines()[0].get_xdata()[0] == sec_d4.K0_X
        assert f.get_lines()[0].get_xdata()[0] == S.FIELD_K0_X
        assert e.get_lines()[0].get_ydata()[0] == 0
    assert (root.figures_dir / "perturbation" / "Fig_sanity_del_2_D4_new_rand-S2_xlog-ylin.pdf").is_file()
    assert (root.figures_dir / "perturbation" / "Fig_sanity_del_2_D4_new_rand-S2_xlog-ylin_caption_notes.txt").is_file()

    figures.configure(d4_log="on")
    fig = S.render_d4_new()
    for r in range(2):
        e, f = fig.axes[3 * r: 3 * r + 2]
        assert e.get_lines()[0].get_xdata()[0] == 5
        assert f.get_lines()[0].get_xdata()[0] == 1
        assert e.get_yscale() == "log" and f.get_yscale() == "log"
    assert (root.figures_dir / "perturbation" / "D4_new_rand-S2_xlog-ylog.pdf").is_file()


def test_all_equal_target_is_nan_and_counted(root):
    tid = TG.targets_of_set(root, TG.RANDOM)[0].target_id
    _write(root, constant=(tid,))
    fig = S.render_d4_new()
    n = len(TG.targets_of_set(root, TG.RANDOM))
    assert f"{n - 1} random points" in fig.axes[2].get_title().replace("\n", " ")
    text = S.summary_path().read_text()
    block = text.split("== rand")[1].split("\n== ")[0]
    assert re.search(rf"Pearson, trained IG .* {n - 1} +1$", block, re.M)
    notes = (root.figures_dir / "perturbation" / "Fig_sanity_del_2_D4_new_rand-S2_xlog-ylin_caption_notes.txt").read_text()
    assert f"rand: 1 trained, 1 input-only of {n}" in notes
    assert "summary file D4_new_rand-S2_summary.txt." in notes and "<set>" not in notes
    assert notes.rstrip("\n").endswith("\n\n" + figures.steps_line())
    assert "input magnitude is not an explanation of the model" in notes
    assert "near-flat" not in notes and "expected near 0" not in notes


def test_waits_without_fields_file(root, capsys):
    for i, tid in enumerate(_members(root)):
        PT.append_rows(PT.curves_path(root), _curve_rows(tid, 1 + i))
        PT.append_rows(S.input_entries_path(root), _input_rows(tid, 1 + i))
    assert S.render_d4_new() is None
    out = capsys.readouterr().out.splitlines()
    assert len(out) == 1, out
    assert re.fullmatch(r"D4_new: waiting for perturbation/per_target_fields\.csv "
                        r"\(Step 7b, run_08_perturbation\.py --fields\)", out[0])
    assert not (root.figures_dir / "perturbation").exists()


# ── task 46: the input-magnitude single-entry line (Step 7e) ─────────────────────

def test_waits_without_input_entries_file(root, capsys):
    _write(root)
    S.input_entries_path(root).unlink()
    assert S.render_d4_new() is None
    out = capsys.readouterr().out.splitlines()
    assert len(out) == 1, out
    assert out[0].startswith("D4_new: waiting for perturbation/input_curves.csv (")
    assert "--input-entries under the main config" in out[0]
    assert not (root.figures_dir / "perturbation").exists()


def test_input_entries_missing_target_raises(root):
    _write(root)
    path = S.input_entries_path(root)
    first = TG.targets_of_set(root, "S2")[0].target_id
    kept = [r for r in PT.read_curves(path) if r["target_id"] != first]
    path.unlink()
    PT.append_rows(path, kept)
    with pytest.raises(ValueError, match=f"no input_entries rows for 1 target.*{re.escape(first)}"):
        S.render_d4_new()


@pytest.mark.parametrize("log", ["off", "on"])
def test_input_entries_line_in_every_single_entry_panel(root, log):
    _write(root)
    figures.configure(d4_log=log)
    fig = S.render_d4_new()
    rows = [r for r in PT.read_curves(S.input_entries_path(root)) if r["condition"] != "all_check"]
    by_key = S.index_rows(PT.read_curves(PT.curves_path(root)) + rows)
    for r, s in enumerate((TG.RANDOM, "S2")):
        e = fig.axes[3 * r]
        gids = [ln.get_gid() for ln in e.get_lines() if ln.get_gid() in S.KEY_ORDER]
        assert sorted(gids) == sorted(["trained_ig", "random_entries", "input_entries"])
        ln = next(ln for ln in e.get_lines() if ln.get_gid() == "input_entries")
        assert ln.get_color() == S.INPUT_COLOUR
        assert ln.get_linestyle() == next(l for l in fig.axes[3 * r + 1].get_lines()
                                          if l.get_gid() == "field_input").get_linestyle()
        ids = [t.target_id for t in TG.targets_of_set(root, s)]
        m = S.curve_matrices(by_key, ids, S.ENTRY_CURVES, KS, S.ENTRY_ALL, 3)["input_entries"]
        med = np.median(m, axis=0)
        y = ln.get_ydata()
        if log == "off":
            assert y[0] == 0 and np.allclose(y[1:], med)
        else:
            assert np.allclose(y, med)
        legend = [t.get_text() for t in e.get_legend().get_texts()]
        assert legend[1] == f"AOPC {S._fmt2(float(np.median(S.aopc(m))))}σ"


def test_missing_member_raises(root):
    _write(root)
    path = PT.fields_path(root)
    first = TG.targets_of_set(root, "S2")[0].target_id
    keep = [r for r in PT.read_curves(path) if r["target_id"] != first]
    path.unlink()
    PT.append_rows(path, keep)
    with pytest.raises(ValueError, match="missing from perturbation/per_target_fields.csv"):
        S.render_d4_new()


def test_wrong_row_count_raises(root):
    _write(root)
    path = PT.fields_path(root)
    rows = PT.read_curves(path)[:-1]
    path.unlink()
    PT.append_rows(path, rows)
    with pytest.raises(ValueError, match="row count"):
        S.render_d4_new()


def test_inactive_set_raises(root):
    root.as_dict()["active_sets"] = ["S1"]
    with pytest.raises(ValueError, match="not in active_sets"):
        S.render_d4_new()


# ── task 29: key below each row, compact legends, headroom, column-3 gap ─────────

KEY_LABELS = ["trained model IG", "input magnitude", "at random (mean of 3 draws)",
              "median over targets", "25–75th percentile"]


def _keys(fig):
    return [leg for leg in fig.legends if leg.get_gid() == "condition_key"]


def _key_texts(fig, key):
    """The key's entries, with those of its wrapped style line (task 39) if there is one."""
    i = fig.legends.index(key)
    nxt = fig.legends[i + 1:i + 2]
    extra = nxt[0].get_texts() if nxt and nxt[0].get_gid() == "condition_key_style" else []
    return [t.get_text() for t in (*key.get_texts(), *extra)]


def _key_order_labels(ax):
    """The panel's line labels in KEY_ORDER: what its legend must show, in that order."""
    lines = {ln.get_gid(): ln.get_label() for ln in ax.get_lines() if ln.get_gid() in S.KEY_ORDER}
    return [lines[c] for c in S.KEY_ORDER if c in lines]


def legend_covers_a_point(ax) -> bool:
    """True if a drawn point of the panel's curves lies inside its legend's bounding box."""
    renderer = ax.figure.canvas.get_renderer()
    b = ax.get_legend().get_window_extent(renderer)
    for ln in ax.get_lines():
        if ln.get_gid() not in S.KEY_ORDER:
            continue
        pts = np.column_stack([ln.get_xdata(), ln.get_ydata()]).astype(float)
        px = ax.transData.transform(pts[np.isfinite(pts).all(axis=1)])
        if np.any((px[:, 0] >= b.x0) & (px[:, 0] <= b.x1) & (px[:, 1] >= b.y0) & (px[:, 1] <= b.y1)):
            return True
    return False


@pytest.mark.parametrize("log", ["off", "on"])
def test_two_keys_compact_legends_in_key_order_clear_of_points(root, log):
    _write(root)
    figures.configure(d4_log=log)
    fig = S.render_d4_new()
    keys = _keys(fig)
    assert len(keys) == 2
    for k in keys:
        assert k.get_title().get_text() == "Top-k removed, ranked by:"
        assert _key_texts(fig, k) == KEY_LABELS
        assert not k.get_frame_on()
    # one key under each row: below row r's panels and above row r + 1's titles
    renderer = fig.canvas.get_renderer()
    tops = sorted((k.get_window_extent(renderer) for k in keys), key=lambda b: -b.y1)
    for r, kb in enumerate(tops):
        row = fig.axes[3 * r: 3 * r + 3]
        assert kb.y1 < min(ax.get_tightbbox(renderer).y0 for ax in row)
        if r == 0:
            assert kb.y0 > max(ax.get_tightbbox(renderer).y1 for ax in fig.axes[3:6])
    for r in range(2):
        for ax in fig.axes[3 * r: 3 * r + 2]:
            assert [t.get_text() for t in ax.get_legend().get_texts()] == _key_order_labels(ax)
            assert not legend_covers_a_point(ax)


def test_single_entry_legend_has_input_magnitude_in_key_order(root):
    _write(root)
    fig = S.render_d4_new()
    e, f = fig.axes[0], fig.axes[1]
    # single-entry panel (task 46): trained, input magnitude, random
    want = {ln.get_gid(): ln.get_label() for ln in e.get_lines()}
    assert [t.get_text() for t in e.get_legend().get_texts()] == [
        want["trained_ig"], want["input_entries"], want["random_entries"]]
    # field panel: trained, input magnitude, random
    want = {ln.get_gid(): ln.get_label() for ln in f.get_lines()}
    assert [t.get_text() for t in f.get_legend().get_texts()] == [
        want["field_trained"], want["field_input"], want["field_random"]]


def test_column3_gap_smaller_panels_not_smaller(root):
    _write(root)
    fig = S.render_d4_new()
    fig_w = fig.get_figwidth()
    o = figures.opts
    tick_w = o["metric_ylab_w"]
    old_gaps = (sec_d4.PANEL_GAP + tick_w, sec_d4.PANEL_GAP + tick_w + sec_d4.YLAB_W)
    old_free = fig_w - sec_d4.YLAB_W - tick_w - sec_d4.R_PAD - sum(old_gaps)
    old_w = [old_free * r / sum(S.COL_RATIOS) for r in S.COL_RATIOS]
    for r in range(2):
        a, b, c = (ax.get_position() for ax in fig.axes[3 * r: 3 * r + 3])
        gap = (c.x0 - b.x1) * fig_w
        assert gap < old_gaps[1] - 1e-9
        assert np.isclose(gap, S.CORR_GAP + tick_w + sec_d4.YLAB_W)
        for pos, w in zip((a, b, c), old_w):
            assert pos.width * fig_w >= w - 1e-9
        assert fig.axes[3 * r + 2].get_ylim()[0] == -1


def test_headroom_raises_when_the_legend_cannot_clear():
    import matplotlib.pyplot as plt
    f3 = figures.builder()
    fig, ax = plt.subplots(figsize=(1.0, .6))
    x = np.array([1., 2., 3.])
    y = np.array([1., 1., 1.])                   # flat at the top: the legend sits on it
    ax.plot(x, y, gid="trained_ig", label="AOPC 1σ")
    ax.set_xlim(1, 3)
    S.compact_legend(ax, f3)
    with pytest.raises(RuntimeError, match="legend still covers"):
        S.fit_headroom(ax, x, {"trained_ig": (np.ones(3), np.ones(3), np.ones(3))}, False)
    plt.close(fig)


# ── task 39: column-3 bracket, median / band key entries ─────────────────────────

@pytest.mark.parametrize("log", ["off", "on"])
def test_column3_bracket_is_the_summary_test(root, log):
    _write(root)
    figures.configure(d4_log=log)
    fig = S.render_d4_new()
    text = S.summary_path().read_text()
    blocks = re.split(r"\n== ", text)[1:]
    assert len(blocks) == 2
    for r, block in enumerate(blocks):
        c = fig.axes[3 * r + 2]
        lines = [a for a in c.get_lines() if a.get_gid() == "bracket"]
        labels = [t for t in c.texts if t.get_gid() == "bracket_label"]
        assert len(lines) == 1 and len(labels) == 1
        m = re.search(r"Pearson ρ, trained − input-only: .*? p_adj (\S+)", block)
        p_adj = float(m.group(1))
        assert labels[0].get_text() == stars(p_adj)
        # the bracket spans the two categories, between 1 and the axis top
        assert list(lines[0].get_xdata()) == [0, 0, 1, 1]
        y = max(lines[0].get_ydata())
        assert 1 < y < c.get_ylim()[1]
        # ticks stop at 1, the axis grows above it; [−1, 1] keeps the curve panels' height
        assert max(c.get_yticks()) == 1 and c.get_ylim()[1] > 1
        e = fig.axes[3 * r].get_position()
        pos = c.get_position()
        h = fig.get_figheight()
        assert np.isclose(pos.y0, e.y0)
        assert np.isclose(pos.height * h * 2 / (c.get_ylim()[1] + 1), e.height * h)
    notes = (root.figures_dir / "perturbation"
             / "Fig_sanity_del_2_D4_new_rand-S2_xlog-ylin_caption_notes.txt")
    if log == "off":
        n = notes.read_text()
        assert "Bonferroni-corrected over the m = 6" in n and "**** ≤ 0.0001" in n


def test_bracket_matches_d2_physical_size(root):
    """The line's offset above 1 and its end ticks keep D2's height in inches."""
    from sanity_d import plot_common as P
    from sanity_d.sec_d2_d3 import BRACKET_TICK, BRACKET_Y
    panel_h = figures.opts["d4n_panel_h"]
    y, tick, hi = S.bracket_geometry(panel_h)
    d2 = figures.opts["d2_metric_h"] / (1 - P.METRIC_AXIS_LO)
    ours = panel_h / 2
    assert np.isclose((y - 1) * ours, (BRACKET_Y - 1) * d2)
    assert np.isclose(tick * ours, BRACKET_TICK * d2)
    assert hi > y


def test_key_style_entries_neutral(root):
    _write(root)
    fig = S.render_d4_new()
    f3 = figures.builder()
    for k in _keys(fig):
        i = fig.legends.index(k)
        handles = [*k.legend_handles]
        nxt = fig.legends[i + 1:i + 2]
        if nxt and nxt[0].get_gid() == "condition_key_style":
            handles += nxt[0].legend_handles
        assert len(handles) == 5
        line, patch = handles[3], handles[4]
        cond = {S.TRAINED_COLOUR, S.RANDOM_COLOUR, S.INPUT_COLOUR}
        assert line.get_color() == f3.UI_TXT and line.get_color() not in cond
        assert line.get_linestyle() == "-"
        from matplotlib.colors import to_hex
        assert to_hex(patch.get_facecolor()) == f3.PALETTE["ui"]["textDim"]


# ── merged rows under a rerun config (task 34) ────────────────────────────────

# sha256 of the caption notes and summary written under the main config before task 34
# (`_texts`, d4_log off then on); the merged reader must not change them. Re-pinned by task 46
# (input-magnitude single-entry line: input_curves.csv input line, the new AOPC row and test,
# m = 6, the column-1 and bracket notes, "Device: cpu, mps" from the fixture's input rows).
MAIN_TEXTS_PIN = "bd440c7054bad490a08dc0a1aa16484ea2ad72bd834a7b9428ec1cae96339331"


def _texts(cfg, tmp_path) -> str:
    import hashlib
    import json
    d = cfg.figures_dir / "perturbation"
    texts = {p.name: p.read_text().replace(str(tmp_path), "<tmp>") for p in sorted(d.glob("*.txt"))}
    return hashlib.sha256(json.dumps(texts, sort_keys=True).encode()).hexdigest()


def test_main_config_texts_unchanged(root, tmp_path):
    _write(root)
    S.render_d4_new()
    figures.configure(d4_log="on")
    S.render_d4_new()
    assert _texts(root, tmp_path) == MAIN_TEXTS_PIN


@pytest.fixture
def rerun(tmp_path, monkeypatch):
    """Dev config as a rerun at m = 4: read root tmp_path/main (scan, set files, reference
    perturbation files), output root tmp_path/m4 (ranked files, figures)."""
    figures.configure(config=DEV)
    cfg = figures.cfg
    dev_scan, dev_targets = cfg.scan_dir, cfg.targets_dir
    raw = cfg.as_dict()
    raw["output_root"], raw["source_root"] = tmp_path / "m4", tmp_path / "main"
    raw["name_suffix"], raw["ig"]["steps"] = "_m4", 4
    shutil.copytree(dev_scan, cfg.scan_dir)
    shutil.copytree(dev_targets, cfg.targets_dir)
    monkeypatch.setattr(S, "_load_tensors", lambda cfg, tid: _tensors(tid))
    return cfg


RANKED_SHIFT = 100                                    # ranked trained values: reference + this


def _write_rerun(cfg, ranked=True):
    """Reference files in the read root as `_write`; ranked files in the output root whose
    trained_ig / field_trained rows are the reference ones + RANKED_SHIFT."""
    for i, (tid, t) in enumerate(_members(cfg).items()):
        curves = _curve_rows(tid, 1 + i)
        shares = PT.field_shares(_tensors(tid)["trained"], PT.identity_flat(t.node, t.component))
        fields = _field_rows(tid, shares + .01 * np.arange(PT.N_FIELDS) % 7, 1 + i)
        PT.append_rows(PT.reference_curves_path(cfg), curves)
        PT.append_rows(S.input_entries_path(cfg), _input_rows(tid, 1 + i))
        PT.append_rows(PT.reference_fields_path(cfg), fields)
        if not ranked:
            continue
        all_row = next(r for r in curves if r["condition"] == "all")
        PT.append_rows(PT.ranked_curves_path(cfg),
                       [{**r, "change": r["change"] + RANKED_SHIFT, "device": "mps"}
                        for r in curves if r["condition"] == "trained_ig"]
                       + [{**all_row, "condition": "all_check", "device": "mps"}])
        PT.append_rows(PT.ranked_fields_path(cfg),
                       [{**r, "change": r["change"] + RANKED_SHIFT, "device": "mps"}
                        for r in fields if r["condition"] == "field_trained"])


def test_rerun_renders_from_the_merged_rows(rerun):
    _write_rerun(rerun)
    fig = S.render_d4_new()
    out = rerun.output_root / "figures" / "perturbation"
    assert (out / "Fig_sanity_del_2_D4_new_rand-S2_xlog-ylin_m4.pdf").is_file()
    text = (out / "D4_new_rand-S2_summary_m4.txt").read_text()
    notes = (out / "Fig_sanity_del_2_D4_new_rand-S2_xlog-ylin_m4_caption_notes.txt").read_text()
    for t in (text, notes):
        assert t.rstrip("\n").endswith("IG: m = 4 steps, midpoint rule.")
    assert "Device: cpu, mps" in notes
    # trained curves from the ranked files, the rest from the reference files
    rand = [t.target_id for t in TG.targets_of_set(rerun, TG.RANDOM)]
    ref = S.index_rows(PT.read_curves(PT.reference_curves_path(rerun))
                       + PT.read_curves(S.input_entries_path(rerun)))
    want = np.median(S.aopc(S.curve_matrices(ref, rand, S.ENTRY_CURVES, KS, S.ENTRY_ALL, 3)
                            ["trained_ig"])) + RANKED_SHIFT
    got = re.search(r"== rand.*?single entries, trained model IG +(\S+)", text, re.S).group(1)
    assert got == S._g(want)
    e_rand = fig.axes[0]
    trained = next(ln for ln in e_rand.get_lines() if ln.get_gid() == "trained_ig")
    assert np.all(trained.get_ydata()[1:-1] > RANKED_SHIFT)
    # both files of each pair named in the summary
    for name in ("main/perturbation/per_target_curves.csv", "m4/perturbation/ranked_curves.csv",
                 "main/perturbation/per_target_fields.csv", "m4/perturbation/ranked_fields.csv",
                 "main/perturbation/summary_fields.txt", "m4/perturbation/summary_ranked.txt"):
        assert name in text
    assert not (rerun.read_root / "figures").exists()


def test_rerun_waits_for_the_ranked_files(rerun, capsys):
    _write_rerun(rerun, ranked=False)
    assert S.render_d4_new() is None
    out = capsys.readouterr().out.splitlines()
    assert len(out) == 1, out
    assert re.fullmatch(r"D4_new: waiting for perturbation/ranked_curves\.csv, "
                        r"perturbation/ranked_fields\.csv \(run_08_perturbation\.py --config "
                        r"experiments/sanity_D/config_dev\.yaml --ranked\)", out[0])


def test_rerun_partial_ranked_file_raises(rerun):
    _write_rerun(rerun)
    path = PT.ranked_fields_path(rerun)
    first = TG.targets_of_set(rerun, "S2")[0].target_id
    keep = [r for r in PT.read_curves(path) if r["target_id"] != first]
    path.unlink()
    PT.append_rows(path, keep)
    with pytest.raises(ValueError, match="ranked file .*ranked_fields.csv covers .* finish it with"):
        S.render_d4_new()


# ── task 35: D4_new_IxG, rerun roots only ─────────────────────────────────────

# Taken from the code before task 35 (`rerun` fixture, `_write_rerun`, d4_log off then on).
# Re-pinned by task 46, for the same changes as MAIN_TEXTS_PIN.
RERUN_TEXTS_PIN = "fed4412a7f00bce36494141b2a4580b7c886c24c6eca80d25d877e43af508abe"
IXG_SHIFT = 1000                                      # IxG trained values: reference + this


def _ixg_tensors(tid):
    """Synthetic trained IxG, different from `_tensors`' trained IG."""
    rng = np.random.default_rng(PT.target_hash(tid) + 7)
    return {"trained": rng.random(store.TENSOR_SHAPE, dtype=np.float32) ** 3,
            "input": _tensors(tid)["input"]}


def _write_ixg(cfg, ranked=False):
    """Reference files in the read root (`_write_rerun`, ranked files only with `ranked`) and the
    read root's IxG files: trained_ixg / field_trained_ixg = the reference trained rows +
    IXG_SHIFT, plus the all_check row."""
    _write_rerun(cfg, ranked=ranked)
    ref_c, ref_f = PT.read_curves(PT.reference_curves_path(cfg)), PT.read_curves(PT.reference_fields_path(cfg))
    for tid in _members(cfg):
        c = [r for r in ref_c if r["target_id"] == tid]
        f = [r for r in ref_f if r["target_id"] == tid]
        all_row = next(r for r in c if r["condition"] == "all")
        PT.append_rows(PT.read_ixg_curves_path(cfg),
                       [{**r, "condition": "trained_ixg", "change": float(r["change"]) + IXG_SHIFT,
                         "device": "mps"} for r in c if r["condition"] == "trained_ig"]
                       + [{**all_row, "condition": "all_check", "device": "mps"}])
        PT.append_rows(PT.read_ixg_fields_path(cfg),
                       [{**r, "condition": "field_trained_ixg",
                         "change": float(r["change"]) + IXG_SHIFT, "device": "mps"}
                        for r in f if r["condition"] == "field_trained"])


@pytest.fixture
def rerun_ixg(rerun, monkeypatch):
    monkeypatch.setattr(S, "_load_ixg_tensors", lambda cfg, tid: _ixg_tensors(tid))
    _write_ixg(rerun)
    return rerun


def test_rerun_d4_new_texts_unchanged(rerun, tmp_path):
    _write_rerun(rerun)
    S.render_d4_new()
    figures.configure(d4_log="on")
    S.render_d4_new()
    assert _texts(rerun, tmp_path) == RERUN_TEXTS_PIN


def test_d4_new_ixg_main_config_one_line(root, capsys):
    _write(root)
    assert S.render_d4_new_ixg() is None
    assert capsys.readouterr().out == "D4_new_IxG: rendered only in a rerun (m<N>) root\n"
    assert not root.figures_dir.exists()


def test_d4_new_ixg_figure_data_and_files(rerun_ixg):
    cfg = rerun_ixg
    fig = S.render_d4_new_ixg()
    out = cfg.output_root / "figures" / "perturbation"
    for name in ("D4_new_IxG_rand-S2_xlog-ylin.pdf", "D4_new_IxG_rand-S2_xlog-ylin_caption_notes.txt",
                 "D4_new_IxG_rand-S2_summary.txt"):
        assert (out / name).is_file(), name                       # no name suffix
    assert not list(out.glob("*IxG*_m4*"))
    notes = (out / "D4_new_IxG_rand-S2_xlog-ylin_caption_notes.txt").read_text()
    text = (out / "D4_new_IxG_rand-S2_summary.txt").read_text()
    for t in (notes, text):
        assert t.rstrip("\n").endswith("\nIxG (no step count).")
        assert "IG: m =" not in t
        assert "trained model IG" not in t and "|trained IG|" not in t
    assert "IxG (Input × Gradient) = X ⊙ ∂f/∂x" in notes
    assert "shared with D4_new" in notes
    # labels
    for r in range(2):
        e, f, c = fig.axes[3 * r: 3 * r + 3]
        assert [t.get_text() for t in c.get_xticklabels()] == ["trained IxG", "input-only"]
        assert {ln.get_gid() for ln in e.get_lines()} >= {"trained_ixg", "random_entries"}
        assert "trained_ig" not in {ln.get_gid() for ln in (*e.get_lines(), *f.get_lines())}
    keys = [lg for lg in fig.legends if lg.get_gid() == "condition_key"]
    assert len(keys) == 2
    assert all(lg.get_texts()[0].get_text() == "trained model IxG" for lg in keys)
    # trained values from trained_ixg, reference curves from the reference file
    rand = [t.target_id for t in TG.targets_of_set(cfg, TG.RANDOM)]
    ref = S.index_rows(PT.read_curves(PT.reference_curves_path(cfg))
                       + PT.read_curves(S.input_entries_path(cfg)))
    m = S.curve_matrices(ref, rand, S.ENTRY_CURVES, KS, S.ENTRY_ALL, 3)
    e = fig.axes[0]
    trained = next(ln for ln in e.get_lines() if ln.get_gid() == "trained_ixg")
    assert np.allclose(trained.get_ydata()[1:-1], np.median(m["trained_ig"][:, :-1], axis=0) + IXG_SHIFT)
    random = next(ln for ln in e.get_lines() if ln.get_gid() == "random_entries")
    assert np.allclose(random.get_ydata()[1:], np.median(m["random_entries"], axis=0))
    # own y-axis: set from its own (shifted) data
    assert e.get_ylim()[1] > IXG_SHIFT
    # correlations use the IxG tensor
    t0 = TG.targets_of_set(cfg, TG.RANDOM)[0]
    singles = S.single_field_matrix(S.index_rows(PT.read_curves(PT.reference_fields_path(cfg))),
                                    [t0.target_id])[0]
    want = S.target_correlations(_ixg_tensors(t0.target_id), PT.identity_flat(t0.node, t0.component),
                                 singles)["trained"][0]
    not_ig = S.target_correlations(_tensors(t0.target_id), PT.identity_flat(t0.node, t0.component),
                                   singles)["trained"][0]
    dots = next(c for c in fig.axes[2].collections if c.get_gid() == "corr_trained").get_offsets()
    assert np.isclose(dots[0][1], want) and not np.isclose(want, not_ig)
    # summary: IxG labels, IxG and input-only correlations, the sources of task 34's rule
    assert "single entries, trained model IxG" in text and "Pearson, trained IxG" in text
    for name in ("main/perturbation/per_target_curves.csv", "main/perturbation/ixg_curves.csv",
                 "main/perturbation/per_target_fields.csv", "main/perturbation/ixg_fields.csv"):
        assert name in text
    assert "ranked_curves.csv" not in text
    assert not (cfg.read_root / "figures").exists()


def test_d4_new_ixg_y_limits_its_own(rerun_ixg):
    """Panel by panel from D4_new_IxG's data: with the ranked IG rows near the reference, D4_new's
    curve panels stay far below D4_new_IxG's."""
    cfg = rerun_ixg
    for path in (PT.reference_curves_path(cfg), PT.reference_fields_path(cfg),
                 S.input_entries_path(cfg)):
        path.unlink()
    _write_rerun(cfg)                                # the same reference rows, plus ranked IG
    ixg = S.render_d4_new_ixg()
    ig = S.render_d4_new()
    for i in (0, 1, 3, 4):
        assert ixg.axes[i].get_ylim()[1] > IXG_SHIFT > ig.axes[i].get_ylim()[1]


def test_d4_new_ixg_no_suffix_at_m6(rerun_ixg):
    raw = rerun_ixg.as_dict()
    raw["output_root"], raw["name_suffix"], raw["ig"]["steps"] = (
        Path(raw["output_root"]).parent / "m6", "_m6", 6)
    S.render_d4_new_ixg()
    out = rerun_ixg.output_root / "figures" / "perturbation"
    assert sorted(p.name for p in out.iterdir()) == [
        "D4_new_IxG_rand-S2_summary.txt", "D4_new_IxG_rand-S2_xlog-ylin.pdf",
        "D4_new_IxG_rand-S2_xlog-ylin_caption_notes.txt"]


def test_d4_new_ixg_waits_for_its_files(rerun, capsys, monkeypatch):
    monkeypatch.setattr(S, "_load_ixg_tensors", lambda cfg, tid: _ixg_tensors(tid))
    _write_rerun(rerun, ranked=False)
    assert S.render_d4_new_ixg() is None
    out = capsys.readouterr().out.splitlines()
    assert len(out) == 1 and out[0].startswith("D4_new_IxG: waiting for ")
    assert "ixg_curves.csv" in out[0] and "ixg_fields.csv" in out[0] and "--ixg" in out[0]


def test_d4_new_ixg_partial_ixg_file_raises(rerun_ixg):
    path = PT.read_ixg_fields_path(rerun_ixg)
    first = TG.targets_of_set(rerun_ixg, "S2")[0].target_id
    keep = [r for r in PT.read_curves(path) if r["target_id"] != first]
    path.unlink()
    PT.append_rows(path, keep)
    with pytest.raises(ValueError, match="ixg_fields.csv covers .* finish it with .*--ixg"):
        S.render_d4_new_ixg()


# ── task 40: D4_new_IG-IxG, rerun roots only ──────────────────────────────────

IGX_FILES = ["Fig_sanity_del_2_IG_IxG_D4_new_IG-IxG_rand-S2_xlog-ylin_m4.pdf",   # task 43 label
             "Fig_sanity_del_2_IG_IxG_D4_new_IG-IxG_rand-S2_xlog-ylin_m4_caption_notes.txt"]


@pytest.fixture
def rerun_igx(rerun, monkeypatch):
    """The rerun fixture with the ranked IG files (+RANKED_SHIFT) and the IxG files (+IXG_SHIFT)."""
    monkeypatch.setattr(S, "_load_ixg_tensors", lambda cfg, tid: _ixg_tensors(tid))
    _write_ixg(rerun, ranked=True)
    return rerun


def _igx_out(cfg):
    return cfg.output_root / "figures" / "perturbation"


def test_ig_ixg_main_config_one_line(root, capsys):
    _write(root)
    capsys.readouterr()
    assert S.render_d4_new_ig_ixg() is None
    assert capsys.readouterr().out == "D4_new_IG-IxG: rendered only in a rerun (m<N>) root\n"
    assert not (root.output_root / "figures").exists()


def test_ig_ixg_waits_for_the_ixg_files(rerun, capsys):
    _write_rerun(rerun)
    assert S.render_d4_new_ig_ixg() is None
    out = capsys.readouterr().out.splitlines()
    assert len(out) == 1 and out[0].startswith("D4_new_IG-IxG: waiting for ")
    assert "ixg_curves.csv" in out[0] and "ixg_fields.csv" in out[0]
    assert "ranked_curves.csv" not in out[0]
    assert not (rerun.output_root / "figures").exists()


def test_ig_ixg_layout_letters_titles_key(rerun_igx):
    from sanity_d import plot_common as P

    fig = S.render_d4_new_ig_ixg()
    assert sorted(p.name for p in _igx_out(rerun_igx).iterdir()) == IGX_FILES
    assert len(fig.axes) == 12
    letters = [t.get_text() for ax in P.reading_order(fig, fig.axes) for t in ax.texts
               if t.get_gid() == "panel_letter"]
    assert letters == [f"({c})" for c in "abcdefghijkl"]
    assert P.reading_order(fig, fig.axes) == fig.axes
    n_rand, n_set = (len(TG.targets_of_set(rerun_igx, s)) for s in (TG.RANDOM, "S2"))
    halves = [t for t in fig.texts if t.get_gid() == "half_title"]
    assert [t.get_text() for t in halves] == [f"{n_rand} random points", f"{n_set} worst points"]
    assert all(t.get_fontweight() == "bold" for t in halves)
    assert not [ln for ln in fig.lines]                                      # no separator
    heads = [t for t in fig.texts if t.get_gid() == "row_header"]
    assert [t.get_text() for t in heads] == ["Integrated Gradients (IG)", "Input × Gradient (IxG)"]
    assert all(t.get_rotation() == 90 for t in heads)
    titles = [ax.get_title().replace("\n", " ") for ax in fig.axes]
    assert not any("points" in t for t in titles)
    # task 43: row 3's titles on one line, with the "|"
    assert [ax.get_title() for ax in fig.axes[8:]] == \
        ["Faithfulness correlation | IG", "Faithfulness correlation | IxG"] * 2
    # rows 1–2: IG then IxG curves; row 3: IG then IxG categories per half
    assert all("trained_ig" in {ln.get_gid() for ln in ax.get_lines()} for ax in fig.axes[0:4:2])
    assert all("trained_ixg" in {ln.get_gid() for ln in ax.get_lines()} for ax in fig.axes[4:8:2])
    assert [ax.get_xticklabels()[0].get_text() for ax in fig.axes[8:]] == \
        ["trained IG", "trained IxG"] * 2
    # one key, under row 2, five entries in the design's order
    keys = _keys(fig)
    assert len(keys) == 1
    assert _key_texts(fig, keys[0]) == [S.IGX_KEY_TRAINED, "input magnitude",
                                        "at random (mean of 3 draws)", S.MEDIAN_KEY, S.BAND_KEY]
    assert keys[0].get_window_extent().y1 < fig.axes[4].get_position().y0 * fig.bbox.height
    # in-panel legends AOPC only
    for ax in fig.axes[:8]:
        assert all(t.get_text().startswith("AOPC ") for t in ax.get_legend().get_texts())
        assert not legend_covers_a_point(ax)


def test_ig_ixg_rows_share_y_per_column(rerun_igx):
    fig = S.render_d4_new_ig_ixg()
    for c in range(4):
        assert fig.axes[c].get_ylim() == fig.axes[4 + c].get_ylim()
        assert fig.axes[c].get_ylim()[1] > IXG_SHIFT                 # row 2's values, in row 1
    for ax in fig.axes[8:]:
        assert ax.get_ylim()[0] == S.IGX_CORR_LO and ax.get_ylim()[1] > 1


# ── task 43: D4_new_IG-IxG second round ───────────────────────────────────────

def _old_igx_heights():
    """Task 40's axes heights, inches: rows 1–2 d4n_panel_h, row 3 that + the bracket band."""
    panel_h = figures.opts["d4n_panel_h"]
    _, _, hi = S.bracket_geometry(panel_h)
    band_h = (hi - 1.0) * panel_h / (1.0 - S.CORR_LO)
    return panel_h, panel_h + band_h, band_h


def _heights(fig):
    return [ax.get_position().height * fig.get_figheight() for ax in fig.axes]


def test_ig_ixg_row_heights(rerun_igx):
    fig = S.render_d4_new_ig_ixg()
    old12, old3, band_h = _old_igx_heights()
    hs = _heights(fig)
    assert all(.90 <= h / old12 <= .95 for h in hs[:8])
    assert np.allclose(hs[:8], hs[0])
    # [−0.5, 1] keeps its physical size: the removed [−1, −0.5] range's height is gone
    want3 = (old3 - band_h) * 1.5 / 2 + band_h
    assert all(abs(h / want3 - 1) < .01 for h in hs[8:])
    for ax in fig.axes[8:]:
        assert ax.get_ylim()[0] == -0.5
        assert list(ax.get_yticks()) == [-0.5, 0, 0.5, 1]
        assert [ln.get_gid() for ln in ax.get_lines()].count("zero_line") == 1   # dashed 0


def test_ig_ixg_row3_letters_clear_their_one_line_titles(rerun_igx):
    fig = S.render_d4_new_ig_ixg()
    r = fig.canvas.get_renderer()
    for ax in fig.axes[8:]:
        letter = next(t for t in ax.texts if t.get_gid() == "panel_letter")
        assert "\n" not in ax.title.get_text()
        assert letter.get_window_extent(r).x1 < ax.title.get_window_extent(r).x0


def test_ig_ixg_row3_notes_range(rerun_igx):
    S.render_d4_new_ig_ixg()
    notes = (_igx_out(rerun_igx) / IGX_FILES[1]).read_text()
    assert "row 3 is [−0.5, 1]." in notes and "row 3 linear, [−0.5, 1]." in notes
    assert "[−1, 1]" not in notes and "instead of −0.5" not in notes


def test_ig_ixg_row3_falls_back_below_minus_half(rerun_igx, monkeypatch):
    """A synthetic dot at −0.73 in one panel: every row-3 panel starts at −0.8, the height
    follows at the same ρ per inch, and the notes say so."""
    real = S.panel_data

    def low(cfg, set_name, att, *a, **k):
        panels = real(cfg, set_name, att, *a, **k)
        if att is S.IXG:
            v = panels[1]["corr"]["pearson"]["trained"]
            v[np.flatnonzero(np.isfinite(v))[0]] = -0.73
        return panels
    monkeypatch.setattr(S, "panel_data", low)
    fig = S.render_d4_new_ig_ixg()
    old12, old3, band_h = _old_igx_heights()
    want3 = (old3 - band_h) * 1.8 / 2 + band_h
    for ax, h in zip(fig.axes[8:], _heights(fig)[8:]):
        assert ax.get_ylim()[0] == pytest.approx(-0.8)
        assert abs(h / want3 - 1) < .01
        assert list(ax.get_yticks()) == [-0.5, 0, 0.5, 1]
    notes = (_igx_out(rerun_igx) / IGX_FILES[1]).read_text()
    assert "row 3 is [−0.8, 1]." in notes and "row 3 linear, [−0.8, 1]." in notes
    assert "Row 3's y-axis starts at −0.8 instead of −0.5" in notes


def test_ig_ixg_corr_lo_and_ticks():
    def panels(*vals):
        return [{"corr": {"pearson": {"trained": np.array(v), "input": np.array([np.nan])}}}
                for v in vals]
    assert S.ig_ixg_corr_lo(panels([.2, -.5]), panels([np.nan, .9])) == -0.5
    assert S.ig_ixg_corr_lo(panels([.2, -.51]), panels([.1])) == -0.6
    assert S.ig_ixg_corr_lo(panels([-1.0]), panels([.1])) == -1.0
    assert S.ig_ixg_corr_ticks(-0.5) == (-0.5, 0, 0.5, 1)
    assert S.ig_ixg_corr_ticks(-1.0) == (-1.0, -0.5, 0, 0.5, 1)
    assert S.ig_ixg_corr_ticks(-0.8) == (-0.5, 0, 0.5, 1)


M4 = Path("experiments/sanity_D/config_m4.yaml")


@pytest.mark.skipif(not (M4.parent / "m4" / "perturbation" / "ranked_fields.csv").exists(),
                    reason="the m4 root's deletion files are not on this machine")
@pytest.mark.parametrize("set_name", ["S2", "S1"])
def test_ig_ixg_row3_starts_at_minus_half_on_the_real_m4_data(set_name):
    """Read-only: the real m4 correlations of both halves, no dot below −0.5."""
    figures.configure(config=str(M4), set=set_name)
    cfg = figures.cfg
    ig, ixg = (S.panel_data(cfg, set_name, att, *att.rows(cfg), section=S.IGX_SECTION)
               for att in (S.IG, S.IXG))
    assert S.ig_ixg_corr_lo(ig, ixg) == -0.5


def test_ig_ixg_brackets_are_the_summaries_stars(rerun_igx):
    S.render_d4_new()
    S.render_d4_new_ixg()
    fig = S.render_d4_new_ig_ixg()

    def summary_stars(att):
        text = S.summary_path(att=att).read_text()
        out = []
        for block in text.split("\n== ")[1:]:
            p_adj = re.search(r"Pearson ρ, trained − input-only: .*p_adj (\S+)", block).group(1)
            out.append(stars(float(p_adj)))
        return out
    ig, ixg = summary_stars(S.IG), summary_stars(S.IXG)
    want = [ig[0], ixg[0], ig[1], ixg[1]]
    got = [next(t.get_text() for t in ax.texts if t.get_gid() == "bracket_label")
           for ax in fig.axes[8:]]
    assert got == want
    assert all(len([ln for ln in ax.get_lines() if ln.get_gid() == "bracket"]) == 1
               for ax in fig.axes[8:])


def test_ig_ixg_notes(rerun_igx):
    S.render_d4_new_ig_ixg()
    notes = (_igx_out(rerun_igx) / IGX_FILES[1]).read_text()
    assert notes.rstrip("\n").endswith("IG: m = 4 steps, midpoint rule.\n\nIxG: one gradient at x.")
    assert notes.count(S.IXG_DEFINITION) == 1
    for once in (S.NOTE_MEET, S.NOTE_K0, S.NOTE_OOD, S.NOTE_NOT_ERROR, "share one y-range per column",
                 "Row 3, brackets", "D4_new_rand-S2_summary_m4.txt", "D4_new_IxG_rand-S2_summary.txt"):
        assert once in notes
    for lab in ("rand IG", "rand IxG", "S2 IG", "S2 IxG"):
        assert notes.count(f"{lab}: n ") == 1 and notes.count(f"{lab}: drawn ") == 1


def test_ig_ixg_ignores_d4_log(rerun_igx):
    figures.configure(d4_log="on")
    S.render_d4_new_ig_ixg()
    assert sorted(p.name for p in _igx_out(rerun_igx).iterdir()) == IGX_FILES


def test_ig_ixg_leaves_d4_new_and_ixg_outputs_byte_identical(rerun_igx, tmp_path, monkeypatch):
    import hashlib
    monkeypatch.setenv("SOURCE_DATE_EPOCH", "0")                 # reproducible PDF dates

    def render_both():
        for log in ("off", "on"):
            figures.configure(d4_log=log)
            S.render_d4_new()
            S.render_d4_new_ixg()
        figures.configure(d4_log="off")
        return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(_igx_out(rerun_igx).iterdir()) if "IG-IxG" not in p.name}

    before = render_both()
    assert len(before) == 10
    S.render_d4_new_ig_ixg()
    assert render_both() == before
