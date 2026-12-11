"""D4 section (task 13): waiting notes, curve statistics, summary cross-check, log masking.

Each test points the dev config at its own tmp_path output root, with the dev fixture's set
files copied in and synthetic perturbation curves, so nothing under `_dev/` is touched.
"""

import re
import shutil

import numpy as np
import pandas as pd
import pytest

from sanity_d import figures, sec_d4
from sanity_d import perturbation as PT
from sanity_d import targets as TG

DEV = "experiments/sanity_D/config_dev.yaml"
KS = [5, 50, 500, 5000, 50000, 500000, "all"]


@pytest.fixture(autouse=True)
def _reset():
    figures.reset()
    yield
    figures.reset()


@pytest.fixture
def root(tmp_path):
    """Dev config with its output root moved to tmp_path; scan and set files copied in."""
    figures.configure(config=DEV)
    cfg = figures.cfg
    dev_scan, dev_targets = cfg.scan_dir, cfg.targets_dir
    cfg.as_dict()["output_root"] = tmp_path
    shutil.copytree(dev_scan, cfg.scan_dir)
    shutil.copytree(dev_targets, cfg.targets_dir)
    return cfg


def _ids(cfg):
    return [t.target_id for t in TG.targets_of_set(cfg, TG.RANDOM)]


def _rows(tid, scale=1.0, zero_k=None):
    """One target's rows in the curves file's layout; change grows with k."""
    rows = []
    for j, k in enumerate(KS[:-1]):
        rows.append(dict(target_id=tid, condition="trained_ig", draw="", k=k,
                         change=scale * (j + 2), device="cpu"))
        rows.append(dict(target_id=tid, condition="random_ig_s0", draw="", k=k,
                         change=scale * (j + 1), device="cpu"))
    for j, k in enumerate(KS[:-1]):
        for d in range(3):
            v = 0.0 if k == zero_k else scale * (j + 1) * (d + 1) / 10
            rows.append(dict(target_id=tid, condition="random_entries", draw=d, k=k,
                             change=v, device="cpu"))
    rows.append(dict(target_id=tid, condition="all", draw="", k="all",
                     change=scale * 10, device="cpu"))
    return rows


def _write_curves(cfg, per_target, summary_counts=None):
    path = PT.curves_path(cfg)
    for rows in per_target:
        PT.append_rows(path, rows)
    n = len(per_target)
    counts = summary_counts or {"rand": (0, n), "S2": (0, n)}
    (path.parent / "summary.txt").write_text(
        "targets with change at all < 0.01 (normalized units), per set:\n"
        + "".join(f"  {s}: {a} of {b}\n" for s, (a, b) in counts.items()))


def _one_waiting_line(capsys, pattern):
    out = capsys.readouterr().out.splitlines()
    assert len(out) == 1, out
    assert re.fullmatch(pattern, out[0]), out[0]


def test_waits_without_curves(root, capsys):
    assert sec_d4.render_d4() is None
    _one_waiting_line(capsys, r"D4: waiting for perturbation/per_target_curves\.csv, "
                              r"perturbation/summary\.txt \(Step 7, run_08_perturbation\.py\)")


def test_waits_without_summary(root, capsys):
    _write_curves(root, [_rows(t) for t in _ids(root)])
    (PT.curves_path(root).parent / "summary.txt").unlink()
    assert sec_d4.render_d4() is None
    _one_waiting_line(capsys, r"D4: waiting for perturbation/summary\.txt \(Step 7, .+\)")


@pytest.mark.parametrize("which", ["rand", "S2"])
def test_waits_without_a_set_file(root, capsys, which):
    _write_curves(root, [_rows(t) for t in _ids(root)])
    path, _ = TG._set_path(root, which)
    path.unlink()
    assert sec_d4.render_d4() is None
    _one_waiting_line(capsys, rf"D4: waiting for .*{re.escape(path.name)} \(.+\)")


def test_waits_without_curves_of_the_sets_targets(root, capsys):
    _write_curves(root, [_rows("2020-01-01T00_5_temperature@925")])
    assert sec_d4.render_d4() is None
    _one_waiting_line(capsys, r"D4: waiting for perturbation curves of the rand and S2 targets "
                              r"in perturbation/per_target_curves\.csv \(Step 7, .+\)")


def test_inactive_set_raises(root):
    root.as_dict()["active_sets"] = ["S1"]
    with pytest.raises(ValueError, match="not in active_sets"):
        sec_d4.render_d4()


def test_wrong_row_count_raises(root):
    ids = _ids(root)
    _write_curves(root, [_rows(ids[0])[:-1], _rows(ids[1])])
    with pytest.raises(ValueError, match="row count"):
        sec_d4.render_d4()


def test_curve_matrices_and_stats():
    rows = [{**r, "k": str(r["k"]), "draw": str(r["draw"])}
            for r in _rows("a", 1.0) + _rows("b", 3.0)]
    m = sec_d4.curve_matrices(rows, ["a", "b"], KS)
    # random entries: mean of the 3 draws, (j+1) * (1+2+3)/30 per unit scale
    assert np.allclose(m["random_entries"][0, :-1], [(j + 1) * .2 for j in range(6)])
    # the all column is shared by every condition
    for c in m.values():
        assert np.allclose(c[:, -1], [10, 30])
    med, lo, hi = sec_d4.curve_stats(m["trained_ig"])
    assert np.allclose(med, np.median(m["trained_ig"], axis=0))
    assert np.allclose(lo, np.percentile(m["trained_ig"], 25, axis=0))
    assert np.allclose(hi, np.percentile(m["trained_ig"], 75, axis=0))


def test_k_labels():
    assert sec_d4.k_labels(KS) == ["5", "50", "500", "5k", "50k", "500k", "all"]


def test_stale_summary_raises(root):
    ids = _ids(root)
    _write_curves(root, [_rows(ids[0], scale=1e-4), _rows(ids[1])],
                  summary_counts={"rand": (0, 2), "S2": (0, 2)})
    with pytest.raises(ValueError, match="summary looks stale"):
        sec_d4.render_d4()


@pytest.mark.parametrize("log", ["off", "on"])
def test_renders_and_notes(root, log):
    figures.configure(d4_log=log)
    ids = _ids(root)
    _write_curves(root, [_rows(ids[0], scale=1e-4, zero_k=5), _rows(ids[1], zero_k=5)],
                  summary_counts={"rand": (1, 2), "S2": (1, 2)})
    assert sec_d4.render_d4() is not None
    name = figures.stem("D4")
    assert name == f"D4_S2_xlog-y{'log' if log == 'on' else 'lin'}"
    assert (root.figures_dir / "perturbation" / f"{name}.pdf").is_file()
    assert not list(root.figures_dir.glob("*.*"))              # nothing at the top level
    notes = (root.figures_dir / "perturbation" / f"{name}_caption_notes.txt").read_text()
    assert "rand: 1 of 2; S2: 1 of 2" in notes
    assert "meet there by construction" in notes
    assert "Device: cpu" in notes
    assert notes.rstrip("\n").endswith("\n\n" + figures.steps_line())      # the last paragraph
    if log == "on":
        assert "rand random_entries: 1" in notes and "S2 random_entries: 1" in notes
    else:
        assert "not drawn" not in notes



def _move_s2_to_other_nodes(cfg):
    """Rewrite the tmp S2 file on the next node, so S2 and rand hold different targets."""
    path, _ = TG._set_path(cfg, "S2")
    df = pd.read_csv(path)
    df["node"] = df["node"] + 1
    df["target_id"] = [TG.make_target_id(t, n, c)
                       for t, n, c in zip(df["time"], df["node"], df["component"])]
    df.to_csv(path, index=False)
    return list(df["target_id"])


@pytest.mark.parametrize("log", ["off", "on"])
def test_panels_have_independent_ylims(root, log):
    """Each panel's y-limits follow its own data: the S2 curves are 100× larger than rand's."""
    figures.configure(d4_log=log)
    s2_ids = _move_s2_to_other_nodes(root)
    _write_curves(root, [_rows(t) for t in _ids(root)] + [_rows(t, scale=100) for t in s2_ids],
                  summary_counts={"rand": (0, 2), "S2": (0, 2)})
    fig = sec_d4.render_d4()
    left, right = fig.axes[:2]
    lo_l, hi_l = left.get_ylim()
    lo_r, hi_r = right.get_ylim()
    assert hi_r > 10 * hi_l
    if log == "on":
        assert lo_r > 10 * lo_l
    notes = (root.figures_dir / "perturbation" / f"{figures.stem('D4')}_caption_notes.txt").read_text()
    assert "independent y-axes" in notes


@pytest.mark.parametrize("log", ["off", "on"])
def test_k0_category_linear_only(root, log):
    """Linear: a first category '0' at change 0 for every condition, plus its caption line.
    Log: no '0' tick and no k = 0 line."""
    figures.configure(d4_log=log)
    _write_curves(root, [_rows(t) for t in _ids(root)])
    fig = sec_d4.render_d4()
    notes = (root.figures_dir / "perturbation" / f"{figures.stem('D4')}_caption_notes.txt").read_text()
    for ax, below in zip(fig.axes[:2], fig.axes[2:4]):
        labels = [t.get_text() for t in below.get_xticklabels()]   # under row 2 (task 21)
        medians = [ln for ln in ax.get_lines() if ln.get_label() in
                   {label for _, label, *_ in sec_d4.CURVES}]
        assert len(medians) == len(sec_d4.CURVES)
        if log == "off":
            assert labels == ["0", *sec_d4.k_labels(KS)]
            for ln in medians:
                assert ln.get_xdata()[0] == sec_d4.K0_X and ln.get_ydata()[0] == 0
                assert len(ln.get_ydata()) == len(KS) + 1
        else:
            assert labels == sec_d4.k_labels(KS)
            assert "0" not in labels
    assert ("At k = 0 nothing is removed" in notes) == (log == "off")


@pytest.mark.parametrize("log", ["off", "on"])
def test_log_x_axis(root, log):
    """Task 19: log x in both modes, 'all' at N_ENTRIES − 1, labels from k_labels. Linear y:
    a '0' tick left of 5, the axis break, every condition starting at (K0_X, 0), and no minor
    ticks. Log y: no '0' tick and no break."""
    figures.configure(d4_log=log)
    _write_curves(root, [_rows(t) for t in _ids(root)])
    fig = sec_d4.render_d4()
    notes = (root.figures_dir / "perturbation" / f"{figures.stem('D4')}_caption_notes.txt").read_text()
    lims = []
    for ax, below in zip(fig.axes[:2], fig.axes[2:4]):
        assert ax.get_xscale() == below.get_xscale() == "log"
        # since task 23 the x label sits under both rows, as the tick labels do (task 22)
        assert below.get_xlabel() == ax.get_xlabel() == "k, input entries removed (log scale)"
        assert [t.get_text() for t in ax.get_xticklabels()] == \
            [t.get_text() for t in below.get_xticklabels()]
        ticks = list(ax.get_xticks())
        assert ticks == list(below.get_xticks())
        labels = [t.get_text() for t in below.get_xticklabels()]
        assert ticks[-1] == PT.N_ENTRIES - 1 == 4_820_639
        assert ticks[labels.index("5")] == 5 and ticks[labels.index("500k")] == 500_000
        assert len(ax.xaxis.get_minorticklocs()) == 0
        breaks = [ln for ln in ax.get_lines() if ln.get_gid() == "x_break"]
        medians = [ln for ln in ax.get_lines() if ln.get_label() in
                   {label for _, label, *_ in sec_d4.CURVES}]
        if log == "off":
            assert labels == ["0", *sec_d4.k_labels(KS)]
            assert ticks[0] == sec_d4.K0_X < 5
            assert len(breaks) == 2
            for ln in medians:
                assert (ln.get_xdata()[0], ln.get_ydata()[0]) == (sec_d4.K0_X, 0)
        else:
            assert labels == sec_d4.k_labels(KS)
            assert not breaks
            assert ax.get_xlim()[0] > sec_d4.K0_X
        lims.append(ax.get_xlim())
    assert lims[0] == lims[1]                        # the break sits at the same place
    assert "The x-axis is logarithmic" in notes
    assert ("left of the axis break" in notes) == (log == "off")


# ── task 21: seed-averaged version and paired-share row 2 ────────────────────

FINITE = KS[:-1]
SEEDS = (1, 2, 3, 4)
MEAN_LABEL = "random model IG (mean of 5 seeds)"


def _custom(tid, trained, s0):
    """`_rows` with the trained_ig and random_ig_s0 changes set per finite k (scalars broadcast)."""
    trained, s0 = np.broadcast_to(trained, 6), np.broadcast_to(s0, 6)
    out = []
    for r in _rows(tid):
        if r["condition"] in ("trained_ig", "random_ig_s0") and r["k"] != "all":
            j = FINITE.index(r["k"])
            r = {**r, "change": float((trained if r["condition"] == "trained_ig" else s0)[j])}
        out.append(r)
    return out


def _seed_rows(tid, per_seed):
    """Seeds-file rows of one target; `per_seed` {s: scalar or 6 values}."""
    return [dict(target_id=tid, condition=f"random_ig_s{s}", draw="", k=k,
                 change=float(np.broadcast_to(per_seed[s], 6)[j]), device="cpu")
            for s in SEEDS for j, k in enumerate(FINITE)]


def _write_seeds(cfg, per_target):
    for rows in per_target:
        PT.append_rows(PT.seeds_curves_path(cfg), rows)


@pytest.fixture
def shown(monkeypatch):
    """The figures render_d4 passes to IPython's display (the seed-0 version)."""
    import IPython.display
    got = []
    monkeypatch.setattr(IPython.display, "display", got.append)
    return got


def _line(ax, gid=None, label=None):
    return next(ln for ln in ax.get_lines()
                if (gid and ln.get_gid() == gid) or (label and ln.get_label() == label))


def _notes(cfg, seedmean):
    return (cfg.figures_dir / "perturbation" /
            f"{figures.stem('D4', seedmean=seedmean)}_caption_notes.txt").read_text()


def test_share_helpers_per_seed_not_seed_mean():
    """Line = mean of the per-seed shares, band = their min–max; not the share against the
    seed-mean change."""
    trained = np.array([[1.0], [1.0]])
    randoms = [np.array([[0.0], [2.0]])] * 4 + [np.array([[10.0], [2.0]])]
    st = sec_d4.share_stats(trained, randoms)
    assert st["per_seed"][:, 0].tolist() == [.5, .5, .5, .5, 0]
    assert st["share"][0] == pytest.approx(.4) and (st["lo"][0], st["hi"][0]) == (0, .5)
    against_mean, _ = sec_d4.paired_share(trained, np.mean(np.stack(randoms), axis=0))
    assert against_mean[0] == 0 != st["share"][0]


def test_ties_not_larger_and_zeros_left_out_of_ratio():
    trained = np.array([[2.0, 1.0], [3.0, 4.0], [5.0, 0.0]])
    random = np.array([[2.0, 0.0], [1.0, 2.0], [0.0, 0.0]])
    share, ties = sec_d4.paired_share(trained, random)
    assert share.tolist() == [pytest.approx(2 / 3), pytest.approx(2 / 3)]
    assert ties.tolist() == [1, 1]                     # [0,0] tie and [2,1] (0 vs 0)
    med, zeros = sec_d4.ratio_median(trained, random)
    assert zeros.tolist() == [1, 2]
    assert med.tolist() == [pytest.approx(np.median([1.0, 3.0])), pytest.approx(2.0)]


def test_waits_for_seeds_file_only_for_the_seedmean_version(root, capsys):
    _write_curves(root, [_rows(t) for t in _ids(root)])
    fig = sec_d4.render_d4()
    assert fig is not None and len(fig.axes) == 4
    out = capsys.readouterr().out.splitlines()
    waiting = [ln for ln in out if "waiting for" in ln]
    assert waiting == ["D4_seedmean: waiting for perturbation/per_target_curves_seeds.csv "
                       "(Step 7, run_08_perturbation.py --extra-seeds)"]
    assert (root.figures_dir / "perturbation" / "D4_S2_xlog-ylin.pdf").is_file()
    assert not (root.figures_dir / "perturbation" / "D4_S2_seedmean_xlog-ylin.pdf").exists()


def test_panel_target_missing_from_seeds_file_is_an_error(root):
    ids = _ids(root)
    _write_curves(root, [_rows(t) for t in ids])
    _write_seeds(root, [_seed_rows(ids[0], dict.fromkeys(SEEDS, 1.0))])
    with pytest.raises(ValueError, match="missing from perturbation/per_target_curves_seeds"):
        sec_d4.render_d4()


def test_seed0_row2_uses_s0_only(root, shown):
    """Changing seeds 1–4 leaves the seed-0 row 2 unchanged, and it has no band."""
    ids = _ids(root)
    _write_curves(root, [_custom(ids[0], 1.0, 0.0), _custom(ids[1], 1.0, 2.0)])
    draws = []
    for v in (0.0, 9.0):
        PT.seeds_curves_path(root).unlink(missing_ok=True)
        _write_seeds(root, [_seed_rows(t, dict.fromkeys(SEEDS, v)) for t in ids])
        sec_d4.render_d4()
        seed0 = shown[-1]
        row2 = seed0.axes[2]
        draws.append(_line(row2, gid="share").get_ydata().tolist())
        assert not [c for c in row2.collections if c.get_gid() == "share_band"]
    assert draws[0] == draws[1] == [50] * 6


def test_seedmean_row2_mean_and_band(root, shown):
    ids = _ids(root)
    _write_curves(root, [_custom(ids[0], 1.0, 0.0), _custom(ids[1], 1.0, 2.0)])
    _write_seeds(root, [_seed_rows(ids[0], {1: 0.0, 2: 0.0, 3: 0.0, 4: 10.0}),
                        _seed_rows(ids[1], dict.fromkeys(SEEDS, 2.0))])
    fig = sec_d4.render_d4()
    row2 = fig.axes[2]
    assert _line(row2, gid="share").get_ydata() == pytest.approx([40] * 6)       # percent
    band, = [c for c in row2.collections if c.get_gid() == "share_band"]
    ys = np.concatenate([p.vertices[:, 1] for p in band.get_paths()])
    assert ys.min() == pytest.approx(0) and ys.max() == pytest.approx(50)
    notes = _notes(root, seedmean=True)
    assert "mean of the 5 per-seed shares" in notes and "not computed against the seed-mean" in notes
    assert "the mean of the 5 seeds' changes" in notes


def _add_s2_target(cfg):
    """A third S2 target on another node, so a median over targets differs from a mean."""
    path, _ = TG._set_path(cfg, "S2")
    df = pd.read_csv(path)
    extra = df.iloc[[0]].copy()
    extra["node"] = extra["node"] + 7
    extra["target_id"] = [TG.make_target_id(t, n, c)
                          for t, n, c in zip(extra["time"], extra["node"], extra["component"])]
    pd.concat([df, extra]).to_csv(path, index=False)
    return list(pd.read_csv(path)["target_id"])


def test_seedmean_row1_averages_per_target_before_the_median(root, shown):
    s2 = _add_s2_target(root)
    seeds = {s2[0]: (0.0, {1: 0.0, 2: 0.0, 3: 0.0, 4: 10.0}),
             s2[1]: (1.0, dict.fromkeys(SEEDS, 1.0)),
             s2[2]: (3.0, {1: 3.0, 2: 3.0, 3: 3.0, 4: 0.0})}
    _write_curves(root, [_custom(t, 5.0, s0) for t, (s0, _) in seeds.items()],
                  summary_counts={"rand": (0, 2), "S2": (0, 3)})
    _write_seeds(root, [_seed_rows(t, per) for t, (_, per) in seeds.items()])
    fig = sec_d4.render_d4()
    drawn = _line(fig.axes[1], label=MEAN_LABEL).get_ydata()[1:-1]     # skip k = 0 and all
    per_target = [np.mean([s0, *per.values()]) for s0, per in seeds.values()]   # 2, 1, 2.4
    seedwise = np.mean([np.median([s0 for s0, _ in seeds.values()])]
                       + [np.median([per[s] for _, per in seeds.values()]) for s in SEEDS])
    assert np.median(per_target) == 2.0 != pytest.approx(seedwise)
    assert drawn == pytest.approx([2.0] * 6)
    assert MEAN_LABEL in [t.get_text() for t in fig.axes[0].get_legend().get_texts()]


def test_tie_and_zero_counts_in_notes_only_when_nonzero(root, shown):
    ids = _ids(root)
    _write_curves(root, [_rows(t) for t in ids])
    _write_seeds(root, [_seed_rows(t, dict.fromkeys(SEEDS, 1.0)) for t in ids])
    sec_d4.render_d4()
    for seedmean in (False, True):
        notes = _notes(root, seedmean)
        assert "Ties" not in notes and "Left out of the ratio" not in notes
        assert "Row 2, rand: share per k: 5 100 %, 50 100 %" in notes

    PT.curves_path(root).unlink()
    tied = np.array([2.0, 0.0, 3, 4, 5, 6])          # s0 at k = 5 ties trained (2), at k = 50 is 0
    _write_curves(root, [_custom(ids[0], [2, 3, 4, 5, 6, 7], tied), _rows(ids[1])])
    sec_d4.render_d4()
    notes = _notes(root, False)
    assert "Ties (trained change equal to the random-model change), rand, targets per k: 5 1." in notes
    assert "Left out of the ratio (random-model change exactly 0), rand, targets per k: 50 1." in notes
    assert "Row 2, rand: share per k: 5 50 %, 50 100 %" in notes
    notes = _notes(root, True)
    assert "rand, targets per k: seed 0: 5 1." in notes


@pytest.mark.parametrize("log", ["off", "on"])
def test_row2_axes(root, shown, log):
    figures.configure(d4_log=log)
    ids = _ids(root)
    _write_curves(root, [_rows(t) for t in ids])
    _write_seeds(root, [_seed_rows(t, dict.fromkeys(SEEDS, 1.0)) for t in ids])
    fig1 = sec_d4.render_d4()
    for fig in (shown[-1], fig1):
        assert len(fig.axes) == 4
        for top, row2 in zip(fig.axes[:2], fig.axes[2:]):
            assert row2.get_ylim() == (0, 100) and row2.get_yscale() == "linear"
            assert list(row2.get_yticks()) == [0, 50, 100]
            assert top.get_yscale() == ("log" if log == "on" else "linear")
            share = _line(row2, gid="share")
            assert len(share.get_xdata()) == 6
            assert share.get_xdata().tolist() == [float(k) for k in FINITE]
            ref = _line(row2, gid="share_ref")
            assert ref.get_color() == "black" and ref.get_linestyle() == "--"
            assert list(ref.get_ydata()) == [50, 50]
            assert row2.get_xlim() == top.get_xlim()
            breaks = [ln for ln in row2.get_lines() if ln.get_gid() == "x_break"]
            assert len(breaks) == (2 if log == "off" else 0)
        assert fig.axes[2].get_ylabel() == sec_d4.SHARE_YLABEL
    for seedmean in (False, True):
        name = figures.stem("D4", seedmean=seedmean)
        assert (root.figures_dir / "perturbation" / f"{name}.pdf").is_file()
        assert (root.figures_dir / "perturbation" / f"{name}_caption_notes.txt").is_file()


# ── task 22: paper labels, titles, legend box and letters ────────────────────

@pytest.mark.parametrize("log", ["off", "on"])
def test_labels_titles_legend_letters(root, shown, log):
    import matplotlib  # noqa: PLC0415
    figures.configure(d4_log=log)
    ids = _ids(root)
    _write_curves(root, [_rows(t) for t in ids])
    _write_seeds(root, [_seed_rows(t, dict.fromkeys(SEEDS, 1.0)) for t in ids])
    fig1 = sec_d4.render_d4()
    assert not matplotlib.rcParams["text.usetex"]
    n = len(ids)
    for fig, seed_entry in ((shown[-1], "random model IG (seed 0)"),
                            (fig1, "random model IG (mean of 5 seeds)")):
        top_l, top_r, bot_l, bot_r = fig.axes
        assert top_l.get_title() == f"Prediction change after deletion | {n} random points"
        assert top_r.get_title() == f"Prediction change after deletion | {n} worst points"
        assert bot_l.get_title() == f"Per-target comparison | {n} random points"
        assert bot_r.get_title() == f"Per-target comparison | {n} worst points"
        assert top_l.get_ylabel() == "|Δ prediction| of trained model (σ)"
        assert bot_l.get_ylabel() == sec_d4.SHARE_YLABEL
        assert "\n" not in sec_d4.SHARE_YLABEL                 # task 23: one line
        assert sec_d4.SHARE_YLABEL == \
            r"$|\Delta|_{\mathrm{trained}} > |\Delta|_{\mathrm{random}}$ (%)"
        leg = top_l.get_legend()
        assert leg.get_title().get_text() == "Top-k entries selected from:"
        assert leg.get_frame_on()
        assert [t.get_text() for t in leg.get_texts()] == \
            ["trained model IG", seed_entry, "at random (mean of 3 draws)"]
        fig.canvas.draw()                                     # mathtext renders, no LaTeX
        for ax in fig.axes:                                   # x tick labels on both rows
            assert any(t.get_visible() and t.get_text() for t in ax.get_xticklabels())
        letters = sorted((t.get_text(), ax) for ax in fig.axes for t in ax.texts
                         if t.get_gid() == "panel_letter")
        assert [(t, ax) for t, ax in letters] == list(zip(["(a)", "(b)", "(c)", "(d)"],
                                                        [top_l, top_r, bot_l, bot_r]))
        r = fig.canvas.get_renderer()
        boxes = [t.get_window_extent(r) for ax in fig.axes for t in ax.texts
                 if t.get_gid() == "panel_letter"]
        for b in boxes:
            for ax in fig.axes:
                assert not b.overlaps(ax.title.get_window_extent(r))
        # row 2's title sits clear of row 1's x tick labels
        for top, bot in ((top_l, bot_l), (top_r, bot_r)):
            ticks = [t.get_window_extent(r) for t in top.get_xticklabels() if t.get_text()]
            assert min(b.y0 for b in ticks) > bot.title.get_window_extent(r).y1


# ── task 23: x-label on both rows, one-line row-2 label, trained IG in green ──

GREEN = "#1B7837"


@pytest.mark.parametrize("log", ["off", "on"])
def test_xlabel_one_line_label_green(root, shown, log):
    from matplotlib.colors import to_hex  # noqa: PLC0415
    figures.configure(d4_log=log)
    ids = _ids(root)
    _write_curves(root, [_rows(t) for t in ids])
    _write_seeds(root, [_seed_rows(t, dict.fromkeys(SEEDS, 1.0)) for t in ids])
    fig1 = sec_d4.render_d4()
    for fig, seedmean in ((shown[-1], False), (fig1, True)):
        top_l, top_r, bot_l, bot_r = fig.axes
        for ax in fig.axes:
            assert ax.get_xlabel() == "k, input entries removed (log scale)"
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        lab = bot_l.yaxis.label
        assert "\n" not in lab.get_text()
        assert lab.get_window_extent(r).height <= bot_l.get_window_extent(r).height
        # row 1's x-label sits clear of row 2's title
        for top, bot in ((top_l, bot_l), (top_r, bot_r)):
            assert top.xaxis.label.get_window_extent(r).y0 > \
                bot.title.get_window_extent(r).y1
        for top, bot in ((top_l, bot_l), (top_r, bot_r)):
            trained = [ln for ln in top.get_lines() if ln.get_label() == "trained model IG"]
            assert len(trained) == 1 and to_hex(trained[0].get_color()) == GREEN.lower()
            bands = [c for c in top.collections
                     if to_hex(c.get_facecolor()[0]) == GREEN.lower()]
            assert len(bands) == 1
            assert to_hex(_line(bot, gid="share").get_color()) == GREEN.lower()
            sb = [c for c in bot.collections if c.get_gid() == "share_band"]
            assert len(sb) == (1 if seedmean else 0)
            for c in sb:
                assert to_hex(c.get_facecolor()[0]) == GREEN.lower()
        leg = top_l.get_legend()
        assert to_hex(leg.legend_handles[0].get_color()) == GREEN.lower()


def test_no_purple_left():
    from pathlib import Path  # noqa: PLC0415
    assert "#4B2A7B" not in Path(sec_d4.__file__).read_text().upper()
