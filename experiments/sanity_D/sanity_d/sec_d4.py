"""D4 section of the figure notebook: the perturbation (deletion) curves.

Design: "D4" in neurips_review_D_XAI_sanity_checks.md, including "Seed-averaged version".
2 rows × 2 panels, the random set (left) and the high-error set `set` (right), each with its
own y-axis.
- Row 1: per condition, the median over the panel's targets of the change in the trained
  prediction, with a 25–75th percentile band, against k on a log x-axis: the finite k at their
  real values and "all" at N_ENTRIES − 1, the entries it removes. On the linear y-axis, k = 0
  at change 0 (exact by definition, not computed) is drawn at a pseudo position one decade
  left of 5, behind an axis break.
- Row 2, sharing row 1's x-axis: per finite k, the paired share of the panel's targets whose
  trained-IG change is strictly larger than the random-model IG change of the same target,
  in percent. y linear, 0–100 %, in both y-scales.

Two versions, both from `render_d4()`:
- seed 0 (`D4_<set>_xlog-y…`): random-model IG is seed 0; row 2 is one share per k;
- seed-averaged (`D4_<set>_seedmean_xlog-y…`): the random-model line is, per target and k, the
  mean of the 5 seeds' changes, then the median over targets; row 2 is the mean of the 5
  per-seed shares, with their min–max as a band.

Reads `perturbation/per_target_curves.csv` and `perturbation/summary.txt` (task 11),
`perturbation/per_target_curves_seeds.csv` (task 21; the seed-averaged version only) and the
set files. Random entries are averaged over their draws per target before the median. The
`all` point is each target's single `all` row, shared by the three conditions.
"""

from __future__ import annotations

import re

import numpy as np

from . import figures
from . import perturbation as PT
from . import plot_common as P
from . import targets as TG

SECTION = "D4"
WHERE = "Step 7, run_08_perturbation.py"
SEEDMEAN_SECTION = "D4_seedmean"
SEEDMEAN_WHERE = "Step 7, run_08_perturbation.py --extra-seeds"

# (condition in the CSV, legend label, line and band colour, line style, band alpha).
# Colours live here, not in colors.json; the line styles keep the figure readable in grey.
CURVES = (
    ("trained_ig", "trained model IG", "#1B7837", "-", .16),                    # dark green
    ("random_ig_s0", "random model IG (seed 0)", "#555555", (0, (3.5, 1.8)), .14),  # dark grey
    ("random_entries", "at random (mean of 3 draws)", "#B0B0B0", (0, (1, 1.4)), .08),  # light grey
)
LEGEND_TITLE = "Top-k entries selected from:"
SEEDMEAN = "random_ig_seedmean"   # the seed-averaged random-model line (not a CSV condition)
TRAINED_COLOUR = CURVES[0][2]
SHARE_BAND_ALPHA = .16
SHARE_TICKS = (0, 50, 100)        # row 2, percent
SHARE_REF = 50
# The design's mathtext label, one line; it fits the 0.9 in row (design, second round).
SHARE_YLABEL = r"$|\Delta|_{\mathrm{trained}} > |\Delta|_{\mathrm{random}}$ (%)"
XLABEL = "k, input entries removed (log scale)"
CURVE_YLABEL = "|Δ prediction| of trained model (σ)"
ROW1_TITLE = "Prediction change after deletion"
ROW2_TITLE = "Per-target comparison"

# Panel geometry, inches. Fixed, not options.
YLAB_W = 0.16             # y-axis label, left of the tick gutter
PANEL_GAP = 0.12          # left panel to right panel, plus the right panel's tick gutter
XTICK_H = 0.30            # tick labels and the x-axis label under the panels
ROW_GAP = 0.10            # row 1 to row 2: room for row 2's top y tick label, plus row 1's
XTICKLAB_H = 0.12         #   x tick labels (this), its x-label (XLAB_H) and row 2's title
XLAB_H = 0.10
R_PAD = 0.05
LEGEND_HEADROOM = 0.4     # extra y range above the data for the legend (linear: fraction of
                          #   the top; log: 3/4 of it, as a fraction of the decades drawn)
TOP_MARGIN = 0.05         # linear: margin above the data of the panel without the legend
K0_X = 0.5                # x position of k = 0 on the log axis, one decade left of 5
X_MARGIN = 1.6            # log x-limits: first point / X_MARGIN … last point × X_MARGIN
BREAK_HALF_W = 0.8        # axis-break strokes: half width and half height, points
BREAK_HALF_H = 2.0
BREAK_SEP = 1.6           # distance between the two strokes, points


# ── inputs and waiting ────────────────────────────────────────────────────────

def _rel(cfg, path) -> str:
    return str(path.relative_to(cfg.output_root)) if path.is_relative_to(cfg.output_root) else str(path)


def _summary_path(cfg):
    return PT.curves_path(cfg).parent / "summary.txt"


def _wait_for_files(cfg, set_name) -> bool:
    """Print one waiting line and return True if the curves, the summary or a set file is missing."""
    what, where = [], []
    for path in (PT.curves_path(cfg), _summary_path(cfg)):
        if not path.is_file():
            what.append(_rel(cfg, path))
            if WHERE not in where:
                where.append(WHERE)
    for s in (TG.RANDOM, set_name):
        path, cmd = TG._set_path(cfg, s)
        if not path.is_file():
            what.append(_rel(cfg, path))
            where.append(cmd)
    if what:
        figures.waiting(SECTION, ", ".join(what), "; ".join(where))
    return bool(what)


def _set_label(set_name: str) -> str:
    return "rand" if set_name == TG.RANDOM else set_name


def k_labels(ks) -> list[str]:
    """'5', '50', '5k', '500k', 'all'."""
    out = []
    for k in ks:
        if k == PT.ALL:
            out.append("all")
        elif k >= 1000 and k % 1000 == 0:
            out.append(f"{k // 1000}k")
        else:
            out.append(str(k))
    return out


def k_positions(ks) -> list[float]:
    """x positions of the k values on the log axis: the finite k themselves, "all" at the
    number of entries it removes (every entry but the identity entry)."""
    return [float(PT.N_ENTRIES - 1) if k == PT.ALL else float(k) for k in ks]


def curve_matrices(rows: list[dict], target_ids: list[str], ks) -> dict:
    """{condition: (n_targets, len(ks)) array of change} for the given targets.

    Finite k columns come from the condition's own rows; random entries are first averaged
    over their draws per target and k. The last column is each target's single `all` row,
    the same for every condition. Raises if an expected row is missing."""
    finite = PT.finite_ks(ks)
    n_draws = None
    by_key: dict = {}
    for r in rows:
        key = (r["target_id"], r["condition"], r["k"])
        by_key.setdefault(key, []).append(float(r["change"]))
    out = {}
    for cond, *_ in CURVES:
        m = np.empty((len(target_ids), len(finite) + 1))
        for i, tid in enumerate(target_ids):
            for j, k in enumerate(finite):
                v = by_key.get((tid, cond, str(k)))
                if not v:
                    raise ValueError(f"{tid}: no {cond} row at k = {k} in the curves file")
                if cond == "random_entries":
                    n_draws = len(v) if n_draws is None else n_draws
                    if len(v) != n_draws:
                        raise ValueError(f"{tid}: {len(v)} random draws at k = {k}, "
                                         f"expected {n_draws}")
                elif len(v) != 1:
                    raise ValueError(f"{tid}: {len(v)} {cond} rows at k = {k}, expected 1")
                m[i, j] = np.mean(v)
            v = by_key.get((tid, PT.ALL, PT.ALL))
            if not v or len(v) != 1:
                raise ValueError(f"{tid}: expected one '{PT.ALL}' row in the curves file")
            m[i, -1] = v[0]
        out[cond] = m
    return out


def curve_stats(m: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(median, 25th, 75th percentile) over targets, per k (numpy's linear interpolation)."""
    return (np.median(m, axis=0), np.percentile(m, 25, axis=0), np.percentile(m, 75, axis=0))


def seed_matrices(seed_rows: list[dict], target_ids: list[str], ks, conditions) -> dict:
    """{condition: (n_targets, n_finite_k) array of change} from the seeds file. A missing or
    duplicated row is an error: n never shrinks silently."""
    finite = PT.finite_ks(ks)
    by_key: dict = {}
    for r in seed_rows:
        by_key.setdefault((r["target_id"], r["condition"], r["k"]), []).append(float(r["change"]))
    out = {}
    for cond in conditions:
        m = np.empty((len(target_ids), len(finite)))
        for i, tid in enumerate(target_ids):
            for j, k in enumerate(finite):
                v = by_key.get((tid, cond, str(k)))
                if not v or len(v) != 1:
                    raise ValueError(f"{tid}: expected one {cond} row at k = {k} in the seeds "
                                     f"file, found {len(v or [])}")
                m[i, j] = v[0]
        out[cond] = m
    return out


def seed_mean_matrix(per_seed: list[np.ndarray], at_all: np.ndarray) -> np.ndarray:
    """Per target and finite k, the mean of the seeds' changes; the shared `all` column last.
    Changes are averaged before any statistic over targets."""
    return np.column_stack([np.mean(np.stack(per_seed), axis=0), at_all])


def paired_share(trained: np.ndarray, random: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per k column: (share of targets with trained strictly > random, number of exact ties)."""
    return np.mean(trained > random, axis=0), np.sum(trained == random, axis=0)


def ratio_median(trained: np.ndarray, random: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per k column: (median over targets of trained / random, leaving out the targets whose
    random change is 0; the number left out). NaN where every target is left out."""
    med, zeros = [], []
    for t, r in zip(trained.T, random.T):
        keep = r != 0
        zeros.append(int(np.sum(~keep)))
        med.append(float(np.median(t[keep] / r[keep])) if keep.any() else np.nan)
    return np.array(med), np.array(zeros)


def share_stats(trained: np.ndarray, randoms: list[np.ndarray]) -> dict:
    """Row 2 of one panel. `trained` (n, n_finite); `randoms` one (n, n_finite) per seed.
    The share and the ratio are computed per seed: line = mean of the per-seed shares, band
    = their min–max; ratio = mean of the per-seed medians. Never against a seed-mean change."""
    shares, ties, ratios, zeros = map(np.array, zip(*(
        (*paired_share(trained, r), *ratio_median(trained, r)) for r in randoms)))
    return dict(share=shares.mean(axis=0), lo=shares.min(axis=0), hi=shares.max(axis=0),
                per_seed=shares, ties=ties, ratio=ratios.mean(axis=0), zeros=zeros)


def summary_count(summary_text: str, set_name: str) -> tuple[int, int] | None:
    """(small, present) from the summary's '<set>: n of m' line, None if there is none."""
    hit = re.search(rf"^\s+{re.escape(set_name)}: (\d+) of (\d+)", summary_text, re.MULTILINE)
    return (int(hit.group(1)), int(hit.group(2))) if hit else None


def _check_summary(summary_text: str, set_name: str, small: int, n: int, path) -> None:
    got = summary_count(summary_text, set_name)
    if got != (small, n):
        found = "no line for this set" if got is None else f"{got[0]} of {got[1]}"
        raise ValueError(
            f"{SECTION}: {path} gives {found} targets of {set_name} with change at all < "
            f"{PT.SMALL_CHANGE}, the curves file gives {small} of {n}. The summary looks stale; "
            "rerun python experiments/sanity_D/run_08_perturbation.py")


# ── render ────────────────────────────────────────────────────────────────────

def render_d4():
    """Both versions. Displays the seed-0 figure and returns the seed-averaged one; returns
    the seed-0 figure when the seeds file is missing (one waiting line)."""
    cfg, o = figures.cfg, figures.opts
    if cfg.is_rerun:                     # the old D4 is not rerun (design "Rerun at m = 4")
        print(f"{SECTION}: not part of the {cfg.run_label} run")
        return None
    set_name = o["set"]
    if set_name not in cfg["active_sets"]:
        raise ValueError(f"{SECTION}: set {set_name} is not in active_sets "
                         f"{cfg['active_sets']} of {cfg.source}")
    if _wait_for_files(cfg, set_name):
        return None

    path = PT.curves_path(cfg)
    rows = PT.read_curves(path)
    present = PT.present_targets(rows, PT.rows_per_target(cfg), path)
    ks = cfg["perturbation"]["ks"]

    panels = []
    for s in (TG.RANDOM, set_name):
        members = TG.targets_of_set(cfg, s)
        ids = [t.target_id for t in members if t.target_id in present]
        panels.append(dict(set=s, ids=ids, n_set=len(members)))
    empty = [_set_label(p["set"]) for p in panels if not p["ids"]]
    if empty:
        figures.waiting(SECTION, f"perturbation curves of the {' and '.join(empty)} targets "
                        f"in {_rel(cfg, path)}", WHERE)
        return None

    summary_text = _summary_path(cfg).read_text()
    for p in panels:
        p["curves"] = curve_matrices(rows, p["ids"], ks)
        at_all = p["curves"][CURVES[0][0]][:, -1]
        p["small"] = int(np.sum(at_all < PT.SMALL_CHANGE))
        _check_summary(summary_text, p["set"], p["small"], len(p["ids"]), _summary_path(cfg))
    ids = {tid for p in panels for tid in p["ids"]}
    devices = sorted({r["device"] for r in rows if r["target_id"] in ids})

    fig0 = _render_version(panels, ks, set_name, devices, seedmean=False)

    seeds_path = PT.seeds_curves_path(cfg)
    if not seeds_path.is_file():
        figures.waiting(SEEDMEAN_SECTION, _rel(cfg, seeds_path), SEEDMEAN_WHERE)
        return fig0
    seed_rows = PT.read_curves(seeds_path)
    PT.present_targets(seed_rows, PT.rows_per_target_seeds(cfg), seeds_path)
    conds = list(PT.seed_conditions(cfg))
    for p in panels:
        try:
            p["seeds"] = seed_matrices(seed_rows, p["ids"], ks, conds)
        except ValueError as e:
            raise ValueError(f"{SEEDMEAN_SECTION}: {_set_label(p['set'])} target missing from "
                             f"{_rel(cfg, seeds_path)}: {e}. Rerun "
                             "run_08_perturbation.py --extra-seeds") from e
    devices = sorted(set(devices) | {r["device"] for r in seed_rows if r["target_id"] in ids})
    fig1 = _render_version(panels, ks, set_name, devices, seedmean=True)
    from IPython.display import display  # noqa: PLC0415

    display(fig0)
    return fig1


def _version(p: dict, seedmean: bool) -> dict:
    """Row 1 matrices and stats, row 2 stats, for one panel and one version."""
    curves = dict(p["curves"])
    s0 = curves["random_ig_s0"][:, :-1]
    randoms = [s0]
    if seedmean:
        randoms += list(p["seeds"].values())
        curves["random_ig_s0"] = seed_mean_matrix(randoms, curves["random_ig_s0"][:, -1])
    return dict(curves=curves, stats={c: curve_stats(m) for c, m in curves.items()},
                share=share_stats(curves["trained_ig"][:, :-1], randoms))


def _render_version(panels, ks, set_name, devices, seedmean: bool):
    import matplotlib.pyplot as plt  # noqa: PLC0415

    o = figures.opts
    log = o["d4_log"] == "on"
    for p in panels:
        p.update(_version(p, seedmean))
    fig, masked = _draw(panels, ks, log, seedmean)
    name, sub = figures.stem(SECTION, seedmean=seedmean), figures.subdir(SECTION)
    figures.save_figure(fig, name, sub)
    P.write_caption_notes(name, _caption_notes(panels, ks, set_name, devices, log, masked,
                                               seedmean) + [figures.steps_line()], sub)
    plt.close(fig)
    return fig


def _curves(seedmean: bool):
    if not seedmean:
        return CURVES
    n = len(PT.seed_conditions(figures.cfg)) + 1
    return tuple((c, f"random model IG (mean of {n} seeds)" if c == "random_ig_s0" else lab, *rest)
                 for c, lab, *rest in CURVES)


def _draw(panels, ks, log: bool, seedmean: bool = False):
    """The 2 × 2 figure, and {(set, condition): number of masked points} on log scale.
    `fig.axes` holds row 1 (left, right), then row 2 (left, right)."""
    import matplotlib.pyplot as plt  # noqa: PLC0415

    f3 = figures.builder()
    o = figures.opts
    fig_w, panel_h, share_h = o["d4_fig_w"], o["d4_panel_h"], o["d4_share_h"]
    title_h = f3.TITLE_FS * 1.6 / 72
    tick_w = o["metric_ylab_w"]
    L, T, B = YLAB_W + tick_w, 0.04 + title_h, XTICK_H
    row_gap = ROW_GAP + XTICKLAB_H + XLAB_H + title_h
    fig_h = T + panel_h + row_gap + share_h + B
    gap = PANEL_GAP + tick_w
    pw = (fig_w - L - R_PAD - gap) / 2

    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="white", dpi=f3.DISPLAY_DPI)
    labels = k_labels(ks) if log else ["0", *k_labels(ks)]
    x = np.array(k_positions(ks) if log else [K0_X, *k_positions(ks)])
    xlim = (x[0] / X_MARGIN, x[-1] * X_MARGIN)
    x_break = None if log else np.sqrt(K0_X * x[1])
    masked = {}
    axes = []
    for i, p in enumerate(panels):
        x0 = L + i * (pw + gap)
        rect = [x0 / fig_w, (B + share_h + row_gap) / fig_h, pw / fig_w, panel_h / fig_h]
        ax = fig.add_axes(rect)
        axes.append(ax)
        for cond, label, colour, ls, alpha in _curves(seedmean):
            med, lo, hi = (s.copy() for s in p["stats"][cond])
            if not log:
                # k = 0: nothing removed, so the change is 0 by definition; drawn, not computed
                med, lo, hi = (np.concatenate([[0.0], a]) for a in (med, lo, hi))
            if log:
                bad = (med <= 0) | (lo <= 0) | (hi <= 0)
                masked[(p["set"], cond)] = int(np.sum(bad))
                for a in (med, lo, hi):
                    a[bad] = np.nan
            ax.fill_between(x, lo, hi, color=colour, alpha=alpha, linewidth=0, zorder=2)
            ax.plot(x, med, color=colour, linestyle=ls, linewidth=.8, marker="o", markersize=1.6,
                    label=label, zorder=3)
        ax.set_title(f"{ROW1_TITLE} {_points(p)}", fontsize=f3.TITLE_FS, color=f3.TITLE_FC,
                     pad=3)
        _style_axis(ax, f3, x, labels, xlim, ylabel=(i == 0))
        if x_break is not None:
            _draw_break(ax, x_break, xlim, pw, panel_h)
        _set_ylim(ax, p, log, legend=(i == 0))
    for i, p in enumerate(panels):
        x0 = L + i * (pw + gap)
        ax = fig.add_axes([x0 / fig_w, B / fig_h, pw / fig_w, share_h / fig_h])
        _draw_share(ax, f3, p["share"], ks, x, labels, xlim, band=seedmean, ylabel=(i == 0))
        ax.set_title(f"{ROW2_TITLE} {_points(p)}", fontsize=f3.TITLE_FS, color=f3.TITLE_FC,
                     pad=3)
        if x_break is not None:
            _draw_break(ax, x_break, xlim, pw, share_h)
    fig.align_ylabels([axes[0], fig.axes[len(panels)]])
    leg = axes[0].legend(loc="upper left", fontsize=f3.LEGEND_FS, frameon=True, fancybox=True,
                         title=LEGEND_TITLE, title_fontsize=f3.LEGEND_FS, alignment="left",
                         handlelength=2.4, borderaxespad=.3, borderpad=.35, labelspacing=.25)
    for t in (*leg.get_texts(), leg.get_title()):
        t.set_color(f3.LEGEND_FC)
    fr = leg.get_frame()
    fr.set_facecolor(f3.PANEL_BG); fr.set_edgecolor(f3.LEGEND_BORDER); fr.set_linewidth(.5)
    P.draw_letters(fig, fig.axes)
    return fig, masked


def _points(p: dict) -> str:
    """'| 50 random points' / '| 50 worst points', n = the panel's targets drawn."""
    return f"| {len(p['ids'])} {'random' if p['set'] == TG.RANDOM else 'worst'} points"


def _draw_share(ax, f3, share: dict, ks, x, labels, xlim, band: bool, ylabel: bool) -> None:
    """Row 2: the paired share at the finite k in percent (the share × 100), y fixed at
    0–100, a black dashed line at 50."""
    xs = np.array(k_positions(PT.finite_ks(ks)))
    if band:
        ax.fill_between(xs, 100 * share["lo"], 100 * share["hi"], color=TRAINED_COLOUR,
                        alpha=SHARE_BAND_ALPHA, linewidth=0, zorder=2, gid="share_band")
    ax.plot(xs, 100 * share["share"], color=TRAINED_COLOUR, linewidth=.8, marker="o",
            markersize=1.6, zorder=3, gid="share")
    ax.axhline(SHARE_REF, color="black", linestyle=(0, (3, 2)), linewidth=.4, zorder=1,
               gid="share_ref")
    _style_axis(ax, f3, x, labels, xlim, ylabel=False)
    ax.set_yscale("linear")
    ax.set_ylim(0, 100)
    ax.set_yticks(SHARE_TICKS)
    ax.set_yticklabels([str(t) for t in SHARE_TICKS])
    if ylabel:
        ax.set_ylabel(SHARE_YLABEL, fontsize=f3.AXLAB_FS, color=f3.AXLAB_FC, labelpad=2)


def _set_ylim(ax, p, log: bool, legend: bool) -> None:
    """The panel's y-limits from its own medians and bands; headroom above the highest band
    on the legend panel, so the upper-left legend clears the curves."""
    drawn = np.concatenate([np.ravel(s) for s in p["stats"].values()])
    top = np.nanmax(drawn)
    if log:
        ax.set_yscale("log")
        bottom = np.min(drawn[drawn > 0]) / 1.5
        ax.set_ylim(bottom, top * (top / bottom) ** (LEGEND_HEADROOM * .75) if legend else top)
    else:
        ax.set_ylim(0, top * (1 + (LEGEND_HEADROOM if legend else TOP_MARGIN)))


def _draw_break(ax, xb, xlim, pw, ph) -> None:
    """Two short slanted strokes on the x spine at data x = xb: the axis is not continuous
    between k = 0 and k = 5."""
    from matplotlib.lines import Line2D  # noqa: PLC0415

    fx = np.log(xb / xlim[0]) / np.log(xlim[1] / xlim[0])
    dx, dy, sep = (BREAK_HALF_W / 72 / pw, BREAK_HALF_H / 72 / ph, BREAK_SEP / 72 / pw)
    for c in (fx - sep / 2, fx + sep / 2):
        ax.add_line(Line2D([c - dx, c + dx], [-dy, dy], transform=ax.transAxes, color="#00000088",
                           linewidth=.5, clip_on=False, zorder=5, gid="x_break"))


def _style_axis(ax, f3, x, labels, xlim, ylabel: bool) -> None:
    from matplotlib.ticker import NullLocator  # noqa: PLC0415

    ax.set_xscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.xaxis.set_minor_locator(NullLocator())      # nothing between the 0 tick and 5
    ax.set_xlim(*xlim)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("bottom", "left"):
        ax.spines[side].set_linewidth(.5)
        ax.spines[side].set_edgecolor("#00000055")
    ax.set_axisbelow(True)
    ax.grid(axis="y", which="major", color="#000000", alpha=.13, linewidth=.45)
    ax.tick_params(axis="y", which="both", labelsize=f3.TICKNUM_FS, length=1.6, width=.4,
                   pad=1.5, colors=f3.TICKNUM_FC)
    ax.tick_params(axis="x", labelsize=f3.TICKLAB_FS, length=1.6, width=.4, pad=2,
                   colors=f3.TICKLAB_FC)
    if ylabel:
        ax.set_ylabel(CURVE_YLABEL, fontsize=f3.AXLAB_FS,
                      color=f3.AXLAB_FC, labelpad=2)
    ax.set_xlabel(XLABEL, fontsize=f3.AXLAB_FS, color=f3.AXLAB_FC, labelpad=2)
    ax.set_facecolor("none")


def _fmt(v: float) -> str:
    return "n/a" if not np.isfinite(v) else f"{v:.3g}"


def _pct(v: float) -> str:
    """A share (0–1) as a percent, as on the row-2 axis: '62 %', '62.4 %'."""
    return "n/a" if not np.isfinite(v) else f"{100 * v:.3g} %"


def _per_k(finite, values, skip_zero: bool = False) -> str:
    return ", ".join(f"{lab} {v}" for lab, v in zip(k_labels(finite), values)
                     if not (skip_zero and v == 0))


def _share_notes(panels, ks, seedmean: bool) -> list[str]:
    """Row 2: the share explained, then per panel and k the share and the median ratio, plus
    the zero-denominator and tie counts where they are not 0."""
    finite = PT.finite_ks(ks)
    n_seeds = len(PT.seed_conditions(figures.cfg)) + 1
    if seedmean:
        explain = (f"Row 2: per k, the share of the panel's targets whose trained-IG change is "
                   f"strictly larger than the random-model IG change of the same target, in "
                   f"percent, computed per seed (s = 0..{n_seeds - 1}); the line is the mean of "
                   f"the {n_seeds} per-seed shares and the band their min–max. It is not "
                   "computed against the seed-mean change. A tie counts as not larger. Dashed "
                   "line: 50 %, no difference. k = 0 and 'all' are left out: there every condition "
                   "removes the same set.")
        ratio = (f"Median over targets of the ratio trained / random-model IG change, per seed, "
                 f"then averaged over the {n_seeds} seeds")
    else:
        explain = ("Row 2: per k, the share of the panel's targets whose trained-IG change is "
                   "strictly larger than the random-model IG (seed 0) change of the same "
                   "target, in percent; a tie counts as not larger. Dashed line: 50 %, no "
                   "difference. "
                   "k = 0 and 'all' are left out: there every condition removes the same set.")
        ratio = "Median over targets of the ratio trained / random-model IG (seed 0) change"
    notes = [explain]
    for p in panels:
        sh = p["share"]
        notes.append(f"Row 2, {_set_label(p['set'])}: share per k: "
                     + _per_k(finite, [_pct(v) for v in sh["share"]])
                     + (" (min–max over seeds: "
                        + _per_k(finite, [f"{_pct(a)}–{_pct(b)}" for a, b in zip(sh["lo"], sh["hi"])])
                        + ")" if seedmean else "")
                     + f". {ratio}, per k: " + _per_k(finite, [_fmt(v) for v in sh["ratio"]]) + ".")
        for what, counts in (("Left out of the ratio (random-model change exactly 0)", sh["zeros"]),
                             ("Ties (trained change equal to the random-model change)", sh["ties"])):
            parts = [f"seed {s}: " + _per_k(finite, c, skip_zero=True)
                     if seedmean else _per_k(finite, c, skip_zero=True)
                     for s, c in enumerate(counts) if np.any(c)]
            if parts:
                notes.append(f"{what}, {_set_label(p['set'])}, targets per k: "
                             + "; ".join(parts) + ".")
    return notes


def _caption_notes(panels, ks, set_name, devices, log, masked, seedmean: bool = False) -> list[str]:
    counts = "; ".join(f"{_set_label(p['set'])}: {len(p['ids'])} of {p['n_set']} targets of "
                       "the set" for p in panels)
    small = "; ".join(f"{_set_label(p['set'])}: {p['small']} of {len(p['ids'])}" for p in panels)
    n_seeds = len(PT.seed_conditions(figures.cfg)) + 1
    random_model = (f"random-model IG (top-k by |R_s| for each seed s = 0..{n_seeds - 1}; per "
                    f"target and k, the {n_seeds} changes are averaged before the median)"
                    if seedmean else "random-model IG (top-k by |R_0|, seed 0)")
    notes = [
        "Deletion test (Bommer et al. 2024; Wickstrøm et al. 2024): the top-k input entries "
        "under a ranking are removed and the trained model is run again. Legend: the ranking "
        "the top k are selected from.",
        "Change |f(x) − f(x′)| in the trained model's prediction at the target, in normalized "
        "units (σ of the target variable), after setting the top-k input entries under a "
        "ranking to the baseline (0 in normalized space, the per-feature training mean). "
        "Row 1 line: median over the panel's targets; band: 25th to 75th percentile. "
        f"Conditions: trained IG (top-k by |T|), {random_model}, random entries "
        "(k entries drawn uniformly; the 3 draws are averaged per target before the median). "
        "The target's own component at the target node at t−6h is never removed, in any "
        "condition; 'all' removes every other entry.",
        *([f"Seed-averaged version: the random-model line is, per target and k, the mean of "
           f"the {n_seeds} seeds' changes; the median and the band are then taken over targets. "
           f"Row 2 is the mean of the {n_seeds} per-seed shares, with their min–max as a band."]
          if seedmean else []),
        "At k = all the three conditions remove the same set, computed once per target, so "
        "the curves meet there by construction. The meeting is not a result.",
        *([] if log else [
            "At k = 0 nothing is removed, so the change is 0 by definition: the point is "
            "drawn, not computed."]),
        "The x-axis is logarithmic." if log else
        "The x-axis is logarithmic; k = 0 cannot sit on a log axis and is drawn separately, "
        "left of the axis break.",
        f"Targets whose change at k = all is < {PT.SMALL_CHANGE}σ (kept, not excluded): "
        f"{small} (from summary.txt, checked against the curves file).",
        "The two panels have independent y-axes: each is read for the trend of each "
        "condition, not compared with the other in absolute size.",
        "Row 2 y-label: Δ is the change in the trained model's prediction; the subscript "
        "names the IG ranking (trained-model IG or random-model IG) whose top k entries were "
        "removed. The trained model is run in both cases.",
        *_share_notes(panels, ks, seedmean),
        "The change measures the prediction, not its error against the truth: removing "
        "important inputs can lower the error by chance.",
        "Zeroing single entries gives inputs the model never saw in training "
        "(out of distribution), the standard objection to deletion tests.",
        f"Targets with curves: {counts}.",
        f"Set: {set_name}. Device: {', '.join(devices)} (from the curves file"
        f"{'s' if seedmean else ''}). y-axis of row 1: {'log' if log else 'linear'} scale; "
        "row 2 is linear, 0 to 100 %.",
    ]
    hidden = {k: v for k, v in masked.items() if v}
    if hidden:
        name = {"random_ig_s0": "random-model IG mean"} if seedmean else {}
        notes.append("Log scale: points with a median or percentile ≤ 0 are not drawn: "
                     + "; ".join(f"{_set_label(s)} {name.get(c, c)}: {v}"
                                 for (s, c), v in hidden.items()) + ".")
    return notes
