"""Panel helpers shared by the D1, D2 and D4 sections of the figure notebook.

Maps and rankings are drawn by `notebooks/figure3_builder.py` (through `figures.builder()`),
so they look like Fig. 3. Every helper takes the target's node and lat/lon explicitly: the
builder's own default is the Laura node, which would silently draw any other target in the
wrong place.

Ranking rows are keyed by (feature, step), with step "t−6h" or "t−12h". With 166 rows the
same feature appears once per input step, and the two rows share a label.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from . import figures
from . import metrics as MX

STEPS = ("t−6h", "t−12h")             # store axis 0 / ranking halves, in that order
COMPARISONS = ("trained_vs_random", "random_vs_random", "trained_vs_input", "random_vs_input")
COMPARISON_TICKS = ("T–R", "R–R", "T–X", "R–X")
# Main comparisons dark red / dark orange; their controls grey, R–R darker than R–X
# (R–R is the reference for T–R, R–X for T–X). Figure code only, not colors.json.
COMPARISON_COLORS = {"trained_vs_random": "#8B1A1A", "random_vs_random": "#7A7A7A",
                     "trained_vs_input": "#C25A00", "random_vs_input": "#C4C4C4"}
N_MEMBERS = {"trained_vs_random": 5, "random_vs_random": 10, "trained_vs_input": 1,
             "random_vs_input": 5}
METRIC_AXIS_LO = -0.2      # D2 row 1; D1 row 1 starts at 0 (D1_METRIC_AXIS_LO)
D1_METRIC_AXIS_LO = 0.0
CORR_LABEL = {"spearman": "Spearman", "pearson": "Pearson", "topk": "Top-k overlap"}
# Row-1 metric panels: y-label = the metric's name, never the mode (that stays in the file
# name and the caption notes); titles as in the design's "Figure labels, titles and letters".
METRIC_YLABEL = {"spearman": "Spearman ρ", "pearson": "Pearson ρ", "topk": "Top-k overlap"}
TAU_YLABEL = "Kendall τ"
METRIC_YLAB_W = 0.10       # inches a metric panel's y-label takes left of its tick labels
RHO_TITLE = "Attribution similarity"
TAU_TITLE = "Ranking agreement"

CAPTION_ABS = ("All similarity metrics compare absolute values: a map and its sign-flipped copy "
               "count as identical.")
CAPTION_TAU_X = ("τ against the input X: inputs are normalized per feature, so every row's share "
                 "of |X| is roughly equal and X's ranking is close to flat (especially in full "
                 "mode). τ against X can sit near 0 for reasons unrelated to the attribution and "
                 "should not be over-read.")


# ── metric records ────────────────────────────────────────────────────────────

def metric_label(corr: str, mode: str, topk_k: int) -> str:
    """'Spearman (full)', 'Top-k overlap (k=1000, full)': the ρ metric in use."""
    if corr == "topk":
        return f"{CORR_LABEL[corr]} (k={topk_k}, full)"
    return f"{CORR_LABEL[corr]} ({mode})"


def load_metric_records(path: Path | str, corr: str, mode: str, topk_k: int
                        ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(ρ records, τ records) of a metrics CSV (`laura_metrics.csv` or
    `per_target_metrics_<corr>-<mode>.csv`; same columns).

    ρ is the `corr` metric in `mode`; top-k has no crop version, so it is always the full
    tensor and only k = `topk_k` is kept. τ follows `mode`."""
    df = pd.read_csv(path, dtype={"member": str}, keep_default_na=False)
    for col in ("target_id", "comparison", "member", "metric", "mode", "k", "value"):
        if col not in df.columns:
            raise ValueError(f"{path}: missing column {col!r}")
    df["value"] = df["value"].astype(float)
    if corr == "topk":
        k = pd.to_numeric(df["k"].replace("", np.nan))
        rho = df[(df["metric"] == "topk") & (df["mode"] == "full") & (k == topk_k)]
    else:
        rho = df[(df["metric"] == corr) & (df["mode"] == mode)]
    tau = df[(df["metric"] == "tau") & (df["mode"] == mode)]
    return rho.reset_index(drop=True), tau.reset_index(drop=True)


def comparison_stats(records: pd.DataFrame, target_id: str) -> dict:
    """{comparison: (mean, std, values)} for one target, std = sample std (ddof = 1) over
    seeds or pairs, NaN for trained vs input. Raises if a comparison has the wrong count."""
    r = records[records["target_id"] == target_id]
    out = {}
    for comp in COMPARISONS:
        v = r.loc[r["comparison"] == comp, "value"].to_numpy(dtype=float)
        if len(v) != N_MEMBERS[comp]:
            raise ValueError(f"{target_id} {comp}: {len(v)} records, expected {N_MEMBERS[comp]}")
        std = float(np.std(v, ddof=1)) if len(v) > 1 else float("nan")
        out[comp] = (float(np.mean(v)), std, v)
    return out


def record_value(records: pd.DataFrame, target_id: str, comparison: str, member: str) -> float:
    r = records[(records["target_id"] == target_id) & (records["comparison"] == comparison)
                & (records["member"] == member)]
    if len(r) != 1:
        raise ValueError(f"{target_id} {comparison} {member}: {len(r)} records, expected 1")
    return float(r["value"].iloc[0])


# ── metric axis ───────────────────────────────────────────────────────────────

def metric_ylabel(corr: str) -> str:
    """'Pearson ρ', 'Spearman ρ', 'Top-k overlap': the ρ panel's y-label."""
    return METRIC_YLABEL[corr]


def metric_ylim(lows, floor: float = METRIC_AXIS_LO) -> tuple[float, float, bool]:
    """(lower, upper, extended) for every metric panel of one figure.

    [floor, 1] (D2: −0.2, D1: 0), unless some drawn value (pass the error-bar bottoms,
    mean − std) is below the floor: then the lower limit drops to that value rounded down
    to 0.1."""
    lows = [x for x in np.asarray(lows, dtype=float).ravel() if np.isfinite(x)]
    lo = min(lows, default=0.0)
    if lo < floor:
        return math.floor(round(lo * 10, 9)) / 10, 1.0, True
    return floor, 1.0, False


def style_metric_axis(ax, ylim: tuple[float, float, bool], ylabel: str | None = None) -> None:
    """Shared y range, a dashed line at 0 when 0 is not the axis itself, the y-label, and the
    builder's axis styling."""
    f3 = figures.builder()
    lo, hi, _ = ylim
    ax.set_ylim(lo, hi)
    if lo < 0:
        ax.axhline(0, color=f3.UI_MUT, linewidth=.5, linestyle=(0, (3, 2)), zorder=1,
                   gid="zero_line")
    ax.set_yticks(sorted({lo, 0.0, 0.5, 1.0}))
    ax.set_yticklabels([f"{t:g}" for t in ax.get_yticks()])
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=f3.AXLAB_FS, color=f3.AXLAB_FC, labelpad=1.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("bottom", "left"):
        ax.spines[side].set_linewidth(.5)
        ax.spines[side].set_edgecolor("#00000055")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#000000", alpha=.13, linewidth=.45)
    ax.tick_params(axis="y", labelsize=f3.TICKNUM_FS, length=1.6, width=.4, pad=1.5,
                   colors=f3.TICKNUM_FC)
    ax.tick_params(axis="x", labelsize=f3.TICKLAB_FS, length=0, pad=2, colors=f3.TICKLAB_FC)
    ax.set_facecolor("none")


def draw_metric_bars(ax, stats: dict, ylim, title: str, ylabel: str) -> None:
    """D1 row 1: one bar per comparison (mean), ±1 std error bars where there is a spread."""
    f3 = figures.builder()
    x = np.arange(len(COMPARISONS))
    means = np.array([stats[c][0] for c in COMPARISONS])
    stds = np.array([stats[c][1] for c in COMPARISONS])
    err = np.where(np.isfinite(stds), stds, 0.0)
    ax.bar(x, means, width=.62, color=[COMPARISON_COLORS[c] for c in COMPARISONS], zorder=2)
    has = np.isfinite(stds)
    ax.errorbar(x[has], means[has], yerr=err[has], fmt="none", ecolor=f3.UI_TXT,
                elinewidth=.5, capsize=1.4, capthick=.5, zorder=3)
    for i, (m, e) in enumerate(zip(means, err)):
        ax.text(i, max(m, 0) + e + .03, f"{m:.2f}", ha="center", va="bottom",
                fontsize=f3.TICKNUM_FS, color=f3.TICKNUM_FC, clip_on=False, zorder=4)
    ax.set_xticks(x)
    ax.set_xticklabels(COMPARISON_TICKS)
    ax.set_xlim(-.6, len(COMPARISONS) - .4)
    style_metric_axis(ax, ylim, ylabel)
    # pad clears the value label of a bar that reaches 1, which sits above the axes
    ax.set_title(title, fontsize=f3.TITLE_FS, color=f3.TITLE_FC, linespacing=1.3,
                 pad=3 + f3.TICKNUM_FS * 1.4)


# ── rankings ──────────────────────────────────────────────────────────────────

def builder_ranking(shares) -> list[dict]:
    """A stored 166-row share vector as figure3_builder ranking dicts (one per component,
    with its t−6h and t−12h shares)."""
    s = np.asarray(shares, dtype=float)
    if s.shape != (2 * MX.N_COMPONENTS,):
        raise ValueError(f"ranking shape {s.shape}, expected {(2 * MX.N_COMPONENTS,)}")
    rows = []
    for c, name in enumerate(MX._column_names()):
        var, _, lev = name.partition("@")
        t6, t12 = float(s[c]), float(s[MX.N_COMPONENTS + c])
        rows.append(dict(feature=name, variable=var, level=int(lev) if lev else None,
                         score=t6 + t12, t6h=t6, t12h=t12))
    rows.sort(key=lambda r: -r["score"])
    return rows


def row_key(row: dict) -> tuple[str, str]:
    """(feature, step) of a row from `f3.rank_rows`: the step is whichever share is set."""
    return row["feature"], ("t−12h" if row["t12"] > 0 else "t−6h")


def top_rows(shares, n: int) -> list[dict]:
    """The top n rows, as `f3.rank_rows` builds them (pct in %), highest first."""
    f3 = figures.builder()
    return f3.rank_rows(builder_ranking(shares))[:n]


def slice_key(component: str, step: int) -> tuple[str, str]:
    """(feature, step) ranking key of a map slice: component at store input step `step`."""
    return component, STEPS[step]


def rank_xlim(group, n: int) -> float:
    """One share-axis limit (%) for a group of ranking panels: the largest share drawn in
    the group, plus room for its value label."""
    top = max(top_rows(s, n)[0]["pct"] for s in group)
    return top * 1.30


def rank_xlims(rows, n: int, scale: str) -> list[float]:
    """Share-axis limit per figure row. `rows` holds each row's group of rankings.

    `scale` "row": each row gets its own axis, shared by that row's panels; "figure": one
    axis for every ranking panel of the figure."""
    if scale == "row":
        return [rank_xlim(g, n) for g in rows]
    if scale == "figure":
        lim = rank_xlim([s for g in rows for s in g], n)
        return [lim] * len(rows)
    raise ValueError(f"rank_scale: {scale!r} is not one of ('row', 'figure')")


RANK_ORIENTS = ("vertical", "horizontal")
RANK_BAR_W = .40          # vertical bars, in category units (horizontal keeps the builder's .6)
RANK_YLABEL = "attribution share (%)"
INPUT_RANK_YLABEL = "share of total |x| (%)"     # D1 row 4: not an attribution


def draw_rank_panel(ax, shares, n: int, lim: float, title: str, *, highlight=(),
                    orient: str = "vertical", ylabel: str = RANK_YLABEL,
                    step_legend: str | None = None) -> list[dict]:
    """Top-n ranking panel as in Fig. 3, on the share axis [0, lim] (%).

    `orient` "vertical": one bar per row, left to right in ranking order, row labels under
    the bars at 45°, value labels above them; "horizontal": the builder's sidebar, row labels
    left of the bars. Either way the axes box is the bar area only, so the labels sit outside
    it. `highlight` is a set of (feature, step) keys drawn bold: the slice shown in the map of
    the same figure row (nothing is bold if it is not in the top n). The builder's own
    highlight and in-axes legend are not used. `ylabel` labels the share axis.
    `step_legend` ("upper right", "lower right") draws the t−12h / t−6h key inside this panel
    (D1); None draws none (D2 has one key per figure, `draw_step_legend`).
    Returns the drawn rows, highest first."""
    if orient not in RANK_ORIENTS:
        raise ValueError(f"rank_orient: {orient!r} is not one of {RANK_ORIENTS}")
    f3 = figures.builder()
    rows = top_rows(shares, n)
    if rows and rows[0]["pct"] >= lim:
        raise ValueError(f"share axis {lim:.2f}% would cut the {rows[0]['pct']:.2f}% bar")
    if orient == "horizontal":
        with f3.overrides(RANK_TOP_N=n, RANK_XMAX=lim):
            f3.draw_ranking(ax, builder_ranking(shares), highlight=None, title=title,
                            legend=False)
        drawn = rows[::-1]                           # draw_ranking draws bottom-up
        # The builder offsets each value label by a fixed 0.3 share units, which fits Fig. 3's
        # axis but detaches the labels on a short one; keep the offset proportional instead.
        labels = [t for t in ax.texts if t.get_position()[1] in range(len(drawn))]
        for t in labels:
            i = int(t.get_position()[1])
            t.set_x(drawn[i]["t12"] + drawn[i]["t6"] + lim * .012)
        ticklabels = ax.get_yticklabels()
        top = ax.get_xlim()[1]
        ax.set_xlabel(ylabel, fontsize=f3.AXLAB_FS, color=f3.AXLAB_FC, labelpad=1.5)
    else:
        drawn = rows
        _draw_rank_vertical(ax, f3, rows, lim, title, ylabel)
        ticklabels = ax.get_xticklabels()
        top = ax.get_ylim()[1]
    if step_legend is not None:
        draw_panel_step_legend(ax, step_legend)
    for i, r in enumerate(drawn):
        if row_key(r) in highlight:
            ticklabels[i].set_fontweight("bold")
    assert top > max(r["pct"] for r in rows), "ranking bar cut off"
    return rows


def _draw_rank_vertical(ax, f3, rows, lim, title, ylabel) -> None:
    """The vertical ranking: features along x, share up y, styled like the builder's
    sidebar (colours, value labels, axis arrows, grid)."""
    from matplotlib.ticker import MaxNLocator  # noqa: PLC0415

    x = np.arange(len(rows))
    t12 = np.array([r["t12"] for r in rows])
    t6 = np.array([r["t6"] for r in rows])
    ax.bar(x, t12, color=f3.C_T12H, width=RANK_BAR_W, zorder=2, label="t−12h")
    ax.bar(x, t6, bottom=t12, color=f3.C_T6H, width=RANK_BAR_W, zorder=2, label="t−6h")
    for i, r in enumerate(rows):
        ax.text(i, t12[i] + t6[i] + lim * .02, f"{r['pct']:.1f}", ha="center", va="bottom",
                rotation=90, fontsize=f3.TICKNUM_FS, color=f3.TICKNUM_FC)
    ax.set_xticks(x)
    # rotation_mode="anchor" pins each label's right end under its tick
    ax.set_xticklabels([r["label"] for r in rows], fontsize=f3.TICKLAB_FS, color=f3.TICKLAB_FC,
                       rotation=RANK_LABEL_ROT, ha="right", rotation_mode="anchor")
    ax.set_xlim(-.6, len(rows) - .4)
    ax.set_ylim(0, lim)
    ax.set_facecolor("none")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("bottom", "left"):
        ax.spines[side].set_linewidth(.5)
        ax.spines[side].set_edgecolor("#00000055")
    f3.axis_arrows(ax)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=3, integer=False))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#000000", alpha=.13, linewidth=.45)
    ax.tick_params(axis="y", labelsize=f3.TICKNUM_FS, length=1.6, width=.4, pad=1.5,
                   colors=f3.TICKNUM_FC)
    ax.tick_params(axis="x", length=0, pad=RANK_LABEL_PAD_PT)
    ax.set_ylabel(ylabel, fontsize=f3.AXLAB_FS, color=f3.AXLAB_FC, labelpad=1.5)
    ax.set_title(title, fontsize=f3.TITLE_FS, color=f3.TITLE_FC, pad=3, linespacing=1.3)


RANK_LABEL_ROT = 45       # degrees, vertical rankings' row labels
RANK_LABEL_PAD_PT = 1.0   # tick label pad under the vertical bars, points


def rank_label_band(all_shares, n: int) -> float:
    """Inches the 45° row labels of vertical rankings take under the bars: the tallest
    rendered label (regular or bold) of any panel, plus its pad."""
    from matplotlib.figure import Figure  # noqa: PLC0415
    from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: PLC0415

    f3 = figures.builder()
    labels = {r["label"] for s in all_shares for r in top_rows(s, n)}
    fig = Figure(dpi=72)
    renderer = FigureCanvasAgg(fig).get_renderer()
    h = 0.0
    for lab in labels:
        for weight in ("normal", "bold"):
            t = fig.text(0, 0, lab, fontsize=f3.TICKLAB_FS, rotation=RANK_LABEL_ROT,
                         fontweight=weight)
            h = max(h, t.get_window_extent(renderer).height / 72)
            t.remove()
    return h + RANK_LABEL_PAD_PT / 72 + .02


def rank_band(all_shares, n: int, orient: str) -> float:
    """Inches a ranking needs under its axes box: rotated row labels (vertical) or the share
    axis ticks and label (horizontal)."""
    f3 = figures.builder()
    return rank_label_band(all_shares, n) if orient == "vertical" else f3.RANK_BELOW


def map_band() -> float:
    """Inches a map needs under its axes box: the colorbar and its value line."""
    f3 = figures.builder()
    return f3.CB_GAP + f3.CB_H + f3.CB_LAB_H


def rank_gutter(all_shares, n: int) -> float:
    """Inches left of a horizontal ranking's bars for its row labels, the same for every panel."""
    f3 = figures.builder()
    return f3._rank_gutter([top_rows(s, n) for s in all_shares])


def draw_step_legend(fig, x_right: float, y_top: float):
    """The t−12h / t−6h key, once per figure and outside every axes, its upper-right corner
    at (x_right, y_top) inches. Styled like the builder's in-axes key, entries side by side."""
    from matplotlib.patches import Patch  # noqa: PLC0415

    f3 = figures.builder()
    fw, fh = fig.get_size_inches()
    leg = fig.legend(handles=[Patch(color=f3.C_T12H, label="t−12h"),
                              Patch(color=f3.C_T6H, label="t−6h")],
                     loc="upper right", bbox_to_anchor=(x_right / fw, y_top / fh),
                     bbox_transform=fig.transFigure, ncol=2, fontsize=f3.LEGEND_FS,
                     frameon=True, fancybox=True, handlelength=f3.LEGEND_HANDLE_L,
                     handleheight=f3.LEGEND_HANDLE_H, labelspacing=.12, handletextpad=.35,
                     columnspacing=.8, borderpad=.35, borderaxespad=0, labelcolor=f3.LEGEND_FC)
    fr = leg.get_frame()
    fr.set_facecolor(f3.PANEL_BG); fr.set_edgecolor(f3.LEGEND_BORDER); fr.set_linewidth(.5)
    leg.set_gid("step_legend")
    return leg


STEP_LEGEND_LOCS = ("upper right", "lower right")


def draw_panel_step_legend(ax, loc: str):
    """The t−12h / t−6h key inside one ranking panel (D1), entries stacked, framed, styled
    like `draw_step_legend`."""
    from matplotlib.patches import Patch  # noqa: PLC0415

    if loc not in STEP_LEGEND_LOCS:
        raise ValueError(f"step legend location {loc!r} is not one of {STEP_LEGEND_LOCS}")
    f3 = figures.builder()
    leg = ax.legend(handles=[Patch(color=f3.C_T12H, label="t−12h"),
                             Patch(color=f3.C_T6H, label="t−6h")],
                    loc=loc, ncol=1, fontsize=f3.LEGEND_FS, frameon=True, fancybox=True,
                    handlelength=f3.LEGEND_HANDLE_L, handleheight=f3.LEGEND_HANDLE_H,
                    labelspacing=.12, handletextpad=.35, borderpad=.35, borderaxespad=.3,
                    labelcolor=f3.LEGEND_FC)
    fr = leg.get_frame()
    fr.set_facecolor(f3.PANEL_BG); fr.set_edgecolor(f3.LEGEND_BORDER); fr.set_linewidth(.5)
    leg.set_zorder(6)
    leg.set_gid("step_legend_panel")
    return leg


# ── panel letters ─────────────────────────────────────────────────────────────

# The published Fig. 3 letter settings (notebooks/figure3_builder.ipynb): "(a)", bold, at the
# title's size, on the title's line above the panel's left corner, nudged 3 pt left.
LETTER_SETTINGS = dict(PANEL_LETTERS=True, PANEL_LETTER_SCOPE="all", PANEL_LETTER_FMT="({})",
                       PANEL_LETTER_START="a", PANEL_LETTER_LOC="above",
                       PANEL_LETTER_SIDE="left", PANEL_LETTER_PAD=(-3, 0),
                       PANEL_LETTER_SIZE=None, PANEL_LETTER_BOLD=True)
LETTER_GAP_PT = 1.0        # clear space between a letter and its panel's title


def reading_order(fig, axes) -> list:
    """`axes` sorted left to right, then top to bottom: by the top edge (rounded to 0.01 in,
    so the panels of one figure row tie), then by the left edge."""
    fh = fig.get_size_inches()[1]

    def key(ax):
        pos = ax.get_position()
        return -round(pos.y1 * fh, 2), pos.x0
    return sorted(axes, key=key)


def draw_letters(fig, axes) -> list:
    """Fig. 3's letter on every axes of `axes`, in reading order from "(a)", with
    `figure3_builder.panel_letter`. Returns the letter annotations, in letter order."""
    f3 = figures.builder()
    out = []
    with f3.overrides(**LETTER_SETTINGS):
        for i, ax in enumerate(reading_order(fig, axes)):
            if f3.panel_letter(ax, i) != 1:
                raise RuntimeError("panel_letter drew no letter")
            ax.texts[-1].set_gid("panel_letter")
            out.append(ax.texts[-1])
    return out


def _text_w_pt(text: str, fontsize: float, bold: bool = False) -> float:
    from matplotlib.figure import Figure  # noqa: PLC0415
    from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: PLC0415

    fig = Figure(dpi=72)
    t = fig.text(0, 0, text, fontsize=fontsize, fontweight="bold" if bold else "normal")
    return t.get_window_extent(FigureCanvasAgg(fig).get_renderer()).width


def letter_safe_title(title: str, col_w_in: float, index: int) -> str:
    """`title` with each line that, centred over a column `col_w_in` wide, would run over
    the panel letter broken in two. The letter sits on the title's last line at the
    column's left edge, and the lines above stack directly over it, so every line must
    clear it. The break replaces " | " when there is one (the "|" is dropped: the break
    separates the two parts), else goes after a comma (so a name like "Random IG" stays
    whole), else between the words that give the narrower longer line. Apart from the
    dropped "|", nothing but line breaks is changed. `index` is the panel's
    letter position (0 = "(a)") in reading order."""
    f3 = figures.builder()
    letter = LETTER_SETTINGS["PANEL_LETTER_FMT"].format("abcdefghijklmnopqrstuvwxyz"[index])
    letter_right = LETTER_SETTINGS["PANEL_LETTER_PAD"][0] + _text_w_pt(letter, f3.TITLE_FS, True)

    def clears(line):
        return (col_w_in * 72 - _text_w_pt(line, f3.TITLE_FS)) / 2 >= letter_right + LETTER_GAP_PT

    def split(line):
        if " | " in line:
            return line.split(" | ", 1)
        if ", " in line:
            a, b = line.split(", ", 1)
            return [a + ",", b]
        words = line.split(" ")
        if len(words) == 1:
            return [line]
        cands = [(" ".join(words[:i]), " ".join(words[i:])) for i in range(1, len(words))]
        return list(min(cands, key=lambda c: max(_text_w_pt(x, f3.TITLE_FS) for x in c)))

    return "\n".join(part for line in title.split("\n")
                     for part in ([line] if clears(line) else split(line)))


# ── maps ──────────────────────────────────────────────────────────────────────

MAP_MARGIN_KM = 500.0      # cells and coastline drawn beyond the view's half-diagonal
COAST_MAX_STEP_KM = 1000.0  # a longer projected step is a wrap, not a coastline: split there


def project_aeqd(lat, lon, center: tuple[float, float]):
    """(x, y, d) in km: local azimuthal-equidistant projection centred on `center`
    (lat, lon), on a sphere of radius 6,371 km, the frame of `metrics.crop_node_mask`.
    d is the great-circle distance from the centre."""
    phi = np.radians(np.asarray(lat, dtype=np.float64))
    lam = np.radians(np.asarray(lon, dtype=np.float64))
    phi0, lam0 = np.radians(center[0]), np.radians(center[1])
    dlam = lam - lam0
    cos_c = np.clip(np.sin(phi0) * np.sin(phi) + np.cos(phi0) * np.cos(phi) * np.cos(dlam),
                    -1.0, 1.0)
    c = np.arccos(cos_c)
    with np.errstate(divide="ignore", invalid="ignore"):
        # c / sin(c) → 1 at the centre; it diverges at the antipode, which is never drawn.
        scale = np.where(c < 1e-12, 1.0, c / np.sin(c))
        x = MX.EARTH_RADIUS_KM * scale * np.cos(phi) * np.sin(dlam)
        y = MX.EARTH_RADIUS_KM * scale * (np.cos(phi0) * np.sin(phi)
                                          - np.sin(phi0) * np.cos(phi) * np.cos(dlam))
    return x, y, MX.EARTH_RADIUS_KM * c


def map_view_km(w_in: float, h_in: float) -> tuple[float, float]:
    """(width, height) in km of the area a w × h panel draws: `map_extent_km` high, and as
    wide as keeps one km the same length on both axes."""
    h_km = float(figures.opts["map_extent_km"])
    return h_km * w_in / h_in, h_km


def cell_outlines(f3, nodes, center: tuple[float, float]) -> np.ndarray:
    """(len(nodes), 8, 2) projected outlines of grid cells: the 4 corners and the edge
    midpoints of the builder's cell (±HALF° around the node), latitude edges clipped to ±90°."""
    la, lo = f3.LAT[nodes][:, None], f3.LON[nodes][:, None]
    s0, s1 = np.maximum(la - f3.HALF, -90.0), np.minimum(la + f3.HALF, 90.0)
    sm = (s0 + s1) / 2
    w0, w1, wm = lo - f3.HALF, lo + f3.HALF, lo
    lat = np.hstack([s0, s0, s0, sm, s1, s1, s1, sm])
    lon = np.hstack([w0, wm, w1, w1, w1, wm, w0, w0])
    x, y, _ = project_aeqd(lat, lon, center)
    return np.stack([x, y], axis=-1)


def coast_lines(f3, center: tuple[float, float], max_km: float) -> list[np.ndarray]:
    """The builder's coastline (`f3.COAST`), projected, keeping vertices within `max_km`
    of the centre. A line is split where a vertex is dropped and where a projected step is
    longer than COAST_MAX_STEP_KM (antimeridian or projection edge)."""
    pts = np.concatenate(f3.COAST)
    part = np.repeat(np.arange(len(f3.COAST)), [len(c) for c in f3.COAST])
    x, y, d = project_aeqd(pts[:, 1], pts[:, 0], center)
    keep = d <= max_km
    step = np.hypot(np.diff(x), np.diff(y))
    joined = ((part[1:] == part[:-1]) & keep[1:] & keep[:-1]
              & (step <= COAST_MAX_STEP_KM))           # pair i joins vertex i to i + 1
    xy = np.stack([x, y], axis=1)
    idx = np.flatnonzero(joined)
    if not idx.size:
        return []
    cut = np.flatnonzero(np.diff(idx) != 1) + 1         # runs of consecutive joined pairs
    lines = [xy[r[0]:r[-1] + 2] for r in np.split(idx, cut)]
    return lines


def draw_map_panel(ax, tensor, step: int, component: str, node: int,
                   latlon: tuple[float, float], w_in: float, h_in: float, title: str,
                   cb_label: str = "attr (norm.)") -> float:
    """One slice (input step × component) of a store tensor in a local azimuthal-equidistant
    projection centred on the target, signed, coloured as in Fig. 3. The view is
    `map_extent_km` high and as wide as the panel's shape allows at one km per km. The colour
    scale is the slice's own max |value| with the target node excluded from the scale only.
    Returns that max."""
    from matplotlib.collections import LineCollection, PolyCollection  # noqa: PLC0415
    from matplotlib.patches import Polygon  # noqa: PLC0415
    import matplotlib.pyplot as plt  # noqa: PLC0415

    f3 = figures.builder()
    field = np.asarray(tensor)[step, :, MX.component_index(component)]
    v = f3.attr_vmax(field, None, node=node)
    center = (float(latlon[0]), float(latlon[1]))
    w_km, h_km = map_view_km(w_in, h_in)
    reach = math.hypot(w_km, h_km) / 2 + MAP_MARGIN_KM

    _, _, d = project_aeqd(f3.LAT, f3.LON, center)
    nodes = np.flatnonzero(d <= reach)
    ax.set_facecolor(f3.UI_BG)
    cells = PolyCollection(cell_outlines(f3, nodes, center), array=field[nodes],
                           cmap=f3.CMAP_ATTR, edgecolors="face", linewidths=.1, antialiaseds=False,
                           rasterized=True)
    cells.set_clim(-v, v)
    ax.add_collection(cells)
    ax.add_collection(LineCollection(coast_lines(f3, center, reach), colors=f3.COAST_COL,
                                     linewidths=.4, zorder=3))
    # target node: black outline on exactly its projected cell
    ax.add_patch(Polygon(cell_outlines(f3, np.array([node]), center)[0], closed=True,
                         fill=False, ec="black", lw=.7, zorder=5))

    ax.set_xlim(-w_km / 2, w_km / 2)
    ax.set_ylim(-h_km / 2, h_km / 2)
    ax.set_aspect("equal", adjustable="box")      # one km is one km on both axes
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_edgecolor("#00000022"); s.set_linewidth(.5)
    var, _, lev = component.partition("@")
    badge = f3.badge_label(var, int(lev) if lev else None, step=STEPS[step])
    ax.text(.04, .96, badge, transform=ax.transAxes, ha="left", va="top",
            fontsize=f3.CHIP_FS, color=f3.CHIP_FC, zorder=6, bbox=f3.BOX)
    ax.set_title(title, fontsize=f3.TITLE_FS, color=f3.TITLE_FC, pad=3, linespacing=1.3)

    # Colorbar under the map, spanning its width, end values as text: as in f3.draw_map.
    pos = ax.get_position()
    fig_h_in = ax.figure.get_size_inches()[1]
    cax = ax.figure.add_axes([pos.x0, pos.y0 - (f3.CB_GAP + f3.CB_H) / fig_h_in,
                              pos.width, f3.CB_H / fig_h_in])
    cax.set_gid("cbar")
    cb = plt.colorbar(cells, cax=cax, orientation="horizontal")
    cb.outline.set_linewidth(.3); cb.outline.set_edgecolor("#00000030")
    cb.set_ticks([])
    ends = [(0.0, "left", "%+.1g" % -v, f3.TICKNUM_FS, f3.TICKNUM_FC),
            (1.0, "right", "%+.1g" % v, f3.TICKNUM_FS, f3.TICKNUM_FC)]
    if f3.CB_LABELS:
        ends.append((0.5, "center", cb_label, f3.AXLAB_FS, f3.AXLAB_FC))
    for x, ha, txt, fs, fc in ends:
        cax.annotate(txt, xy=(x, 0), xycoords="axes fraction", xytext=(0, -2.5),
                     textcoords="offset points", ha=ha, va="top", fontsize=fs, color=fc)
    return v


def map_caption() -> str:
    """The maps' projection sentence for the caption notes."""
    return ("Maps use a local azimuthal-equidistant projection centred on the target; the area "
            f"drawn is {figures.opts['map_extent_km']:,.0f} km high (its width follows the "
            "panel's shape, with equal km on both axes).")


def short_component(component: str) -> str:
    """'Temp.@925hPa', 'Precip.': the builder's label for a state component."""
    var, _, lev = component.partition("@")
    return figures.builder().short(var, int(lev) if lev else None)


# ── layout and caption notes ──────────────────────────────────────────────────

def axes_at(fig, x: float, y: float, w: float, h: float):
    """Axes at (x, y) with size w × h, all in inches from the lower-left corner."""
    fw, fh = fig.get_size_inches()
    return fig.add_axes([x / fw, y / fh, w / fw, h / fh])


def write_caption_notes(name: str, lines, sub: str, *, suffix: bool = True) -> Path:
    """`<output_root>/figures/<sub>/<suffixed(paper_name(name, sub))>_caption_notes.txt`, next
    to its figure, one note per paragraph. `name` is the unsuffixed code name."""
    out = (figures.figures_dir() / figures.check_subdir(sub)
           / f"{figures.suffixed(figures.paper_name(name, sub), suffix=suffix)}_caption_notes.txt")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n\n".join(lines) + "\n")
    return out
