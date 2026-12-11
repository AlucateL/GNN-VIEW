"""C1 and C2 sections of the figure notebook: IG as its step count m (and so its completeness)
varies.

Design: "Figures", "C1" and "C2" in neurips_review_IG_completeness.md. C1 is Fig. 3's
attribution panels at m = `completeness.c1_steps` (row 1, drawn as D1 row 2) over the
successive-m ρ and τ of each Laura target (row 2). The convergence-panel helpers here are
shared with C2. C2 (task 05) is a 2×3 figure of the median and 25–75 % band over the sets
in `completeness.sets`, and the same call writes the C_s summary file. Reads only
`completeness/` (task 02's loader and CSV, task 03's CSV) and the target lists.

Every render writes its y-scale files: `_ylin` (ρ, τ on a linear axis) and `_ylog1m`
(1 − ρ, 1 − τ on a log axis), and for C1 also `_ylog` (ρ, τ on a log axis, one extent from
0.85 to 1 for all four row-2 panels). Only the convergence panels differ between them. C2
also writes `_ylin_gaplin`: `_ylin` with the gap column on a linear axis, with a 5 % line and
bold tick, the median gap at Fig. 3's m labelled, and no m = c1_steps line in that column.
Linear y-axes get a small margin beyond their range so points at the limits are not cut.

Under a rerun config (`source_root` set, task 37 of neurips_review_D_XAI_sanity_checks) the
same files are rendered into the rerun root with `_m<N>` names, from the main root's
completeness data, read only. The dashed GNN-VIEW line and everything tied to it sit at the
rerun's m = N (`marker_m`), the texts name that run, and C2's 1/m² guide is fitted on the
median gaps at `completeness.guide_fit_steps` (`fit_guide`) instead of anchored at `ig.steps`.
N must be in `completeness.steps` and not its largest m, or C1 and C2 print one line and skip.
The m of the consistency check is always read from the drawn targets' `done` metadata.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd

from . import completeness as CO
from . import completeness_metrics as CM
from . import figures
from . import metrics as MX
from . import plot_common as P
from . import sec_d1

SECTION_C1, SECTION_C2 = "C1", "C2"
STEP_T6H = 0
STEP_T12H = 1                  # the same field at t−12h: bold in C1's ranking too (2026-10-11)
CONV_COLOUR = "#762A83"        # completeness lines and bands, purple (PRGn end opposite D4's green)
BAR_COLOUR = "#8B0000"         # the 5 % gap line (C2 `_ylin_gaplin`), dark red
FIG3_TICK_MIN_GAP = .07        # axes fraction: a regular y tick this close to a Fig. 3 tick is dropped
YSCALE_LOG = "log1m"           # 1 − ρ, 1 − τ on a log axis (C1, C2)
YSCALE_RHO_LOG = "log"         # ρ, τ themselves on a log axis (C1 only)
RHO_LOG_LO = 0.85              # `_ylog` lower limit, unless a drawn value is below it
RHO_LOG_STEP = 0.05            # `_ylog` tick spacing, and the rounding of a moved lower limit
LIN_MARGIN = 0.04              # linear y-axes: margin beyond the range, as a fraction of it
CONV_TITLES = ("Attribution convergence", "Ranking convergence")      # ρ, τ
ROW2_TARGET = {"temperature@925": "temperature 925 hPa",
               "total_precipitation_6hr": "precipitation"}
XLABEL_M = "IG steps m (log scale)"
XLABEL_C1 = "IG steps (completeness gap)"
FIG3_LABEL = "GNN-VIEW"      # the paper's Fig. 3 (the tool's m); all caps, so set smaller
FIG3_LABEL_SCALE = .85       # of the tick font size
TASK02_FIX = "task 02: run_13_completeness.py --only laura"


# ── numbers and labels ────────────────────────────────────────────────────────

def fmt_gap(v: float) -> str:
    """gap_pct at 2 significant digits, never in exponent form: '9.9 %', '0.0062 %', '91 %';
    NaN gives '–'."""
    if v is None or not math.isfinite(v):
        return "–"
    if v == 0:
        return "0 %"
    dec = max(0, 1 - math.floor(math.log10(abs(v))))
    r = round(v, dec)
    if r != 0 and math.floor(math.log10(abs(r))) > math.floor(math.log10(abs(v))):
        dec = max(0, dec - 1)          # 9.96 → 10, not 10.0
        r = round(v, dec)
    return f"{r:.{dec}f} %"


def tick_positions(steps) -> list[int]:
    """The convergence panels' x ticks: every m of the list except the last. Each point is
    drawn at the smaller m of its pair (2026-10-11, user): the point at m compares IG at m with
    IG at the next m, so the point at the GNN-VIEW line is "m = 4 vs m = 8"."""
    return [int(m) for m in sorted(steps)[:-1]]


def pair_suffix(steps) -> str:
    """The convergence y-labels' pair note: " (m vs 2m)" when the list doubles, else
    " (m vs next m)"."""
    s = sorted(int(m) for m in steps)
    return " (m vs 2m)" if all(b == 2 * a for a, b in zip(s, s[1:])) else " (m vs next m)"


def tick_labels(ticks, gaps: dict | None = None) -> list[str]:
    """One one-line label per tick: with `gaps` ({m: gap_pct}) "m (gap %)", e.g.
    "4 (0.58 %)", "4 (–)" for a NaN gap (C1). Without `gaps`, m only (C2)."""
    if gaps is None:
        return [str(m) for m in ticks]
    return [f"{m} ({fmt_gap(gaps.get(m, math.nan))})" for m in ticks]


def xlabel(with_gap: bool) -> str:
    return XLABEL_C1 if with_gap else XLABEL_M


def to_yscale(values, yscale: str) -> tuple[np.ndarray, np.ndarray, int]:
    """(kept mask, y, n left out). `lin`: the values, NaN left out. `log`: the values; a
    value ≤ 0 cannot be drawn on a log axis and is left out and counted, as is NaN.
    `log1m`: 1 − value; a point with 1 − value ≤ 0 (exactly 1, or above 1 by rounding)
    cannot be drawn on a log axis and is left out and counted, as is NaN."""
    v = np.asarray(values, dtype=float)
    if yscale == "lin":
        keep = np.isfinite(v)
        return keep, v, int((~keep).sum())
    if yscale == YSCALE_RHO_LOG:
        keep = np.isfinite(v) & (v > 0)
        return keep, v, int((~keep).sum())
    if yscale != YSCALE_LOG:
        raise ValueError(f"yscale: {yscale!r} is not one of {figures.C1_YSCALES}")
    y = 1.0 - v
    keep = np.isfinite(y) & (y > 0)
    return keep, y, int((~keep).sum())


def lin_ylim(values) -> tuple[float, float]:
    """(lowest drawn value rounded down to 0.1, 1). All values at 1 give (0.9, 1)."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    lo = math.floor(round(float(v.min()) * 10, 9)) / 10 if v.size else 0.0
    return (min(lo, 0.9), 1.0)


def lin_margin(ylim) -> tuple[float, float]:
    """The drawn extent of a linear y-range: `ylim` widened by LIN_MARGIN of its span on each
    side, so markers at the limits (ρ = 1, a gap of 0) are not cut by the axis."""
    lo, hi = ylim
    pad = LIN_MARGIN * (hi - lo)
    return (lo - pad, hi + pad)


def log_ylim(values) -> tuple[float, float]:
    """(min / 2, max × 2) of the positive finite values drawn; (1e-3, 1) if there are none."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v) & (v > 0)]
    if not v.size:
        return (1e-3, 1.0)
    return (float(v.min()) / 2, float(v.max()) * 2)


def rho_log_ylim(values) -> tuple[float, float]:
    """`_ylog`'s extent: (0.85, 1), or, when a drawn value (finite, > 0) is below 0.85, that
    minimum rounded down to 0.05; if the rounding gives 0, the minimum / 2."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v) & (v > 0)]
    lo = float(v.min()) if v.size else RHO_LOG_LO
    if lo >= RHO_LOG_LO:
        return (RHO_LOG_LO, 1.0)
    floored = math.floor(round(lo / RHO_LOG_STEP, 9)) * RHO_LOG_STEP
    return (round(floored, 10) if floored > 0 else lo / 2, 1.0)


def rho_log_ticks(lo: float) -> list[float]:
    """`_ylog`'s ticks: every 0.05 from the first multiple of 0.05 at or above `lo` up to 1."""
    k0 = max(1, math.ceil(round(lo / RHO_LOG_STEP, 9)))
    k1 = round(1 / RHO_LOG_STEP)
    return [round(k * RHO_LOG_STEP, 10) for k in range(k0, k1 + 1)]


def shared_ylim(groups, yscale: str) -> tuple[float, float]:
    """One y-range for every panel of a group (all ρ panels, or all τ panels), from the
    values each panel draws in `yscale`. In `log` (C1's `_ylog`) pass every row-2 panel as
    one group: they share a single extent."""
    drawn = []
    for values in groups:
        keep, y, _ = to_yscale(values, yscale)
        drawn.append(y[keep])
    drawn = np.concatenate(drawn) if drawn else np.array([])
    if yscale == YSCALE_RHO_LOG:
        return rho_log_ylim(drawn)
    return lin_ylim(drawn) if yscale == "lin" else log_ylim(drawn)


def ylabel(base: str, yscale: str) -> str:
    return f"1 − {base}" if yscale == YSCALE_LOG else base


# ── convergence panel ─────────────────────────────────────────────────────────

def tick_band(labels, rot: float, with_gap: bool) -> float:
    """Inches a convergence panel needs under its axes box: the tallest rendered tick label at
    rotation `rot`, its pad, and the one-line x-label."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: PLC0415
    from matplotlib.figure import Figure  # noqa: PLC0415

    f3 = figures.builder()
    fig = Figure(dpi=72)
    renderer = FigureCanvasAgg(fig).get_renderer()
    h = 0.0
    for lab in labels:
        t = fig.text(0, 0, lab, fontsize=f3.TICKNUM_FS, rotation=rot, linespacing=1.15)
        h = max(h, t.get_window_extent(renderer).height / 72)
        t.remove()
    t = fig.text(0, 0, xlabel(with_gap), fontsize=f3.AXLAB_FS, linespacing=1.15)
    h_lab = t.get_window_extent(renderer).height / 72
    return h + h_lab + (TICK_PAD_PT + XLABEL_PAD_PT) / 72 + .02


TICK_PAD_PT = 1.5
XLABEL_PAD_PT = 1.5


def draw_convergence_panel(ax, m, values, *, yscale: str, ylim, steps, fig3_steps: int,
                           title: str, ylabel_text: str, gaps: dict | None = None,
                           tick_rot: float = 0.0, line=True, ticks=None) -> int:
    """One convergence panel: `values` (ρ or τ, one per pair) at `m` (the smaller m of each
    pair), on a log₂ x-axis with ticks at every m of `steps` but the first, or at `ticks`
    when given (C2's gap column, which has a point at every m). `gaps`
    ({m: gap_pct}) adds the gap to each tick label and to the x-label (C1); None shows m
    only (C2). One dashed vertical line, at `fig3_steps`, labelled FIG3_LABEL (2026-10-11: no
    line at c1_steps). `line` False draws no data (C2 draws its own median and band).
    Returns the number of points left out (NaN, or a value the log axis cannot draw)."""
    from matplotlib.ticker import (FixedFormatter, FixedLocator, MaxNLocator,  # noqa: PLC0415
                                   NullLocator)

    f3 = figures.builder()
    keep, y, dropped = to_yscale(values, yscale)
    x = np.asarray(m, dtype=float)
    if line:
        ax.plot(x[keep], y[keep], color=CONV_COLOUR, linewidth=.8, marker="o",
                markersize=1.6, zorder=3, gid="convergence")

    ticks = tick_positions(steps) if ticks is None else [int(v) for v in ticks]
    ax.set_xscale("log", base=2)
    ax.set_xlim(ticks[0] / 2 ** .5, ticks[-1] * 2 ** .5)
    ax.set_xticks(ticks)
    ax.set_xticklabels(tick_labels(ticks, gaps), rotation=tick_rot, linespacing=1.15,
                       ha="center", va="top")
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel(xlabel(gaps is not None), fontsize=f3.AXLAB_FS, color=f3.AXLAB_FC,
                  labelpad=XLABEL_PAD_PT, linespacing=1.15)

    ax.axvline(fig3_steps, color=f3.UI_MUT, linewidth=.5, linestyle=(0, (3, 2)), zorder=1,
               gid=f"mline:{int(fig3_steps)}")
    # The label sits at the bottom of its line on every axis: at m = fig3_steps the ρ, τ
    # curves are near 1 (top) and the falling 1 − value and gap curves are still high.
    bold(ax.annotate(FIG3_LABEL, xy=(fig3_steps, .02), xycoords=ax.get_xaxis_transform(),
                         xytext=(-1.0, 0), textcoords="offset points", rotation=90, ha="right",
                         va="bottom", fontsize=f3.TICKNUM_FS * FIG3_LABEL_SCALE,
                         color=f3.TICKLAB_FC, gid="fig3_label"))

    if yscale == "lin":
        ax.set_ylim(*lin_margin(ylim))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=3, steps=[1, 2, 2.5, 5, 10]))
    elif yscale == YSCALE_RHO_LOG:
        ax.set_yscale("log")
        ax.set_ylim(*ylim)
        yt = rho_log_ticks(ylim[0])
        ax.yaxis.set_major_locator(FixedLocator(yt))
        ax.yaxis.set_major_formatter(FixedFormatter([f"{v:.2f}" for v in yt]))
        ax.yaxis.set_minor_locator(NullLocator())
    else:
        ax.set_yscale("log")
        ax.set_ylim(*ylim)
    ax.set_ylabel(ylabel_text, fontsize=f3.AXLAB_FS, color=f3.AXLAB_FC, labelpad=1.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("bottom", "left"):
        ax.spines[side].set_linewidth(.5)
        ax.spines[side].set_edgecolor("#00000055")
    ax.set_axisbelow(True)
    ax.grid(axis="y", which="major", color="#000000", alpha=.13, linewidth=.45)
    ax.tick_params(axis="y", which="both", labelsize=f3.TICKNUM_FS, length=1.6, width=.4,
                   pad=1.5, colors=f3.TICKNUM_FC)
    ax.tick_params(axis="x", labelsize=f3.TICKNUM_FS, length=1.6, width=.4, pad=TICK_PAD_PT,
                   colors=f3.TICKNUM_FC)
    ax.set_facecolor("none")
    ax.set_title(title, fontsize=f3.TITLE_FS, color=f3.TITLE_FC, pad=3, linespacing=1.3)
    return dropped


# ── inputs ────────────────────────────────────────────────────────────────────

def _laura_targets(cfg) -> list[dict]:
    return sec_d1.laura_targets(cfg)


def _successive(df: pd.DataFrame, tid: str, steps) -> pd.DataFrame | None:
    """The successive rows of one target, by ascending m_b, or None unless every pair is there."""
    r = df[(df["target_id"] == tid) & (df["kind"] == "successive")].sort_values("m_b")
    want = [int(m) for m in sorted(steps)[1:]]
    return r if [int(v) for v in r["m_b"]] == want else None


def _c1_inputs(cfg, targets, corr: str, mode: str):
    """(convergence DataFrame or None, missing items, fixes)."""
    root = cfg.completeness_dir
    c1 = cfg["completeness"]["c1_steps"]
    missing, fixes = [], []
    for t in targets:
        tid = t["target_id"]
        if not CO.is_done(root, tid):
            missing.append(f"completeness/{tid}/done")
            fixes.append(TASK02_FIX)
        elif not (root / tid / CO.ig_filename(c1)).is_file():
            missing.append(f"completeness/{tid}/{CO.ig_filename(c1)}")
            fixes.append(TASK02_FIX)
    path = CM.csv_path(root, corr, mode)
    fix03 = f"task 03: run_14_completeness_metrics.py --corr {corr} --mode {mode}"
    df = None
    if not path.is_file():
        missing.append(f"completeness/{path.name}")
        fixes.append(fix03)
    else:
        df = pd.read_csv(path)
        for t in targets:
            if _successive(df, t["target_id"], cfg["completeness"]["steps"]) is None:
                missing.append(f"the successive rows of {t['target_id']} in {path.name}")
                fixes.append(fix03)
    return df, missing, list(dict.fromkeys(fixes))


# ── C1 ────────────────────────────────────────────────────────────────────────

def render_c1():
    """C1, 2×4: Fig. 3's maps and rankings at m = c1_steps over the successive-m ρ and τ of
    each Laura target. Writes `_ylin`, `_ylog1m` and `_ylog` with their caption notes.
    Returns {yscale: figure}, or None if an input is missing or the rerun's m cannot be marked."""
    cfg, o = figures.cfg, figures.opts
    if rerun_skip(cfg, SECTION_C1):
        return None
    corr, mode = o["corr"], o["mode"]
    targets = _laura_targets(cfg)
    df, missing, fixes = _c1_inputs(cfg, targets, corr, mode)
    if missing:
        figures.waiting(SECTION_C1, ", ".join(missing), "; ".join(fixes))
        return None

    root = cfg.completeness_dir
    steps = [int(m) for m in cfg["completeness"]["steps"]]
    c1 = int(cfg["completeness"]["c1_steps"])
    fig3 = marker_m(cfg)
    m_check = stored_ig_steps(root, [t["target_id"] for t in targets])
    for t in targets:
        tid = t["target_id"]
        t["scalars"] = CO.load_scalars(root, tid)
        t["gaps"] = {int(p["m"]): float(p["gap_pct"]) for p in t["scalars"]["per_m"]}
        t["tensor"] = CO.load_ig(root, tid, c1)
        t["shares"] = MX.ranking_shares(t["tensor"])
        r = _successive(df, tid, steps)
        t["m"] = r["m_a"].to_numpy(dtype=int)          # drawn at the smaller m of each pair
        t["rho"] = r["rho"].to_numpy(dtype=float)
        t["tau"] = r["tau"].to_numpy(dtype=float)

    figs = {}
    for yscale in figures.C1_YSCALES:
        figs[yscale] = _draw_c1(cfg, o, targets, steps, c1, m_check, fig3, corr, mode, yscale)
    return figs


def fig3_sentence(fig3_steps: int, ig_steps: int) -> str:
    """The C1/C2 caption notes' and the C_s header's sentence on which m Fig. 3 uses."""
    return (f"Fig. 3 uses m = {fig3_steps} (rebuilt 2026-10-10); the D experiments and the "
            f"consistency check use m = {ig_steps}.")


def bold(text):
    """Sets `text` bold and returns it."""
    text.set_fontweight("bold")
    return text


def dashed_lines_text(fig3_steps: int, rerun: bool = False) -> str:
    """'m = 4 (labelled GNN-VIEW: the m of Fig. 3).'; in a rerun root 'm = N (labelled
    GNN-VIEW: the m the sanity checks in this run use).'"""
    if rerun:
        return f"m = {fig3_steps} (labelled {FIG3_LABEL}: the m the sanity checks in this run use)."
    return f"m = {fig3_steps} (labelled {FIG3_LABEL}: the m of Fig. 3)."


# ── rerun roots (task 37 of neurips_review_D_XAI_sanity_checks) ──────────────

def marker_m(cfg) -> int:
    """The m of the dashed GNN-VIEW line and everything tied to it: `completeness.fig3_steps`
    under the main config, `ig.steps` under a rerun config."""
    return int(cfg["ig"]["steps"] if cfg.is_rerun else cfg["completeness"]["fig3_steps"])


def next_m(steps, m: int) -> int:
    """The m after `m` in the sorted list: the other end of the pair drawn at `m`."""
    s = sorted(int(v) for v in steps)
    return s[s.index(int(m)) + 1]


def pair_text(steps, m: int) -> str:
    """'m = 4 vs 8': the pair of the point drawn at `m`."""
    return f"m = {m} vs {next_m(steps, m)}"


def rerun_skip(cfg, section: str) -> bool:
    """Under a rerun config whose m = N cannot be marked (not in completeness.steps, or its
    largest m, with no pair drawn at it), prints one line and returns True; else False."""
    if not cfg.is_rerun:
        return False
    steps = sorted(int(m) for m in cfg["completeness"]["steps"])
    n = int(cfg["ig"]["steps"])
    if n not in steps:
        why = "is not in completeness.steps"
    elif n == steps[-1]:
        why = "is the largest m in completeness.steps (no next m to compare it with)"
    else:
        return False
    print(f"{section}: not rendered in the {cfg.run_label} run: m = {n} {why}")
    return True


def stored_ig_steps(root, target_ids) -> int | None:
    """The m of the consistency check against the D tensors, read from `ig_steps` in each
    target's `completeness/<target_id>/done` (written by run_13), never from the config.
    Raises when a `done` has no `ig_steps` or the targets disagree; None for no targets."""
    found, missing = {}, []
    for tid in dict.fromkeys(target_ids):
        meta = json.loads((root / tid / CO.DONE).read_text())
        if "ig_steps" not in meta:
            missing.append(tid)
        else:
            found.setdefault(int(meta["ig_steps"]), []).append(tid)
    if missing:
        raise ValueError(f"completeness `done` without ig_steps: {', '.join(missing)}")
    if len(found) > 1:
        raise ValueError("completeness targets disagree on ig_steps: " + "; ".join(
            f"{m}: {', '.join(t)}" for m, t in sorted(found.items())))
    return next(iter(found)) if found else None


def steps_sentence(cfg, m_check: int | None) -> str:
    """The caption notes' and the C_s header's step sentence: `fig3_sentence` under the main
    config; in a rerun root it names the run's m, Fig. 3's and the consistency check's."""
    fig3 = int(cfg["completeness"]["fig3_steps"])
    if not cfg.is_rerun:
        return fig3_sentence(fig3, int(cfg["ig"]["steps"]))
    return (f"The sanity checks in this run use m = {marker_m(cfg)}; Fig. 3 uses m = {fig3} "
            f"(rebuilt 2026-10-10); the consistency check against the D tensors used "
            f"m = {'–' if m_check is None else m_check}.")


def fit_guide(ms, medians) -> dict:
    """The fitted 1/m² guide of one C2 row, from the median gaps (%) at the fit m. Points with a
    NaN or zero median are left out. `C`: the height of C / m² with the slope fixed at −2, by
    least squares in log₁₀ space (the geometric mean of gap · m²), in % · m². `p`: the free
    log₁₀-space least-squares slope as gap ∝ m^(−p), with a t-based 95 % CI on n − 2 degrees of
    freedom (`ci` None with exactly 2 points). With fewer than 2 valid points, `C`, `p` are
    None. Also `used` (the m fitted) and `left_out` ([(m, "NaN" | "zero")])."""
    from scipy import stats as sps  # noqa: PLC0415

    used, vals, left = [], [], []
    for m, v in zip(ms, medians):
        v = float(v)
        if not math.isfinite(v):
            left.append((int(m), "NaN"))
        elif v == 0:
            left.append((int(m), "zero"))
        else:
            used.append(int(m))
            vals.append(v)
    out = {"used": used, "left_out": left, "C": None, "p": None, "ci": None}
    if len(used) < 2:
        return out
    x, y = np.log10(np.asarray(used, dtype=float)), np.log10(np.asarray(vals))
    out["C"] = float(10 ** np.mean(y + 2 * x))
    slope, icpt = np.polyfit(x, y, 1)
    out["p"] = float(-slope)
    n = len(used)
    if n > 2:
        resid = y - (slope * x + icpt)
        se = math.sqrt(float(resid @ resid) / (n - 2) / float(((x - x.mean()) ** 2).sum()))
        h = float(sps.t.ppf(.975, n - 2)) * se
        out["ci"] = (out["p"] - h, out["p"] + h)
    return out


GUIDE_POINTS = 64     # points of the fitted guide curve over its fit range (a hyperbola on a linear axis)


def guide_curve(fit: dict) -> tuple[np.ndarray, np.ndarray] | None:
    """(m, C / m²) at GUIDE_POINTS log-spaced m from the first to the last fitted m; None
    without a fit. Computed once per row and drawn unchanged in every C2 file."""
    if fit["C"] is None:
        return None
    m = np.geomspace(fit["used"][0], fit["used"][-1], GUIDE_POINTS)
    return m, fit["C"] / m ** 2


def _fmt_p(fit: dict) -> str:
    p = f"p = {fit['p']:.2f}"
    return f"{p} [{fit['ci'][0]:.2f}, {fit['ci'][1]:.2f}]" if fit["ci"] else f"{p}, CI n/a (2 points)"


def _left_out_fit(fit: dict) -> str:
    return ", ".join(f"m = {m}, {why}" for m, why in fit["left_out"])


def fit_guide_line(set_name: str, fit: dict, fit_steps) -> str:
    """The C2 caption notes' guide text of one row in a rerun root."""
    if fit["C"] is None:
        return (f"{set_name}: no guide (fewer than 2 valid medians in m = "
                f"{', '.join(str(m) for m in fit_steps)}"
                + (f"; left out: {_left_out_fit(fit)}" if fit["left_out"] else "") + ")")
    return (f"{set_name}: 1/m² guide: slope fixed at −2, height fitted in log space (relative "
            f"error) on the median gaps at m = {', '.join(str(m) for m in fit['used'])}; "
            f"measured exponent {_fmt_p(fit)}"
            + (f"; left out: {_left_out_fit(fit)}" if fit["left_out"] else ""))


def _shift_colliding_letters(letters, titles, col_ws) -> None:
    """Move each row-2 letter left by the amount it would run into its one-line title,
    centred over a column `col_ws[i]` inches wide: the clearance test of
    `P.letter_safe_title`, applied as an offset instead of a line break."""
    f3 = figures.builder()
    pad = P.LETTER_SETTINGS["PANEL_LETTER_PAD"][0]
    for letter, title, w in zip(letters, titles, col_ws):
        right = pad + P._text_w_pt(letter.get_text(), f3.TITLE_FS, True)
        free = (w * 72 - P._text_w_pt(title, f3.TITLE_FS)) / 2
        short = right + P.LETTER_GAP_PT - free
        if short > 0:
            x, y = letter.xyann
            letter.xyann = (x - short, y)


def _draw_c1(cfg, o, targets, steps, c1, m_check, fig3, corr, mode, yscale):
    import matplotlib.pyplot as plt  # noqa: PLC0415

    f3 = figures.builder()
    n, orient, rot = o["rank_top_n"], o["rank_orient"], o["c1_tick_rot"]
    topk_k = cfg["metrics"]["topk_k"]
    xlim = P.rank_xlim([t["shares"] for t in targets], n)
    if yscale == YSCALE_RHO_LOG:          # one extent for all four row-2 panels
        ylims = [shared_ylim([t[key] for t in targets for key in ("rho", "tau")], yscale)] * 2
    else:
        ylims = [shared_ylim([t[key] for t in targets], yscale) for key in ("rho", "tau")]
    sfx = pair_suffix(steps)
    ylabels = [ylabel(P.metric_ylabel(corr), yscale) + sfx, ylabel(P.TAU_YLABEL, yscale) + sfx]

    # ── geometry, inches: D1's columns ───────────────────────────────────────
    L, R, T, B = 0.25 + P.METRIC_YLAB_W, 0.10, 0.05, 0.05
    fig_w, col_gap = o["c1_fig_w"], o["c1_col_gap"]
    if orient == "horizontal":
        col_gap = max(col_gap, P.rank_gutter([t["shares"] for t in targets], n))
    avail = fig_w - L - R - 2 * col_gap - o["c1_group_gap"]
    ratios = o["c1_width_ratios"]
    cw = [avail * r / sum(ratios) for r in ratios]
    xs = [L, L + cw[0] + col_gap]
    xs += [xs[1] + cw[1] + o["c1_group_gap"], 0.0]
    xs[3] = xs[2] + cw[2] + col_gap

    titles1, titles2 = [], []
    for j, t in enumerate(targets):
        mt = f"IG attribution | m = {c1}"
        rt = f"Ranked input fields | m = {c1}"
        titles1 += [P.letter_safe_title(mt, cw[2 * j], 2 * j),
                    P.letter_safe_title(rt, cw[2 * j + 1], 2 * j + 1)]
        titles2 += list(CONV_TITLES)          # one line; a colliding letter moves left
    line_h = f3.TITLE_FS * 1.3 / 72

    def title_h(ts):
        # TITLE_H holds two lines; row 2's one-line titles give back the second one.
        return f3.TITLE_H + line_h * (max(x.count("\n") + 1 for x in ts) - 2)

    hdr_h = f3.TITLE_FS * 1.6 / 72
    map_h, conv_h = o["c1_map_h"], o["c1_conv_h"]
    band1 = max(P.map_band(), P.rank_band([t["shares"] for t in targets], n, orient))
    ticks = tick_positions(steps)
    band2 = max(tick_band(tick_labels(ticks, t["gaps"]), rot, True) for t in targets)
    fig_h = (T + hdr_h + title_h(titles1) + map_h + band1 + o["c1_row_gap"] + title_h(titles2)
             + conv_h + band2 + B)

    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="white", dpi=f3.DISPLAY_DPI)
    top = fig_h - T
    for j, t in enumerate(targets):
        xc = (xs[2 * j] + xs[2 * j + 1] + cw[2 * j + 1]) / 2
        fig.text(xc / fig_w, top / fig_h, f"Target: {P.short_component(t['component'])}",
                 ha="center", va="top", fontsize=f3.TITLE_FS, color=f3.TITLE_FC,
                 fontweight="bold", gid="header")
    y = top - hdr_h

    # row 1: map and ranking at m = c1, as D1 row 2
    panels = []
    y -= title_h(titles1)
    for j, t in enumerate(targets):
        mc, rc = 2 * j, 2 * j + 1
        ax = P.axes_at(fig, xs[mc], y - map_h, cw[mc], map_h)
        ax.set_gid(f"map:r1:c{mc + 1}")
        P.draw_map_panel(ax, t["tensor"], STEP_T6H, t["component"], t["node"], t["latlon"],
                         cw[mc], map_h, titles1[mc])
        panels.append(ax)
        ax = P.axes_at(fig, xs[rc], y - map_h, cw[rc], map_h)
        ax.set_gid(f"rank:r1:c{rc + 1}")
        P.draw_rank_panel(ax, t["shares"], n, xlim, titles1[rc],
                          highlight={P.slice_key(t["component"], s) for s in (STEP_T6H, STEP_T12H)},
                          orient=orient,
                          step_legend="upper right")
        panels.append(ax)
    y -= map_h + band1

    # row 2: ρ under the map, τ under the ranking
    y -= o["c1_row_gap"] + title_h(titles2) + conv_h
    dropped = {}
    for j, t in enumerate(targets):
        for c, key in enumerate(("rho", "tau")):
            col = 2 * j + c
            ax = P.axes_at(fig, xs[col], y, cw[col], conv_h)
            ax.set_gid(f"conv:r2:c{col + 1}")
            dropped[(t["component"], key)] = draw_convergence_panel(
                ax, t["m"], t[key], yscale=yscale, ylim=ylims[c], steps=steps,
                fig3_steps=fig3, title=titles2[col], ylabel_text=ylabels[c],
                gaps=t["gaps"], tick_rot=rot)
            _fig3_ytick(ax, fig3, _value_at(t["m"], t[key], fig3, yscale), yscale)
            panels.append(ax)
    letters = P.draw_letters(fig, panels)
    _shift_colliding_letters(letters[4:], titles2, cw)

    xd = _group_gap_mid(fig, [a for a in fig.axes if a.get_gid() in ("rank:r1:c2", "conv:r2:c2")],
                        [a for a in fig.axes if a.get_gid() in ("map:r1:c3", "conv:r2:c3")])
    fig.add_artist(plt.Line2D([xd / fig_w] * 2, [B / fig_h, (top - hdr_h) / fig_h],
                              transform=fig.transFigure, color=f3.UI_MUT, linewidth=.5,
                              linestyle=(0, (1, 2.2)), alpha=.6))

    name, sub = figures.stem(SECTION_C1, yscale=yscale), figures.subdir(SECTION_C1)
    figures.save_figure(fig, name, sub)
    P.write_caption_notes(name, _c1_caption_notes(targets, steps, c1, m_check, fig3, corr, mode,
                                                  topk_k, n, yscale, ylims, dropped,
                                                  steps_sentence(cfg, m_check), cfg.is_rerun), sub)
    plt.close(fig)
    return fig


def _group_gap_mid(fig, left_axes, right_axes) -> float:
    """Inches: midway between the right edge of the left group's drawn extent and the left edge
    of the right group's (tick labels, y-labels and legends included), so the separator never
    runs through panel (g)'s y-label or a bold tick."""
    renderer = fig.canvas.get_renderer()
    right = max(a.get_tightbbox(renderer).x1 for a in left_axes)
    left = min(a.get_tightbbox(renderer).x0 for a in right_axes)
    return (right + left) / 2 / fig.dpi


def _c1_caption_notes(targets, steps, c1, m_check, fig3, corr, mode, topk_k, n, yscale,
                      ylims, dropped, sentence, rerun=False) -> list[str]:
    """`fig3` is the marker m (`marker_m`); `m_check` the consistency check's m from `done`;
    `sentence` the step sentence (`steps_sentence`)."""
    def gaps_line(t):
        return ", ".join(f"m = {m}: {fmt_gap(t['gaps'].get(m, math.nan))}" for m in steps)

    def check_line(t):
        c = t["scalars"].get("consistency")
        if not isinstance(c, dict):
            return f"{t['component']}: no result recorded"
        return (f"{t['component']}: {'passed' if c['passed'] else 'FAILED'} (max |difference| "
                f"/ max |IG| = {c['ratio']:.2g}; top-10 rows "
                f"{'identical' if c['top10_identical'] else 'different'})")

    pairs = ", ".join(f"({a}, {b})" for a, b in zip(steps[:-1], steps[1:]))
    notes = [
        f"IG with m steps approximates the path integral from the zero baseline to the input "
        f"by a midpoint Riemann sum: m gradient evaluations at α = (k − ½)/m, k = 1…m. "
        f"{sentence} Row 1 shows m = {c1}.",
        "Completeness gap = |Σ IG_m − Δf| / |Δf| (%), Δf = f(x) − f(baseline) at the target, "
        "summed over every state entry, identity entry included (Sundararajan et al. 2017). "
        "It is the error of the m-step sum; the exact integral is complete.",
        "Completeness gap per m, " + "; ".join(f"{t['component']}: {gaps_line(t)}"
                                               for t in targets) + ".",
        f"Row 2: each point compares IG at two consecutive m of the list ({pairs}) and is "
        f"drawn at the smaller m: the point at m says how much the attribution at m changes "
        f"when m is doubled (at the dashed line: {pair_text(steps, fig3)}). Each tick label gives m and, in brackets, the panel target's "
        f"completeness gap at that m. Dashed line: " + dashed_lines_text(fig3, rerun),
        f"ρ = {P.metric_label(corr, mode, topk_k)} between the two IG tensors, on absolute "
        f"values, identity entry excluded. τ = Kendall τ between their 166-row rankings "
        f"({mode}), identity entry kept. " + P.CAPTION_ABS,
        f"Row 1: the target's own component at t−6h, signed, colour scale from the panel's own "
        f"max |value| with the target node excluded from the scale only. " + P.map_caption()
        + f" Rankings: top {n} of 166 rows (component × input step), full-grid shares of the "
        f"m = {c1} tensor; the bold row is the slice shown in the map. Both rankings share "
        "one share axis (the rank_scale option does not apply: C1 has one ranking row).",
        "Consistency check (m = " + str(m_check) + " tensor against the stored D trained "
        "tensor, tolerance 1e-3 of max |IG|, same top-10 rows): "
        + "; ".join(check_line(t) for t in targets) + ".",
        f"Row 2: the bold y tick, joined to its point by a thin dotted line, is the target's "
        f"value at m = {fig3} ({'' if rerun else 'Fig. 3; '}{pair_text(steps, fig3)})" + (", as 1 − value" if yscale == YSCALE_LOG else "")
        + "; regular ticks too close to it are left out.",
    ]
    if mode == "crop":
        notes.append("Rankings in row 1 are full-grid; τ in row 2 is computed in crop mode "
                     "from crop shares, which are not drawn.")
    if yscale == "lin":
        lo = min(v[0] for v in [shared_ylim([t[k] for t in targets], "lin")
                                for k in ("rho", "tau")])
        notes.append("Row 2 y-axes are linear, from the lowest drawn value rounded down to "
                     f"0.1, to 1 (lowest axis start: {lo:g}), with a small margin so points at "
                     "the limits are not cut; all ρ panels share one range, "
                     "all τ panels another. Values above 0.999 look flat here; the _ylog1m "
                     "file shows the remaining change.")
    elif yscale == YSCALE_RHO_LOG:
        counts = "; ".join(f"{comp} {'ρ' if k == 'rho' else 'τ'}: {d}"
                           for (comp, k), d in dropped.items())
        lo = ylims[0][0]
        if lo == RHO_LOG_LO:
            extent = f"from {RHO_LOG_LO:.2f} to 1 (every drawn value is at or above {RHO_LOG_LO:.2f})"
        elif lo >= RHO_LOG_STEP:
            extent = (f"from {lo:.2f} to 1: a drawn value is below {RHO_LOG_LO:.2f}, so the lower "
                      f"limit is the lowest drawn value rounded down to {RHO_LOG_STEP:.2f}")
        else:
            extent = (f"from {lo:.3g} to 1: the lowest drawn value is below {RHO_LOG_STEP:.2f}, "
                      "so the lower limit is half of it")
        notes.append("Row 2 y-axes are logarithmic and show ρ and τ themselves; all four "
                     f"panels share one extent, {extent}. Ticks every {RHO_LOG_STEP:.2f}. "
                     "Values ≤ 0 and NaN cannot be drawn on a log axis and are left out. "
                     f"Left out per panel: {counts}.")
    else:
        counts = "; ".join(f"{comp} {'ρ' if k == 'rho' else 'τ'}: {d}"
                           for (comp, k), d in dropped.items())
        notes.append("Row 2 y-axes are logarithmic and show 1 − ρ and 1 − τ; all ρ panels "
                     "share one range, all τ panels another. Points with 1 − value ≤ 0 (the "
                     "two tensors or rankings agree exactly at float precision) cannot be "
                     f"drawn on a log axis and are left out. Left out per panel: {counts}.")
    return notes


# ── C2 and C_s: statistics over targets ───────────────────────────────────────

SECTION_CS = "C_s"
GAP_TITLE = "Completeness gap"
GAP_YLABEL = "completeness gap (%)"
GUIDE_LABEL = r"$\propto$ 1/m²"   # mathtext: Arial has no ∝ glyph
MEDIAN_LABEL, BAND_LABEL = "median", "25–75 %"
GAP_BAR = 5.0              # %, the tolerance Sundararajan et al. (2017) suggest checking; `_ylin_gaplin`
GAP_VALUE_AT = (32, .4)    # `_ylin_gaplin`: the Fig. 3 median's value at m = 32, 40 % up the axis
GAP_LIN_TOP = 75.0         # %, top of `_ylin_gaplin`'s gap axis; the m = 1 band may run above it
C2_COL_GAP = 0.42          # inches between C2 columns: the next panel's y ticks and label
BAND_ALPHA = .22
TASK06_FIX = "task 06: run_13_completeness.py, then run_14_completeness_metrics.py"
GAP_KEYS = ("gap_pct", "gap_learned_pct", "abs_gap")


def column_stats(values, drop_zero: bool = False) -> dict:
    """Per column of `values` (targets × points): median, 25th and 75th percentile over the
    finite values (numpy's linear interpolation, as sec_d4), leaving out exact zeros too
    when `drop_zero`. `n` counts the values used; `n_nan` and `n_zero` count the NaN and the
    exact zeros, whether or not the zeros are left out. A column with nothing left has NaN
    statistics."""
    v = np.asarray(values, dtype=float)
    if v.ndim != 2:
        raise ValueError(f"values: expected targets × points, got shape {v.shape}")
    cols = v.shape[1]
    out = {k: np.full(cols, np.nan) for k in ("median", "p25", "p75")}
    out.update({k: np.zeros(cols, dtype=int) for k in ("n", "n_nan", "n_zero")})
    for j in range(cols):
        col = v[:, j]
        fin = np.isfinite(col)
        zero = fin & (col == 0)
        keep = fin & ~zero if drop_zero else fin
        out["n"][j], out["n_nan"][j], out["n_zero"][j] = keep.sum(), (~fin).sum(), zero.sum()
        if keep.any():
            out["median"][j] = np.median(col[keep])
            out["p25"][j], out["p75"][j] = np.percentile(col[keep], [25, 75])
    return out


def conv_stats(values, yscale: str) -> dict:
    """`column_stats` of ρ or τ (targets × pairs) as drawn in `yscale`: the values on the
    linear axis, 1 − value on the log axis. A value that `to_yscale` cannot draw (NaN, or
    1 − value ≤ 0) is left out; `n_nan` counts it."""
    v = np.asarray(values, dtype=float)
    y = np.full(v.shape, np.nan)
    for j in range(v.shape[1]):
        keep, yj, _ = to_yscale(v[:, j], yscale)
        y[keep, j] = yj[keep]
    return column_stats(y)


def gap_stats(values, gap_scale: str = "log") -> dict:
    """`column_stats` of gap_pct (targets × m) for C2's gap column: NaN gaps are left out and
    counted; gaps of exactly 0 are left out too on the log axis (not drawable), kept on the
    linear one (`gap_scale` "lin")."""
    return column_stats(values, drop_zero=gap_scale != "lin")


def gap_lin_ylim(stats_list) -> tuple[float, float]:
    """The linear gap column's range: 0 to the largest median or 75th percentile drawn, capped
    at GAP_LIN_TOP so the small-m points have room; what runs above the cap is cut."""
    drawn = np.concatenate([np.concatenate([st["median"], st["p75"]]) for st in stats_list])
    drawn = drawn[np.isfinite(drawn)]
    top = float(drawn.max()) if drawn.size and drawn.max() > 0 else 1.0
    return (0.0, min(top, GAP_LIN_TOP))


def gap_lin_cut(stats_list, top: float) -> list[str]:
    """Where the median or the 75th percentile runs above the linear gap axis's top, as
    "set m = …: 75th percentile 109 %" items, in `stats_list` order (pairs of (set, stats, steps))."""
    out = []
    for s, st, steps in stats_list:
        for j, m in enumerate(steps):
            for key, name in (("median", "median"), ("p75", "75th percentile")):
                v = st[key][j]
                if np.isfinite(v) and v > top:
                    out.append(f"{s} m = {m}: {name} {fmt_gap(v)}")
    return out


def guide(steps, ref_m: int, ref_value: float) -> np.ndarray | None:
    """The ∝ 1/m² reference line at every m of `steps`, through `ref_value` at `ref_m`;
    None when `ref_value` is not a finite positive number."""
    if ref_value is None or not math.isfinite(ref_value) or ref_value <= 0:
        return None
    m = np.asarray(steps, dtype=float)
    return float(ref_value) * (float(ref_m) / m) ** 2


def stat_ylim(stats_list, yscale: str) -> tuple[float, float]:
    """One y-range for panels drawing these statistics (median and band), on a linear axis
    (`lin`) or a log axis (any other value; the statistics are already the drawn values)."""
    drawn = np.concatenate([np.concatenate([st["median"], st["p25"], st["p75"]])
                            for st in stats_list]) if stats_list else np.array([])
    return lin_ylim(drawn) if yscale == "lin" else log_ylim(drawn)


# ── C2 and C_s: inputs ────────────────────────────────────────────────────────

def _rel(cfg, path) -> str:
    """`path` relative to the output root; under a rerun config the inputs sit under the read
    root, so relative to the repo root, or else to the read root (no machine-specific
    absolute path)."""
    for base in ((figures.REPO_ROOT, cfg.read_root) if cfg.is_rerun else (cfg.output_root,)):
        if path.is_relative_to(base):
            return str(path.relative_to(base))
    return str(path)


def _index_tables(gaps_df: pd.DataFrame, conv_df: pd.DataFrame) -> tuple[dict, dict]:
    """{target_id: {m: gap row}} and {(target_id, kind, m_a, m_b): (ρ, τ)}; the first row wins
    where a key repeats."""
    gaps = {}
    for r in gaps_df.itertuples(index=False):
        gaps.setdefault(r.target_id, {}).setdefault(int(r.m), r)
    conv = {}
    for r in conv_df.itertuples(index=False):
        conv.setdefault((r.target_id, r.kind, int(r.m_a), int(r.m_b)), (float(r.rho), float(r.tau)))
    return gaps, conv


def _target_data(root, tid: str, gaps: dict, conv: dict, steps) -> tuple[dict | None, str | None]:
    """(values, None) for a target that counts: done in `completeness/`, a gap row for every m
    and a convergence row for every successive and vs_max pair of `steps`. Else (None, the
    reason: "done", "gaps" or "conv")."""
    if not CO.is_done(root, tid):
        return None, "done"
    g = gaps.get(tid, {})
    if any(m not in g for m in steps):
        return None, "gaps"
    pairs = CM.pairs(steps)
    if any((tid, *p) not in conv for p in pairs):
        return None, "conv"
    d = {"target_id": tid, **{k: np.array([float(getattr(g[m], k)) for m in steps])
                              for k in GAP_KEYS}}
    for k in ("delta_f", "x_t", "delta_delta"):
        d[k] = float(getattr(g[steps[0]], k))
    for kind in ("successive", "vs_max"):
        vals = [conv[(tid, k_, a, b)] for k_, a, b in pairs if k_ == kind]
        d[f"{kind}_rho"] = np.array([v[0] for v in vals])
        d[f"{kind}_tau"] = np.array([v[1] for v in vals])
    return d, None


def _load_set(cfg, set_name: str, gaps: dict, conv: dict, steps) -> tuple[list[dict], dict]:
    """The set's targets that count, in set rank order, and the counts: listed, and left out
    because not done, not in the gap CSV, not in the convergence CSV."""
    from .targets import targets_of_set  # noqa: PLC0415

    listed = targets_of_set(cfg, set_name)
    rows, counts = [], {"listed": len(listed), "done": 0, "gaps": 0, "conv": 0}
    for t in listed:
        d, why = _target_data(cfg.completeness_dir, t.target_id, gaps, conv, steps)
        if d is None:
            counts[why] += 1
        else:
            rows.append(d)
    return rows, counts


def _left_out_text(counts: dict, gaps_name: str, conv_name: str) -> str:
    parts = [f"{counts['done']} not done in completeness/" if counts["done"] else "",
             f"{counts['gaps']} not in {gaps_name}" if counts["gaps"] else "",
             f"{counts['conv']} not in {conv_name}" if counts["conv"] else ""]
    return ", ".join(p for p in parts if p)


def _points_suffix(set_name: str, n: int) -> str:
    from .sec_d2_d3 import points_suffix  # noqa: PLC0415

    return points_suffix(set_name, n)


# ── C2 ────────────────────────────────────────────────────────────────────────

def render_c2():
    """C2, 2×3: per row (completeness.sets[0], then [1]) the median and 25–75 % band over
    targets of the successive-m ρ and τ and of the completeness gap per m. Writes `_ylin`,
    `_ylog1m` and `_ylin_gaplin` (gap column linear) with their caption notes, and the C_s
    summary file. Returns {file: figure} keyed by figures.C2_FILES, or None if C2 is not
    drawn (C_s may still be written). Under a rerun config whose m cannot be marked, prints one
    line and writes nothing, C_s included."""
    cfg, o = figures.cfg, figures.opts
    if rerun_skip(cfg, SECTION_C2):
        return None
    corr, mode = o["corr"], o["mode"]
    root = cfg.completeness_dir
    steps = sorted(int(m) for m in cfg["completeness"]["steps"])
    gaps_path, conv_path = root / CO.CSV_FILE, CM.csv_path(root, corr, mode)
    fix14 = f"task 03: run_14_completeness_metrics.py --corr {corr} --mode {mode}"
    missing = [(gaps_path, TASK02_FIX), (conv_path, fix14)]
    missing = [(p, f) for p, f in missing if not p.is_file()]
    if missing:
        figures.waiting(SECTION_C2, ", ".join(f"completeness/{p.name}" for p, _ in missing),
                        "; ".join(f for _, f in missing))
        return None
    gaps, conv = _index_tables(pd.read_csv(gaps_path), pd.read_csv(conv_path))

    laura, laura_missing = [], []
    for t in _laura_targets(cfg):
        d, why = _target_data(root, t["target_id"], gaps, conv, steps)
        if d is None:
            laura_missing.append((t["target_id"], why))
        else:
            laura.append({**d, "component": t["component"]})
    sets = [(s, *_load_set(cfg, s, gaps, conv, steps)) for s in cfg["completeness"]["sets"]]
    m_check = stored_ig_steps(root, [d["target_id"] for d in laura]
                              + [r["target_id"] for _, rows, _ in sets for r in rows])
    fits = [_row_fit(cfg, rows, steps) for _, rows, _ in sets] if cfg.is_rerun else None

    if laura_missing:
        where = {"done": "completeness/{}/done", "gaps": "the rows of {} in " + gaps_path.name,
                 "conv": "the rows of {} in " + conv_path.name}
        fixes = {"done": TASK02_FIX, "gaps": TASK02_FIX, "conv": fix14}
        figures.waiting(SECTION_CS, ", ".join(where[w].format(tid) for tid, w in laura_missing),
                        "; ".join(dict.fromkeys(fixes[w] for _, w in laura_missing)))
    else:
        write_cs(cfg, laura, sets, steps, corr, mode, gaps_path, conv_path, m_check, fits)

    empty = [(s, c) for s, rows, c in sets if not rows]
    if empty:
        what = " and ".join(f"{s} (0 of {c['listed']} listed targets done in completeness/ and in "
                            f"{conv_path.name})" for s, c in empty)
        figures.waiting(SECTION_C2, f"computed targets of {what}", TASK06_FIX)
        return None

    figs = {}
    for yscale in figures.YSCALES:
        figs[yscale] = _draw_c2(cfg, o, sets, steps, corr, mode, yscale,
                                gaps_path.name, conv_path.name, m_check=m_check, fits=fits)
    figs[figures.C2_GAPLIN] = _draw_c2(cfg, o, sets, steps, corr, mode, "lin",
                                       gaps_path.name, conv_path.name, gap_scale="lin",
                                       m_check=m_check, fits=fits)
    return figs


def _row_fit(cfg, rows, steps) -> dict | None:
    """One C2 row's fitted 1/m² guide (rerun roots): `fit_guide` on the row's median gaps at
    `completeness.guide_fit_steps` (NaN left out, exact zeros kept in the median, as C_s prints
    them), with its `curve`. None for a set without targets. Fitted once, used by all three C2
    files and C_s."""
    if not rows:
        return None
    fit_steps = [int(m) for m in cfg["completeness"]["guide_fit_steps"]]
    med = column_stats(np.stack([r["gap_pct"] for r in rows]))["median"]
    fit = fit_guide(fit_steps, [med[steps.index(m)] for m in fit_steps])
    fit["curve"] = guide_curve(fit)
    return fit


def _draw_c2(cfg, o, sets, steps, corr, mode, yscale, gaps_name, conv_name, gap_scale="log",
             m_check=None, fits=None):
    import matplotlib.pyplot as plt  # noqa: PLC0415

    f3 = figures.builder()
    ig_steps, c1 = int(cfg["ig"]["steps"]), int(cfg["completeness"]["c1_steps"])
    fig3 = marker_m(cfg)
    topk_k = cfg["metrics"]["topk_k"]
    stats = []
    for k, (s, rows, counts) in enumerate(sets):
        st = {key: conv_stats(np.stack([r[f"successive_{key}"] for r in rows]), yscale)
              for key in ("rho", "tau")}
        st["gap"] = gap_stats(np.stack([r["gap_pct"] for r in rows]), gap_scale)
        if fits is not None:                 # rerun: the row's fitted curve, never refitted here
            st["guide"] = fits[k]["curve"]
        else:                                # main: through the median at ig.steps
            g = guide(steps, ig_steps, st["gap"]["median"][steps.index(ig_steps)])
            st["guide"] = None if g is None else (steps, g)
        stats.append(st)
    ylims = [stat_ylim([st[k] for st in stats], yscale) for k in ("rho", "tau")]
    ylims.append(gap_lin_ylim([st["gap"] for st in stats]) if gap_scale == "lin"
                 else stat_ylim([st["gap"] for st in stats], "log"))
    sfx = pair_suffix(steps)
    ylabels = [ylabel(P.metric_ylabel(corr), yscale) + sfx, ylabel(P.TAU_YLABEL, yscale) + sfx,
               GAP_YLABEL]

    # ── geometry, inches ─────────────────────────────────────────────────────
    L, R, T, B = 0.25 + P.METRIC_YLAB_W, 0.10, 0.05, 0.05
    fig_w, panel_h, row_gap = o["c2_fig_w"], o["c2_panel_h"], o["c2_row_gap"]
    ratios = o["c2_width_ratios"]
    avail = fig_w - L - R - 2 * C2_COL_GAP
    cw = [avail * r / sum(ratios) for r in ratios]
    xs = [L, L + cw[0] + C2_COL_GAP, L + cw[0] + cw[1] + 2 * C2_COL_GAP]

    titles = []
    for k, (s, rows, _) in enumerate(sets):
        suffix = _points_suffix(s, len(rows))
        titles.append([P.letter_safe_title(f"{base} {suffix}", cw[c], 3 * k + c)
                       for c, base in enumerate((*CONV_TITLES, GAP_TITLE))])
    line_h = f3.TITLE_FS * 1.3 / 72

    def title_h(ts):
        return f3.TITLE_H + line_h * max(0, max(x.count("\n") + 1 for x in ts) - 2)

    band = tick_band(tick_labels(steps), 0.0, False)
    fig_h = T + sum(title_h(ts) + panel_h + band for ts in titles) + row_gap + B
    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="white", dpi=f3.DISPLAY_DPI)

    panels = []
    y = fig_h - T
    for k, ((s, rows, _), st) in enumerate(zip(sets, stats)):
        if k:
            y -= row_gap
        y -= title_h(titles[k]) + panel_h
        for c, key in enumerate(("rho", "tau")):
            ax = P.axes_at(fig, xs[c], y, cw[c], panel_h)
            ax.set_gid(f"conv:r{k + 1}:c{c + 1}")
            draw_convergence_panel(ax, [], [], yscale=yscale, ylim=ylims[c], steps=steps,
                                   fig3_steps=fig3, title=titles[k][c],
                                   ylabel_text=ylabels[c], line=False)
            _draw_band(ax, steps[:-1], st[key])                 # at the smaller m of each pair
            if fig3 in steps[:-1]:
                _fig3_ytick(ax, fig3, st[key]["median"][steps[:-1].index(fig3)], yscale)
            # bottom right on the linear axis (curves near 1, top); on log1m they end there
            _draw_legend(ax, "lower right" if yscale == "lin" else "upper right")
            panels.append(ax)
        ax = P.axes_at(fig, xs[2], y, cw[2], panel_h)
        ax.set_gid(f"gap:r{k + 1}:c3")
        # The log₂ x-axis, ticks and dashed lines of a convergence panel, with a tick at every
        # m; YSCALE_LOG gives the log y-axis, "lin" the linear one.
        draw_convergence_panel(ax, [], [], yscale="lin" if gap_scale == "lin" else YSCALE_LOG,
                               ylim=ylims[2], steps=steps,
                               fig3_steps=fig3, title=titles[k][2],
                               ylabel_text=GAP_YLABEL, line=False, ticks=steps)
        _draw_band(ax, steps, st["gap"])
        if st["guide"] is not None:
            _draw_guide(ax, *st["guide"], ylims[2], label=False)
        if gap_scale == "lin":
            _finish_gap_lin(ax, fig3, ylims[2], st["gap"]["median"][steps.index(fig3)]
                            if fig3 in steps else math.nan)
        _draw_legend(ax, "upper right")
        panels.append(ax)
        y -= band
    P.draw_letters(fig, panels)

    file = figures.C2_GAPLIN if gap_scale == "lin" else yscale
    name, sub = figures.stem(SECTION_C2, yscale=file), figures.subdir(SECTION_C2)
    figures.save_figure(fig, name, sub)
    P.write_caption_notes(name, _c2_caption_notes(sets, stats, steps, ig_steps, fig3, c1, corr, mode,
                                                  topk_k, yscale, ylims, gaps_name, conv_name,
                                                  gap_scale, steps_sentence(cfg, m_check), fits,
                                                  cfg["completeness"]["guide_fit_steps"]), sub)
    plt.close(fig)
    return fig


def _draw_band(ax, x, st) -> None:
    """The median as a purple line with markers, the 25–75 % band in the same purple; points
    without statistics are skipped."""
    x = np.asarray(x, dtype=float)
    ok = np.isfinite(st["median"])
    band = np.isfinite(st["p25"]) & np.isfinite(st["p75"])
    ax.fill_between(x, np.where(band, st["p25"], np.nan), np.where(band, st["p75"], np.nan),
                    where=band, color=CONV_COLOUR, alpha=BAND_ALPHA, linewidth=0, zorder=2,
                    gid="band", label=BAND_LABEL)
    ax.plot(x[ok], st["median"][ok], color=CONV_COLOUR, linewidth=.8, marker="o",
            markersize=1.6, zorder=3, gid="median", label=MEDIAN_LABEL)


def _draw_legend(ax, loc: str) -> None:
    """The panel's legend: median, 25–75 %, then the ∝ 1/m² guide and the 5 % gap line if
    drawn, framed and styled like the ranking panels' step key (`draw_panel_step_legend`)."""
    f3 = figures.builder()
    handles, labels = ax.get_legend_handles_labels()
    order = [MEDIAN_LABEL, BAND_LABEL, GUIDE_LABEL, f"{GAP_BAR:g} % gap"]
    pairs = sorted(((h, lab) for h, lab in zip(handles, labels) if lab in order),
                   key=lambda p: order.index(p[1]))
    if not pairs:
        return
    leg = ax.legend(*zip(*pairs), loc=loc, ncol=1, fontsize=f3.LEGEND_FS, frameon=True,
                    fancybox=True, framealpha=1, handlelength=2.0, labelspacing=.12,
                    handletextpad=.35, borderpad=.35, borderaxespad=.3, labelcolor=f3.LEGEND_FC)
    fr = leg.get_frame()
    fr.set_facecolor(f3.PANEL_BG); fr.set_edgecolor(f3.LEGEND_BORDER); fr.set_linewidth(.5)
    leg.set_zorder(6)
    leg.set_gid("legend")


def _draw_guide(ax, steps, values, ylim, label: bool = True) -> None:
    """The thin dashed black ∝ 1/m² line, labelled below and left of it at the second m (or the
    first after it inside the axis), where the falling median and band are above the line.
    `label` False leaves the label to a legend (the linear gap column)."""
    f3 = figures.builder()
    ax.plot(steps, values, color="black", linewidth=.5, linestyle=(0, (3, 2)), zorder=2.5,
            gid="guide", label=GUIDE_LABEL)
    if not label:
        return
    inside = [i for i, v in enumerate(values) if i >= 1 and ylim[0] <= v <= ylim[1]]
    if inside:
        i = inside[0]
        ax.annotate(GUIDE_LABEL, xy=(steps[i], values[i]), xytext=(-2.0, -1.5),
                    textcoords="offset points", ha="right", va="top",
                    fontsize=f3.TICKNUM_FS, color="black", gid="guide_label")


def _value_at(m, values, at: int, yscale: str) -> float:
    """The value drawn in `yscale` at m = `at` (ρ or τ, or 1 − value on the log1m axis); NaN
    if there is no point at `at` or it cannot be drawn."""
    m = [int(v) for v in m]
    if at not in m:
        return math.nan
    keep, y, _ = to_yscale(values, yscale)
    j = m.index(at)
    return float(y[j]) if keep[j] else math.nan


def fmt_near_one(v: float) -> str:
    """ρ or τ at 3 decimals, or more (up to 6) while the value would round to 1: "1.000" would
    read as exact agreement, e.g. 0.99990 → "0.9999"."""
    d = 3
    while d < 6 and v < 1 and round(v, d) >= 1:
        d += 1
    return f"{v:.{d}f}"


def _fig3_ytick(ax, fig3_steps: int, value: float, yscale: str) -> None:
    """Reads the value at m = `fig3_steps` (C2: the median; C1: the target's) off the y-axis:
    an extra y tick at it, labelled in bold dark (3 decimals for ρ, τ; 2 significant digits
    for 1 − value on the log1m axis), and a thin
    dotted line from the axis to the point. Regular ticks closer than FIG3_TICK_MIN_GAP (axes
    fraction) lose their place, so the labels do not overlap. Nothing when the value is NaN
    or outside the axis. Call after the panel's limits are set."""
    lo, hi = ax.get_ylim()
    if not math.isfinite(value) or not lo <= value <= hi:
        return
    f3 = figures.builder()
    to_frac = ax.transAxes.inverted().transform
    frac = lambda y: to_frac(ax.transData.transform((fig3_steps, y)))[1]  # noqa: E731
    regular = [float(t) for t in ax.get_yticks() if lo <= t <= hi]
    labels = ax.yaxis.get_major_formatter().format_ticks(regular)
    keep = [(t, lab) for t, lab in zip(regular, labels)
            if abs(frac(t) - frac(value)) >= FIG3_TICK_MIN_GAP]
    text = f"{value:.1e}" if yscale == YSCALE_LOG else fmt_near_one(value)
    ticks = sorted([*keep, (value, text)])
    ax.set_yticks([t for t, _ in ticks], [lab for _, lab in ticks])
    for lab in ax.get_yticklabels():
        if lab.get_text() == text:
            lab.set_color(f3.TICKLAB_FC)
            bold(lab)
    ax.plot([ax.get_xlim()[0], fig3_steps], [value, value], color=f3.TICKLAB_FC, linewidth=.5,
            linestyle=(0, (1, 1.5)), zorder=2.6, gid="fig3_tick_line")


def _finish_gap_lin(ax, fig3_steps: int, ylim, fig3_median: float) -> None:
    """The linear gap column's extras: y ticks every 25 plus a bold dark-red tick at 5 %, with
    its dotted dark-red line, labelled "5 % gap" for the legend (when 5 % is in range); the
    median gap at m = `fig3_steps` as a bold value in the open middle of the panel
    (GAP_VALUE_AT), joined to its point by a thin line; and the FIG3_LABEL moved to the top of
    its line, since near 0 the median, band and reference lines crowd it. The caller draws
    the legend."""
    from matplotlib.ticker import MaxNLocator  # noqa: PLC0415

    f3 = figures.builder()
    ticks = [float(t) for t in MaxNLocator(nbins=4, steps=[1, 2.5, 5, 10]).tick_values(*ylim)
             if ylim[0] <= t <= ylim[1]]                                     # 0, 25, 50, 75
    bar = GAP_BAR <= ylim[1]
    if bar:
        ticks = sorted({*ticks, GAP_BAR})
    ax.set_yticks(ticks, [f"{t:g}" for t in ticks])
    for lab in ax.get_yticklabels():
        if bar and lab.get_text() == f"{GAP_BAR:g}":
            lab.set_color(BAR_COLOUR)
            bold(lab)
    if bar:
        ax.axhline(GAP_BAR, color=BAR_COLOUR, linewidth=.6, linestyle=(0, (1, 1.5)),
                   zorder=2.4, gid="gap_bar", label=f"{GAP_BAR:g} % gap")
    if math.isfinite(fig3_median) and ylim[0] <= fig3_median <= ylim[1]:
        mx, fy = GAP_VALUE_AT
        bold(ax.annotate(fmt_gap(fig3_median), xy=(fig3_steps, fig3_median),
                    xytext=(mx, ylim[0] + fy * (ylim[1] - ylim[0])), textcoords="data",
                    ha="center", va="bottom", fontsize=f3.TICKNUM_FS,
                    color=f3.TICKLAB_FC, gid="fig3_median", zorder=4,
                    arrowprops=dict(arrowstyle="-", color=f3.TICKLAB_FC, linewidth=.5,
                                    shrinkA=1, shrinkB=2)))
    label = next(t for t in ax.texts if t.get_gid() == "fig3_label")
    label.xy = (fig3_steps, .98)
    label.set_va("top")


def _c2_caption_notes(sets, stats, steps, ig_steps, fig3, c1, corr, mode, topk_k, yscale, ylims,
                      gaps_name, conv_name, gap_scale="log", sentence=None, fits=None,
                      fit_steps=()) -> list[str]:
    """`fig3` is the marker m (`marker_m`); `sentence` the step sentence (`steps_sentence`);
    `fits` the rows' fitted guides in a rerun root, None under the main config."""
    rerun = fits is not None
    def n_line(s, rows, counts):
        left = _left_out_text(counts, gaps_name, conv_name)
        return (f"{s}: n = {len(rows)} of {counts['listed']} listed targets"
                + (f" ({left})" if left else ""))

    def gap_at(st, m):
        if m not in steps:
            return None
        j = steps.index(m)
        g = st["gap"]
        return (f"m = {m}: {fmt_gap(g['median'][j])} ({fmt_gap(g['p25'][j])}–"
                f"{fmt_gap(g['p75'][j])}, n = {g['n'][j]})")

    def gap_counts(st):
        g = st["gap"]
        parts = [f"m = {m}: {g['n_nan'][j]} NaN, {g['n_zero'][j]} zero"
                 for j, m in enumerate(steps) if g["n_nan"][j] or g["n_zero"][j]]
        return "; ".join(parts) if parts else "none"

    def guide_line(s, st):
        ref = st["gap"]["median"][steps.index(ig_steps)]
        if st["guide"] is None:
            return f"{s}: no guide (no valid gap at m = {ig_steps})"
        return f"{s}: through {fmt_gap(ref)} at m = {ig_steps}"

    rows_txt = "; ".join(f"row {k + 1} {n_line(s, rows, c)}" for k, (s, rows, c) in enumerate(sets))
    pairs = ", ".join(f"({a}, {b})" for a, b in zip(steps[:-1], steps[1:]))
    marks = [m for m in dict.fromkeys((fig3,) if rerun else (fig3, ig_steps)) if m in steps]
    guide_txt = ("drawn over its fit range only; " + "; ".join(
        fit_guide_line(s, f, fit_steps) for (s, _, _), f in zip(sets, fits)) if rerun else
        "; ".join(guide_line(s, st) for (s, _, _), st in zip(sets, stats)))
    notes = [
        f"Targets per row: {rows_txt}. Titles give the n drawn.",
        sentence if sentence is not None else fig3_sentence(fig3, ig_steps),
        "Completeness gap = |Σ IG_m − Δf| / |Δf| (%), Δf = f(x) − f(baseline) at the target, "
        "summed over every state entry, identity entry included: the standard convention of "
        "Sundararajan et al. (2017), who suggest checking per input that it is within ≈ 5 %. It is the error "
        "of the m-step midpoint sum; the exact integral is complete.",
        "Every panel: median over the row's targets (line) and 25th–75th percentile (band, "
        "numpy's linear interpolation).",
        f"Columns 1–2: each point compares IG at two consecutive m of the list ({pairs}) and is "
        f"drawn at the smaller m: the point at m says how much the attribution at m changes when "
        f"m is doubled (at the dashed line: {pair_text(steps, fig3)}). "
        f"ρ = {P.metric_label(corr, mode, topk_k)} between the two IG "
        f"tensors, on absolute values, identity entry excluded. τ = Kendall τ between their "
        f"166-row rankings ({mode}), identity entry kept. " + P.CAPTION_ABS,
        (f"Column 3: the completeness gap at every m, on a log₂ x-axis and a linear y-axis, "
         f"from 0 to the largest median or 75th percentile drawn, capped at {GAP_LIN_TOP:g} % "
         f"(here {ylims[2][1]:.3g} %), with a small margin; one y-range for both rows. Cut at "
         f"the top: "
         + ("; ".join(gap_lin_cut([(s, st["gap"], steps) for (s, _, _), st in zip(sets, stats)],
                                  ylims[2][1])) or "nothing")
         + f". Dotted dark-red horizontal line and bold dark-red y tick (legend \"{GAP_BAR:g} % gap\"): a gap of {GAP_BAR:g} %, the tolerance Sundararajan et al. (2017) suggest checking. Bold value, joined "
         f"by a thin line to its point: the median gap at m = {fig3}{'' if rerun else ' (Fig. 3)'}. Gaps that are NaN (|Δf| < 0.01σ) are left out of the statistics; gaps of "
         f"exactly 0 are kept. NaN and zero counts: "
         if gap_scale == "lin" else
         f"Column 3: the completeness gap at every m, on log axes; one y-range for both rows. "
         f"Gaps that are NaN (|Δf| < 0.01σ) or exactly 0 (not drawable on a log axis) are left "
         f"out of the statistics. NaN and zero counts: ")
        + "; ".join(f"{s}: {gap_counts(st)}" for (s, _, _), st in zip(sets, stats)) + ".",
        "Column 3, dashed black line: a reference slope ∝ 1/m² (the expected shape for a smooth "
        "model; a straight line only on the log axis), not data; one per row, "
        + guide_txt + ".",
        "Median completeness gap (25th–75th percentile): "
        + "; ".join(f"{s}: " + ", ".join(gap_at(st, m) for m in marks)
                    for (s, _, _), st in zip(sets, stats)) + ".",
        "Dashed vertical line: " + dashed_lines_text(fig3, rerun),
        f"Columns 1–2: the bold y tick, joined to its point by a thin dotted line, is the "
        f"median at m = {fig3} ({'' if rerun else 'Fig. 3; '}{pair_text(steps, fig3)})"
        + ("" if yscale == "lin" else ", as 1 − value") + "; regular ticks too close to it are "
        "left out.",
    ]
    left = "; ".join(f"{s} {'ρ' if key == 'rho' else 'τ'}: {int(st[key]['n_nan'].sum())}"
                     for (s, _, _), st in zip(sets, stats) for key in ("rho", "tau"))
    col3 = ("Column 3 is on a log axis in _ylin and _ylog1m." if gap_scale == "lin" else
            "Column 3 is the same in _ylin and _ylog1m; _ylin_gaplin shows it on a linear axis.")
    if yscale == "lin":
        notes.append("Columns 1–2: linear y-axes, from the lowest drawn value rounded down to "
                     f"0.1, to 1 (ρ from {ylims[0][0]:g}, τ from {ylims[1][0]:g}), with a small "
                     "margin so points at the limits are not cut; all ρ panels "
                     "share one range, all τ panels another. Values above 0.999 look flat here; "
                     f"the _ylog1m file shows the remaining change. {col3} "
                     f"NaN values left out, per panel: {left}.")
    else:
        notes.append("Columns 1–2: logarithmic y-axes showing 1 − ρ and 1 − τ; all ρ panels "
                     "share one range, all τ panels another. Values with 1 − value ≤ 0 (the two "
                     "tensors or rankings agree exactly at float precision) and NaN cannot be "
                     "drawn on a log axis and are left out of the median and band. Left out, "
                     f"per panel, summed over m: {left}. {col3}")
    if mode == "crop":
        notes.append("τ is computed in crop mode from crop shares.")
    return notes


# ── C_s ───────────────────────────────────────────────────────────────────────

def _fmt_num(v, kind: str) -> str:
    """'–' for not applicable (None), 'NaN' for NaN; gaps at 3 significant digits; 1 − ρ and
    1 − τ (`kind` "corr") at 3 significant digits in scientific notation, an exact 0 as '0'."""
    if v is None:
        return "–"
    if not math.isfinite(v):
        return "NaN"
    if kind == "corr":
        return "0" if v == 0 else f"{v:.2e}"
    return f"{v:.3g}"


def _per_m(values, steps, at: str):
    """{m: value} for one quantity of one target: gaps at every m, successive and vs_max values
    at the smaller m of each pair. `values` are as C_s prints them."""
    if at == "all":
        return dict(zip(steps, values))
    ms = steps[1:] if at == "larger" else steps[:-1]
    return dict(zip(ms, values))


def _cs_values(values, kind: str) -> np.ndarray:
    """The values C_s prints for one quantity: 1 − value for ρ and τ (monotone, so medians
    and percentiles carry over), the gaps as they are."""
    v = np.asarray(values, dtype=float)
    return 1.0 - v if kind == "corr" else v


CS_QUANTITIES = (  # (key, column title, kind, where each value sits in m); "corr" prints 1 − value
    ("gap_pct", "gap %", "gap", "all"),
    ("gap_learned_pct", "learned gap %", "gap", "all"),
    ("abs_gap", "abs gap σ", "gap", "all"),
    ("successive_rho", "1−ρ succ", "corr", "smaller"),
    ("successive_tau", "1−τ succ", "corr", "smaller"),
    ("vs_max_rho", "1−ρ vs max", "corr", "smaller"),
    ("vs_max_tau", "1−τ vs max", "corr", "smaller"),
)


def _cs_fit_lines(fit: dict, fit_steps) -> list[str]:
    """C_s (rerun roots): one set's fitted 1/m² guide, the numbers of the C2 caption notes."""
    fit_txt = ", ".join(str(m) for m in fit_steps)
    left = _left_out_fit(fit) or "none"
    head = "  1/m² guide fit (C2): slope fixed at −2, height fitted in log₁₀ space on the median gaps"
    if fit["C"] is None:
        return [head, f"    no guide (fewer than 2 valid medians in m = {fit_txt}); left out: {left}"]
    ci = (f"[{fit['ci'][0]:.3f}, {fit['ci'][1]:.3f}] (95 %, t with n − 2 = {len(fit['used']) - 2} "
          f"degrees of freedom)" if fit["ci"] else "n/a (2 points)")
    return [head,
            f"    fit m: {', '.join(str(m) for m in fit['used'])} (of {fit_txt}); left out: {left}",
            f"    C = {fit['C']:.4g} % · m² (guide C / m²)",
            f"    measured exponent p = {fit['p']:.3f} (gap ∝ m^−p, slope free), CI {ci}"]


def write_cs(cfg, laura, sets, steps, corr, mode, gaps_path, conv_path, m_check=None, fits=None):
    """The C_s summary file (`figures.cs_summary_path()`): per m, every Laura target's values
    and every set's median [25th–75th] over targets with n, NaN and zero counts. A set
    without targets is listed as "not computed yet". In a rerun root (`fits` given) each set's
    block ends with its fitted 1/m² guide. Returns its path."""
    m_max = steps[-1]
    topk_k = cfg["metrics"]["topk_k"]
    lines = [
        "C_s: IG completeness per step count m",
        "",
        f"Metric: ρ = {P.metric_label(corr, mode, topk_k)} between two IG tensors, on absolute "
        f"values, identity entry excluded; τ = Kendall τ between their 166-row rankings "
        f"({mode}), identity entry kept.",
        f"m list: {', '.join(str(m) for m in steps)}. "
        + steps_sentence(cfg, m_check)
        + f" C1 shows m = {cfg['completeness']['c1_steps']}.",
        f"Inputs: {_rel(cfg, gaps_path)}; {_rel(cfg, conv_path)}; target lists: Laura (the "
        f"config's laura section), {', '.join(s for s, _, _ in sets)} (targets_of_set).",
        "",
        "Columns:",
        "  gap %          standard full-Δf completeness gap, 100 · |Σ IG_m − Δf| / |Δf| "
        "(Sundararajan et al. 2017, who suggest checking it is within ≈ 5 %)",
        "  learned gap %  backup: gap over the learned change, 100 · |Σ IG_m − Δf| / |Δδ|, "
        "Δδ = Δf − x_t (the residual's identity term removed)",
        "  abs gap σ      |Σ IG_m − Δf|, in σ of the target variable",
        "  1−ρ succ, 1−τ succ      1 − ρ and 1 − τ of IG at this m vs IG at the next m of the "
        "list (each pair at its smaller m, as in the figures)",
        f"  1−ρ vs max, 1−τ vs max  1 − ρ and 1 − τ of IG at this m vs IG at m = {m_max}",
        "  1 − ρ and 1 − τ are printed at 3 significant digits; 0 means exact agreement at "
        "float precision.",
        "Relative gaps are NaN when |Δf| (or |Δδ|) < 0.01σ. '–': not applicable at this m.",
        "Sets: median [25th–75th percentile] over the set's targets (numpy's linear "
        "interpolation); NaN left out and counted; exact zeros (for 1 − ρ and 1 − τ: values ≤ 0) "
        "kept and counted.",
    ]
    width = 15
    head = f"{'m':>5}" + "".join(f"{q[1]:>{width}}" for q in CS_QUANTITIES)

    for t in laura:
        lines += ["", f"Laura: {ROW2_TARGET.get(t['component'], t['component'])} ({t['target_id']})",
                  f"Δf = {t['delta_f']:.4g} σ, x_t = {t['x_t']:.4g} σ, Δδ = {t['delta_delta']:.4g} σ",
                  head]
        per = [_per_m(_cs_values(t[key], kind), steps, at) for key, _, kind, at in CS_QUANTITIES]
        for m in steps:
            lines.append(f"{m:>5}" + "".join(
                f"{_fmt_num(p.get(m), kind):>{width}}"
                for p, (_, _, kind, _) in zip(per, CS_QUANTITIES)))

    gaps_name, conv_name = gaps_path.name, conv_path.name
    for k, (s, rows, counts) in enumerate(sets):
        kind_txt = "random" if s == "rand" else "worst"
        left = _left_out_text(counts, gaps_name, conv_name)
        head_s = (f"Set {s} ({counts['listed']} {kind_txt} points): n = {len(rows)} of "
                  f"{counts['listed']} listed targets" + (f" ({left})" if left else ""))
        lines += ["", head_s]
        if not rows:
            lines.append("not computed yet")
            continue
        for key, title, kind, at in CS_QUANTITIES:
            mat = np.stack([_cs_values(r[key], kind) for r in rows])
            st = column_stats(mat)
            if kind == "corr":     # 1 − value ≤ 0 is kept as a real value and counted as zero
                st["n_zero"] = (np.isfinite(mat) & (mat <= 0)).sum(axis=0)
            ms = steps if at == "all" else steps[1:] if at == "larger" else steps[:-1]
            lines += ["", f"  {title}",
                      f"{'m':>7}{'median':>12}{'25th–75th':>26}{'n':>6}{'NaN':>6}{'zero':>6}"]
            for m in steps:
                if m not in ms:
                    lines.append(f"{m:>7}{'–':>12}")
                    continue
                j = ms.index(m)
                rng = f"{_fmt_num(st['p25'][j], kind)}–{_fmt_num(st['p75'][j], kind)}"
                lines.append(f"{m:>7}{_fmt_num(st['median'][j], kind):>12}{rng:>26}"
                             f"{st['n'][j]:>6}{st['n_nan'][j]:>6}{st['n_zero'][j]:>6}")
        if fits is not None:
            lines += ["", *_cs_fit_lines(fits[k], cfg["completeness"]["guide_fit_steps"])]

    path = figures.cs_summary_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    print(f"saved {path.relative_to(figures.REPO_ROOT) if path.is_relative_to(figures.REPO_ROOT) else path}")
    return path
