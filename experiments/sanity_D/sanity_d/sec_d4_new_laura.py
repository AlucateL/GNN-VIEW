"""D4_new_laura section of the figure notebook: deletion test and faithfulness correlation on
the two Fig. 3 (Laura) targets.

Design: "D4_new_laura" in neurips_review_D_XAI_sanity_checks.md. One figure, 2 rows × 4
columns, in three files (D4NL_VERSIONS); one y-axis per panel.
- Two halves, temperature (columns 1–2) and precipitation (columns 3–4), each under its own
  bold supertitle, with no separator line between them; panel titles do not name the target.
- Row 1, the same in every file: temperature single entries, temperature fields,
  precipitation single entries, precipitation fields. One condition key below row 1. D4_new's columns 1–2 for one target:
  trained IG and the input-only order are one line each; random entries and the random order
  are the mean of their 3 draws, with a min–max band over the draws. Always a linear y-axis.
- Row 2, faithfulness correlation (the 166 single-field changes against the field shares of
  `perturbation.field_shares`, identity entry excluded; never `rankings.npz`):
  - `bar`: one panel per target, Pearson ρ of trained IG and input-only as two bars, y from
    0 to 1 (extended below 0 only for a negative ρ);
  - `scatter-lin` / `scatter-log`: one panel per target and share, one dot per field, with the
    least-squares line of the linear values (drawn as a curve where positive on log axes).

`render_d4_new_laura()` also writes `D4_new_laura_summary.txt`: per target, AOPC per
condition (random: mean, min and max of the per-draw AOPCs) and Pearson and Spearman, no
p-values. Independent of `set` and `d4_log`.

Reads `perturbation/laura_curves.csv` and `perturbation/laura_fields.csv` (task 27) and each
Laura target's stored `trained` and `input` tensors, one target at a time; `rankings.npz` only
for the caption note on how the shares differ from Fig. 3's. Under a rerun config (task 34) the
rows come from `perturbation.merged_rows`: the trained-IG rows from the output root's
`laura_ranked_curves.csv` / `laura_ranked_fields.csv`, every other condition from the read
root's two Laura files. The `input_entries` rows (input-magnitude order, task 46) always come
from the read root's `laura_input_curves.csv`: one line per panel, no band.
"""

from __future__ import annotations

import numpy as np

from . import figures
from . import metrics as MX
from . import perturbation as PT
from . import plot_common as P
from . import store
from . import targets as TG
from .sec_d4 import (CURVE_YLABEL, K0_X, PANEL_GAP, R_PAD, ROW_GAP, X_MARGIN, XLAB_H, XLABEL,
                     XTICK_H, XTICKLAB_H, YLAB_W, _draw_break, _rel, _style_axis, k_labels,
                     k_positions)
from .sec_d4_new import (BOTTOM_PAD, CORR_CATEGORIES, CORR_YLABEL, FIELD_CURVES, FIELD_K0_X,
                         FIELD_XLABEL, ENTRY_CURVES, INPUT_COLOUR, KEY_PAD, RANDOM_COLOUR,
                         TITLE_LINE, TRAINED_COLOUR, _g, _r, _input_entries_line, _repo_rel, aopc,
                         compact_legend, condition_key, correlation, fit_headroom,
                         input_entries_per_target, input_entries_source, with_input_entries)

SECTION = figures.D4NL_SECTION
VERSIONS = figures.D4NL_VERSIONS
WHERE = "Step 7c, run_08_perturbation.py --laura"

RANDOM_CONDITIONS = ("random_entries", "field_random")
ENTRY_ALL = (PT.ALL, PT.ALL)                       # (condition, k) of the "all" row
FIELD_ALL = ("field_all", str(PT.N_FIELDS))
SINGLE = "single_field"

ROW1_TITLES = ("Deletion of single entries", "Deletion of whole fields")
# Supertitle of each half, by target component (the caption notes keep the raw strings).
HALF_TITLES = {"temperature@925": "Temperature at 925 hPa",
               "total_precipitation_6hr": "Precipitation, 6 h total"}
BAR_TITLE = "Faithfulness correlation"
SCATTER_TITLES = {"trained": "Trained model IG", "input": "Input magnitude"}
SCATTER_XLABELS = {"trained": "field share of |trained IG| (%)",
                   "input": "field share of total |x| (%)"}
SCATTER_YLABEL = "|Δ prediction| (σ)"
N_TOP_LABELS = 3                                   # labelled fields in the trained-IG scatters
N_FIG3_TOP = 5                                     # "leaves the top 5" in the caption note

# Panel geometry, inches. Fixed, not options; d4nl_fig_w and d4nl_panel_h are.
BAR_W = .5                                         # bar width, in category units
BAR_XPAD = .7                                      # bar panel x-limits: −BAR_XPAD … 1 + BAR_XPAD
FIT_POINTS = 200                                   # samples of the fit curve on log axes
DOT_SIZE = 3.0
DOT_ALPHA = .6
SCATTER_HEADROOM = .45                             # y range above the dots for the statistics
LABEL_PAD_PX = 2.0                                 # clear space kept around a field label, pixels
LABEL_GRID = 24                                    # candidate label positions per panel side
LABEL_SIZE_MARGIN = 1.08                           # measured label size × this, for placement
KEY_H = 0.20                                       # the condition key below row 1 (title + 1 row)
ROW1_SCALE = 1.4 / 1.5 * 0.92                      # row 1 height = d4nl_panel_h × this (tasks 29, 43)
BAR_ROW_SCALE = 0.95 / 1.5                         # bar row 2 height = d4nl_panel_h × this
SUPER_H = 0.16                                     # the half supertitles above the row-1 titles
SUPER_FS_UP = 1.0                                  # supertitle font size: TITLE_FS + this
ROW1_LETTER_EXTRA_PT = 4.5                         # row-1 letters: this much further left of the shift
BAR_TICK = .5                                      # bar row 2 y tick step
BAR_VALUE_ROOM = .15                               # below a negative bar, room for its value
UNLABELLED_FIELD_KS = ("100",)                     # tick kept, label dropped: it would overlap "all"


# ── inputs and waiting ────────────────────────────────────────────────────────

def _wait_for_files(cfg) -> bool:
    """Print one waiting line and return True if a Laura CSV is missing."""
    if cfg.is_rerun:
        missing = [(_rel(cfg, p), cmd) for p, cmd in PT.rerun_sources(cfg, laura=True)
                   if not p.is_file()]
        missing += [(_rel(cfg, p) if p.is_relative_to(cfg.output_root) else _repo_rel(p), cmd)
                    for p, cmd in [input_entries_source(cfg, laura=True)] if not p.is_file()]
        if missing:
            figures.waiting(SECTION, ", ".join(m for m, _ in missing),
                            "; ".join(dict.fromkeys(c for _, c in missing)))
        return bool(missing)
    missing = [(_rel(cfg, p), WHERE) for p in (PT.laura_curves_path(cfg), PT.laura_fields_path(cfg))
               if not p.is_file()]
    missing += [(_rel(cfg, p), cmd) for p, cmd in [input_entries_source(cfg, laura=True)]
                if not p.is_file()]
    if missing:
        figures.waiting(SECTION, ", ".join(m for m, _ in missing),
                        "; ".join(dict.fromkeys(c for _, c in missing)))
    return bool(missing)


def index_draws(rows: list[dict]) -> dict:
    """{(target_id, condition, k as in the CSV): {draw as in the CSV: [change, …]}}."""
    out: dict = {}
    for r in rows:
        out.setdefault((r["target_id"], r["condition"], r["k"]), {}).setdefault(
            r["draw"], []).append(float(r["change"]))
    return out


def draw_matrices(by_key: dict, tid: str, curves, finite: list[int], all_key: tuple[str, str],
                  draws: int) -> dict:
    """{condition: (n_draws, len(finite) + 1)} for one target: one row per draw (1 for the
    ranked orders, `draws` for the random ones, in draw order), the last column the target's
    single `all_key` row, shared by every condition and draw. A missing or duplicated row is
    an error."""
    out = {}
    v = by_key.get((tid, *all_key), {})
    if sum(map(len, v.values())) != 1:
        raise ValueError(f"{tid}: {sum(map(len, v.values()))} '{all_key[0]}' row(s), expected 1")
    at_all = next(iter(v.values()))[0]
    for cond, *_ in curves:
        names = [str(d) for d in range(draws)] if cond in RANDOM_CONDITIONS else [""]
        m = np.empty((len(names), len(finite) + 1))
        for j, k in enumerate(finite):
            got = by_key.get((tid, cond, str(k)), {})
            if sorted(got) != sorted(names) or any(len(got[d]) != 1 for d in names):
                raise ValueError(f"{tid}: {cond} rows at k = {k} have draws "
                                 f"{ {d: len(x) for d, x in got.items()} }, expected one each of {names}")
            for i, d in enumerate(names):
                m[i, j] = got[d][0]
        m[:, -1] = at_all
        out[cond] = m
    return out


def single_fields(by_key: dict, tid: str) -> np.ndarray:
    """(N_FIELDS,): the target's single-field changes, by ranking row index."""
    out = np.empty(PT.N_FIELDS)
    for r in range(PT.N_FIELDS):
        v = [x for xs in by_key.get((tid, SINGLE, str(r)), {}).values() for x in xs]
        if len(v) != 1:
            raise ValueError(f"{tid}: {len(v)} {SINGLE} row(s) for row {r}, expected 1")
        out[r] = v[0]
    return out


def band(m: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(line, low, high) per k over the draws (rows) of one condition: the draw mean and the
    draw min and max. A ranked order has one row: line = low = high."""
    return m.mean(axis=0), m.min(axis=0), m.max(axis=0)


def aopc_stats(m: np.ndarray) -> dict:
    """The per-draw AOPCs of one condition and their mean (the legend value), min and max.
    The mean equals the AOPC of the draw-averaged curve."""
    per_draw = aopc(m)
    return dict(per_draw=per_draw, mean=float(per_draw.mean()), min=float(per_draw.min()),
                max=float(per_draw.max()))


def _fmt2(v: float) -> str:
    """2 significant digits, trailing zero kept (1.99 -> '2.0', 0.0997 -> '0.10'); never in
    exponent form. Local: sec_d4_new's `_fmt2` drops the trailing zero."""
    if not np.isfinite(v):
        return "n/a"
    if v == 0:
        return "0"
    r = float(f"{v:.2g}")
    return f"{r:.{max(0, 1 - int(np.floor(np.log10(abs(r)))))}f}"


def lsq_fit(x, y) -> tuple[float, float]:
    """(slope, intercept) of the least-squares line of y on x, on the linear values."""
    slope, intercept = np.polyfit(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64), 1)
    return float(slope), float(intercept)


def field_name(row: int) -> str:
    """'temperature@700, t−6h': the component and input step of a ranking row."""
    names = MX._column_names()
    return f"{names[row % MX.N_COMPONENTS]}, {P.STEPS[row // MX.N_COMPONENTS]}"


def top_fields(shares, n: int = N_TOP_LABELS) -> list[int]:
    """The n ranking rows with the highest share, ties to the lower row index."""
    return [int(r) for r in PT.field_order(shares)[:n]]


def _load_tensors(cfg, target_id: str) -> dict:
    return store.load_target(cfg.attributions_dir, target_id, [k for k, *_ in CORR_CATEGORIES])


def _load_fig3_shares(cfg, target_id: str) -> np.ndarray:
    """Fig. 3's trained shares (`rankings.npz`, identity entry included); caption note only."""
    return store.load_rankings(cfg.attributions_dir, target_id)["trained"]


def fig3_comparison(fig3_shares, shares, own_row: int, top_n: int) -> dict:
    """How the identity-excluded trained shares differ from Fig. 3's for one target: the own
    row's share and 1-based rank under each, and whether the top `top_n` order is the same."""
    o3, o = PT.field_order(fig3_shares), PT.field_order(shares)
    return dict(fig3_share=float(fig3_shares[own_row]), fig3_rank=int(np.where(o3 == own_row)[0][0]) + 1,
                share=float(shares[own_row]), rank=int(np.where(o == own_row)[0][0]) + 1,
                top_same=bool(np.array_equal(o3[:top_n], o[:top_n])), top_n=top_n)


def target_data(cfg, t, by_key, by_key_f, finite, finite_f, draws) -> dict:
    """Everything one target contributes to the figure, the notes and the summary. Its
    tensors are loaded here and released before returning."""
    d = dict(target=t)
    d["entries"] = draw_matrices(by_key, t.target_id, ENTRY_CURVES, finite, ENTRY_ALL, draws)
    d["fields"] = draw_matrices(by_key_f, t.target_id, FIELD_CURVES, finite_f, FIELD_ALL, draws)
    d["aopc_entries"] = {c: aopc_stats(m) for c, m in d["entries"].items()}
    d["aopc_fields"] = {c: aopc_stats(m) for c, m in d["fields"].items()}
    d["all"] = float(d["entries"]["trained_ig"][0, -1])
    d["singles"] = single_fields(by_key_f, t.target_id)
    identity = PT.identity_flat(t.node, t.component)
    tensors = _load_tensors(cfg, t.target_id)
    d["shares"] = {key: PT.field_shares(tensors[key], identity) for key, *_ in CORR_CATEGORIES}
    del tensors
    d["corr"] = {key: correlation(d["singles"], s) for key, s in d["shares"].items()}
    d["fit"] = {key: lsq_fit(100 * s, d["singles"]) for key, s in d["shares"].items()}
    d["top"] = top_fields(d["shares"]["trained"])
    own_row = MX.component_index(t.component)          # t−6h row of the target's component
    d["fig3"] = fig3_comparison(_load_fig3_shares(cfg, t.target_id), d["shares"]["trained"],
                                own_row, figures.opts["rank_top_n"])
    return d


# ── render ────────────────────────────────────────────────────────────────────

def render_d4_new_laura():
    """The three figure versions, their caption notes and the summary file. Each figure is
    shown through `display`; returns {version: figure}, or None after one waiting line."""
    cfg = figures.cfg
    if _wait_for_files(cfg):
        return None
    curves_path = PT.reference_curves_path(cfg, laura=True)
    fields_path = PT.reference_fields_path(cfg, laura=True)
    rows, field_rows = with_input_entries(cfg, PT.merged_rows(cfg, laura=True), laura=True)
    n_rows, n_rows_f = input_entries_per_target(cfg, PT.merged_rows_per_target(cfg, laura=True))
    present = PT.present_targets(rows, n_rows, curves_path)
    present_f = PT.present_targets(field_rows, n_rows_f, fields_path)
    members = TG.laura_targets(cfg)
    for have, path in ((present, curves_path), (present_f, fields_path)):
        missing = [t.target_id for t in members if t.target_id not in have]
        if missing:
            raise ValueError(f"{SECTION}: Laura target(s) missing from {_rel(cfg, path)}: "
                             f"{', '.join(missing)}")
    p_cfg = cfg["perturbation"]
    finite, finite_f = PT.finite_ks(p_cfg["ks"]), PT.finite_field_ks(p_cfg["field_ks"])
    by_key, by_key_f = index_draws(rows), index_draws(field_rows)
    data = [target_data(cfg, t, by_key, by_key_f, finite, finite_f, p_cfg["draws"])
            for t in members]
    ids = {t.target_id for t in members}
    devices = sorted({r["device"] for r in (*rows, *field_rows) if r["target_id"] in ids})

    import matplotlib.pyplot as plt  # noqa: PLC0415

    sub, out = figures.subdir(SECTION), {}
    for version in VERSIONS:
        fig, masked = _draw(data, finite, finite_f, version)
        name = figures.stem(SECTION, version=version)
        figures.save_figure(fig, name, sub)
        P.write_caption_notes(name, _caption_notes(data, version, devices, masked)
                              + [figures.steps_line()], sub)
        plt.close(fig)
        out[version] = fig
    write_summary(cfg, data)
    from IPython.display import display  # noqa: PLC0415

    for fig in out.values():                       # a cell shows only one returned value
        display(fig)
    return out


def summary_path(*, suffix: bool = True):
    """`figures/perturbation/D4_new_laura_summary<name_suffix>.txt`. Never a paper label."""
    return (figures.figures_dir() / figures.subdir(SECTION)
            / f"{figures.suffixed(SECTION + '_summary', suffix=suffix)}.txt")


# ── figure ────────────────────────────────────────────────────────────────────

def _geometry(fig_w: float, tick_w: float) -> tuple[list[float], float]:
    """Left edges of the 4 columns and their common width, inches. Columns 1 and 3 carry the
    y-label of their target block; every column has its own tick gutter."""
    L = YLAB_W + tick_w
    gaps = (PANEL_GAP + tick_w, PANEL_GAP + tick_w + YLAB_W, PANEL_GAP + tick_w)
    w = (fig_w - L - R_PAD - sum(gaps)) / 4
    x = [L]
    for g in gaps:
        x.append(x[-1] + w + g)
    return x, w


def _row2_panels(version: str, col_x, col_w) -> list[tuple[float, float]]:
    """(left edge, width) of row 2's panels: two wide bar panels or four scatter panels."""
    if version == "bar":
        return [(col_x[0], col_x[1] + col_w - col_x[0]), (col_x[2], col_x[3] + col_w - col_x[2])]
    return [(x, col_w) for x in col_x]


def _row2_keys(data, version: str) -> list[tuple[dict, str | None]]:
    """(target data, share key) per row-2 panel; the key is None for a bar panel."""
    if version == "bar":
        return [(d, None) for d in data]
    return [(d, key) for d in data for key, *_ in CORR_CATEGORIES]


def _titles(data, version, col_w, row2) -> tuple[list[str], list[str]]:
    """Panel titles without the target: the half supertitles name it. Row 1's stay on one
    line; a colliding letter moves left instead (`_shift_colliding_letters`, task 47)."""
    row1 = [title for _ in data for title in ROW1_TITLES]
    row2_t = []
    for i, ((_, key), (_, w)) in enumerate(zip(_row2_keys(data, version), row2)):
        title = BAR_TITLE if key is None else SCATTER_TITLES[key]
        row2_t.append(P.letter_safe_title(title, w, 4 + i))
    return row1, row2_t


def half_title(component: str) -> str:
    if component not in HALF_TITLES:
        raise ValueError(f"no half supertitle for target component {component!r}")
    return HALF_TITLES[component]


def _draw(data, finite, finite_f, version: str):
    """One version of the 2 × 4 figure, and {(target id, share key): masked points} (only
    `scatter-log` masks). `fig.axes` holds row 1 (4 panels), then row 2."""
    import matplotlib.pyplot as plt  # noqa: PLC0415

    from .sec_completeness import _shift_colliding_letters  # noqa: PLC0415

    if version not in VERSIONS:
        raise ValueError(f"version: {version!r} is not one of {VERSIONS}")
    f3 = figures.builder()
    o = figures.opts
    fig_w, panel_h, tick_w = o["d4nl_fig_w"], o["d4nl_panel_h"], o["metric_ylab_w"]
    h1 = panel_h * ROW1_SCALE
    h2 = panel_h * BAR_ROW_SCALE if version == "bar" else panel_h
    col_x, col_w = _geometry(fig_w, tick_w)
    row2 = _row2_panels(version, col_x, col_w)
    titles1, titles2 = _titles(data, version, col_w, row2)
    line_h = f3.TITLE_FS / 72
    title_h = [line_h * (1.6 + TITLE_LINE * max(t.count("\n") for t in ts)) for ts in (titles1, titles2)]
    under = XTICKLAB_H + XLAB_H + KEY_PAD                  # row 1's bottom to the key's top
    T, B = 0.04 + SUPER_H + title_h[0], XTICK_H
    row_gap = under + KEY_H + ROW_GAP + title_h[1]
    fig_h = T + h1 + row_gap + h2 + B
    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="white", dpi=f3.DISPLAY_DPI)

    x_e = np.array([K0_X, *k_positions([*finite, PT.ALL])])
    x_f = np.array([FIELD_K0_X, *map(float, finite_f), float(PT.N_FIELDS)])
    lab_e = ["0", *k_labels([*finite, PT.ALL])]
    lab_f = ["0", *("" if str(k) in UNLABELLED_FIELD_KS else str(k) for k in finite_f), "all"]

    y1, y2 = (B + h2 + row_gap) / fig_h, B / fig_h
    for i, d in enumerate(data):
        for j, (curves, m, a, x, labels) in enumerate((
                (ENTRY_CURVES, d["entries"], d["aopc_entries"], x_e, lab_e),
                (FIELD_CURVES, d["fields"], d["aopc_fields"], x_f, lab_f))):
            c = 2 * i + j
            ax = fig.add_axes([col_x[c] / fig_w, y1, col_w / fig_w, h1 / fig_h])
            _draw_curves(ax, f3, curves, m, a, x, labels, col_w, h1, fields=(j == 1),
                         ylabel=(j == 0))
            ax.set_title(titles1[c], fontsize=f3.TITLE_FS, color=f3.TITLE_FC,
                         linespacing=TITLE_LINE, pad=3)

    masked = {}
    for i, ((d, key), (x0, w)) in enumerate(zip(_row2_keys(data, version), row2)):
        ax = fig.add_axes([x0 / fig_w, y2, w / fig_w, h2 / fig_h])
        if key is None:
            _draw_bars(ax, f3, d)
        else:
            n = _draw_scatter(ax, f3, d, key, log=(version == "scatter-log"),
                              ylabel=(i % 2 == 0))
            if version == "scatter-log":
                masked[(d["target"].target_id, key)] = n
        ax.set_title(titles2[i], fontsize=f3.TITLE_FS, color=f3.TITLE_FC,
                     linespacing=TITLE_LINE, pad=3)
    condition_key(fig, f3, .5, y1 - under / fig_h)
    _halves(fig, f3, data, col_x, col_w, fig_w, fig_h)
    letters = P.draw_letters(fig, fig.axes)
    _shift_colliding_letters(letters[:4], titles1, [col_w] * 4)
    for letter in letters[:4]:                     # more air between letter and title
        x, y = letter.xyann
        letter.xyann = (x - ROW1_LETTER_EXTRA_PT, y)
    return fig, masked


def _halves(fig, f3, data, col_x, col_w, fig_w, fig_h) -> None:
    """A bold supertitle over each target's half (no separator line, task 39)."""
    top = 1 - 0.04 / fig_h
    for i, d in enumerate(data):
        centre = (col_x[2 * i] + col_x[2 * i + 1] + col_w) / 2 / fig_w
        fig.text(centre, top, half_title(d["target"].component), ha="center", va="top",
                 fontsize=f3.TITLE_FS + SUPER_FS_UP, fontweight="bold", color=f3.TITLE_FC,
                 gid="half_title")


def _draw_curves(ax, f3, curves, m, aopcs, x, labels, pw, ph, fields: bool, ylabel: bool):
    """One row-1 panel for one target: per condition the draw-mean line and, for a random
    condition, the min–max band over its draws; k = 0 drawn at 0. Linear y-axis always."""
    stats = {}
    for cond, label, colour, ls, alpha in curves:
        line, lo, hi = (np.concatenate([[0.0], a]) for a in band(m[cond]))
        stats[cond] = (line, lo, hi)
        if cond in RANDOM_CONDITIONS:
            ax.fill_between(x, lo, hi, color=colour, alpha=alpha, linewidth=0, zorder=2,
                            gid=f"band_{cond}")
        ax.plot(x, line, color=colour, linestyle=ls, linewidth=.8, marker="o", markersize=1.6,
                label=f"AOPC {_fmt2(aopcs[cond]['mean'])}σ", zorder=3, gid=cond)
    xlim = (x[0] / X_MARGIN, x[-1] * X_MARGIN)
    _style_axis(ax, f3, x, labels, xlim, ylabel=False)
    if fields:
        ax.set_xlabel(FIELD_XLABEL, fontsize=f3.AXLAB_FS, color=f3.AXLAB_FC, labelpad=2)
    if ylabel:
        ax.set_ylabel(CURVE_YLABEL, fontsize=f3.AXLAB_FS, color=f3.AXLAB_FC, labelpad=2)
    _draw_break(ax, np.sqrt(x[0] * x[1]), xlim, pw, ph)
    compact_legend(ax, f3)
    fit_headroom(ax, x, stats, False)


def _style_plain(ax, f3) -> None:
    """Spines, grid and ticks of a row-2 panel, as the row-1 panels."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("bottom", "left"):
        ax.spines[side].set_linewidth(.5)
        ax.spines[side].set_edgecolor("#00000055")
    ax.set_axisbelow(True)
    ax.grid(axis="y", which="major", color="#000000", alpha=.13, linewidth=.45)
    ax.tick_params(axis="both", which="both", labelsize=f3.TICKNUM_FS, length=1.6, width=.4,
                   pad=1.5, colors=f3.TICKNUM_FC)
    ax.set_facecolor("none")


def bar_ylim(values) -> tuple[float, float]:
    """Bar row 2's y-limits: (0, 1), or, if a ρ is negative, down to the multiple of BAR_TICK
    at or below it less BAR_VALUE_ROOM for its printed value."""
    low = min([0.0, *(v for v in values if np.isfinite(v))])
    if low >= 0:
        return 0.0, 1.0
    return float(np.floor((low - BAR_VALUE_ROOM) / BAR_TICK) * BAR_TICK), 1.0


def _draw_bars(ax, f3, d) -> None:
    """Bar row 2: Pearson ρ of trained IG and input-only, the value printed on each bar
    (sign, 2 decimals). y from 0 to 1 with the x-axis at 0; if a ρ is negative, the axis
    extends below 0 (`bar_ylim`) and a dashed line marks 0."""
    for i, (key, label, colour) in enumerate(CORR_CATEGORIES):
        v = d["corr"][key][0]
        h = v if np.isfinite(v) else 0.0
        ax.bar(i, h, width=BAR_W, color=colour, zorder=3, gid=f"bar_{key}")
        txt = f"{v:+.2f}" if np.isfinite(v) else "n/a"
        ax.text(i, h + (.04 if h >= 0 else -.04), txt, ha="center", va="bottom" if h >= 0 else "top",
                fontsize=f3.TICKNUM_FS, color=f3.TICKNUM_FC, zorder=4, gid=f"bar_value_{key}")
    lo, hi = bar_ylim([d["corr"][key][0] for key, *_ in CORR_CATEGORIES])
    if lo < 0:
        ax.axhline(0, color="#00000088", linewidth=.5, linestyle=(0, (3, 2)), zorder=2,
                   gid="zero_line")
    ax.set_xticks(np.arange(len(CORR_CATEGORIES)))
    ax.set_xticklabels([lab for _, lab, _ in CORR_CATEGORIES])
    ax.set_xlim(-BAR_XPAD, len(CORR_CATEGORIES) - 1 + BAR_XPAD)
    _style_plain(ax, f3)
    ax.tick_params(axis="x", labelsize=f3.TICKLAB_FS, colors=f3.TICKLAB_FC)
    ticks = np.arange(lo, hi + BAR_TICK / 2, BAR_TICK)
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"{t:g}" for t in ticks])
    ax.set_ylim(lo, hi)
    ax.set_ylabel(CORR_YLABEL, fontsize=f3.AXLAB_FS, color=f3.AXLAB_FC, labelpad=2)


def corr_text(corr: tuple[float, float]) -> str:
    """The scatter panels' statistics, in the summary's format."""
    return f"Pearson ρ {_r(corr[0])}\nSpearman {_r(corr[1])}"


def _draw_scatter(ax, f3, d, key: str, log: bool, ylabel: bool) -> int:
    """Scatter row 2: one dot per field (x = share in %, y = single-field change), the
    least-squares line of the linear values, Pearson and Spearman. On log axes, points with a
    share or change ≤ 0 are masked (their count is returned) and the same fit is drawn as a
    curve where it is positive, over the x-range of the drawn points."""
    x, y = 100 * d["shares"][key], d["singles"]
    colour = TRAINED_COLOUR if key == "trained" else INPUT_COLOUR
    keep = (x > 0) & (y > 0) if log else np.ones(x.size, bool)
    ax.scatter(x[keep], y[keep], s=DOT_SIZE, color=colour, alpha=DOT_ALPHA, linewidths=0,
               zorder=3, gid=f"scatter_{key}")
    slope, intercept = d["fit"][key]
    lo, hi = x[keep].min(), x[keep].max()
    xs = np.geomspace(lo, hi, FIT_POINTS) if log else np.array([lo, hi])
    ys = slope * xs + intercept
    if log:
        ys = np.where(ys > 0, ys, np.nan)
    ax.plot(xs, ys, color="black", linewidth=.6, zorder=4, gid=f"fit_{key}")
    if log:
        ax.set_xscale("log")
        ax.set_yscale("log")
    _scatter_ylim(ax, y[keep], log)
    if log:
        for axis in (ax.xaxis, ax.yaxis):
            _plain_log_ticks(axis)
    _style_plain(ax, f3)
    ax.text(.03, .97, corr_text(d["corr"][key]), transform=ax.transAxes, ha="left", va="top",
            fontsize=f3.LEGEND_FS, color=f3.LEGEND_FC, linespacing=1.2, zorder=5, gid="corr_text")
    if key == "trained":
        _label_fields(ax, f3, [(r, x[r], y[r]) for r in d["top"] if keep[r]],
                      np.column_stack([x[keep], y[keep]]), np.column_stack([xs, ys]))
    ax.set_xlabel(SCATTER_XLABELS[key], fontsize=f3.AXLAB_FS, color=f3.AXLAB_FC, labelpad=2)
    if ylabel:
        ax.set_ylabel(SCATTER_YLABEL, fontsize=f3.AXLAB_FS, color=f3.AXLAB_FC, labelpad=2)
    return int(np.sum(~keep))


def _scatter_ylim(ax, y, log: bool) -> None:
    """The dots' own range, with SCATTER_HEADROOM above it for the statistics text."""
    top = float(np.max(y))
    if log:
        bottom = float(np.min(y)) / 1.5
        ax.set_ylim(bottom, top * (top / bottom) ** (SCATTER_HEADROOM / 2))
    else:
        bottom = min(0.0, float(np.min(y)))
        ax.set_ylim(bottom, top + (top - bottom) * SCATTER_HEADROOM)


def _plain_log_ticks(axis) -> None:
    """Log-axis tick labels as plain numbers (0.01, 0.5); 1-2-…-9 ticks when the data span
    less than a decade, so the axis still has labelled ticks."""
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter  # noqa: PLC0415

    lo, hi = axis.get_view_interval()
    subs = np.arange(1., 10.) if hi / lo < 10 else (1.,)
    axis.set_major_locator(LogLocator(base=10, subs=subs))
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axis.set_minor_formatter(NullFormatter())


def _label_fields(ax, f3, points, dots, fit) -> None:
    """'component@level, t−6h' for each (row, x, y) point (on two lines, broken after the
    comma, if one line is wider than the panel), placed in free space with a thin
    leader line to its dot. Each label takes, among a grid of positions inside the panel, the
    one that overlaps no other label, the statistics text or the panel edge, covers the
    fewest dots and the least of the fit line, and is then nearest to its dot. Positions are
    in axes fraction, so they hold at any output dpi."""
    fig = ax.figure
    renderer = fig.canvas.get_renderer()
    ab = ax.get_window_extent(renderer)
    blocked = [t.get_window_extent(renderer) for t in ax.texts if t.get_gid() == "corr_text"]
    blocked = [(b.x0, b.y0, b.x1, b.y1) for b in blocked]
    d_px = ax.transData.transform(dots)
    f_px = ax.transData.transform(fit[np.isfinite(fit).all(axis=1)])
    if len(f_px) == 2:                                  # straight line: sample it
        f_px = np.linspace(f_px[0], f_px[1], 100)
    fs = f3.LEGEND_FS - .5
    pad = LABEL_PAD_PX

    def overlaps(a, b):
        return a[0] < b[2] + pad and b[0] < a[2] + pad and a[1] < b[3] + pad and b[1] < a[3] + pad

    def inside(box, pts):
        return int(np.sum((pts[:, 0] > box[0] - pad) & (pts[:, 0] < box[2] + pad)
                          & (pts[:, 1] > box[1] - pad) & (pts[:, 1] < box[3] + pad)))

    for r, x, y in points:
        text = field_name(r)
        w, h = _text_size(ax, text, fs, renderer)
        if w > ab.width - 2 * pad:                      # too wide for the panel: break after the comma
            text = text.replace(", ", ",\n", 1)
            w, h = _text_size(ax, text, fs, renderer)
        px, py = ax.transData.transform((x, y))
        best = None
        for gx in np.linspace(ab.x0 + pad, ab.x1 - w - pad, LABEL_GRID):
            for gy in np.linspace(ab.y0 + pad, ab.y1 - h - pad, LABEL_GRID):
                box = (gx, gy, gx + w, gy + h)
                if any(overlaps(box, b) for b in blocked):
                    continue
                cx, cy = min(max(px, box[0]), box[2]), min(max(py, box[1]), box[3])
                dist = np.hypot(px - cx, py - cy)
                score = (inside(box, d_px), inside(box, f_px), dist)
                if best is None or score < best[0]:
                    best = (score, box)
        if best is None:
            raise RuntimeError(f"no free space for the label {text!r}")
        box = best[1]
        blocked.append(box)
        ax.annotate(text, (x, y), xytext=((box[0] - ab.x0) / ab.width, (box[1] - ab.y0) / ab.height),
                    textcoords="axes fraction", ha="left", va="bottom", fontsize=fs,
                    color=f3.LEGEND_FC, zorder=5, gid="field_label",
                    arrowprops=dict(arrowstyle="-", color=f3.LEGEND_FC, linewidth=.3,
                                    shrinkA=0, shrinkB=1.2, relpos=_relpos(box, px, py)))


def _text_size(ax, text: str, fontsize: float, renderer) -> tuple[float, float]:
    """Width and height of `text` in pixels, with LABEL_SIZE_MARGIN: the text drawn later
    can come out slightly larger than measured."""
    probe = ax.text(0, 0, text, fontsize=fontsize, transform=None)
    tb = probe.get_window_extent(renderer)
    probe.remove()
    return tb.width * LABEL_SIZE_MARGIN, tb.height * LABEL_SIZE_MARGIN


def _relpos(box, px: float, py: float) -> tuple[float, float]:
    """Where on the label box the leader line starts: the box point nearest to the dot."""
    w, h = box[2] - box[0], box[3] - box[1]
    return (min(max((px - box[0]) / w, 0), 1), min(max((py - box[1]) / h, 0), 1))


# ── caption notes ─────────────────────────────────────────────────────────────

def _share3(v: float) -> str:
    """A field share: 3 decimals, or 3 significant digits below 0.01 so a small share still
    shows its change."""
    return f"{v:.3f}" if v >= .01 else f"{v:.3g}"


def _fig3_note(data) -> str:
    parts = []
    for d in data:
        c = d["fig3"]
        own = f"{d['target'].component}, {P.STEPS[0]}"
        if c["fig3_rank"] == c["rank"] and c["top_same"]:
            parts.append(f"{d['target'].component}: the order of the top {c['top_n']} is "
                         f"unchanged (own row {own}: {_share3(c['fig3_share'])}, rank {c['fig3_rank']} "
                         f"in Fig. 3; {_share3(c['share'])}, rank {c['rank']} here)")
            continue
        where = (f"and leaves the top {N_FIG3_TOP}" if c["fig3_rank"] <= N_FIG3_TOP < c["rank"]
                 else f"rank {c['rank']}")
        top = ("the top-{n} order is unchanged" if c["top_same"] else
               "the top-{n} order changes").format(n=c["top_n"])
        parts.append(f"{d['target'].component}: the target's own row ({own}) falls from "
                     f"{_share3(c['fig3_share'])} (rank {c['fig3_rank']} in Fig. 3) to "
                     f"{_share3(c['share'])} ({where}); {top}")
    return ("The field shares here exclude the identity entry and are renormalised over the "
            "rest, so they differ from Fig. 3's sidebar (rankings.npz, identity entry "
            "included): " + "; ".join(parts) + ".")


def _contrast_note(data) -> str:
    ok = [d["corr"]["input"][0] > 0 and d["corr"]["input"][0] < d["corr"]["trained"][0]
          for d in data]
    head = "The input-only correlation is a weak contrast: input magnitude is not an explanation of the model."
    if all(ok):
        return head + " It is positive, but below that of trained IG for both targets."
    parts = []
    for d in data:
        p_in, p_tr = d["corr"]["input"][0], d["corr"]["trained"][0]
        parts.append(f"{d['target'].component}: {'positive' if p_in > 0 else 'not positive'}, "
                     f"{'below' if p_in < p_tr else 'not below'} that of trained IG")
    return head + " Its Pearson ρ is " + "; ".join(parts) + "."


def _caption_notes(data, version, devices, masked) -> list[str]:
    t = data[0]["target"]
    comps = " and ".join(d["target"].component for d in data)
    notes = [
        "Deletion test (Bommer et al. 2024; Wickstrøm et al. 2024) and faithfulness "
        "correlation (Bhatt et al. 2020; Bommer et al. 2024) on the two Fig. 3 targets, "
        f"{comps}, at {t.time}:00 UTC, node {t.node} ({t.lat:.2f}°, {t.lon:.2f}°). Every "
        "number is the change |f(x) − f(x′)| in the trained model's prediction at the target, "
        "in normalized units (σ of the target variable). 'Remove' = set to the baseline, 0 in "
        "normalized space, i.e. the per-feature training mean (the IG baseline); forcing and "
        "static features are never touched.",
        "The target's own component at the target node at t−6h (the identity entry) is never "
        "removed, in any condition; when its field is removed, it keeps its value. 'All' "
        "removes every other entry.",
        "Row 1, columns 1 and 3, deletion of single entries: the top-k input entries by "
        "|trained IG|, by input magnitude (|x|; Step 7e, laura_input_curves.csv), or k random "
        "entries. Columns 2 and 4, deletion of whole fields: a "
        "field is one row of the 166-row ranking (one component at one input step, all "
        "nodes); fields removed cumulatively in the order of the trained IG field shares, of "
        "the input magnitude shares (|x|), or at random (the key below row 1). Each panel is "
        "one target: trained IG and input magnitude are one measurement per k; the random "
        "line ('at random' in the key below row 1) is the mean of 3 draws (entries) or 3 "
        "orders (fields), and its band is the min–max over those 3 draws, not a spread over "
        "targets.",
        f"The left half of the figure is {data[0]['target'].component}, the right half "
        f"{data[1]['target'].component}.",
        "At k = all every condition removes the same set, so the curves meet there by "
        "construction. The meeting is not a result.",
        "At k = 0 nothing is removed, so the change is 0 by definition: the point is drawn, "
        "not computed. The x-axes are logarithmic; k = 0 cannot sit on a log axis and is "
        "drawn separately, left of the axis break.",
        "In the field-deletion panels the tick at k = 100 has no label (it would overlap "
        "'all' at 166); the point is drawn.",
        "The key below row 1 names the conditions. Each row-1 panel's legend gives, in the "
        "key's order, per condition, "
        "this target's AOPC, the mean change over the finite k "
        "(single entries: k = 5 … 500,000; fields: k = 1 … 100; k = 0 and 'all' left out); "
        "for random, the mean of the 3 per-draw AOPCs, which equals the AOPC of the drawn "
        "mean line. With log-spaced k this is the area under the curve as drawn on the log "
        "x-axis. The per-draw min and max are in the summary file "
        f"{summary_path().name}.",
        "Row 2, faithfulness correlation: each of the 166 fields is removed alone, and the "
        "166 changes are correlated with the field shares of |trained IG| or of |x| "
        "(input-only control). Absolute values on both sides, unlike Bhatt et al. 2020, who "
        "use signed attributions and signed changes: the paper reads the absolute ranking."
        + (" Bars: Pearson ρ; Spearman is in the summary file." if version == "bar" else
           " One dot per field: x = its share (%), y = the change when that field alone is "
           "removed (σ). Each panel prints Pearson ρ and Spearman, as in the summary file."),
        _fig3_note(data),
        _contrast_note(data),
        "Each panel has its own y-axis: the panels are read for the trend of each condition, "
        "not compared in absolute size.",
        "Removing a whole field sets it to its mean everywhere, an input even further from the "
        "training distribution than single entries (Hooker et al. 2019); zeroing single "
        "entries is already out of distribution, the standard objection to deletion tests.",
        "The change measures the prediction, not its error against the truth: removing "
        "important inputs can lower the error by chance.",
        f"Device: {', '.join(devices)} (from the Laura curves files). Row 1 y-axis: linear.",
    ]
    if version != "bar":
        notes.append("The black line is the least-squares fit of the change on the share, on "
                     "the linear values (all 166 fields). The trained IG panels label the top "
                     f"{N_TOP_LABELS} fields by trained IG share (identity entry excluded).")
    if version == "scatter-log":
        notes.append("Both axes logarithmic, to spread the cloud. The fit is the same linear "
                     "fit, drawn as a curve, only where it is positive and over the range of "
                     "the drawn points; it is not refitted on log values. Points with a share "
                     "or change ≤ 0 are not drawn: "
                     + "; ".join(f"{tid.split('_', 2)[2]} {dict((c, lab) for c, lab, _ in CORR_CATEGORIES)[k]}: {n}"
                                 for (tid, k), n in masked.items()) + ".")
    return notes


# ── summary file ──────────────────────────────────────────────────────────────

def summary_text(cfg, data) -> str:
    p_cfg = cfg["perturbation"]
    finite, finite_f = PT.finite_ks(p_cfg["ks"]), PT.finite_field_ks(p_cfg["field_ks"])
    lines = [
        "D4_new_laura paper summary: deletion test and faithfulness correlation on the two "
        "Fig. 3 (Laura) targets.",
        "Written by sanity_d/sec_d4_new_laura.py render_d4_new_laura() (figure notebook); "
        "independent of set and d4_log. No pass or fail threshold is applied; one target per "
        "variable, so no p-values.",
        f"config: {_repo_rel(cfg.source)}",
        "inputs:",
        *_perturbation_inputs(cfg),
        f"  {_repo_rel(cfg.attributions_dir)}/<target>/trained.npy, input.npy (field shares by "
        "perturbation.field_shares, identity entry excluded; not rankings.npz)",
        "",
        "Units: change |f(x) − f(x′)| in the trained model's prediction at the target, σ of "
        "the target variable.",
        f"AOPC: the mean change over the finite k (single entries: k = "
        f"{', '.join(map(str, finite))}; fields: k = {', '.join(map(str, finite_f))}); k = 0 and "
        f"all are left out. Random: one AOPC per draw ({p_cfg['draws']} draws); mean, min and "
        "max over them. The mean equals the AOPC of the draw-averaged curve.",
        "Correlation: the 166 single-field changes against the field shares of |trained IG| or "
        "|x| (input-only), absolute values; n/a when either side is constant.",
    ]
    for d in data:
        t = d["target"]
        lines += ["", f"== {t.component} ({t.target_id}, node {t.node}, "
                      f"{t.lat:.2f}°, {t.lon:.2f}°) ==", "",
                  "AOPC (σ)                                         value      min        max"]
        for title, curves, a in (("single entries", ENTRY_CURVES, d["aopc_entries"]),
                                 ("fields", FIELD_CURVES, d["aopc_fields"])):
            for cond, label, *_ in curves:
                s = a[cond]
                extra = (f" {_g(s['min']):<10} {_g(s['max'])}" if cond in RANDOM_CONDITIONS else "")
                lines.append(f"  {title + ', ' + label:<46} {_g(s['mean']):<10}{extra}".rstrip())
        lines += ["", "Correlation                                      Pearson    Spearman"]
        for key, label, _ in CORR_CATEGORIES:
            pe, sp = d["corr"][key]
            lines.append(f"  {label:<46} {_r(pe):<10} {_r(sp)}")
        lines += ["", f"Change at all (σ): {_g(d['all'])}"]
    lines += ["", figures.steps_line()]
    return "\n".join(lines) + "\n"


def _perturbation_inputs(cfg) -> list[str]:
    """The summary's perturbation input lines: under a rerun config the read root's reference
    file and the output root's ranked file for each pair."""
    if not cfg.is_rerun:
        return [f"  {_repo_rel(PT.laura_curves_path(cfg))} (single-entry deletion: trained_ig, "
                "random_entries, all)",
                _input_entries_line(cfg, laura=True),
                f"  {_repo_rel(PT.laura_fields_path(cfg))} (field deletion and single-field removal)"]
    steps = cfg["ig"]["steps"]
    return [f"  {_repo_rel(PT.reference_curves_path(cfg, laura=True))} (single-entry deletion: "
            "random_entries, all; its trained_ig rows are not read)",
            f"  {_repo_rel(PT.ranked_curves_path(cfg, laura=True))} (single-entry deletion: "
            f"trained_ig at m = {steps}; all_check not read)",
            _input_entries_line(cfg, laura=True),
            f"  {_repo_rel(PT.reference_fields_path(cfg, laura=True))} (field deletion: "
            "field_random, field_input, field_all, single-field removal; its field_trained rows "
            "are not read)",
            f"  {_repo_rel(PT.ranked_fields_path(cfg, laura=True))} (field deletion: field_trained "
            f"at m = {steps})"]


def write_summary(cfg, data):
    out = summary_path()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(summary_text(cfg, data))
    print(f"saved {_repo_rel(out)}")
    return out
