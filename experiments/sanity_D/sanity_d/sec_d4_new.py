"""D4_new section of the figure notebook: deletion test and faithfulness correlation.

Design: "D4_new" in neurips_review_D_XAI_sanity_checks.md. 2 rows × 3 columns, row 1 the
random set, row 2 the high-error set `set`; one y-axis per panel.
- Column 1, single-entry deletion: D4's curves for trained IG and random entries (the 3 draws
  averaged per target first), plus the input-magnitude order (task 46: |X|, Step 7e, the read
  root's `input_curves.csv`, `with_input_entries`). True log x-axis as D4: "all" at
  N_ENTRIES − 1, and on the linear y-axis k = 0 at change 0 behind an axis break.
- Column 2, field deletion: trained, random-order (3 orders averaged) and input-only order
  against the number of fields removed, log x-axis, "all" at 166, k = 0 as in column 1.
- Column 3, faithfulness correlation: per target, Pearson ρ between the 166 single-field
  changes and the field shares of |trained IG| or |X| (`perturbation.field_shares`, identity
  entry excluded; never `rankings.npz`), one dot per target with a box plot, y in [−1, 1],
  and one significance bracket over the two categories (task 39): the stars of the summary's
  own Bonferroni-corrected p of the paired Pearson test, trained vs input-only.

Median + 25–75th percentile band over the panel's targets in columns 1–2. A condition key
below each row names the conditions, then the two neutral style entries "median over targets"
and "25–75th percentile"; each curve panel's compact legend gives each condition's
median AOPC (mean change over the finite k) over the panel's targets, in the key's order.

`render_d4_new()` also writes `D4_new_rand-<set>_summary.txt`: AOPC per condition, paired
differences and correlations with two-sided Wilcoxon signed-rank p-values, raw and
Bonferroni-corrected over the M_TESTS tests of each set. The summary does not depend on
`d4_log`.

Reads `perturbation/per_target_curves.csv` (task 11; `random_ig_*` rows are not read),
`perturbation/per_target_fields.csv` (task 25), the set files and each target's stored
`trained` and `input` tensors, two at a time. Under a rerun config (task 34) the curve rows come
from `perturbation.merged_rows`: the trained-IG rows from the output root's `ranked_curves.csv` /
`ranked_fields.csv`, every other condition from the read root's two files. The
`input_entries` rows always come from the read root's `input_curves.csv`.

D4_new_IxG (`render_d4_new_ixg`, rerun configs only) is the same renderer with the `IXG`
attribution: trained-model IxG in place of trained-model IG (`perturbation.ixg_merged_rows`,
`ixg.load_ixg`), its own y-axes, its own summary file, no name suffix. Everything that differs
between the two is in one `Attribution`, so other sections can draw either.

D4_new_IG-IxG (`render_d4_new_ig_ixg`, rerun configs only, task 40) draws both in one 3 × 4
figure from the same `panel_data`: rand | `set` halves, IG deletion over IxG deletion (one
y-range per column over both rows), and the four correlation panels with their brackets.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np

from . import figures
from . import perturbation as PT
from . import plot_common as P
from . import store
from . import targets as TG
from .sec_d2_d3 import (BOX_LW, BOX_W, BRACKET_LW, BRACKET_PAD, BRACKET_TICK, BRACKET_Y,
                        DOT_ALPHA, JITTER, STARS, _bracket_ylim_hi, stars)
from .sec_d4 import (CURVE_YLABEL, K0_X, LEGEND_HEADROOM, PANEL_GAP, R_PAD, ROW_GAP, X_MARGIN,
                     XLAB_H, XTICK_H, XTICKLAB_H, YLAB_W, _draw_break, _rel, _set_label,
                     _style_axis, k_labels, k_positions)

SECTION = "D4_new"
WHERE = "Step 7, run_08_perturbation.py"
FIELDS_WHERE = "Step 7b, run_08_perturbation.py --fields"

TRAINED_COLOUR = "#1B7837"   # dark green, as in D4
RANDOM_COLOUR = "#B0B0B0"    # light grey, as D4's random entries
INPUT_COLOUR = "#7A7A7A"     # mid grey, the control grey

# (condition in the CSV, legend label, colour, line style, band alpha). D4's line styles, so
# the figure reads in grey. The trained-attribution curve comes from the `Attribution`.
RANDOM_ENTRY_CURVE = ("random_entries", "at random (mean of 3 draws)", RANDOM_COLOUR,
                      (0, (1, 1.4)), .08)
RANDOM_FIELD_CURVE = ("field_random", "at random (mean of 3 draws)", RANDOM_COLOUR,
                      (0, (1, 1.4)), .08)
INPUT_FIELD_CURVE = ("field_input", "input magnitude", INPUT_COLOUR, (0, (3.5, 1.8)), .12)
INPUT_ENTRY_CURVE = ("input_entries", "input magnitude", INPUT_COLOUR, (0, (3.5, 1.8)), .12)
INPUT_STEP = ("Step 7e (input-magnitude single-entry deletion, run_08_perturbation.py "
              "--input-entries)")
INPUT_CATEGORY = ("input", "input-only", INPUT_COLOUR)
RANDOM_CONDITIONS = ("random_entries", "field_random")   # several draws per (target, k)
ENTRY_ALL = (PT.ALL, PT.ALL)                             # (condition, k) of the "all" row
FIELD_ALL = ("field_all", str(PT.N_FIELDS))
SINGLE = "single_field"
CORR_KINDS = ("pearson", "spearman")                     # Pearson drawn, both in the summary

KEY_TITLE = "Top-k removed, ranked by:"
TITLES = ("Deletion of single entries", "Deletion of whole fields", "Faithfulness correlation")
FIELD_XLABEL = "k, fields removed (log scale)"
CORR_YLABEL = "Pearson ρ"
CORR_TICKS = (-1, -0.5, 0, 0.5, 1)
CORR_LO = -1.0
BRACKET_TEST = "Pearson ρ, trained − input-only"   # the summary test the column-3 bracket shows
# The key's two neutral style entries (task 39): no condition colour, so not a fourth condition
MEDIAN_KEY = "median over targets"
BAND_KEY = "25–75th percentile"
BAND_KEY_ALPHA = .25

# Panel geometry, inches. Fixed, not options; d4n_fig_w and d4n_panel_h are.
COL_RATIOS = (1.25, 1.25, 0.72)  # curve, curve, correlation panel widths
CORR_GAP = 0.02                  # column 2 to column 3, plus column 3's tick gutter and y-label
                                 #   (was PANEL_GAP, 0.12; task 29)
KEY_H = 0.20                     # a condition key below a row: title + one row of entries
KEY_LINE_H = 0.09                # one more row of key entries, when the style entries wrap
KEY_PAD = 0.04                   # x-label of the row above to the top of its key
BOTTOM_PAD = 0.03                # last key to the bottom edge
MIN_HEADROOM = 0.08              # legend headroom search, as a fraction of the y range (log:
HEADROOM_STEP = 0.02             #   of the decades shown, × .75 as D4), up to D4's LEGEND_HEADROOM
CLEAR_PX = 1.5                   # clear space kept between a legend and the drawn data, pixels
SEGMENT_SAMPLES = 24             # samples per line or band-edge segment for the clearance check
FIELD_K0_X = 0.1                 # x of k = 0 in column 2, one decade left of k = 1
CORR_XPAD = .6                   # column 3 x-limits: −CORR_XPAD … 1 + CORR_XPAD
TITLE_LINE = 1.3                 # title line spacing, as D2's

# Bonferroni family per set: AOPC differences (entries trained − random, entries trained −
# input-only, fields trained − random, fields trained − input-only) + trained vs input-only for
# Pearson and Spearman.
M_TESTS = 6


@dataclass(frozen=True)
class Attribution:
    """The attribution D4_new is drawn for, and everything that depends on it: the trained
    conditions, labels, data source, tensors, summary inputs and closing lines. `IG` gives
    D4_new, `IXG` D4_new_IxG; the random and input-only conditions are the same in both."""
    method: str                       # "IG" | "IxG", in keys, legends, notes and summary
    section: str                      # figures.py section of the figure and summary names
    entries: str                      # trained single-entry condition in the curves rows
    fields: str                       # trained field condition in the fields rows
    suffix: bool                      # the config's name suffix on the files
    rerun_only: bool                  # renders only under a rerun config
    rows: Callable                    # cfg -> (curves rows, fields rows)
    rows_per_target: Callable         # cfg -> (curves rows, fields rows) per target
    sources: Callable                 # cfg -> [(file, the command that writes it)]
    load_tensors: Callable            # (cfg, target_id) -> {"trained": …, "input": …}
    tensor_inputs: Callable           # cfg -> summary input lines of the tensors
    perturbation_inputs: Callable     # cfg -> summary input lines of the rows
    closing: Callable                 # () -> the last lines of the notes and the summary

    @property
    def trained_label(self) -> str:
        return f"trained model {self.method}"

    @property
    def entry_curves(self) -> tuple:
        return ((self.entries, self.trained_label, TRAINED_COLOUR, "-", .16), RANDOM_ENTRY_CURVE,
                INPUT_ENTRY_CURVE)

    @property
    def field_curves(self) -> tuple:
        return ((self.fields, self.trained_label, TRAINED_COLOUR, "-", .16), RANDOM_FIELD_CURVE,
                INPUT_FIELD_CURVE)

    @property
    def key_order(self) -> tuple:
        """Key and in-panel legend order (task 29); the curves are drawn in the tuples' order."""
        return (self.entries, self.fields, "input_entries", "field_input", "random_entries",
                "field_random")

    @property
    def corr_categories(self) -> tuple:
        """Column 3 categories: (key, tick label, colour). The key names the tensor."""
        return (("trained", f"trained {self.method}", TRAINED_COLOUR), INPUT_CATEGORY)


# ── inputs and waiting ────────────────────────────────────────────────────────

def _wait_for_files(cfg, set_name, att: "Attribution | None" = None, *,
                    section: str | None = None, sources: list | None = None) -> bool:
    """Print one waiting line and return True if a curves file or a set file is missing.
    `section` and `sources` default to the attribution's."""
    att = IG if att is None else att
    section = att.section if section is None else section
    what, where = [], []
    for path, cmd in (att.sources(cfg) if sources is None else sources):
        if not path.is_file():
            what.append(_rel(cfg, path) if path.is_relative_to(cfg.output_root)
                        else _repo_rel(path))
            where.append(cmd)
    for s in (TG.RANDOM, set_name):
        path, cmd = TG._set_path(cfg, s)
        if not path.is_file():
            what.append(_rel(cfg, path))
            where.append(cmd)
    if what:
        figures.waiting(section, ", ".join(what),
                        "; ".join(dict.fromkeys(where) if cfg.is_rerun else where))
    return bool(what)


def index_rows(rows: list[dict]) -> dict:
    """{(target_id, condition, k as in the CSV): [change, …]}, one value per draw."""
    out: dict = {}
    for r in rows:
        out.setdefault((r["target_id"], r["condition"], r["k"]), []).append(float(r["change"]))
    return out


def curve_matrices(by_key: dict, target_ids: list[str], curves, finite: list[int],
                   all_key: tuple[str, str], draws: int) -> dict:
    """{condition: (n_targets, len(finite) + 1)} for the conditions of `curves`. A random
    condition is first averaged over its `draws` draws per target and k (draws first, then
    k). The last column is each target's single `all_key` row, shared by every condition.
    A missing or duplicated row is an error."""
    out = {}
    for cond, *_ in curves:
        expected = draws if cond in RANDOM_CONDITIONS else 1
        m = np.empty((len(target_ids), len(finite) + 1))
        for i, tid in enumerate(target_ids):
            for j, k in enumerate(finite):
                v = by_key.get((tid, cond, str(k)), [])
                if len(v) != expected:
                    raise ValueError(f"{tid}: {len(v)} {cond} row(s) at k = {k}, expected {expected}")
                m[i, j] = np.mean(v)
            v = by_key.get((tid, *all_key), [])
            if len(v) != 1:
                raise ValueError(f"{tid}: {len(v)} '{all_key[0]}' row(s), expected 1")
            m[i, -1] = v[0]
        out[cond] = m
    return out


def single_field_matrix(by_key: dict, target_ids: list[str]) -> np.ndarray:
    """(n_targets, N_FIELDS): each target's single-field changes, by ranking row index."""
    m = np.empty((len(target_ids), PT.N_FIELDS))
    for i, tid in enumerate(target_ids):
        for r in range(PT.N_FIELDS):
            v = by_key.get((tid, SINGLE, str(r)), [])
            if len(v) != 1:
                raise ValueError(f"{tid}: {len(v)} {SINGLE} row(s) for row {r}, expected 1")
            m[i, r] = v[0]
    return m


def aopc(m: np.ndarray) -> np.ndarray:
    """Per target: the mean change over the finite k (every column but the last, "all").
    k = 0 is not a column, so neither k = 0 nor "all" enters."""
    return m[:, :-1].mean(axis=1)


def curve_stats(m: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(median, 25th, 75th percentile) over targets, per k."""
    return np.median(m, axis=0), np.percentile(m, 25, axis=0), np.percentile(m, 75, axis=0)


def correlation(changes, shares) -> tuple[float, float]:
    """(Pearson, Spearman) between one target's single-field changes and its field shares,
    both absolute. NaN for both when either side is constant."""
    from scipy import stats  # noqa: PLC0415

    a, b = np.asarray(changes, dtype=np.float64), np.asarray(shares, dtype=np.float64)
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return np.nan, np.nan
    return float(stats.pearsonr(a, b).statistic), float(stats.spearmanr(a, b).statistic)


def target_correlations(tensors: dict, identity: int, changes) -> dict:
    """{category: (Pearson, Spearman)} for one target. The shares come from
    `perturbation.field_shares` (identity entry excluded), the field order's own code path."""
    return {key: correlation(changes, PT.field_shares(tensors[key], identity))
            for key, *_ in CORR_CATEGORIES}


def _load_tensors(cfg, target_id: str) -> dict:
    return store.load_target(cfg.attributions_dir, target_id, [k for k, *_ in CORR_CATEGORIES])


def _load_ixg_tensors(cfg, target_id: str) -> dict:
    """Trained-model IxG from the read root's store (computed once, in the main root) and the
    input from the config's own store folder."""
    from . import ixg  # noqa: PLC0415

    return {"trained": ixg.load_ixg(cfg.read_root / "attributions", target_id, ["trained"])["trained"],
            **store.load_target(cfg.attributions_dir, target_id, ["input"])}


def panel_correlations(cfg, members, singles: np.ndarray,
                       att: "Attribution | None" = None) -> dict:
    """{kind: {category: (n_targets,) array}}. Tensors are loaded per target, two at a time."""
    att = IG if att is None else att
    out = {kind: {key: np.empty(len(members)) for key, *_ in CORR_CATEGORIES}
           for kind in CORR_KINDS}
    for i, t in enumerate(members):
        tensors = att.load_tensors(cfg, t.target_id)
        identity = PT.identity_flat(t.node, t.component)
        for key, (pearson, spearman) in target_correlations(tensors, identity, singles[i]).items():
            out["pearson"][key][i], out["spearman"][key][i] = pearson, spearman
        del tensors
    return out


# ── paired statistics ─────────────────────────────────────────────────────────

def wilcoxon_p(a, b) -> float:
    """Two-sided Wilcoxon signed-rank p-value of the pairs (a, b), scipy's defaults (zero
    differences dropped). NaN when no non-zero difference is left."""
    from scipy import stats  # noqa: PLC0415

    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if not np.any(a - b != 0):
        return np.nan
    return float(stats.wilcoxon(a, b).pvalue)


def bonferroni(p: float, m: int = M_TESTS) -> float:
    return min(1.0, m * p) if np.isfinite(p) else np.nan


def paired(a, b) -> dict:
    """The paired comparison a − b over the targets where both are finite: n, median
    difference, number with a strictly greater than b, ties (zero differences), p, p_adj."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    keep = np.isfinite(a) & np.isfinite(b)
    a, b = a[keep], b[keep]
    d = a - b
    p = wilcoxon_p(a, b) if d.size else np.nan
    return dict(n=int(d.size), median=float(np.median(d)) if d.size else np.nan,
                greater=int(np.sum(a > b)), ties=int(np.sum(d == 0)), p=p, p_adj=bonferroni(p))


def spread(v) -> dict:
    """Median, 25th and 75th percentile, mean, share above 0 over the finite values; n and
    the NaN count."""
    v = np.asarray(v, dtype=np.float64)
    f = v[np.isfinite(v)]
    if not f.size:
        return dict(n=0, nan=int(v.size), median=np.nan, p25=np.nan, p75=np.nan, mean=np.nan,
                    above0=0)
    return dict(n=int(f.size), nan=int(v.size - f.size), median=float(np.median(f)),
                p25=float(np.percentile(f, 25)), p75=float(np.percentile(f, 75)),
                mean=float(np.mean(f)), above0=int(np.sum(f > 0)))


def panel_tests(p: dict, att: "Attribution | None" = None) -> list[tuple[str, dict]]:
    """The M_TESTS paired tests of one set, in summary order."""
    att = IG if att is None else att
    e, f, c = p["aopc_entries"], p["aopc_fields"], p["corr"]
    tests = [("AOPC single entries, trained − random", paired(e[att.entries], e["random_entries"])),
             ("AOPC single entries, trained − input-only",
              paired(e[att.entries], e["input_entries"])),
             ("AOPC fields, trained − random", paired(f[att.fields], f["field_random"])),
             ("AOPC fields, trained − input-only", paired(f[att.fields], f["field_input"]))]
    tests += [(f"{kind.capitalize()} ρ, trained − input-only",
               paired(c[kind]["trained"], c[kind]["input"])) for kind in CORR_KINDS]
    if len(tests) != M_TESTS:
        raise RuntimeError(f"{len(tests)} tests per set, M_TESTS is {M_TESTS}")
    return tests


# ── render ────────────────────────────────────────────────────────────────────

def render_d4_new():
    """The figure for the current `d4_log`, its caption notes and the summary file. Returns
    the figure, or None after one waiting line."""
    return render(IG)


def render_d4_new_ixg():
    """D4_new_IxG: D4_new with trained-model IxG in place of trained-model IG, in a rerun root
    only (one line and nothing written under the main config). Files without the name suffix."""
    return render(IXG)


def panel_data(cfg, set_name: str, att: "Attribution", rows, field_rows,
               section: str | None = None) -> list[dict]:
    """Per set (rand, then `set_name`) the curve matrices, AOPCs, correlations, the small-change
    count and the column-3 bracket test, from the attribution's rows. A set member missing from
    either rows file is an error."""
    section = att.section if section is None else section
    curves_path, fields_path = PT.reference_curves_path(cfg), PT.reference_fields_path(cfg)
    n_rows, n_rows_f = att.rows_per_target(cfg)
    present = PT.present_targets(rows, n_rows, curves_path)
    present_f = PT.present_targets(field_rows, n_rows_f, fields_path)
    p_cfg = cfg["perturbation"]
    finite, finite_f = PT.finite_ks(p_cfg["ks"]), PT.finite_field_ks(p_cfg["field_ks"])
    by_key, by_key_f = index_rows(rows), index_rows(field_rows)

    panels = []
    for s in (TG.RANDOM, set_name):
        members = TG.targets_of_set(cfg, s)
        ids = [t.target_id for t in members]
        for have, path in ((present, curves_path), (present_f, fields_path)):
            missing = [tid for tid in ids if tid not in have]
            if missing:
                raise ValueError(f"{section}: {len(missing)} of {len(ids)} {_set_label(s)} "
                                 f"targets missing from {_rel(cfg, path)}: {', '.join(missing)}")
        p = dict(set=s, ids=ids)
        p["entries"] = curve_matrices(by_key, ids, att.entry_curves, finite, ENTRY_ALL,
                                      p_cfg["draws"])
        p["fields"] = curve_matrices(by_key_f, ids, att.field_curves, finite_f, FIELD_ALL,
                                     p_cfg["draws"])
        p["aopc_entries"] = {c: aopc(m) for c, m in p["entries"].items()}
        p["aopc_fields"] = {c: aopc(m) for c, m in p["fields"].items()}
        p["corr"] = panel_correlations(cfg, members, single_field_matrix(by_key_f, ids), att)
        p["small"] = int(np.sum(p["entries"][att.entries][:, -1] < PT.SMALL_CHANGE))
        p["bracket"] = bracket_test(p, att)
        panels.append(p)
    return panels


def render(att: "Attribution"):
    """The figure of `att` for the current `d4_log`, its caption notes and the summary file.
    Returns the figure, or None after one line (waiting, or not part of this config's run)."""
    cfg, o = figures.cfg, figures.opts
    if att.rerun_only and not cfg.is_rerun:
        print(f"{att.section}: rendered only in a rerun (m<N>) root")
        return None
    set_name = o["set"]
    if set_name not in cfg["active_sets"]:
        raise ValueError(f"{att.section}: set {set_name} is not in active_sets "
                         f"{cfg['active_sets']} of {cfg.source}")
    if _wait_for_files(cfg, set_name, att):
        return None

    rows, field_rows = att.rows(cfg)
    panels = panel_data(cfg, set_name, att, rows, field_rows)
    p_cfg = cfg["perturbation"]
    finite, finite_f = PT.finite_ks(p_cfg["ks"]), PT.finite_field_ks(p_cfg["field_ks"])
    ids = {tid for p in panels for tid in p["ids"]}
    devices = sorted({r["device"] for r in (*rows, *field_rows) if r["target_id"] in ids})

    import matplotlib.pyplot as plt  # noqa: PLC0415

    log = o["d4_log"] == "on"
    fig, masked = _draw(panels, finite, finite_f, log, att)
    name, sub = figures.stem(att.section), figures.subdir(att.section)
    figures.save_figure(fig, name, sub, suffix=att.suffix)
    P.write_caption_notes(name, _caption_notes(panels, set_name, devices, log, masked, att)
                          + att.closing(), sub, suffix=att.suffix)
    write_summary(cfg, panels, set_name, att)
    plt.close(fig)
    return fig


def summary_path(*, suffix: bool | None = None, att: "Attribution | None" = None):
    """`figures/perturbation/<section>_rand-<set>_summary<name_suffix>.txt`: the figure stem
    without its axes part (no name suffix for D4_new_IxG). Summary files never get a paper
    label."""
    att = IG if att is None else att
    suffix = att.suffix if suffix is None else suffix
    base = figures.stem(att.section).split("_xlog-", 1)[0]
    return (figures.figures_dir() / figures.subdir(att.section)
            / f"{figures.suffixed(base + '_summary', suffix=suffix)}.txt")


# ── figure ────────────────────────────────────────────────────────────────────

def _fmt2(v: float) -> str:
    """2 significant digits, never in exponent form for the values a change can take."""
    if not np.isfinite(v):
        return "n/a"
    return f"{v:.0f}" if abs(v) >= 100 else f"{float(f'{v:.2g}'):g}"


def _points(p: dict, n: int | None = None) -> str:
    n = len(p["ids"]) if n is None else n
    return f"| {n} {'random' if p['set'] == TG.RANDOM else 'worst'} points"


def corr_drawn(p: dict) -> int:
    """Column 3's n: targets with a finite Pearson ρ in at least one category."""
    c = p["corr"]["pearson"]
    return int(np.sum(np.isfinite(c["trained"]) | np.isfinite(c["input"])))


def _titles(panels, col_w) -> list[list[str]]:
    out = []
    for r, p in enumerate(panels):
        ns = (None, None, corr_drawn(p))
        out.append([P.letter_safe_title(f"{t} {_points(p, n)}", w, 3 * r + c)
                    for c, (t, n, w) in enumerate(zip(TITLES, ns, col_w))])
    return out


def _draw(panels, finite, finite_f, log: bool, att: "Attribution | None" = None):
    """The 2 × 3 figure, and {(set, condition): masked points} on the log y-scale.
    `fig.axes` holds row 1 (columns 1–3), then row 2."""
    import matplotlib.pyplot as plt  # noqa: PLC0415

    att = IG if att is None else att
    f3 = figures.builder()
    o = figures.opts
    fig_w, panel_h, tick_w = o["d4n_fig_w"], o["d4n_panel_h"], o["metric_ylab_w"]
    L = YLAB_W + tick_w
    gaps = (PANEL_GAP + tick_w, CORR_GAP + tick_w + YLAB_W)    # column 3 has its own y-label
    free = fig_w - L - R_PAD - sum(gaps)
    col_w = [free * r / sum(COL_RATIOS) for r in COL_RATIOS]
    col_x = [L, L + col_w[0] + gaps[0], L + col_w[0] + gaps[0] + col_w[1] + gaps[1]]

    titles = _titles(panels, col_w)
    line_h = f3.TITLE_FS / 72
    title_h = [line_h * (1.6 + TITLE_LINE * (max(t.count("\n") for t in row))) for row in titles]
    # column 3 grows upward by the bracket band; every title of a row sits on its baseline
    y_line, tick, hi = bracket_geometry(panel_h)
    band_h = (hi - 1.0) * panel_h / (1.0 - CORR_LO)
    centre_w = col_x[2] + col_w[2] - col_x[0]
    wrap = not key_fits(f3, centre_w, att)
    key_h = KEY_H + (KEY_LINE_H if wrap else 0.0)
    under = XTICKLAB_H + XLAB_H + KEY_PAD                       # a row's bottom to its key's top
    T, B = 0.04 + title_h[0] + band_h, under + key_h + BOTTOM_PAD
    row_gap = under + key_h + ROW_GAP + title_h[1] + band_h
    fig_h = T + 2 * panel_h + row_gap + B
    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="white", dpi=f3.DISPLAY_DPI)

    x_e = np.array(k_positions([*finite, PT.ALL]) if log else
                   [K0_X, *k_positions([*finite, PT.ALL])])
    x_f = np.array([*map(float, finite_f), float(PT.N_FIELDS)])
    x_f = x_f if log else np.concatenate([[FIELD_K0_X], x_f])
    lab_e = k_labels([*finite, PT.ALL]) if log else ["0", *k_labels([*finite, PT.ALL])]
    lab_f = [*map(str, finite_f), "all"] if log else ["0", *map(str, finite_f), "all"]

    masked = {}
    for r, p in enumerate(panels):
        y0 = (B + (1 - r) * (panel_h + row_gap)) / fig_h
        for c, (curves, m, aopcs, x, labels) in enumerate((
                (att.entry_curves, p["entries"], p["aopc_entries"], x_e, lab_e),
                (att.field_curves, p["fields"], p["aopc_fields"], x_f, lab_f))):
            ax = fig.add_axes([col_x[c] / fig_w, y0, col_w[c] / fig_w, panel_h / fig_h])
            masked.update(_draw_curves(ax, f3, p["set"], curves, m, aopcs, x, labels, log,
                                       col_w[c], panel_h, fields=(c == 1),
                                       key_order=att.key_order)[0])
            ax.set_title(titles[r][c], fontsize=f3.TITLE_FS, color=f3.TITLE_FC,
                         linespacing=TITLE_LINE, pad=3 + band_h * 72)
        ax = fig.add_axes([col_x[2] / fig_w, y0, col_w[2] / fig_w, (panel_h + band_h) / fig_h])
        _draw_corr(ax, f3, p["corr"]["pearson"], titles[r][2], hi, att.corr_categories)
        _draw_bracket(ax, f3, p["bracket"]["label"], y_line, tick)
        centre = (col_x[0] + col_x[2] + col_w[2]) / 2 / fig_w
        condition_key(fig, f3, centre, y0 - under / fig_h, median_band=True, wrap=wrap, att=att)
    _draw_letters(fig, band_h * 72)
    return fig, masked


def _draw_letters(fig, lift_pt: float) -> None:
    """`P.draw_letters` with the order given: `fig.axes` is created in reading order, but
    column 3's taller axes would sort first in `P.reading_order`. The curve panels' letters
    are lifted by the bracket band, onto the row's shared title line."""
    f3 = figures.builder()
    with f3.overrides(**P.LETTER_SETTINGS):
        for i, ax in enumerate(fig.axes):
            if f3.panel_letter(ax, i) != 1:
                raise RuntimeError("panel_letter drew no letter")
            t = ax.texts[-1]
            t.set_gid("panel_letter")
            if i % 3 != 2:
                x, y = t.xyann
                t.xyann = (x, y + lift_pt)


def bracket_test(p: dict, att: "Attribution | None" = None) -> dict:
    """The summary's own paired test drawn as column 3's bracket (`panel_tests`, so p_adj is
    Bonferroni over the set's M_TESTS), with its star label."""
    t = dict(panel_tests(p, att))[BRACKET_TEST]
    return dict(t, label=stars(t["p_adj"]))


def bracket_geometry(panel_h: float) -> tuple[float, float, float]:
    """(bracket line y, end-tick length, column-3 upper y-limit) in ρ units. The line's offset
    above 1 and the tick keep their height in inches in the D2 combined figure (its default
    range [METRIC_AXIS_LO, 1] over d2_metric_h); the label room is D2's `_bracket_ylim_hi`
    band, both rescaled to [CORR_LO, 1] over `panel_h`. Rounded up to 0.01."""
    d2 = figures.opts["d2_metric_h"] / (1.0 - P.METRIC_AXIS_LO)   # inches per unit, D2
    scale = d2 / (panel_h / (1.0 - CORR_LO))                       # D2 units → ρ units
    y_line = 1.0 + (BRACKET_Y - 1.0) * scale
    label = _bracket_ylim_hi(CORR_LO, panel_h) - BRACKET_Y
    return y_line, BRACKET_TICK * scale, math.ceil(round((y_line + label) * 100, 9)) / 100


def _draw_bracket(ax, f3, label: str, y: float, tick: float) -> None:
    """D2's bracket (`sec_d2_d3._draw_bracket`) over column 3's two categories: thin black
    line at `y` with downward end ticks, star label centred above in the tick-label size."""
    x0, x1 = 0, len(CORR_CATEGORIES) - 1
    ax.plot([x0, x0, x1, x1], [y - tick, y, y, y - tick], color="black", linewidth=BRACKET_LW,
            solid_capstyle="butt", zorder=6, gid="bracket")
    ax.annotate(label, ((x0 + x1) / 2, y), xytext=(0, BRACKET_PAD), textcoords="offset points",
                ha="center", va="bottom", fontsize=f3.TICKNUM_FS, color="black", zorder=6,
                gid="bracket_label")


def _draw_curves(ax, f3, set_name, curves, m, aopcs, x, labels, log, pw, ph, fields: bool,
                 key_order: tuple | None = None, headroom: bool = True):
    """One curve panel: per condition the median line and 25–75 % band, k = 0 at 0 on the
    linear y-axis; a legend with each condition's median AOPC over the panel's targets.
    Returns (masked points, {condition: (median, p25, p75) as drawn}). With `headroom=False`
    the y-limits are left to the caller (`fit_shared_headroom`)."""
    masked = {}
    stats = {}
    for cond, label, colour, ls, alpha in curves:
        med, lo, hi = curve_stats(m[cond])
        if not log:
            # k = 0: nothing removed, so the change is 0 by definition; drawn, not computed
            med, lo, hi = (np.concatenate([[0.0], a]) for a in (med, lo, hi))
        else:
            bad = (med <= 0) | (lo <= 0) | (hi <= 0)
            masked[(set_name, cond)] = int(np.sum(bad))
            for a in (med, lo, hi):
                a[bad] = np.nan
        stats[cond] = (med, lo, hi)
        ax.fill_between(x, lo, hi, color=colour, alpha=alpha, linewidth=0, zorder=2)
        ax.plot(x, med, color=colour, linestyle=ls, linewidth=.8, marker="o", markersize=1.6,
                label=f"AOPC {_fmt2(float(np.median(aopcs[cond])))}σ", zorder=3, gid=cond)
    xlim = (x[0] / X_MARGIN, x[-1] * X_MARGIN)
    _style_axis(ax, f3, x, labels, xlim, ylabel=not fields)
    if fields:
        ax.set_xlabel(FIELD_XLABEL, fontsize=f3.AXLAB_FS, color=f3.AXLAB_FC, labelpad=2)
    else:
        ax.set_ylabel(CURVE_YLABEL, fontsize=f3.AXLAB_FS, color=f3.AXLAB_FC, labelpad=2)
    if not log:
        _draw_break(ax, np.sqrt(x[0] * x[1]), xlim, pw, ph)
    compact_legend(ax, f3, key_order)
    if headroom:
        fit_headroom(ax, x, stats, log)
    return masked, stats


def style_legend(leg, f3) -> None:
    for t in (*leg.get_texts(), leg.get_title()):
        t.set_color(f3.LEGEND_FC)
    fr = leg.get_frame()
    fr.set_facecolor(f3.PANEL_BG); fr.set_edgecolor(f3.LEGEND_BORDER); fr.set_linewidth(.5)


def compact_legend(ax, f3, key_order: tuple | None = None):
    """The panel's legend: line handle and "AOPC <value>σ" per condition, in `key_order`
    (default KEY_ORDER), no title. The condition names are in the row's key (`condition_key`)."""
    order = KEY_ORDER if key_order is None else key_order
    handles = sorted((ln for ln in ax.get_lines() if ln.get_gid() in order),
                     key=lambda ln: order.index(ln.get_gid()))
    leg = ax.legend(handles=handles, loc="upper left", fontsize=f3.LEGEND_FS, frameon=True,
                    fancybox=True, handlelength=2.4, borderaxespad=.3, borderpad=.35,
                    labelspacing=.25)
    style_legend(leg, f3)
    return leg


def _key_handles(f3, median_band: bool, att: "Attribution | None" = None,
                 trained_label: str | None = None) -> tuple[list, list]:
    """(the 3 condition handles in the key order, the 2 neutral style handles or none).
    `trained_label` replaces the trained condition's label (D4_new_IG-IxG's key)."""
    from matplotlib.lines import Line2D  # noqa: PLC0415
    from matplotlib.patches import Patch  # noqa: PLC0415

    att = IG if att is None else att
    curves = sorted(att.field_curves, key=lambda c: att.key_order.index(c[0]))
    conds = [Line2D([], [], color=colour, linestyle=ls, linewidth=.8, marker="o", markersize=1.6,
                    label=trained_label if trained_label is not None and cond == att.fields
                    else label) for cond, label, colour, ls, _ in curves]
    style = [Line2D([], [], color=f3.UI_TXT, linestyle="-", linewidth=.8, label=MEDIAN_KEY),
             Patch(facecolor=f3.PALETTE["ui"]["textDim"], alpha=BAND_KEY_ALPHA,
                   edgecolor="none", label=BAND_KEY)] if median_band else []
    return conds, style


def _key_legend(fig, f3, handles, x_centre, y_top, title):
    return fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(x_centre, y_top),
                      ncol=len(handles), fontsize=f3.LEGEND_FS, frameon=False, title=title,
                      title_fontsize=f3.LEGEND_FS, handlelength=2.4, borderaxespad=0,
                      borderpad=0, columnspacing=1.2)


def key_fits(f3, width_in: float, att: "Attribution | None" = None,
             trained_label: str | None = None) -> bool:
    """True if the key with all 5 entries fits on one line within `width_in` inches."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: PLC0415
    from matplotlib.figure import Figure  # noqa: PLC0415

    fig = Figure(figsize=(2 * width_in, 1), dpi=72)
    leg = _key_legend(fig, f3, sum(_key_handles(f3, True, att, trained_label), []), .5, 1,
                      KEY_TITLE)
    return leg.get_window_extent(FigureCanvasAgg(fig).get_renderer()).width / 72 <= width_in


def condition_key(fig, f3, x_centre: float, y_top: float, median_band: bool = False,
                  wrap: bool = False, att: "Attribution | None" = None,
                  trained_label: str | None = None):
    """A frameless condition key centred at `x_centre` with its top at `y_top` (figure
    fraction): KEY_TITLE over the 3 conditions, in KEY_ORDER, with their line styles. With
    `median_band`, the two neutral style entries follow (MEDIAN_KEY, BAND_KEY); with `wrap`
    they go in a second, untitled legend (gid "condition_key_style") right under the first.
    `trained_label` replaces the trained condition's label. Returns the first legend."""
    conds, style = _key_handles(f3, median_band, att, trained_label)
    leg = _key_legend(fig, f3, conds + ([] if wrap else style), x_centre, y_top, KEY_TITLE)
    leg.set_gid("condition_key")
    style_legend(leg, f3)
    if wrap and style:
        kb = leg.get_window_extent(fig.canvas.get_renderer()).transformed(
            fig.transFigure.inverted())
        second = _key_legend(fig, f3, style, x_centre, kb.y0, None)
        second.set_gid("condition_key_style")
        style_legend(second, f3)
    return leg


def _set_ylim(ax, stats: dict, log: bool, headroom: float) -> None:
    """The panel's own y-limits from its lines and bands, with `headroom` above the highest:
    a fraction of the range on a linear axis (bottom 0), of the decades shown × .75 on a log
    axis (as D4's legend panel)."""
    drawn = np.concatenate([np.ravel(s) for s in stats.values()])
    top = np.nanmax(drawn)
    if log:
        ax.set_yscale("log")
        bottom = np.nanmin(drawn[drawn > 0]) / 1.5
        ax.set_ylim(bottom, top * (top / bottom) ** (headroom * .75))
    else:
        ax.set_ylim(0, top * (1 + headroom))


def _drawn_px(ax, x, stats: dict) -> np.ndarray:
    """Display coordinates of every marker, and samples along every line and band-edge
    segment between finite points, of the panel's curves."""
    out = []
    t = np.linspace(0, 1, SEGMENT_SAMPLES)[:, None]
    for arrays in stats.values():
        for y in arrays:
            pts = np.column_stack([x, y])
            px = ax.transData.transform(pts[np.isfinite(pts).all(axis=1)])
            ok = np.isfinite(y)
            out.append(px)
            for i in range(len(y) - 1):
                if ok[i] and ok[i + 1]:
                    a, b = ax.transData.transform([(x[i], y[i]), (x[i + 1], y[i + 1])])
                    out.append(a + t * (b - a))
    return np.concatenate(out)


def legend_clear(ax, leg, pts_px) -> bool:
    """True if no point of `pts_px` (display coordinates) lies in the legend's box, CLEAR_PX
    widened."""
    b = leg.get_window_extent(ax.figure.canvas.get_renderer())
    return not np.any((pts_px[:, 0] > b.x0 - CLEAR_PX) & (pts_px[:, 0] < b.x1 + CLEAR_PX)
                      & (pts_px[:, 1] > b.y0 - CLEAR_PX) & (pts_px[:, 1] < b.y1 + CLEAR_PX))


def fit_headroom(ax, x, stats: dict, log: bool) -> float:
    """Raise the panel's top y-limit from MIN_HEADROOM in HEADROOM_STEP steps until its legend
    is clear of every marker, line and band edge; returns the headroom used. An error if it is
    not clear at D4's LEGEND_HEADROOM."""
    return fit_shared_headroom([(ax, x, stats)], log)


def fit_shared_headroom(group: list[tuple], log: bool) -> float:
    """`fit_headroom` for panels that share one y-range: every (ax, x, stats) of `group` gets
    the y-limits of the union of their drawn values, and the headroom rises until each panel's
    legend is clear of its own data. An error if one is not clear at D4's LEGEND_HEADROOM."""
    union = {(i, k): v for i, (_, _, stats) in enumerate(group) for k, v in stats.items()}
    h = MIN_HEADROOM
    while True:
        for ax, _, _ in group:
            _set_ylim(ax, union, log, h)
        blocked = [ax for ax, x, stats in group
                   if not legend_clear(ax, ax.get_legend(), _drawn_px(ax, x, stats))]
        if not blocked:
            return h
        if h >= LEGEND_HEADROOM - 1e-9:
            raise RuntimeError(f"{blocked[0].get_title()!r}: the legend still covers the data "
                               f"at headroom {LEGEND_HEADROOM}")
        h = min(h + HEADROOM_STEP, LEGEND_HEADROOM)


def _draw_corr(ax, f3, values: dict, title: str, hi: float = 1.0,
               categories: tuple | None = None, lo: float = CORR_LO,
               ticks: tuple = CORR_TICKS) -> None:
    """Column 3: per category one dot per target (NaN left out) and a box plot over the
    dots; ticks −1 … 1 with a dashed line at 0, the axis running from `lo` up to `hi` (the
    bracket's room, `_draw_bracket`). `categories` defaults to CORR_CATEGORIES (IG); `lo` and
    `ticks` to CORR_LO and CORR_TICKS (D4_new_IG-IxG's row 3 starts higher)."""
    categories = CORR_CATEGORIES if categories is None else categories
    nt = len(next(iter(values.values())))
    offsets = np.linspace(-JITTER, JITTER, nt) if nt > 1 else np.zeros(1)
    black = dict(color="black", linewidth=BOX_LW)
    for i, (key, _, colour) in enumerate(categories):
        v = values[key]
        keep = np.isfinite(v)
        if keep.any():
            ax.boxplot([v[keep]], positions=[i], widths=BOX_W, showfliers=False,
                       patch_artist=True, zorder=2, manage_ticks=False,
                       boxprops=dict(facecolor="none", edgecolor="black", linewidth=BOX_LW),
                       whiskerprops=black, capprops=black, medianprops=black)
        ax.scatter((i + offsets)[keep], v[keep], s=3.5, color=colour, alpha=DOT_ALPHA,
                   linewidths=0, zorder=4, gid=f"corr_{key}")
    ax.set_xticks(np.arange(len(categories)))
    ax.set_xticklabels([lab for _, lab, _ in categories])
    ax.set_xlim(-CORR_XPAD, len(categories) - 1 + CORR_XPAD)
    P.style_metric_axis(ax, (lo, 1.0, False), CORR_YLABEL)
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"{t:g}" for t in ticks])
    ax.set_ylim(lo, hi)
    ax.set_title(title, fontsize=f3.TITLE_FS, color=f3.TITLE_FC, linespacing=TITLE_LINE, pad=3)


# ── caption notes ─────────────────────────────────────────────────────────────

# Sentences shared word for word by D4_new's and D4_new_IG-IxG's caption notes
NOTE_MEET = ("At k = all every condition removes the same set, so the curves meet there by "
             "construction. The meeting is not a result.")
NOTE_K0 = ("At k = 0 nothing is removed, so the change is 0 by definition: the point is drawn, "
           "not computed. The x-axes are logarithmic; k = 0 cannot sit on a log axis and is "
           "drawn separately, left of the axis break.")
NOTE_OOD = ("Removing a whole field sets it to its mean everywhere, an input even further from "
            "the training distribution than single entries (Hooker et al. 2019); zeroing single "
            "entries is already out of distribution, the standard objection to deletion tests.")
NOTE_NOT_ERROR = ("The change measures the prediction, not its error against the truth: "
                  "removing important inputs can lower the error by chance.")

def _caption_notes(panels, set_name, devices, log, masked,
                   att: "Attribution | None" = None) -> list[str]:
    att = IG if att is None else att
    m, ixg = att.method, att.method != "IG"

    def lab(p):
        return _set_label(p["set"])

    nan_parts = []
    for p in panels:
        c = p["corr"]["pearson"]
        n_t, n_i = (int(np.sum(np.isfinite(c[k]))) for k in ("trained", "input"))
        nan_parts.append(f"{lab(p)}: {len(p['ids']) - n_t} trained, {len(p['ids']) - n_i} "
                         f"input-only of {len(p['ids'])}"
                         + (f" (drawn: {n_t} trained, {n_i} input-only)" if n_t != n_i else ""))
    small = "; ".join(f"{lab(p)}: {p['small']} of {len(p['ids'])}" for p in panels)
    notes = [
        "Deletion test (Bommer et al. 2024; Wickstrøm et al. 2024) and faithfulness "
        "correlation (Bhatt et al. 2020; Bommer et al. 2024). Every number is the change "
        "|f(x) − f(x′)| in the trained model's prediction at the target, in normalized units "
        "(σ of the target variable). 'Remove' = set to the baseline, 0 in normalized space, "
        "i.e. the per-feature training mean (the IG baseline"
        + (", also IxG's: x − baseline = X" if ixg else "") + "); forcing and static features "
        "are never touched.",
        *([IXG_DEFINITION,
           "The reference conditions (random entries, random field orders, the input-magnitude "
           "orders, 'all' and the 166 single-field changes) do not depend on the attribution: "
           "they are D4_new's numbers, read from per_target_curves.csv, per_target_fields.csv "
           "and input_curves.csv, and shared with D4_new. Only the trained-model IxG curves "
           "and correlations are IxG's own (Step 7d, ixg_curves.csv and ixg_fields.csv)."]
          if ixg else []),
        "The target's own component at the target node at t−6h (the identity entry) is never "
        "removed, in any condition; when its field is removed, it keeps its value. 'All' "
        "removes every other entry.",
        f"Column 1, deletion of single entries: the top-k input entries by |trained {m}|, by "
        "input magnitude (|x|; Step 7e, input_curves.csv), or k random entries (3 draws, "
        "averaged per target before the median); "
        + ("random entries: D4's data; trained IxG: Step 7d (ixg_curves.csv). " if ixg
           else "D4's data. ") +
        "Column 2, deletion of whole fields: a field is one row of the 166-row ranking (one "
        "component at one input step, all nodes); fields removed cumulatively in the order of "
        f"the trained {m} field shares, of the input magnitude shares (|x|), or at random "
        "(3 orders, averaged per target before the median). Line: median over the panel's "
        "targets; band: 25th to 75th percentile.",
        NOTE_MEET,
        *([] if log else [NOTE_K0]),
        *(["The x-axes are logarithmic."] if log else []),
        "The key below each row names the conditions (top-k removed, ranked by trained model "
        f"{m}, by input magnitude, or at random), then two style entries: every curve is a "
        "median over the panel's targets (the line style only tells the conditions apart), "
        "and its band is the 25th to 75th percentile over targets. Each curve panel's legend gives, in the key's "
        "order, per condition, the median over the panel's targets of each target's "
        "AOPC, the mean change over the finite k (single entries: k = 5 … 500,000; fields: "
        "k = 1 … 100; k = 0 and 'all' left out). With log-spaced k this is the area under the "
        "curve as drawn on the log x-axis. The spread, the paired differences and the "
        f"Wilcoxon tests are in the summary file {summary_path(att=att).name}.",
        "Column 3, faithfulness correlation: each of the 166 fields is removed alone, and the "
        "166 changes are correlated (Pearson ρ, one dot per target, box over the dots) with "
        f"the field shares of |trained {m}| or of |x| (input-only control). Absolute values on "
        "both sides, unlike Bhatt et al. 2020, who use signed attributions and signed "
        "changes: the paper reads the absolute ranking.",
        _bracket_note(panels, att),
        ("The field shares in columns 2–3 exclude the identity entry and are renormalised over "
         "the rest, so they can differ from the full-grid IxG shares with the identity entry "
         "kept (rankings_ixg.npz), strongly for a target whose own row is dominated by the "
         "identity entry." if ixg else
         "The field shares in columns 2–3 exclude the identity entry and are renormalised over "
         "the rest, so they can differ from those in Fig. 3, strongly for a target whose own "
         "row is dominated by the identity entry."),
        ("The input-only correlation is a weak contrast: input magnitude is not an explanation "
         "of the model. The medians of both categories are in the summary file." if ixg else
         "The input-only correlation is a weak contrast: input magnitude is not an explanation "
         "of the model. It is positive, but well below that of trained IG in every set."),
        "Targets without a correlation (all 166 changes equal, or constant shares), left out "
        f"of column 3: {'; '.join(nan_parts)}.",
        "Each panel has its own y-axis: the panels are read for the trend of each condition, "
        "not compared in absolute size.",
        NOTE_OOD,
        f"Targets whose single-entry change at k = all is < {PT.SMALL_CHANGE}σ (kept, not "
        f"excluded), counted from the 'all' rows of per_target_curves.csv: {small}.",
        NOTE_NOT_ERROR,
        "Targets: " + "; ".join(f"{lab(p)}: {len(p['ids'])}" for p in panels) + ", every member "
        f"of the set. Set: {set_name}. Device: {', '.join(devices)} (from the curves files). "
        f"y-axis of columns 1–2: {'log' if log else 'linear'} scale; column 3 linear, [−1, 1].",
    ]
    hidden = {k: v for k, v in masked.items() if v}
    if hidden:
        notes.append("Log scale: points with a median or percentile ≤ 0 are not drawn: "
                     + "; ".join(f"{_set_label(s)} {c}: {v}" for (s, c), v in hidden.items()) + ".")
    return notes


def _bracket_note(panels, att: "Attribution | None" = None) -> str:
    m = (IG if att is None else att).method
    thr = ", ".join(f"{lab} ≤ {t:g}" for t, lab in reversed(STARS))
    per_set = "; ".join(
        f"{_set_label(p['set'])}: n {p['bracket']['n']}, p {_p(p['bracket']['p'])}, p_adj "
        f"{_p(p['bracket']['p_adj'])} ({p['bracket']['label']})" for p in panels)
    return ("Column 3, bracket: two-sided Wilcoxon signed-rank test of the Pearson ρ of trained "
            f"{m} against that of the input-only control, paired by target (targets where both "
            f"are finite), Bonferroni-corrected over the m = {M_TESTS} paired tests of each set "
            f"in the summary file (the same test and p_adj as there): {per_set}. Stars: ns > 0.05, "
            f"{thr}; n/a when p is undefined.")


# ── D4_new_IG-IxG (task 40) ───────────────────────────────────────────────────

IGX_SECTION = figures.D4N_IG_IXG
IGX_FIG_W = 6.5                  # figure width, inches (task 40: see below)
IGX_MIN_W, IGX_MAX_W = 5.5, 7.0  # the paper width, and the most the design allows
IGX_HEADER_W = 0.14              # the rotated row headers' gutter, left of column 1's y-label
IGX_KEY_TRAINED = "trained model attribution (row 1: IG, row 2: IxG)"
IGX_CURVE_SCALE = 0.92           # rows 1–2 axes height = d4n_panel_h × this (task 43)
IGX_CORR_LO = -0.5               # row 3's lower y-limit, unless a dot lies below it (task 43)
IGX_CORR_TICK = 0.5              # row 3's y tick step


def render_d4_new_ig_ixg():
    """D4_new_IG-IxG: D4_new (IG) and D4_new_IxG (IxG) in one 3 × 4 figure, rand on the left
    half, `set` on the right; IG deletion in row 1, IxG deletion in row 2, the four
    faithfulness-correlation panels in row 3. Rerun roots only (one line and nothing written
    under the main config), with the name suffix. A linear y-axis only: `d4_log` is ignored.
    No summary file: the numbers are those of D4_new's and D4_new_IxG's. Returns the figure,
    or None after one line."""
    cfg, o = figures.cfg, figures.opts
    if not cfg.is_rerun:
        print(f"{IGX_SECTION}: rendered only in a rerun (m<N>) root")
        return None
    set_name = o["set"]
    if set_name not in cfg["active_sets"]:
        raise ValueError(f"{IGX_SECTION}: set {set_name} is not in active_sets "
                         f"{cfg['active_sets']} of {cfg.source}")
    sources = list(dict.fromkeys((*IG.sources(cfg), *IXG.sources(cfg))))
    if _wait_for_files(cfg, set_name, IG, section=IGX_SECTION, sources=sources):
        return None

    data, devices = {}, set()
    for att in (IG, IXG):
        rows, field_rows = att.rows(cfg)
        data[att.method] = panel_data(cfg, set_name, att, rows, field_rows, section=IGX_SECTION)
        ids = {tid for p in data[att.method] for tid in p["ids"]}
        devices |= {r["device"] for r in (*rows, *field_rows) if r["target_id"] in ids}
    p_cfg = cfg["perturbation"]
    finite, finite_f = PT.finite_ks(p_cfg["ks"]), PT.finite_field_ks(p_cfg["field_ks"])

    import matplotlib.pyplot as plt  # noqa: PLC0415

    fig = _draw_ig_ixg(data["IG"], data["IxG"], finite, finite_f)
    name, sub = figures.stem(IGX_SECTION), figures.subdir(IGX_SECTION)
    figures.save_figure(fig, name, sub)
    P.write_caption_notes(name, _ig_ixg_caption_notes(data["IG"], data["IxG"], set_name,
                                                      sorted(devices)), sub)
    plt.close(fig)
    return fig


def _minus(v: float) -> str:
    """`v` in `g` format with a typographic minus, as the notes write ρ limits."""
    return f"{v:g}".replace("-", "−")


def _half_title(p: dict) -> str:
    """"50 random points" / "50 worst points", with the set's real n."""
    return _points(p).removeprefix("| ")


def ig_ixg_corr_lo(ig, ixg) -> float:
    """Row 3's lower y-limit, the same for its four panels: IGX_CORR_LO, or the lowest drawn
    dot rounded down to 0.1 when one lies below it."""
    dots = np.concatenate([np.ravel(p["corr"]["pearson"][key]) for att, panels in
                           ((IG, ig), (IXG, ixg)) for p in panels
                           for key, _, _ in att.corr_categories])
    dots = dots[np.isfinite(dots)]
    low = float(dots.min()) if dots.size else IGX_CORR_LO
    return IGX_CORR_LO if low >= IGX_CORR_LO else math.floor(round(low * 10, 9)) / 10


def ig_ixg_corr_ticks(lo: float) -> tuple:
    """Row 3's y ticks: the multiples of IGX_CORR_TICK in [lo, 1]."""
    first = math.ceil(round(lo / IGX_CORR_TICK, 9))
    return tuple(i * IGX_CORR_TICK for i in range(first, int(round(1 / IGX_CORR_TICK)) + 1))


def _draw_ig_ixg(ig, ixg, finite, finite_f):
    """The 3 × 4 figure. `ig` and `ixg` are `panel_data` of IG and IxG (rand, then `set`).
    `fig.axes` holds row 1 (IG: rand entries, rand fields, set entries, set fields), row 2
    (the same for IxG), then row 3 (rand IG, rand IxG, set IG, set IxG correlation).
    Rows 1–2 are IGX_CURVE_SCALE × d4n_panel_h high; row 3 keeps D4_new's ρ per inch
    (d4n_panel_h over [CORR_LO, 1]) and its bracket band, from `ig_ixg_corr_lo` up."""
    import matplotlib.pyplot as plt  # noqa: PLC0415

    from .sec_completeness import _shift_colliding_letters  # noqa: PLC0415
    from .sec_d2_d3 import ROW_HEADER_FS_UP, ROW_HEADERS  # noqa: PLC0415
    from .sec_d4_new_laura import SUPER_FS_UP, SUPER_H, UNLABELLED_FIELD_KS  # noqa: PLC0415

    fig_w = IGX_FIG_W
    if not IGX_MIN_W <= fig_w <= IGX_MAX_W:
        raise ValueError(f"{IGX_SECTION}: width {fig_w} in outside [{IGX_MIN_W}, {IGX_MAX_W}]")
    f3 = figures.builder()
    o = figures.opts
    panel_h, tick_w = o["d4n_panel_h"], o["metric_ylab_w"]
    curve_h = panel_h * IGX_CURVE_SCALE
    corr_lo = ig_ixg_corr_lo(ig, ixg)
    L = IGX_HEADER_W + YLAB_W + tick_w
    # entries → fields: the fields panel's tick gutter; fields → the next half's entries: its
    # tick gutter and y-label
    gaps = (PANEL_GAP + tick_w, PANEL_GAP + tick_w + YLAB_W, PANEL_GAP + tick_w)
    col_w = (fig_w - L - R_PAD - sum(gaps)) / 4
    col_x = [L + c * col_w + sum(gaps[:c]) for c in range(4)]
    span_w = col_x[3] + col_w - col_x[0]

    rows = ((IG, ig), (IXG, ixg))
    titles = [[P.letter_safe_title(TITLES[c % 2], col_w, 4 * r + c) for c in range(4)]
              for r in range(2)]
    # one line each; a colliding letter moves left (`_shift_colliding_letters`)
    titles.append([f"{TITLES[2]} | {att.method}" for _ in range(2) for att, _ in rows])
    line_h = f3.TITLE_FS / 72
    title_h = [line_h * (1.6 + TITLE_LINE * max(t.count("\n") for t in row)) for row in titles]
    y_line, tick, hi = bracket_geometry(panel_h)
    band_h = (hi - 1.0) * panel_h / (1.0 - CORR_LO)
    corr_h = (1.0 - corr_lo) * panel_h / (1.0 - CORR_LO)       # row 3 below the band
    wrap = not key_fits(f3, span_w, IG, IGX_KEY_TRAINED)
    key_h = KEY_H + (KEY_LINE_H if wrap else 0.0)
    under = XTICKLAB_H + XLAB_H + KEY_PAD                       # row 2's bottom to the key's top
    T = 0.04 + SUPER_H + title_h[0]
    gap12 = XTICKLAB_H + XLAB_H + ROW_GAP + title_h[1]
    gap23 = under + key_h + ROW_GAP + title_h[2] + band_h
    B = XTICKLAB_H + BOTTOM_PAD
    fig_h = T + 2 * curve_h + corr_h + gap12 + gap23 + B
    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="white", dpi=f3.DISPLAY_DPI)
    y_rows = [(fig_h - T - curve_h) / fig_h, (fig_h - T - 2 * curve_h - gap12) / fig_h, B / fig_h]

    x_e = np.array([K0_X, *k_positions([*finite, PT.ALL])])
    x_f = np.array([FIELD_K0_X, *map(float, finite_f), float(PT.N_FIELDS)])
    lab_e = ["0", *k_labels([*finite, PT.ALL])]
    lab_f = ["0", *("" if str(k) in UNLABELLED_FIELD_KS else str(k) for k in finite_f), "all"]

    shared = [[] for _ in range(4)]                             # per column: (ax, x, stats)
    for r, (att, panels) in enumerate(rows):
        for h, p in enumerate(panels):
            for j, (curves, m, aopcs, x, labels) in enumerate((
                    (att.entry_curves, p["entries"], p["aopc_entries"], x_e, lab_e),
                    (att.field_curves, p["fields"], p["aopc_fields"], x_f, lab_f))):
                c = 2 * h + j
                ax = fig.add_axes([col_x[c] / fig_w, y_rows[r], col_w / fig_w, curve_h / fig_h])
                _, stats = _draw_curves(ax, f3, p["set"], curves, m, aopcs, x, labels, False,
                                        col_w, curve_h, fields=(j == 1),
                                        key_order=att.key_order, headroom=False)
                ax.set_title(titles[r][c], fontsize=f3.TITLE_FS, color=f3.TITLE_FC,
                             linespacing=TITLE_LINE, pad=3)
                shared[c].append((ax, x, stats))
        fig.text(IGX_HEADER_W / 2 / fig_w, y_rows[r] + curve_h / 2 / fig_h, ROW_HEADERS[r],
                 rotation=90, ha="center", va="center", fontsize=f3.TITLE_FS + ROW_HEADER_FS_UP,
                 fontweight="bold", color=f3.TITLE_FC, gid="row_header")
    for group in shared:
        fit_shared_headroom(group, False)

    for h in range(2):
        for j, (att, panels) in enumerate(rows):
            c = 2 * h + j
            ax = fig.add_axes([col_x[c] / fig_w, y_rows[2], col_w / fig_w,
                               (corr_h + band_h) / fig_h])
            _draw_corr(ax, f3, panels[h]["corr"]["pearson"], titles[2][c], hi,
                       att.corr_categories, lo=corr_lo, ticks=ig_ixg_corr_ticks(corr_lo))
            _draw_bracket(ax, f3, panels[h]["bracket"]["label"], y_line, tick)
            if j:                                               # the half's first panel has them
                ax.set_ylabel("")
                ax.tick_params(axis="y", labelleft=False)

    centre = (col_x[0] + span_w / 2) / fig_w
    condition_key(fig, f3, centre, y_rows[1] - under / fig_h, median_band=True, wrap=wrap,
                  att=IG, trained_label=IGX_KEY_TRAINED)
    top = 1 - 0.04 / fig_h
    for h, p in enumerate(ig):
        fig.text((col_x[2 * h] + col_x[2 * h + 1] + col_w) / 2 / fig_w, top, _half_title(p),
                 ha="center", va="top", fontsize=f3.TITLE_FS + SUPER_FS_UP, fontweight="bold",
                 color=f3.TITLE_FC, gid="half_title")
    letters = P.draw_letters(fig, fig.axes)
    _shift_colliding_letters(letters[8:], titles[2], [col_w] * 4)
    return fig


def _ig_ixg_caption_notes(ig, ixg, set_name, devices) -> list[str]:
    """D4_new's and D4_new_IxG's notes that apply to the merged figure, each once, then the
    two step-count lines."""
    lab = _set_label
    halves = [f"{_half_title(p)} ({lab(p['set'])})" for p in ig]
    thr = ", ".join(f"{s} ≤ {t:g}" for t, s in reversed(STARS))
    brackets, corr_n = [], []
    for att, panels in ((IG, ig), (IXG, ixg)):
        for p in panels:
            b = p["bracket"]
            brackets.append(f"{lab(p['set'])} {att.method}: n {b['n']}, p {_p(b['p'])}, p_adj "
                            f"{_p(b['p_adj'])} ({b['label']})")
            c = p["corr"]["pearson"]
            n_t, n_i = (int(np.sum(np.isfinite(c[k]))) for k in ("trained", "input"))
            corr_n.append(f"{lab(p['set'])} {att.method}: drawn {corr_drawn(p)} of "
                          f"{len(p['ids'])}; no correlation: {len(p['ids']) - n_t} trained "
                          f"{att.method}, {len(p['ids']) - n_i} input-only")
    small = "; ".join(f"{lab(p['set'])}: {p['small']} of {len(p['ids'])}" for p in ig)
    summaries = f"{summary_path(att=IG).name} (IG) and {summary_path(att=IXG).name} (IxG)"
    lo = ig_ixg_corr_lo(ig, ixg)
    corr_range = f"[{_minus(lo)}, 1]"
    low_note = [] if lo == IGX_CORR_LO else [
        f"Row 3's y-axis starts at {_minus(lo)} instead of {_minus(IGX_CORR_LO)}: the lowest dot "
        "of the four row-3 panels lies below it, so the limit is that dot rounded down to 0.1, "
        "the same for all four panels."]
    return [
        f"Layout: left half {halves[0]}, right half {halves[1]}. Row 1 (a)–(d): Integrated "
        f"Gradients (IG) at m = {figures.cfg['ig']['steps']}, as D4_new columns 1–2; row 2 "
        "(e)–(h): Input × Gradient (IxG), as D4_new_IxG columns 1–2; in each half deletion of "
        "single entries, then of whole fields. Row 3 (i)–(l): faithfulness correlation, in each "
        "half IG then IxG, as column 3 of D4_new and D4_new_IxG.",
        "Deletion test (Bommer et al. 2024; Wickstrøm et al. 2024) and faithfulness "
        "correlation (Bhatt et al. 2020; Bommer et al. 2024). Every number is the change "
        "|f(x) − f(x′)| in the trained model's prediction at the target, in normalized units "
        "(σ of the target variable). 'Remove' = set to the baseline, 0 in normalized space, "
        "i.e. the per-feature training mean (the IG baseline, also IxG's: x − baseline = X); "
        "forcing and static features are never touched.",
        IXG_DEFINITION,
        "The reference conditions (random entries, random field orders, the input-magnitude "
        "orders, 'all' and the 166 single-field changes) do not depend on the attribution: rows "
        "1 and 2 draw the same numbers for them (D4_new's, read from per_target_curves.csv, "
        "per_target_fields.csv and input_curves.csv), and row 3's input-only strips are the same in the IG and IxG "
        "panels of a half. Only the trained-model curves and correlations differ: IG at m = "
        f"{figures.cfg['ig']['steps']} (ranked_curves.csv, ranked_fields.csv) in row 1, IxG "
        "(Step 7d, ixg_curves.csv and ixg_fields.csv) in row 2.",
        "The target's own component at the target node at t−6h (the identity entry) is never "
        "removed, in any condition; when its field is removed, it keeps its value. 'All' "
        "removes every other entry.",
        "Deletion of single entries: the top-k input entries by |trained IG| (row 1) or "
        "|trained IxG| (row 2), by input magnitude (|x|; Step 7e, input_curves.csv), or k "
        "random entries (3 draws, averaged per target before the median). Deletion of whole fields: a field is one row of the 166-row ranking (one "
        "component at one input step, all nodes); fields removed cumulatively in the order of "
        "the trained IG (row 1) or IxG (row 2) field shares, of the input magnitude shares "
        "(|x|), or at random (3 orders, averaged per target before the median). Line: median "
        "over the panel's targets; band: 25th to 75th percentile.",
        NOTE_MEET,
        NOTE_K0,
        "The key below row 2 names the conditions (top-k removed, ranked by the trained-model "
        "attribution, IG in row 1 and IxG in row 2, by input magnitude, or at random), then two "
        "style entries: every curve is a median over the panel's targets (the line style only "
        "tells the conditions apart), and its band is the 25th to 75th percentile over targets. "
        "Each curve panel's legend gives, in the key's order, per condition, the median over "
        "the panel's targets of each target's AOPC, the mean change over the finite k (single "
        "entries: k = 5 … 500,000; fields: k = 1 … 100; k = 0 and 'all' left out). With "
        "log-spaced k this is the area under the curve as drawn on the log x-axis. The spread, "
        f"the paired differences and the Wilcoxon tests are in the summary files {summaries}.",
        "Rows 1 and 2 share one y-range per column: the union of both rows' medians and bands, "
        "with room above for the legends, so the IG and IxG curves of the same test and set "
        f"compare directly. The four columns have their own ranges; row 3 is {corr_range}.",
        *low_note,
        "Faithfulness correlation: each of the 166 fields is removed alone, and the 166 changes "
        "are correlated (Pearson ρ, one dot per target, box over the dots) with the field "
        "shares of |trained IG| or |trained IxG|, or of |x| (input-only control). Absolute "
        "values on both sides, unlike Bhatt et al. 2020, who use signed attributions and "
        "signed changes: the paper reads the absolute ranking.",
        "Row 3, brackets: two-sided Wilcoxon signed-rank test of the Pearson ρ of the trained "
        "attribution against that of the input-only control, paired by target (targets where "
        f"both are finite), Bonferroni-corrected over the m = {M_TESTS} paired tests of each set "
        f"in the method's summary file ({summaries}; the same test and p_adj as there): "
        f"{'; '.join(brackets)}. Stars: ns > 0.05, {thr}; n/a when p is undefined.",
        "Row 3, targets drawn and targets without a correlation (all 166 changes equal, or "
        f"constant shares), left out: {'; '.join(corr_n)}.",
        "The field shares in rows 1–3 exclude the identity entry and are renormalised over the "
        "rest, so they can differ from those in Fig. 3 (IG) and from the full-grid IxG shares "
        "with the identity entry kept (rankings_ixg.npz), strongly for a target whose own row "
        "is dominated by the identity entry.",
        "The input-only correlation is a weak contrast: input magnitude is not an explanation "
        "of the model. The medians of all categories are in the summary files.",
        NOTE_OOD,
        f"Targets whose single-entry change at k = all is < {PT.SMALL_CHANGE}σ (kept, not "
        f"excluded), counted from the 'all' rows of per_target_curves.csv: {small}.",
        NOTE_NOT_ERROR,
        "Targets: " + "; ".join(f"{lab(p['set'])}: {len(p['ids'])}" for p in ig) + ", every "
        f"member of the set. Set: {set_name}. Device: {', '.join(devices)} (from the curves "
        "files). y-axis of rows 1–2: linear scale (this figure has no log version); row 3 "
        f"linear, {corr_range}.",
        *figures.ixg_steps_lines(),
    ]


# ── summary file ──────────────────────────────────────────────────────────────

def _g(v: float) -> str:
    """A change or difference in σ: 4 significant digits."""
    return "n/a" if not np.isfinite(v) else f"{v:.4g}"


def _r(v: float) -> str:
    """A correlation or a difference of correlations: 3 decimals."""
    return "n/a" if not np.isfinite(v) else f"{v:+.3f}"


def _p(v: float) -> str:
    return "n/a" if not np.isfinite(v) else f"{v:.2e}"


def _share(k: int, n: int) -> str:
    return f"{k}/{n} ({100 * k / n:.1f} %)" if n else f"{k}/0 (n/a)"


def _repo_rel(path) -> str:
    return str(path.relative_to(figures.REPO_ROOT)) if path.is_relative_to(figures.REPO_ROOT) else str(path)


def summary_text(cfg, panels, set_name: str, att: "Attribution | None" = None) -> str:
    att = IG if att is None else att
    ixg = att.method != "IG"
    p_cfg = cfg["perturbation"]
    finite, finite_f = PT.finite_ks(p_cfg["ks"]), PT.finite_field_ks(p_cfg["field_ks"])
    lines = [
        f"{att.section} paper summary: deletion test and faithfulness correlation"
        + (" with trained-model IxG in place of trained-model IG" if ixg else "")
        + f", sets rand and {set_name}.",
        f"Written by sanity_d/sec_d4_new.py render_d4_new{'_ixg' if ixg else ''}() (figure "
        "notebook); the same for both d4_log values. No pass or fail threshold is applied.",
        f"config: {_repo_rel(cfg.source)}",
        "inputs:",
        *att.perturbation_inputs(cfg),
        *att.tensor_inputs(cfg),
        *[f"  {_repo_rel(TG._set_path(cfg, s)[0])} (set {_set_label(s)})"
          for s in (TG.RANDOM, set_name)],
        "",
        "Units: change |f(x) − f(x′)| in the trained model's prediction at the target, σ of "
        "the target variable.",
        f"AOPC: per target, the mean change over the finite k (single entries: k = "
        f"{', '.join(map(str, finite))}; fields: k = {', '.join(map(str, finite_f))}); k = 0 and "
        "all are left out. Random entries and random orders are averaged over their "
        f"{p_cfg['draws']} draws per target and k first.",
        "Correlation: per target, the 166 single-field changes against the field shares of "
        f"|trained {att.method}| or |x| (input-only), absolute values; NaN when either side is "
        "constant.",
        "Paired tests: two-sided Wilcoxon signed-rank (scipy.stats.wilcoxon, zero_method='wilcox', "
        "method='auto'), paired by target id over the targets where both values are finite; zero "
        "differences are dropped by the test and counted as ties. 'trained > other' is strict.",
        f"Bonferroni over the m = {M_TESTS} tests of each set: p_adj = min(1, {M_TESTS}·p).",
    ]
    for p in panels:
        n = len(p["ids"])
        lines += ["", f"== {_set_label(p['set'])} (n = {n}) ==", "",
                  "AOPC (σ)                                         median     p25        p75        mean"]
        for title, curves, a in (("single entries", att.entry_curves, p["aopc_entries"]),
                                 ("fields", att.field_curves, p["aopc_fields"])):
            for cond, label, *_ in curves:
                s = spread(a[cond])
                lines.append(f"  {title + ', ' + label:<46} " + " ".join(
                    f"{_g(s[k]):<10}" for k in ("median", "p25", "p75", "mean")).rstrip())
        lines += ["", "Correlation                                      median     p25        p75        "
                      "> 0              n   NaN"]
        for kind in CORR_KINDS:
            for key, label, _ in att.corr_categories:
                s = spread(p["corr"][kind][key])
                lines.append(f"  {kind.capitalize() + ', ' + label:<46} "
                             + " ".join(f"{_r(s[k]):<10}" for k in ("median", "p25", "p75"))
                             + f" {_share(s['above0'], s['n']):<16} {s['n']:<3} {s['nan']}")
        lines += ["", f"Paired tests (family m = {M_TESTS})"]
        for title, t in panel_tests(p, att):
            fmt = _r if "ρ" in title else _g
            lines.append(f"  {title}: n {t['n']}, median difference {fmt(t['median'])}, "
                         f"trained > other {_share(t['greater'], t['n'])}, ties {t['ties']}, "
                         f"p {_p(t['p'])}, p_adj {_p(t['p_adj'])}")
    lines += ["", *att.closing()]
    return "\n".join(lines) + "\n"


def _input_entries_line(cfg, laura: bool = False) -> str:
    return (f"  {_repo_rel(input_entries_path(cfg, laura))} (single-entry deletion: input_entries, "
            f"{INPUT_STEP}; all_check not read)")


def _perturbation_inputs(cfg) -> list[str]:
    """The summary's perturbation input lines: under a rerun config the read root's reference
    file and the output root's ranked file for each pair, and both run summaries."""
    if not cfg.is_rerun:
        return [f"  {_repo_rel(PT.curves_path(cfg))} (single-entry deletion: trained_ig, random_entries, all)",
                _input_entries_line(cfg),
                f"  {_repo_rel(PT.fields_path(cfg))} (field deletion and single-field removal)",
                f"  {_repo_rel(PT.fields_path(cfg).parent / 'summary_fields.txt')} (run summary of the "
                "field computation)"]
    ref_f = PT.reference_fields_path(cfg)
    return [f"  {_repo_rel(PT.reference_curves_path(cfg))} (single-entry deletion: random_entries, all; "
            "its trained_ig and random_ig rows are not read)",
            f"  {_repo_rel(PT.ranked_curves_path(cfg))} (single-entry deletion: trained_ig at "
            f"m = {cfg['ig']['steps']}; all_check not read)",
            _input_entries_line(cfg),
            f"  {_repo_rel(ref_f)} (field deletion: field_random, field_input, field_all, "
            "single-field removal; its field_trained rows are not read)",
            f"  {_repo_rel(PT.ranked_fields_path(cfg))} (field deletion: field_trained at "
            f"m = {cfg['ig']['steps']})",
            f"  {_repo_rel(ref_f.parent / 'summary_fields.txt')} (run summary of the field computation)",
            f"  {_repo_rel(PT.ranked_summary_path(cfg))} (run summary of the ranked-only computation)"]


def write_summary(cfg, panels, set_name: str, att: "Attribution | None" = None):
    out = summary_path(att=att)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(summary_text(cfg, panels, set_name, att))
    print(f"saved {_repo_rel(out)}")
    return out


def _ixg_perturbation_inputs(cfg) -> list[str]:
    """D4_new_IxG's perturbation input lines: the read root's reference files (D4_new's
    reference conditions) and its IxG files (task 34's rule)."""
    ref_c, ref_f = PT.reference_curves_path(cfg), PT.reference_fields_path(cfg)
    return [f"  {_repo_rel(ref_c)} (single-entry deletion: random_entries, all; its trained_ig "
            "and random_ig rows are not read)",
            f"  {_repo_rel(PT.read_ixg_curves_path(cfg))} (single-entry deletion: trained_ixg; "
            "all_check not read)",
            _input_entries_line(cfg),
            f"  {_repo_rel(ref_f)} (field deletion: field_random, field_input, field_all, "
            "single-field removal; its field_trained rows are not read)",
            f"  {_repo_rel(PT.read_ixg_fields_path(cfg))} (field deletion: field_trained_ixg)",
            f"  {_repo_rel(ref_f.parent / 'summary_fields.txt')} (run summary of the field computation)",
            f"  {_repo_rel(PT.read_ixg_curves_path(cfg).parent / PT.ixg_summary_path(cfg).name)} "
            "(run summary of the IxG ranked-only computation)"]


def _ig_tensor_inputs(cfg) -> list[str]:
    return [f"  {_repo_rel(cfg.attributions_dir)}/<target>/trained.npy, input.npy (field shares by "
            "perturbation.field_shares, identity entry excluded; not rankings.npz)"]


def _ixg_tensor_inputs(cfg) -> list[str]:
    from . import ixg  # noqa: PLC0415

    return [f"  {_repo_rel(cfg.read_root / 'attributions')}/<target>/{ixg.ixg_filename('trained')} "
            "(trained-model IxG; field shares by perturbation.field_shares, identity entry "
            "excluded; not rankings_ixg.npz)",
            f"  {_repo_rel(cfg.attributions_dir)}/<target>/input.npy (input-only control)"]


def input_entries_path(cfg, laura: bool = False):
    """The read root's input-magnitude single-entry file (Step 7e, main root only):
    `input_curves.csv`, or `laura_input_curves.csv`."""
    return cfg.read_root / "perturbation" / PT.input_curves_path(cfg, laura).name


def input_entries_source(cfg, laura: bool = False) -> tuple:
    """(file, the command that writes it) of `input_entries_path`."""
    return (input_entries_path(cfg, laura),
            PT.reference_command(cfg, "--input-entries" + (" --laura" if laura else "")))


def with_input_entries(cfg, pair: tuple, laura: bool = False) -> tuple[list[dict], list[dict]]:
    """(curves rows + the `input_entries` rows of their targets, fields rows). The input rows
    come from `input_entries_path` without `all_check`, one per finite k and target; a target
    of the curves rows without them is an error."""
    rows, field_rows = pair
    path, cmd = input_entries_source(cfg, laura)
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing; run {cmd}")
    finite = PT.finite_ks(cfg["perturbation"]["ks"])
    extra = [r for r in PT.read_curves(path) if r["condition"] != PT.ALL_CHECK]
    have = PT.present_targets(extra, len(finite), path)
    ids = dict.fromkeys(r["target_id"] for r in rows)
    missing = [tid for tid in ids if tid not in have]
    if missing:
        raise ValueError(f"{path} has no input_entries rows for {len(missing)} target(s): "
                         f"{', '.join(missing)}; finish it with {cmd}")
    return rows + [r for r in extra if r["target_id"] in ids], field_rows


def input_entries_per_target(cfg, pair: tuple[int, int]) -> tuple[int, int]:
    """`pair` (curves rows, fields rows per target) plus the input rows of `with_input_entries`."""
    return pair[0] + len(PT.finite_ks(cfg["perturbation"]["ks"])), pair[1]


def _ig_sources(cfg) -> list[tuple]:
    """D4_new's files with the commands that write them, for the waiting line: under a rerun
    config the four of `merged_rows`, under the main config the curves and fields files."""
    if cfg.is_rerun:
        return [*PT.rerun_sources(cfg), input_entries_source(cfg)]
    return [(PT.curves_path(cfg), WHERE), (PT.fields_path(cfg), FIELDS_WHERE),
            input_entries_source(cfg)]


IXG_DEFINITION = ("IxG (Input × Gradient) = X ⊙ ∂f/∂x: the gradient of the trained model's "
                  "prediction at the target, evaluated at the real input x, times x minus the "
                  "baseline (zero in normalized space, as for IG, so x − baseline = X). One "
                  "gradient at x; it is not IG with one step, which the midpoint rule would "
                  "evaluate at x/2.")

IG = Attribution(
    method="IG", section=SECTION, entries="trained_ig", fields="field_trained", suffix=True,
    rerun_only=False,
    rows=lambda cfg: with_input_entries(cfg, PT.merged_rows(cfg)),
    rows_per_target=lambda cfg: input_entries_per_target(cfg, PT.merged_rows_per_target(cfg)),
    sources=_ig_sources,
    load_tensors=lambda cfg, tid: _load_tensors(cfg, tid),   # looked up at call time
    tensor_inputs=_ig_tensor_inputs,
    perturbation_inputs=lambda cfg: _perturbation_inputs(cfg),
    closing=lambda: [figures.steps_line()],
)
IXG = Attribution(
    method="IxG", section=figures.D4N_IXG, entries="trained_ixg", fields="field_trained_ixg",
    suffix=False, rerun_only=True,
    rows=lambda cfg: with_input_entries(cfg, PT.ixg_merged_rows(cfg)),
    rows_per_target=lambda cfg: input_entries_per_target(cfg, PT.ixg_merged_rows_per_target(cfg)),
    sources=lambda cfg: [*PT.ixg_sources(cfg), input_entries_source(cfg)],
    load_tensors=lambda cfg, tid: _load_ixg_tensors(cfg, tid),
    tensor_inputs=_ixg_tensor_inputs,
    perturbation_inputs=_ixg_perturbation_inputs,
    closing=lambda: [figures.IXG_NO_STEPS_LINE],
)

# D4_new's (IG) tables, also read by sec_d4_new_laura and the tests
ENTRY_CURVES, FIELD_CURVES = IG.entry_curves, IG.field_curves
KEY_ORDER = IG.key_order
CORR_CATEGORIES = IG.corr_categories
