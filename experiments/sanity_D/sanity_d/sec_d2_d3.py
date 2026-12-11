"""D2_rand, D2_top and D3_t sections of the figure notebook.

Design: "D2" and "D3_t" in neurips_review_D_XAI_sanity_checks.md. D2 is one 3×4 figure per
target set: row 1 the per-target metrics (ρ over c1–c2, τ over c3–c4), row 2 the worst
trained-vs-random (target, seed), row 3 the worst trained-vs-input target. D3_t is the same
numbers as a table, random set and high-error set together.

D2_IxG (`render_d2_ixg`, rerun configs only) is the `_oneline` figure with a second row of the
same four panels for IxG: IG at the rerun's m = N from its own metrics, IxG from the read
root's `per_target_metrics_ixg_<corr>-<mode>.csv`, one y-range over all 8 panels.

Reads the store, the set files and `metrics/per_target_metrics_<corr>-<mode>.csv`. Every
metric comes from that CSV except the per-slice Pearson that picks the slice of rows 2–3,
computed here for the worst-case targets only.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import stats as sps

from . import figures
from . import metrics as MX
from . import plot_common as P
from . import store
from . import targets as TG

# Panel gaps in inches. Fixed, not options (elephant w5, 2026-10-05).
COL_GAP = 0.32            # map to map, ranking to ranking (holds the ranking's ticks)
GROUP_GAP = 0.40          # maps block to rankings block
ROW_GAP = 0.06            # clear space between rows

N_SLICE_CANDIDATES = 10   # trained top-10 full-grid rows; fixed, not rank_top_n
JITTER = 0.15             # strip-plot dots spread over ±JITTER around each comparison
DOT_ALPHA = 0.5           # strip-plot dots, coloured per comparison
BOX_LW = 0.6              # box plot lines (box, whiskers, caps, median), black, points
RING_S = 22               # row-1 ring around a worst-case dot (marker area, points²)
SEED_S = 5                # row-1 marker at the row-2 seed's own value
BOX_W = 0.55              # row-1 box plot width, data units
MARK_PAD = 0.04           # row-1 label "2"/"3": gap from its column's box, data units
# D2 combined (2 × 2 and one-line): lighter dots, thinner boxes drawn above the dots
COMBINED_DOT_ALPHA = 0.3
COMBINED_BOX_LW = 0.4

# D2 combined: paired-test brackets (task 24). Columns of each test, first − second.
BRACKET_PAIRS = (("trained_vs_random", "random_vs_random"),
                 ("trained_vs_input", "random_vs_input"))
BRACKET_Y = 1.05          # bracket line, data units, every panel
BRACKET_TICK = 0.02       # downward end ticks, data units
BRACKET_LW = 0.5          # points
BRACKET_PAD = 1.0         # label baseline above the line, points
STARS = ((1e-4, "****"), (1e-3, "***"), (1e-2, "**"), (0.05, "*"))
# D2_IxG: a rotated bold method label left of each row (D4_new_IG-IxG's style)
ROW_HEADERS = ("Integrated Gradients (IG)", "Input × Gradient (IxG)")
ROW_HEADER_FS_UP = 1.0    # label font size: TITLE_FS + this
D2_IXG_WAITING_CMD = "run_07_metrics.py --ixg --corr {corr} --mode {mode}"
ONELINE_NOTE = ("Layout: the four panels on one line. Panels (a)–(b) are the random set "
                "(\"row 1\" in the notes below), panels (c)–(d) the high-error set {set} (\"row 2\").")


# ── inputs and waiting ────────────────────────────────────────────────────────

def _metrics_path(cfg, corr, mode):
    return cfg.metrics_dir / f"per_target_metrics_{corr}-{mode}.csv"


def _metrics_cmd(cfg, corr, mode) -> str:
    return (f"Step 6, python experiments/sanity_D/run_07_metrics.py --config {cfg.source} "
            f"--corr {corr} --mode {mode}")


def _rel(cfg, path) -> str:
    return str(path.relative_to(cfg.output_root)) if path.is_relative_to(cfg.output_root) else str(path)


def _wait_for_files(section: str, cfg, set_names, corr, mode) -> bool:
    """Print one waiting line and return True if a set file or the metrics CSV is missing."""
    what, where = [], []
    for s in set_names:
        path, cmd = TG._set_path(cfg, s)
        if not path.is_file():
            what.append(_rel(cfg, path))
            where.append(cmd)
    csv = _metrics_path(cfg, corr, mode)
    if not csv.is_file():
        what.append(_rel(cfg, csv))
        where.append(_metrics_cmd(cfg, corr, mode))
    if what:
        figures.waiting(section, ", ".join(what), "; ".join(where))
    return bool(what)


def _set_label(set_name: str) -> str:
    return "rand" if set_name == TG.RANDOM else set_name


def points_suffix(set_name: str, n: int) -> str:
    """'| 50 random points' (random set) or '| 50 worst points' (any high-error set), n =
    the number of targets drawn."""
    return f"| {n} {'random' if set_name == TG.RANDOM else 'worst'} points"


def _load_set(cfg, set_name, rho, tau) -> list[dict]:
    """The set's targets that have rows in the CSV, in set rank order, with their per-target
    stats. A target without rows is not done yet and is left out."""
    have = set(rho["target_id"])
    out = []
    for t in TG.targets_of_set(cfg, set_name):
        if t.target_id not in have:
            continue
        out.append(dict(target=t, rho=P.comparison_stats(rho, t.target_id),
                        tau=P.comparison_stats(tau, t.target_id)))
    return out


def _devices(records, ids) -> list[str]:
    return sorted(set(records.loc[records["target_id"].isin(ids), "device"].astype(str)))


# ── worst cases and slices ────────────────────────────────────────────────────

def _worst(rho, rows, comparison):
    """(target dict, member) with the highest ρ in `comparison` over the set. NaN skipped;
    ties go to the earlier target in set rank order, then the lower seed."""
    best = None
    for i, r in enumerate(rows):
        recs = rho[(rho["target_id"] == r["target"].target_id) & (rho["comparison"] == comparison)]
        for member, value in zip(recs["member"], recs["value"]):
            if not np.isfinite(value):
                continue
            seed = int(member[1:]) if member else 0
            key = (-value, i, seed)
            if best is None or key < best[0]:
                best = (key, r, member)
    if best is None:
        raise ValueError(f"no finite {comparison} value in the set; cannot pick a worst case")
    return best[1], best[2]


def _slice_of(row_index: int) -> tuple[int, str]:
    """Ranking row 0..165 → (input step, component name)."""
    return row_index // MX.N_COMPONENTS, MX._column_names()[row_index % MX.N_COMPONENTS]


def _pick_slice(trained_shares, a, b, target, crop_nodes, slice_opt):
    """(step, component, per-slice Pearson, all_nan) for one row of D2.

    Candidates: the trained model's top-10 rows of the full-grid ranking. `top` takes the
    first; `worst` the highest per-slice Pearson, NaN skipped, ties to the earlier rank. If
    every candidate is NaN, the first is shown and `all_nan` is True."""
    order = np.argsort(-np.asarray(trained_shares, dtype=float), kind="stable")
    candidates = [_slice_of(int(i)) for i in order[:N_SLICE_CANDIDATES]]

    def psp(step, comp):
        return MX.per_slice_pearson(a, b, step, comp, crop_nodes, target.node, target.component)

    if slice_opt == "top":
        step, comp = candidates[0]
        return step, comp, psp(step, comp), False
    best = None
    for step, comp in candidates:
        v = psp(step, comp)
        if np.isfinite(v) and (best is None or v > best[2]):
            best = (step, comp, v)
    if best is None:
        step, comp = candidates[0]
        return step, comp, float("nan"), True
    return (*best, False)


def _slice_name(step: int, comp: str) -> str:
    return f"{P.short_component(comp)} {P.STEPS[step]}"


def _where(t) -> str:
    lat = f"{abs(t.lat):.1f}°{'N' if t.lat >= 0 else 'S'}"
    lon = f"{abs(t.lon):.1f}°{'E' if t.lon >= 0 else 'W'}"
    return f"{t.time.replace('T', ' ')}h UTC, {lat} {lon}, {P.short_component(t.component)}"


# ── D2 ────────────────────────────────────────────────────────────────────────

def render_d2_rand():
    return _show(_render_d2("D2_rand", TG.RANDOM))


def render_d2_top():
    return _show(_render_d2("D2_top", figures.opts["set"]))


def _show(figs):
    """The full figure, returned so the notebook cell shows it; the row-1 companion is shown
    through `display`, since a cell shows only one returned value."""
    if figs is None:
        return None
    fig, companion = figs
    from IPython.display import display  # noqa: PLC0415

    display(companion)
    return fig


def _render_d2(section: str, set_name: str):
    """(full figure, row-1-only companion), both saved; None when waiting."""
    cfg, o = figures.cfg, figures.opts
    corr, mode, n = o["corr"], o["mode"], o["rank_top_n"]
    if set_name != TG.RANDOM and set_name not in cfg["active_sets"]:
        raise ValueError(f"{section}: set {set_name} is not in active_sets "
                         f"{cfg['active_sets']} of {cfg.source}")
    if _wait_for_files(section, cfg, [set_name], corr, mode):
        return None
    topk_k = cfg["metrics"]["topk_k"]
    csv = _metrics_path(cfg, corr, mode)
    rho, tau = P.load_metric_records(csv, corr, mode, topk_k)
    rows = _load_set(cfg, set_name, rho, tau)
    if not rows:
        figures.waiting(section, f"metrics rows of the {_set_label(set_name)} targets in "
                        f"{_rel(cfg, csv)}", _metrics_cmd(cfg, corr, mode))
        return None

    import matplotlib.pyplot as plt  # noqa: PLC0415

    f3 = figures.builder()
    grid_lat, grid_lon = TG.grid_latlon()
    crop_km = cfg["metrics"]["crop_km"]

    # ── worst cases (rows 2–3) ───────────────────────────────────────────────
    cases = []
    for comparison, other in (("trained_vs_random", None), ("trained_vs_input", "input")):
        r, member = _worst(rho, rows, comparison)
        t = r["target"]
        other = other or f"random_{member}"
        tensors = store.load_target(cfg.attributions_dir, t.target_id, ("trained", other))
        ranks = store.load_rankings(cfg.attributions_dir, t.target_id)
        crop_nodes = MX.crop_node_mask(grid_lat, grid_lon, t.node, crop_km)
        step, comp, psp, all_nan = _pick_slice(ranks["trained"], tensors["trained"],
                                               tensors[other], t, crop_nodes, o["slice"])
        cases.append(dict(
            target=t, member=member, other=other, tensors=tensors,
            ranks=[ranks["trained"], ranks[other]],
            rho=P.record_value(rho, t.target_id, comparison, member),
            tau=P.record_value(tau, t.target_id, comparison, member),
            step=step, comp=comp, psp=psp, all_nan=all_nan,
            latlon=(float(grid_lat[t.node]), float(grid_lon[t.node]))))

    xlims = P.rank_xlims([c["ranks"] for c in cases], n, o["rank_scale"])
    all_ranks = [r for c in cases for r in c["ranks"]]
    orient = o["rank_orient"]
    seed_std = o["seed_std"] == "on"
    lows = _strip_lows(rows, seed_std)
    lows += [cases[0]["rho"], cases[0]["tau"]]          # the row-2 seed markers of row 1
    ylim = P.metric_ylim(lows)

    # ── geometry, inches ─────────────────────────────────────────────────────
    col_gap, group_gap = COL_GAP, GROUP_GAP
    if orient == "horizontal":               # the row labels sit left of each ranking's bars
        gutter = P.rank_gutter(all_ranks, n)
        col_gap, group_gap = max(col_gap, gutter), max(group_gap, gutter)
    fig_w = o["d2_fig_w"]
    xs, cw = _columns(fig_w, col_gap, group_gap)
    L, R, T, B = MARGINS

    title_h = f3.TITLE_H
    hdr_h = f3.TITLE_FS * 2 * 1.45 / 72         # 2-line row title
    tick_h = f3.TICKLAB_FS * 2.2 / 72
    map_h = o["d2_map_h"]
    band = max(P.map_band(), P.rank_band(all_ranks, n, orient))
    row1_h = title_h + o["d2_metric_h"] + tick_h
    rowk_h = hdr_h + title_h + map_h + band
    fig_h = T + row1_h + 2 * (ROW_GAP + rowk_h) + B

    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="white", dpi=f3.DISPLAY_DPI)
    y = fig_h - T

    # row 1: strip + box plots, ρ over c1–c2, τ over c3–c4
    y -= title_h + o["d2_metric_h"]
    suffix = points_suffix(set_name, len(rows))
    row1_panels = (("rho", f"{P.RHO_TITLE} {suffix}", P.metric_ylabel(corr)),
                   ("tau", f"{P.TAU_TITLE} {suffix}", P.TAU_YLABEL))

    def draw_row1(fig, y, marked: bool) -> list:
        out = []
        for j, (key, ttl, ylab) in enumerate(row1_panels):
            x0, x1 = xs[2 * j], xs[2 * j + 1] + cw[2 * j + 1]
            ax = P.axes_at(fig, x0, y, x1 - x0, o["d2_metric_h"])
            ax.set_gid(f"metric:r1:c{2 * j + 1}-c{2 * j + 2}")
            _draw_strip(ax, [r[key] for r in rows], ylim, ttl, ylab, seed_std,
                        marks=_worst_marks(rows, cases, key) if marked else ())
            out.append(ax)
        return out

    panels = draw_row1(fig, y, marked=True)
    y -= tick_h

    # rows 2–3: worst cases
    for k, c in enumerate(cases):
        t = c["target"]
        y -= ROW_GAP
        fig.text(L / fig_w, y / fig_h, _row_title(k, c, o["slice"]), ha="left", va="top",
                 fontsize=f3.TITLE_FS, color=f3.TITLE_FC, linespacing=1.35, gid="rowtitle")
        if k == 0:                                   # one step key serves every ranking
            P.draw_step_legend(fig, xs[3] + cw[3], y)
        y -= hdr_h + title_h
        if k == 0:
            labels = ["Trained IG", f"Random IG, seed {c['member']}"]
            tags, cbs = ["trained", f"random {c['member']}"], ["attr (norm.)"] * 2
        else:
            labels = ["Trained IG", "Input X"]
            tags, cbs = ["trained", "input X"], ["attr (norm.)", "x (norm.)"]
        maps = [c["tensors"]["trained"], c["tensors"][c["other"]]]
        # line breaks only, where a title would run over its panel letter: row 1 has a, b;
        # then 4 per row, maps before rankings
        first = 2 + 4 * k
        labels = [P.letter_safe_title(lab, cw[p], first + p) for p, lab in enumerate(labels)]
        rank_titles = [P.letter_safe_title(f"Ranked input fields | {tags[p]}", cw[2 + p],
                                           first + 2 + p) for p in range(2)]
        highlight = {P.slice_key(c["comp"], c["step"])}
        for p in range(2):
            ax = P.axes_at(fig, xs[p], y - map_h, cw[p], map_h)
            ax.set_gid(f"map:r{k + 2}:c{p + 1}")
            P.draw_map_panel(ax, maps[p], c["step"], c["comp"], t.node, c["latlon"],
                             cw[p], map_h, labels[p], cb_label=cbs[p])
            panels.append(ax)
            rc = 2 + p
            ax = P.axes_at(fig, xs[rc], y - map_h, cw[rc], map_h)
            ax.set_gid(f"rank:r{k + 2}:c{rc + 1}")
            P.draw_rank_panel(ax, c["ranks"][p], n, xlims[k], rank_titles[p],
                              highlight=highlight, orient=orient)
            panels.append(ax)
        y -= map_h + band
    P.draw_letters(fig, panels)

    name, sub = figures.stem(section), figures.subdir(section)
    figures.save_figure(fig, name, sub)
    ids = [r["target"].target_id for r in rows]
    note_args = (set_name, len(rows), cases, corr, mode, topk_k, n, ylim, o["rank_scale"],
                 seed_std, o["slice"], _devices(rho, ids))
    P.write_caption_notes(name, _d2_caption_notes(*note_args) + [figures.steps_line()], sub)
    plt.close(fig)

    # row-1-only companion: the same row 1 (size, y-axis, panels), no worst-case marks
    c_h = T + row1_h + B
    companion = plt.figure(figsize=(fig_w, c_h), facecolor="white", dpi=f3.DISPLAY_DPI)
    P.draw_letters(companion, draw_row1(companion, c_h - T - title_h - o["d2_metric_h"],
                                        marked=False))
    name1 = figures.stem(section, row1=True)
    figures.save_figure(companion, name1, sub)
    P.write_caption_notes(name1, _d2_caption_notes(*note_args, row1_only=True)
                          + [figures.steps_line()], sub)
    plt.close(companion)
    return fig, companion


MARGINS = (0.25 + P.METRIC_YLAB_W, 0.10, 0.05, 0.05)    # L, R, T, B, inches


def _columns(fig_w, col_gap, group_gap, left=None):
    """(x, width) of D2's four columns, inches: every axes box spans its column exactly;
    tick and row labels sit in the gaps (L holds the ρ panel's ticks) or in the band under
    each row. `left` replaces MARGINS' L when given."""
    L, R, _, _ = MARGINS
    L = L if left is None else left
    avail = fig_w - L - R - 2 * col_gap - group_gap
    ratios = figures.opts["d2_width_ratios"]
    cw = [avail * r / sum(ratios) for r in ratios]
    xs = [L, L + cw[0] + col_gap]
    xs.append(xs[1] + cw[1] + group_gap)
    xs.append(xs[2] + cw[2] + col_gap)
    return xs, cw


def _strip_lows(rows, seed_std) -> list[float]:
    """The lowest drawn value of every row-1 dot (mean, or mean − std with seed_std)."""
    lows = []
    for r in rows:
        for st in (r["rho"], r["tau"]):
            for m, s, _ in st.values():
                lows.append(m - s if seed_std and np.isfinite(s) else m)
    return lows


# ── D2 combined: rand on row 1, the high-error set on row 2 ───────────────────

def render_d2_rand_top():
    """The 2 × 2 strip + box figure: row 1 the random set, row 2 the set `set`; columns ρ
    and τ, each row drawn like that set's `_row1` file, one y-range for all 4 panels."""
    cfg, o = figures.cfg, figures.opts
    section, set_name = figures.D2_COMBINED, o["set"]
    corr, mode = o["corr"], o["mode"]
    if set_name not in cfg["active_sets"]:
        raise ValueError(f"{section}: set {set_name} is not in active_sets "
                         f"{cfg['active_sets']} of {cfg.source}")
    if _wait_for_files(section, cfg, [TG.RANDOM, set_name], corr, mode):
        return None
    topk_k = cfg["metrics"]["topk_k"]
    csv = _metrics_path(cfg, corr, mode)
    rho, tau = P.load_metric_records(csv, corr, mode, topk_k)
    sets = [(s, _load_set(cfg, s, rho, tau)) for s in (TG.RANDOM, set_name)]
    empty = [_set_label(s) for s, rows in sets if not rows]
    if empty:
        figures.waiting(section, f"metrics rows of the {' and '.join(empty)} targets in "
                        f"{_rel(cfg, csv)}", _metrics_cmd(cfg, corr, mode))
        return None

    import matplotlib.pyplot as plt  # noqa: PLC0415

    seed_std = o["seed_std"] == "on"
    ylim = P.metric_ylim([v for _, rows in sets for v in _strip_lows(rows, seed_std)])

    fig, tests = _draw_combined(sets, corr, ylim, seed_std, oneline=False)
    name, sub = figures.stem(section), figures.subdir(section)
    figures.save_figure(fig, name, sub)
    devices = [(s, _devices(rho, [r["target"].target_id for r in rows])) for s, rows in sets]
    notes = _combined_caption_notes(
        [(s, len(rows)) for s, rows in sets], corr, mode, topk_k, ylim, seed_std, devices,
        below=[s for s, rows in sets
               if min(_strip_lows(rows, seed_std), default=0.0) < P.METRIC_AXIS_LO]) \
        + _test_caption_notes(tests) + [figures.steps_line()]
    P.write_caption_notes(name, notes, sub)

    # the same four panels on one line: (a)–(b) the random set, (c)–(d) the set `set`
    one, _ = _draw_combined(sets, corr, ylim, seed_std, oneline=True)
    name1 = name + figures.ONELINE_SUFFIX
    figures.save_figure(one, name1, sub)
    P.write_caption_notes(name1, [ONELINE_NOTE.format(set=_set_label(set_name))] + notes, sub)
    plt.close(one)
    plt.close(fig)
    return fig


def _draw_combined(sets, corr, ylim, seed_std, oneline: bool):
    """The combined figure's four strip + box panels with their brackets: 2 × 2 (a row per
    set), or with `oneline` 1 × 4 (ρ · τ of the random set, then of the other set). Every
    panel keeps the 2 × 2 height; on one line the titles take two lines. Returns (fig, tests) as `_test_caption_notes` reads them."""
    import matplotlib.pyplot as plt  # noqa: PLC0415

    f3 = figures.builder()
    o = figures.opts
    fig_w, metric_h = o["d2_fig_w"], o["d2_metric_h"]
    # brackets above 1: the axes grow upward by the band, [lo, 1] keeps its physical size
    hi = _bracket_ylim_hi(ylim[0], metric_h)
    band_h = (hi - 1.0) * metric_h / (1.0 - ylim[0])
    ylim_b, axes_h = (ylim[0], hi, ylim[2]), metric_h + band_h
    xs, cw = _columns(fig_w, COL_GAP, GROUP_GAP)
    L, R, T, B = MARGINS
    title_h, tick_h = f3.TITLE_H, f3.TICKLAB_FS * 2.2 / 72
    row_h = title_h + axes_h + tick_h
    fig_h = T + row_h + B if oneline else T + row_h + ROW_GAP + row_h + B
    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="white", dpi=f3.DISPLAY_DPI)
    panels, tests = [], []
    y = fig_h - T - title_h - axes_h
    for k, (s, rows) in enumerate(sets):
        if k and not oneline:
            y -= tick_h + ROW_GAP + title_h + axes_h
        suffix = points_suffix(s, len(rows))
        for j, (key, ttl, ylab) in enumerate((("rho", P.RHO_TITLE, P.metric_ylabel(corr)),
                                              ("tau", P.TAU_TITLE, P.TAU_YLABEL))):
            if oneline:
                c = 2 * k + j
                x0, w = xs[c], cw[c]
                title = f"{ttl}\n{suffix.removeprefix('| ')}"
                gid = f"metric:r1:c{c + 1}"
            else:
                x0 = xs[2 * j]
                w = xs[2 * j + 1] + cw[2 * j + 1] - x0
                title = f"{ttl} {suffix}"
                gid = f"metric:r{k + 1}:c{2 * j + 1}-c{2 * j + 2}"
            ax, results = _combined_panel(fig, x0, y, w, axes_h, rows, key, title, ylab, gid,
                                          ylim_b, seed_std)
            tests.append((k, s, key, results))
            panels.append(ax)
    P.draw_letters(fig, panels)
    return fig, tests


def _combined_panel(fig, x0, y, w, axes_h, rows, key, title, ylab, gid, ylim_b, seed_std):
    """One combined strip + box panel (the 2 × 2, `_oneline` and D2_IxG figures) with its two
    paired-test brackets. Returns (axes, test results)."""
    ax = P.axes_at(fig, x0, y, w, axes_h)
    ax.set_gid(gid)
    stats_list = [r[key] for r in rows]
    _draw_strip(ax, stats_list, ylim_b, title, ylab, seed_std,
                dot_alpha=COMBINED_DOT_ALPHA, box_lw=COMBINED_BOX_LW, box_on_top=True)
    results = _panel_tests(stats_list)
    for res in results:
        _draw_bracket(ax, res)
    return ax, results


# ── D2_IxG: the `_oneline` panels for IG (row 1) and IxG (row 2), rerun roots only ──────────

def _ixg_metrics_path(cfg, corr, mode):
    """IxG has no step count: its metrics are computed once, in the main (read) root."""
    return cfg.read_root / "metrics" / f"per_target_metrics_ixg_{corr}-{mode}.csv"


def _repo_rel(path) -> str:
    return (str(path.relative_to(figures.REPO_ROOT)) if path.is_relative_to(figures.REPO_ROOT)
            else str(path))


def render_d2_ixg():
    """D2_IxG: the `_oneline` figure (rand ρ, rand τ, `set` ρ, `set` τ) for IG at the rerun's
    m = N on row 1 and for IxG on row 2, one y-range over all 8 panels, brackets in every panel.
    One line and nothing written under the main config; a waiting line while a file is missing.
    `render_d2_rand_top()` does not depend on this."""
    cfg, o = figures.cfg, figures.opts
    section, set_name = figures.D2_IXG, o["set"]
    corr, mode = o["corr"], o["mode"]
    if not cfg.is_rerun:
        print(f"{section}: rendered only in a rerun (m<N>) root")
        return None
    if set_name not in cfg["active_sets"]:
        raise ValueError(f"{section}: set {set_name} is not in active_sets "
                         f"{cfg['active_sets']} of {cfg.source}")
    if _wait_for_files(section, cfg, [TG.RANDOM, set_name], corr, mode):
        return None
    ixg_csv = _ixg_metrics_path(cfg, corr, mode)
    if not ixg_csv.is_file():
        figures.waiting(section, _repo_rel(ixg_csv),
                        D2_IXG_WAITING_CMD.format(corr=corr, mode=mode)
                        + f" under the main config (output_root {_repo_rel(cfg.read_root)})")
        return None
    topk_k = cfg["metrics"]["topk_k"]
    methods = []
    for method, csv, cmd in (("IG", _metrics_path(cfg, corr, mode), _metrics_cmd(cfg, corr, mode)),
                             ("IxG", ixg_csv, D2_IXG_WAITING_CMD.format(corr=corr, mode=mode))):
        rho, tau = P.load_metric_records(csv, corr, mode, topk_k)
        sets = [(s, _load_set(cfg, s, rho, tau)) for s in (TG.RANDOM, set_name)]
        empty = [_set_label(s) for s, rows in sets if not rows]
        if empty:
            figures.waiting(section, f"{method} metrics rows of the {' and '.join(empty)} "
                            f"targets in {_repo_rel(csv)}", cmd)
            return None
        devices = [(s, _devices(rho, [r["target"].target_id for r in rows])) for s, rows in sets]
        methods.append((method, sets, devices))

    import matplotlib.pyplot as plt  # noqa: PLC0415

    seed_std = o["seed_std"] == "on"
    lows = {(m, s): _strip_lows(rows, seed_std) for m, sets, _ in methods for s, rows in sets}
    ylim = P.metric_ylim([v for vs in lows.values() for v in vs])
    fig, tests = _draw_d2_ixg([(m, sets) for m, sets, _ in methods], corr, ylim, seed_std)
    name, sub = figures.stem(section), figures.subdir(section)
    figures.save_figure(fig, name, sub)
    below = [k for k, vs in lows.items() if min(vs, default=0.0) < P.METRIC_AXIS_LO]
    notes = (_d2_ixg_caption_notes(methods, set_name, corr, mode, topk_k, ylim, seed_std, below)
             + _d2_ixg_test_notes(tests) + figures.ixg_steps_lines())
    P.write_caption_notes(name, notes, sub)
    plt.close(fig)
    return fig


def _draw_d2_ixg(methods, corr, ylim, seed_std):
    """Two rows of the `_oneline` panels, `methods` [(method, [(set, rows), …]), …] top to
    bottom, in D4_new_IG-IxG's header layout: bold set supertitles over columns 1–2 and 3–4
    (row 1's n), one-line panel titles, and each row's method as a rotated bold label in a
    left gutter. One y-range and bracket band for all 8 panels.
    Returns (fig, tests [(method, set, "rho"|"tau", letter, results)])."""
    import matplotlib.pyplot as plt  # noqa: PLC0415

    from .sec_d4_new import IGX_HEADER_W  # noqa: PLC0415
    from .sec_d4_new_laura import SUPER_FS_UP, SUPER_H  # noqa: PLC0415

    f3 = figures.builder()
    o = figures.opts
    fig_w, metric_h = o["d2_fig_w"], o["d2_metric_h"]
    hi = _bracket_ylim_hi(ylim[0], metric_h)
    band_h = (hi - 1.0) * metric_h / (1.0 - ylim[0])
    ylim_b, axes_h = (ylim[0], hi, ylim[2]), metric_h + band_h
    L, R, T, B = MARGINS
    xs, cw = _columns(fig_w, COL_GAP, GROUP_GAP, left=IGX_HEADER_W + L)
    title_h, tick_h = f3.TITLE_FS * 1.6 / 72, f3.TICKLAB_FS * 2.2 / 72   # one-line titles
    row_h = title_h + axes_h + tick_h
    head = T + SUPER_H
    fig_h = head + len(methods) * row_h + (len(methods) - 1) * ROW_GAP + B
    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="white", dpi=f3.DISPLAY_DPI)
    panels, tests = [], []
    for r, (method, sets) in enumerate(methods):
        top = fig_h - head - r * (row_h + ROW_GAP)
        y = top - title_h - axes_h
        header = ROW_HEADERS[("IG", "IxG").index(method)]
        fig.text(IGX_HEADER_W / 2 / fig_w, (y + axes_h / 2) / fig_h, header, rotation=90,
                 ha="center", va="center", fontsize=f3.TITLE_FS + ROW_HEADER_FS_UP,
                 fontweight="bold", color=f3.TITLE_FC, gid="row_header")
        for k, (s, rows) in enumerate(sets):
            for j, (key, ttl, ylab) in enumerate((("rho", P.RHO_TITLE, P.metric_ylabel(corr)),
                                                  ("tau", P.TAU_TITLE, P.TAU_YLABEL))):
                c = 2 * k + j
                ax, results = _combined_panel(fig, xs[c], y, cw[c], axes_h, rows, key, ttl,
                                              ylab, f"metric:r{r + 1}:c{c + 1}", ylim_b,
                                              seed_std)
                tests.append((method, s, key, "abcdefgh"[4 * r + c], results))
                panels.append(ax)
    for k, (s, rows) in enumerate(methods[0][1]):
        fig.text((xs[2 * k] + xs[2 * k + 1] + cw[2 * k + 1]) / 2 / fig_w, 1 - T / fig_h,
                 points_suffix(s, len(rows)).removeprefix("| "), ha="center", va="top",
                 fontsize=f3.TITLE_FS + SUPER_FS_UP, fontweight="bold", color=f3.TITLE_FC,
                 gid="half_title")
    P.draw_letters(fig, panels)
    return fig, tests


def _d2_ixg_caption_notes(methods, set_name, corr, mode, topk_k, ylim, seed_std, below
                          ) -> list[str]:
    """The `_oneline` notes stated for D2_IxG's layout: rows are methods, column pairs are
    sets. `methods` [(method, [(set, rows)], [(set, devices)])]; `below` the (method, set)
    pairs whose values reach below −0.2."""
    def label(s):
        return "random set" if s == TG.RANDOM else f"high-error set {s}"
    st = _set_label(set_name)
    counts = {s: [len(rows) for _, sets, _ in methods for s2, rows in sets if s2 == s]
              for s in (TG.RANDOM, set_name)}
    sets_txt = "; ".join(
        f"{label(s)}, {n[0]} targets with metrics" if len(set(n)) == 1 else
        f"{label(s)}, " + " and ".join(f"{c} ({m})" for c, (m, _, _) in zip(n, methods))
        + " targets with metrics" for s, n in counts.items())
    notes = [
        f"Layout: row 1 (a)–(d) Integrated Gradients (IG) at m = {figures.cfg['ig']['steps']}, "
        f"row 2 (e)–(h) Input × Gradient (IxG); in each row the first two panels are the random "
        f"set and the last two the high-error set {st}.",
        f"Metric in use: ρ = {P.metric_label(corr, mode, topk_k)}; τ = Kendall τ between "
        f"166-row rankings ({mode}). Sets: {sets_txt}. The y-labels name the metric only; the "
        "mode is the one given here. For IxG, T and R_s are the IxG tensors of the trained and "
        "random models and τ uses the IxG rankings; X is the same input tensor.",
        "Every panel: one dot per target, its mean over the 5 seeds (T–R, R–X) or the 10 seed "
        "pairs (R–R); T–X is a single value per target. Box plot over the dots (median, "
        "quartiles, whiskers at 1.5 IQR)."
        + (" Thin vertical bars: ±1 sample std (ddof = 1) per target over seeds or pairs."
           if seed_std else ""),
        P.CAPTION_ABS,
        P.CAPTION_TAU_X,
        "IxG (Input × Gradient) = X ⊙ ∂f/∂x: the gradient of the model's output at the target, "
        "evaluated at the real input x, times x minus the baseline (zero in normalized space, as "
        "for IG, so x − baseline = X). One gradient at x per model; it is not IG with one step, "
        "which the midpoint rule would evaluate at x/2.",
    ]
    devs = [(m, s, d) for m, _, devices in methods for s, d in devices]
    if len({tuple(d) for *_, d in devs}) == 1:
        notes.append(f"Device: {', '.join(devs[0][2])} (from the metrics CSVs).")
    else:
        notes += [f"Device, {m}, {label(s)}: {', '.join(d)} (from the metrics CSV)."
                  for m, s, d in devs]
    notes.append(
        "All eight panels share one y-axis range, the same for both methods, so the IG and IxG "
        "rows compare directly. Rule: the lower limit is −0.2, unless a drawn value (dot, or "
        "error-bar bottom) over both rows and both sets is lower, then that value rounded down "
        f"to 0.1 (here {ylim[0]:g}); above 1 the axis grows by the bracket band. Row 1 can "
        "therefore reach lower than in the _oneline file.")
    if ylim[2]:
        notes.append(f"The metric y-axis is extended below −0.2 to {ylim[0]:g} so that no value "
                     "or error bar of "
                     + " or ".join(f"{m}, {label(s)}" for m, s in below) + " is clipped.")
    return notes


def _d2_ixg_test_notes(tests) -> list[str]:
    """The paired-test notes of D2_IxG's 8 panels: method, one line per bracket labelled by
    method, panel letter and set, significance is not size (all 4 ρ panels), and the n/a note."""
    def label(s):
        return "random set" if s == TG.RANDOM else f"high-error set {s}"
    tick = dict(zip(P.COMPARISONS, P.COMPARISON_TICKS))
    metric = {"rho": "ρ", "tau": "τ"}
    notes = [_test_method_note()]
    for method, s, key, letter, results in tests:
        for r in results:
            a, b = tick[r["first"]], tick[r["second"]]
            share = (f"{r['n_greater']}/{r['n']} ({100 * r['n_greater'] / r['n']:.0f}%)"
                     if r["n"] else "n/a")
            notes.append(
                f"{method} ({letter}), {label(s)}, {metric[key]}, {a} vs {b}: n = {r['n']}, "
                f"median paired difference ({a} − {b}) {_signed(r['median'])}, {a} > {b} in "
                f"{share} of targets, p_adj = {_p_txt(r['p_adj'])} ({r['label']}).")
    quotes = []
    for method, s, key, letter, results in tests:
        if key != "rho":
            continue
        r = next(r for r in results if r["first"] == "trained_vs_input")
        quotes.append(f"{_signed(r['median'])} in ({letter}) ({method}, {label(s)}, "
                      f"n = {r['n']}, p_adj = {_p_txt(r['p_adj'])}, {r['label']})")
    notes.append(
        "Significance is not size: with n ≈ 50 targets a very small paired difference can be "
        "significant while being negligible. The median paired ρ difference T–X − R–X is "
        + ", ".join(quotes[:-1]) + " and " + quotes[-1] + "; a difference of that size is "
        "negligible on the ρ scale whatever its p-value.")
    na = [f"{method} ({letter}), {label(s)}, {metric[key]}, {tick[r['first']]} vs "
          f"{tick[r['second']]}"
          for method, s, key, letter, results in tests for r in results if r["label"] == "n/a"]
    if na:
        notes.append(f"Brackets labelled n/a ({'; '.join(na)}): p could not be computed (no "
                     "complete pairs).")
    return notes


def _bracket_ylim_hi(lo: float, metric_h: float) -> float:
    """Upper y-limit of every combined panel: the bracket line at BRACKET_Y plus room for
    its label (tick-label font size), in the data scale [lo, 1] ↔ metric_h inches. Rounded
    up to 0.01."""
    f3 = figures.builder()
    label_in = (BRACKET_PAD + 1.25 * f3.TICKNUM_FS) / 72
    hi = BRACKET_Y + label_in * (1.0 - lo) / metric_h
    return math.ceil(round(hi * 100, 9)) / 100


def stars(p_adj: float) -> str:
    """Star label of an adjusted p-value: ns > 0.05, * ≤ 0.05, … **** ≤ 0.0001, n/a if NaN."""
    if not np.isfinite(p_adj):
        return "n/a"
    for thr, label in STARS:
        if p_adj <= thr:
            return label
    return "ns"


def paired_test(first, second, family: int = 2) -> dict:
    """Two-sided Wilcoxon signed-rank test (scipy defaults) of `first` vs `second`, paired
    by position (= target id). Pairs with a non-finite value are dropped; n = pairs kept.
    p_adj = min(1, family × p) (Bonferroni over the panel's tests)."""
    a, b = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
    keep = np.isfinite(a) & np.isfinite(b)
    a, b = a[keep], b[keep]
    n = int(a.size)
    if n:
        p = float(sps.wilcoxon(a, b).pvalue)
        d = a - b
        median, n_greater = float(np.median(d)), int(np.sum(d > 0))
    else:
        p, median, n_greater = float("nan"), float("nan"), 0
    p_adj = min(1.0, family * p) if np.isfinite(p) else float("nan")
    return dict(n=n, median=median, n_greater=n_greater, p=p, p_adj=p_adj,
                label=stars(p_adj))


def _panel_tests(stats_list) -> list[dict]:
    """The panel's two tests (BRACKET_PAIRS) on the per-target values drawn as dots."""
    out = []
    for first, second in BRACKET_PAIRS:
        res = paired_test([st[first][0] for st in stats_list],
                          [st[second][0] for st in stats_list], family=len(BRACKET_PAIRS))
        out.append(dict(res, first=first, second=second))
    return out


def _draw_bracket(ax, res: dict) -> None:
    """Black thin bracket at BRACKET_Y over the two columns of `res`, star label centred
    above it in the y tick-label font size."""
    f3 = figures.builder()
    x0, x1 = P.COMPARISONS.index(res["first"]), P.COMPARISONS.index(res["second"])
    y0 = BRACKET_Y - BRACKET_TICK
    ax.plot([x0, x0, x1, x1], [y0, BRACKET_Y, BRACKET_Y, y0], color="black",
            linewidth=BRACKET_LW, solid_capstyle="butt", zorder=6, gid="bracket")
    ax.annotate(res["label"], ((x0 + x1) / 2, BRACKET_Y), xytext=(0, BRACKET_PAD),
                textcoords="offset points", ha="center", va="bottom",
                fontsize=f3.TICKNUM_FS, color="black", zorder=6, gid="bracket_label")


def _signed(v: float) -> str:
    return "n/a" if not np.isfinite(v) else f"{v:+.3f}".replace("-", "−")


def _p_txt(p: float) -> str:
    if not np.isfinite(p):
        return "n/a"
    return "1" if p >= 1.0 else f"{p:.2g}"


def _test_method_note() -> str:
    star_txt = ", ".join(f"{lab} ≤ {thr:g}" for thr, lab in reversed(STARS))
    return ("Brackets: two-sided Wilcoxon signed-rank test (scipy.stats.wilcoxon, default "
            "settings) of T–R vs R–R and of T–X vs R–X, paired by target id on the per-target "
            "values drawn as dots (each target's mean over seeds or pairs; T–X as is). Pairs with "
            "a missing value are left out; n is the number of pairs kept. Bonferroni correction "
            "×2 per panel, p_adj = min(1, 2p); the family is the 2 tests of one panel (one metric "
            f"on one set). Labels on p_adj: ns > 0.05, {star_txt}.")


def _test_caption_notes(tests) -> list[str]:
    """The paired-test notes: method, one line per bracket, significance is not size, and
    the n/a note when a bracket is n/a. `tests` [(row index, set, "rho"|"tau", results)]."""
    def label(s):
        return "random set" if s == TG.RANDOM else f"high-error set {s}"
    tick = dict(zip(P.COMPARISONS, P.COMPARISON_TICKS))
    metric = {"rho": "ρ", "tau": "τ"}
    notes = [_test_method_note()]
    for k, s, key, results in tests:
        for r in results:
            a, b = tick[r["first"]], tick[r["second"]]
            share = (f"{r['n_greater']}/{r['n']} ({100 * r['n_greater'] / r['n']:.0f}%)"
                     if r["n"] else "n/a")
            notes.append(
                f"Row {k + 1} ({label(s)}), {metric[key]}, {a} vs {b}: n = {r['n']}, median "
                f"paired difference ({a} − {b}) {_signed(r['median'])}, {a} > {b} in {share} "
                f"of targets, p_adj = {_p_txt(r['p_adj'])} ({r['label']}).")
    quotes = []
    for k, s, key, results in tests:
        if key != "rho":
            continue
        r = next(r for r in results if r["first"] == "trained_vs_input")
        quotes.append(f"{_signed(r['median'])} in row {k + 1} ({label(s)}, n = {r['n']}, "
                      f"p_adj = {_p_txt(r['p_adj'])}, {r['label']})")
    notes.append(
        "Significance is not size: with n ≈ 50 targets a very small paired difference can be "
        "significant while being negligible. The median paired ρ difference T–X − R–X is "
        + " and ".join(quotes) + "; a difference of that size is negligible on the ρ scale "
        "whatever its p-value.")
    na = [f"row {k + 1} ({label(s)}), {metric[key]}, {tick[r['first']]} vs "
          f"{tick[r['second']]}"
          for k, s, key, results in tests for r in results if r["label"] == "n/a"]
    if na:
        notes.append(f"Brackets labelled n/a ({'; '.join(na)}): p could not be computed (no "
                     "complete pairs).")
    return notes


def _combined_caption_notes(sets, corr, mode, topk_k, ylim, seed_std, devices, below
                            ) -> list[str]:
    """The `_row1` notes, stated once for each set where they differ (n, extension, device).
    `sets` [(set, n targets)], row 1 first; `below` the sets whose values reach below −0.2."""
    def label(s):
        return "random set" if s == TG.RANDOM else f"high-error set {s}"
    rows_txt = "; ".join(f"row {k + 1}: {label(s)}, {n} targets with metrics"
                         for k, (s, n) in enumerate(sets))
    notes = [
        f"Metric in use: ρ = {P.metric_label(corr, mode, topk_k)}; τ = Kendall τ between "
        f"166-row rankings ({mode}). Sets: {rows_txt}. The y-labels name the metric only; the "
        "mode is the one given here.",
        "Both rows: one dot per target, its mean over the 5 seeds (T–R, R–X) or the 10 seed "
        "pairs (R–R); T–X is a single value per target. Box plot over the dots (median, "
        "quartiles, whiskers at 1.5 IQR)."
        + (" Thin vertical bars: ±1 sample std (ddof = 1) per target over seeds or pairs."
           if seed_std else ""),
        P.CAPTION_ABS,
        P.CAPTION_TAU_X,
    ]
    if len({tuple(d) for _, d in devices}) == 1:
        notes.append(f"Device: {', '.join(devices[0][1])} (from the metrics CSV).")
    else:
        notes += [f"Device, {label(s)}: {', '.join(d)} (from the metrics CSV)."
                  for s, d in devices]
    notes.append("All four panels share one y-axis range, the same in both rows.")
    if ylim[2]:
        notes.append(f"The metric y-axis is extended below −0.2 to {ylim[0]:g} (shared by "
                     f"both rows) so that no value or error bar of the "
                     f"{' or the '.join(label(s) for s in below)} is clipped.")
    return notes


def _worst_marks(rows, cases, key) -> list[dict]:
    """Row-1 marks of the targets shown in rows 2–3, for the ρ or τ panel (`key`): the
    target's index in `rows`, its comparison column, the figure row as label, and for row 2
    the selected seed's own value."""
    out = []
    for k, (c, comparison) in enumerate(zip(cases, ("trained_vs_random", "trained_vs_input"))):
        idx = next(i for i, r in enumerate(rows) if r["target"] is c["target"])
        out.append(dict(index=idx, comparison=comparison, label=str(k + 2),
                        seed_value=c[key] if k == 0 else None))
    return out


def _draw_strip(ax, stats_list, ylim, title, ylabel, seed_std, marks=(),
                dot_alpha=DOT_ALPHA, box_lw=BOX_LW, box_on_top=False):
    """Row 1: one dot per target (its mean over seeds or pairs) with a box plot over the
    dots, per comparison. Dots spread evenly in set rank order, so reruns are identical.

    `marks` (from `_worst_marks`): a black open ring around each worst-case target's dot,
    labelled with its figure row, and for row 2 a small black marker at the seed's value.
    `dot_alpha`, `box_lw` and `box_on_top` (box plot above the dots) are the combined
    figure's overrides."""
    f3 = figures.builder()
    nt = len(stats_list)
    offsets = np.linspace(-JITTER, JITTER, nt) if nt > 1 else np.zeros(1)
    for i, comp in enumerate(P.COMPARISONS):
        means = np.array([st[comp][0] for st in stats_list])
        stds = np.array([st[comp][1] for st in stats_list])
        finite = means[np.isfinite(means)]
        if finite.size:
            black = dict(color="black", linewidth=box_lw)
            ax.boxplot([finite], positions=[i], widths=BOX_W, showfliers=False,
                       patch_artist=True, zorder=4.5 if box_on_top else 2,
                       manage_ticks=False,
                       boxprops=dict(facecolor="none", edgecolor="black", linewidth=box_lw),
                       whiskerprops=black, capprops=black, medianprops=black)
        xs = i + offsets
        colour = P.COMPARISON_COLORS[comp]
        if seed_std:
            has = np.isfinite(stds)
            ax.errorbar(xs[has], means[has], yerr=stds[has], fmt="none", ecolor=colour,
                        alpha=dot_alpha, elinewidth=.35, capsize=0, zorder=3)
        ax.scatter(xs, means, s=3.5, color=colour, alpha=dot_alpha, linewidths=0, zorder=4)
    ax.set_xticks(np.arange(len(P.COMPARISONS)))
    ax.set_xticklabels(P.COMPARISON_TICKS)
    ax.set_xlim(-.6, len(P.COMPARISONS) - .4)
    P.style_metric_axis(ax, ylim, ylabel)
    ax.set_title(title, fontsize=f3.TITLE_FS, color=f3.TITLE_FC, linespacing=1.3, pad=3)
    for m in marks:
        i = P.COMPARISONS.index(m["comparison"])
        x, y = i + offsets[m["index"]], stats_list[m["index"]][m["comparison"]][0]
        ax.scatter([x], [y], s=RING_S, facecolors="none", edgecolors="black", linewidths=.6,
                   zorder=5, gid="worst_ring")
        if m["seed_value"] is not None:
            ax.scatter([x], [m["seed_value"]], s=SEED_S, color="black", linewidths=0,
                       zorder=6, gid="worst_seed")
        label = ax.text(i + BOX_W / 2 + MARK_PAD, y, m["label"], ha="left", va="center",
                        fontsize=f3.TICKNUM_FS, color="black", zorder=6, gid="worst_label")
        _flip_label_if_outside(ax, label, i - BOX_W / 2 - MARK_PAD)


def _flip_label_if_outside(ax, label, x_left) -> None:
    """Move a row-1 label to the left of its dot band if, on the right, it leaves the
    panel or touches the title."""
    fig = ax.figure
    renderer = fig.canvas.get_renderer()
    b = label.get_window_extent(renderer)
    panel = ax.get_window_extent(renderer)
    title = ax.title.get_window_extent(renderer)
    if b.x1 > panel.x1 or b.y1 > panel.y1 or b.overlaps(title):
        label.set_x(x_left)
        label.set_ha("right")


def _row_title(k: int, c: dict, slice_opt: str) -> str:
    t = c["target"]
    if k == 0:
        head = f"Worst trained vs random: {_where(t)}, seed {c['member']}"
        pair = "trained vs random"
    else:
        head = f"Worst trained vs input: {_where(t)}"
        pair = "trained vs input"
    if c["all_nan"]:
        which = "top slice: per-slice Pearson NaN for all 10 candidates"
    else:
        which = "worst slice" if slice_opt == "worst" else "top slice"
    psp = "n/a" if not np.isfinite(c["psp"]) else f"{c['psp']:.2f}"
    return (f"{head}\nSlice {_slice_name(c['step'], c['comp'])} ({which}) · {pair}: "
            f"ρ {c['rho']:.2f} · τ {c['tau']:.2f} · per-slice Pearson {psp}")


def _d2_caption_notes(set_name, n_targets, cases, corr, mode, topk_k, n, ylim, rank_scale,
                      seed_std, slice_opt, devices, row1_only=False) -> list[str]:
    """The full figure's notes, or with `row1_only` those of the row-1-only companion: the
    same notes minus every one about rows 2–3, the slice, the rankings, the maps and the
    rings. Nothing is reworded, so the companion's notes are a subset of the full ones."""
    label = "random set" if set_name == TG.RANDOM else f"high-error set {set_name}"
    row1 = [   # notes that hold for row 1 alone
        f"Metric in use: ρ = {P.metric_label(corr, mode, topk_k)}; τ = Kendall τ between "
        f"166-row rankings ({mode}). Set: {label}, {n_targets} targets with metrics. Row 1 "
        "y-labels name the metric only; the mode is the one given here.",
        "Row 1: one dot per target, its mean over the 5 seeds (T–R, R–X) or the 10 seed "
        "pairs (R–R); T–X is a single value per target. Box plot over the dots (median, "
        "quartiles, whiskers at 1.5 IQR)."
        + (" Thin vertical bars: ±1 sample std (ddof = 1) per target over seeds or pairs."
           if seed_std else ""),
        P.CAPTION_ABS,
        P.CAPTION_TAU_X,
    ]
    device = f"Device: {', '.join(devices)} (from the metrics CSV)."
    extension = (f"The metric y-axis is extended below −0.2 to {ylim[0]:g} (the same in "
                 "both panels) so that no value or error bar is clipped." if ylim[2] else None)
    if row1_only:
        return row1 + [device] + ([extension] if extension else [])
    notes = row1 + [
        "Row 2: the (target, seed) pair of the set with the highest ρ between trained and "
        "random IG. Row 3: the target of the set with the highest ρ between trained IG and the "
        "input X. Both are worst cases, chosen on purpose.",
        "Black open rings in row 1 mark the targets shown in rows 2 (T–R column) and 3 (T–X "
        "column), labelled with their row; the small black filled marker is the row 2 seed's "
        "own value, since a dot is the mean over seeds.",
        "The slice shown in rows 2–3 is one component at one input step, the same in both maps "
        "of a row. Candidates are the trained model's top 10 rows in the full-grid ranking; "
        + ("the one shown has the highest per-slice Pearson (absolute values, nodes inside the "
           "crop, identity entry excluded) between the two tensors of the row."
           if slice_opt == "worst" else "the one shown is the trained model's top row.")
        + " Titles give ρ and τ of the whole tensors and the per-slice Pearson of the slice."
        + (" The per-slice Pearson includes the target node, which the map colour scale "
           "excludes: when the target node dominates the slice, the per-slice Pearson can be "
           "near 1 while the visible maps differ." if slice_opt == "worst" else ""),
        f"Maps: signed values, colour scale from the panel's own max |value| with the target "
        f"node excluded from the scale only. " + P.map_caption()
        + f" Rankings: top {n} of 166 rows (component × input step), full-grid shares; the "
        "bold row is the slice shown in the map of that row.",
        device,
    ]
    for k, c in enumerate(cases):
        if c["all_nan"]:
            notes.append(f"Row {k + 2}: the per-slice Pearson is NaN for all 10 candidate "
                         "slices (constant inside the crop), so the trained model's top slice "
                         "is shown instead.")
    notes.append("The share axes of the rankings differ between rows: rows 2 and 3 each have "
                 "their own scale, shared by the two ranking panels of that row."
                 if rank_scale == "row" else
                 "All ranking panels share one share axis.")
    if mode == "crop":
        notes.append("Rankings are full-grid; τ in the titles is computed in crop mode from "
                     "crop shares, which are not drawn.")
    if extension:
        notes.append(extension)
    return notes


# ── D3_t ──────────────────────────────────────────────────────────────────────

COMPARISON_NAMES = {"trained_vs_random": "trained vs. random", "random_vs_random": "random vs. random",
                    "trained_vs_input": "trained vs. input", "random_vs_input": "random vs. input"}


def _summary(rows, key, comp) -> tuple[float, float, float]:
    """(mean over targets of the per-target mean, median and max over targets of the
    per-target std). NaN std for trained vs input."""
    means = np.array([r[key][comp][0] for r in rows])
    stds = np.array([r[key][comp][1] for r in rows])
    if comp == "trained_vs_input":
        return float(np.mean(means)), float("nan"), float("nan")
    return float(np.mean(means)), float(np.median(stds)), float(np.max(stds))


def _num(v: float) -> str:
    s = f"{v:.2f}"
    return f"${s}$" if s.startswith("-") else s        # math-mode minus


def render_d3_t():
    cfg, o = figures.cfg, figures.opts
    corr, mode, set_name = o["corr"], o["mode"], o["set"]
    section = "D3_t"
    if set_name not in cfg["active_sets"]:
        raise ValueError(f"{section}: set {set_name} is not in active_sets "
                         f"{cfg['active_sets']} of {cfg.source}")
    if _wait_for_files(section, cfg, [TG.RANDOM, set_name], corr, mode):
        return None
    topk_k = cfg["metrics"]["topk_k"]
    csv = _metrics_path(cfg, corr, mode)
    rho, tau = P.load_metric_records(csv, corr, mode, topk_k)
    sets = [(s, _load_set(cfg, s, rho, tau)) for s in (TG.RANDOM, set_name)]
    empty = [_set_label(s) for s, rows in sets if not rows]
    if empty:
        figures.waiting(section, f"metrics rows of the {' and '.join(empty)} targets in "
                        f"{_rel(cfg, csv)}", _metrics_cmd(cfg, corr, mode))
        return None

    import pandas as pd  # noqa: PLC0415

    records = []
    for s, rows in sets:
        for comp in P.COMPARISONS:
            rm, rmed, rmax = _summary(rows, "rho", comp)
            tm, tmed, tmax = _summary(rows, "tau", comp)
            records.append({"Target set": f"{_set_label(s)} (n={len(rows)})",
                            "Comparison": COMPARISON_NAMES[comp],
                            "ρ mean": rm, "ρ std (median / max)": (rmed, rmax),
                            "τ mean": tm, "τ std (median / max)": (tmed, tmax)})

    def std_cell(pair, tex):
        if not all(np.isfinite(pair)):
            return "–" if not tex else "--"
        a, b = pair
        return f"{_num(a)} / {_num(b)}" if tex else f"{a:.2f} / {b:.2f}"

    ids = [r["target"].target_id for _, rows in sets for r in rows]
    counts = ", ".join(f"{_set_label(s)} n = {len(rows)}" for s, rows in sets)
    rho_label = P.metric_label(corr, mode, topk_k)
    lines = [
        f"% D3_t: {rho_label} (rho) and Kendall tau ({mode}) between 166-row rankings.",
        f"% Targets with metrics: {counts}.",
        "% Mean: mean over targets of each target's mean over seeds (5) or seed pairs (10).",
        "% Std (median / max): median and max over targets of each target's sample std "
        "(ddof = 1) over seeds or pairs; trained vs. input has no seed spread.",
    ]
    if corr == "topk":
        lines.append(f"% rho is top-k overlap (k = {topk_k}) over the full tensor; tau "
                     f"follows mode = {mode}.")
    lines += ["% " + P.CAPTION_TAU_X,
              "% " + P.CAPTION_ABS,
              f"% Device: {', '.join(_devices(rho, ids))} (from the metrics CSV).",
              r"\begin{tabular}{llcccc}",
              r"\toprule",
              r"Target set & Comparison & $\rho$ mean & $\rho$ std (median / max) "
              r"& $\tau$ mean & $\tau$ std (median / max) \\",
              r"\midrule"]
    for i, r in enumerate(records):
        if i == len(P.COMPARISONS):
            lines.append(r"\midrule")
        lines.append(" & ".join([r["Target set"], r["Comparison"], _num(r["ρ mean"]),
                                 std_cell(r["ρ std (median / max)"], True), _num(r["τ mean"]),
                                 std_cell(r["τ std (median / max)"], True)]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    # first line: the run's IG step count, as a LaTeX comment (nothing changes when compiled)
    text = "\n".join([f"% {figures.steps_line().rstrip('.')}", *lines]) + "\n"
    figures.save_table(text, figures.stem(section), figures.subdir(section))

    df = pd.DataFrame([{**r, "ρ mean": f"{r['ρ mean']:.2f}", "τ mean": f"{r['τ mean']:.2f}",
                        "ρ std (median / max)": std_cell(r["ρ std (median / max)"], False),
                        "τ std (median / max)": std_cell(r["τ std (median / max)"], False)}
                       for r in records])
    from IPython.display import display  # noqa: PLC0415

    display(df)
    return text
