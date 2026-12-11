"""D1 section of the figure notebook: the 4×4 sanity check on the two Fig. 3 targets.

Design: "D1" in neurips_review_D_XAI_sanity_checks.md. Columns 1–2 are Laura
temperature@925, columns 3–4 Laura precipitation; rows are metrics, trained, the most
similar random seed, and the input X. Reads only the store and `metrics/laura_metrics.csv`.
"""

from __future__ import annotations

import json

import numpy as np

from . import figures
from . import plot_common as P
from . import store

SECTION = "D1"
STEP_T6H = 0
# Map title, ranking title and ranking y-label per row (2 trained, 3 random, 4 input); the
# ρ / τ against the trained model go on a second line in rows 3–4.
ROW_LABELS = (
    ("IG attribution | trained", "Ranked input fields | trained", P.RANK_YLABEL),
    ("IG attribution | random seed {seed}", "Ranked input fields | random {seed}", P.RANK_YLABEL),
    ("input", "Input fields ranked by magnitude", P.INPUT_RANK_YLABEL),
)
STEP_LEGEND_LOC = ("upper right", "upper right", "lower right")     # rows 2, 3, 4


def laura_targets(cfg) -> list[dict]:
    """The two Laura targets: id, component, grid node and the node's (lat, lon).

    The node is picked with the same formula as run_02_laura.py and figure3_builder."""
    from .targets import grid_latlon  # noqa: PLC0415

    lat, lon = grid_latlon()
    la, lo = cfg["laura"]["lat"], cfg["laura"]["lon"]
    node = int(np.argmin((lat - la) ** 2 + (((lon - lo + 180) % 360) - 180) ** 2))
    return [dict(target_id=store.make_target_id(cfg["laura"]["time"], node, comp),
                 component=comp, node=node, latlon=(float(lat[node]), float(lon[node])))
            for comp in cfg["laura"]["components"]]


def _missing(cfg, targets) -> list[str]:
    missing = [f"attributions/{t['target_id']}/done" for t in targets
               if not store.is_done(cfg.attributions_dir, t["target_id"])]
    if not (cfg.metrics_dir / "laura_metrics.csv").is_file():
        missing.append("metrics/laura_metrics.csv")
    return missing


def render_d1():
    cfg, o = figures.cfg, figures.opts
    targets = laura_targets(cfg)
    missing = _missing(cfg, targets)
    if missing:
        figures.waiting(SECTION, f"the Laura data: {', '.join(missing)}", "Step 1, task 05")
        return None

    import matplotlib.pyplot as plt  # noqa: PLC0415

    f3 = figures.builder()
    corr, mode, n = o["corr"], o["mode"], o["rank_top_n"]
    topk_k = cfg["metrics"]["topk_k"]
    rho, tau = P.load_metric_records(cfg.metrics_dir / "laura_metrics.csv", corr, mode, topk_k)

    # ── data per target ──────────────────────────────────────────────────────
    for t in targets:
        tid = t["target_id"]
        t["rho"], t["tau"] = P.comparison_stats(rho, tid), P.comparison_stats(tau, tid)
        tvr = rho[(rho["target_id"] == tid) & (rho["comparison"] == "trained_vs_random")]
        best = tvr.loc[tvr["value"].idxmax(), "member"]      # first on ties
        t["seed"] = best
        t["seed_rho"] = P.record_value(rho, tid, "trained_vs_random", best)
        t["seed_tau"] = P.record_value(tau, tid, "trained_vs_random", best)
        t["x_rho"] = P.record_value(rho, tid, "trained_vs_input", "")
        t["x_tau"] = P.record_value(tau, tid, "trained_vs_input", "")
        rnd = f"random_{best}"
        t["tensors"] = store.load_target(cfg.attributions_dir, tid, ("trained", rnd, "input"))
        ranks = store.load_rankings(cfg.attributions_dir, tid)
        t["ranks"] = [ranks["trained"], ranks[rnd], ranks["input"]]
        t["tensor_rows"] = [t["tensors"]["trained"], t["tensors"][rnd], t["tensors"]["input"]]
        t["meta"] = json.loads((cfg.attributions_dir / tid / store.DONE).read_text())

    all_ranks = [r for t in targets for r in t["ranks"]]
    xlims = P.rank_xlims([[t["ranks"][row] for t in targets] for row in range(3)], n,
                         o["rank_scale"])
    orient = o["rank_orient"]
    lows = [m - (s if np.isfinite(s) else 0.0)
            for t in targets for st in (t["rho"], t["tau"]) for (m, s, _) in st.values()]
    ylim = P.metric_ylim(lows, floor=P.D1_METRIC_AXIS_LO)

    # ── geometry, inches ─────────────────────────────────────────────────────
    # Four columns, every axes box spanning its column exactly; tick and row labels sit in
    # the gaps (L holds column 1's metric ticks) or in the band under each row.
    L, R, T, B = 0.25 + P.METRIC_YLAB_W, 0.10, 0.05, 0.05
    fig_w = o["d1_fig_w"]
    col_gap = o["d1_col_gap"]
    if orient == "horizontal":               # the row labels sit left of the bars
        col_gap = max(col_gap, P.rank_gutter(all_ranks, n))
    avail = fig_w - L - R - 2 * col_gap - o["d1_group_gap"]
    ratios = o["d1_width_ratios"]
    cw = [avail * r / sum(ratios) for r in ratios]
    xs = [L, L + cw[0] + col_gap]
    xs += [xs[1] + cw[1] + o["d1_group_gap"], 0.0]
    xs[3] = xs[2] + cw[2] + col_gap

    # titles of rows 2–4, broken where they would run over the panel letter
    titles = []
    for row in range(3):
        titles.append([])
        for j, t in enumerate(targets):
            mt, rt = _titles(row, t)
            first = 4 + 4 * row + 2 * j              # letters: row 1 a–d, then 4 per row
            titles[row] += [P.letter_safe_title(mt, cw[2 * j], first),
                            P.letter_safe_title(rt, cw[2 * j + 1], first + 1)]
    line_h = f3.TITLE_FS * 1.3 / 72
    row_title_h = [f3.TITLE_H + line_h * max(0, max(x.count("\n") + 1 for x in ts) - 2)
                   for ts in titles]

    title_h, hdr_h = f3.TITLE_H, f3.TITLE_FS * 1.6 / 72
    tick_h = f3.TICKLAB_FS * 2.2 / 72
    map_h = o["d1_map_h"]
    band = max(P.map_band(), P.rank_band(all_ranks, n, orient))
    row1_h = title_h + o["d1_metric_h"] + tick_h
    fig_h = (T + hdr_h + row1_h + sum(o["d1_row_gap"] + h + map_h + band for h in row_title_h)
             + B)

    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="white", dpi=f3.DISPLAY_DPI)
    top = fig_h - T

    # group headers: which target each half shows (the step key sits in every ranking)
    for j, t in enumerate(targets):
        xc = (xs[2 * j] + xs[2 * j + 1] + cw[2 * j + 1]) / 2
        fig.text(xc / fig_w, top / fig_h, f"Target: {P.short_component(t['component'])}",
                 ha="center", va="top", fontsize=f3.TITLE_FS, color=f3.TITLE_FC,
                 fontweight="bold", gid="header")
    y = top - hdr_h

    # row 1: metric bars — ρ in c1/c3, τ in c2/c4
    y -= title_h + o["d1_metric_h"]
    panels = []
    for j, t in enumerate(targets):
        for c, (stats, ttl, ylab) in enumerate(((t["rho"], P.RHO_TITLE, P.metric_ylabel(corr)),
                                                (t["tau"], P.TAU_TITLE, P.TAU_YLABEL))):
            col = 2 * j + c
            ax = P.axes_at(fig, xs[col], y, cw[col], o["d1_metric_h"])
            ax.set_gid(f"metric:r1:c{col + 1}")
            P.draw_metric_bars(ax, stats, ylim, P.letter_safe_title(ttl, cw[col], col),
                               ylab)
            panels.append(ax)
    y -= tick_h

    # rows 2–4: trained, random (most similar seed), input
    for row in range(3):
        y -= o["d1_row_gap"] + row_title_h[row]
        rank_ylabel = ROW_LABELS[row][2]
        cb = "x (norm.)" if row == 2 else "attr (norm.)"
        for j, t in enumerate(targets):
            mc, rc = 2 * j, 2 * j + 1
            ax = P.axes_at(fig, xs[mc], y - map_h, cw[mc], map_h)
            ax.set_gid(f"map:r{row + 2}:c{mc + 1}")
            P.draw_map_panel(ax, t["tensor_rows"][row], STEP_T6H, t["component"], t["node"],
                             t["latlon"], cw[mc], map_h, titles[row][mc], cb_label=cb)
            panels.append(ax)
            ax = P.axes_at(fig, xs[rc], y - map_h, cw[rc], map_h)
            ax.set_gid(f"rank:r{row + 2}:c{rc + 1}")
            P.draw_rank_panel(ax, t["ranks"][row], n, xlims[row], titles[row][rc],
                              highlight={P.slice_key(t["component"], STEP_T6H)},
                              orient=orient, ylabel=rank_ylabel,
                              step_legend=STEP_LEGEND_LOC[row])
            panels.append(ax)
        y -= map_h + band
    P.draw_letters(fig, panels)

    # dotted rule between the two targets, as in Fig. 3
    xd = (xs[1] + cw[1] + xs[2]) / 2
    fig.add_artist(plt.Line2D([xd / fig_w] * 2, [B / fig_h, (top - hdr_h) / fig_h],
                              transform=fig.transFigure, color=f3.UI_MUT, linewidth=.5,
                              linestyle=(0, (1, 2.2)), alpha=.6))

    name, sub = figures.stem(SECTION), figures.subdir(SECTION)
    figures.save_figure(fig, name, sub)
    P.write_caption_notes(name, _caption_notes(targets, corr, mode, topk_k, n, ylim,
                                               o["rank_scale"]) + [figures.steps_line()], sub)
    plt.close(fig)
    return fig


def _titles(row: int, t: dict) -> tuple[str, str]:
    """(map title, ranking title) of row 2 + `row` for one target, before any line break:
    ρ against the trained model under the map title, τ under the ranking title (rows 3–4)."""
    map_t, rank_t, _ = ROW_LABELS[row]
    if row == 0:
        return map_t, rank_t
    rho, tau = (t["seed_rho"], t["seed_tau"]) if row == 1 else (t["x_rho"], t["x_tau"])
    return (map_t.format(seed=t["seed"]) + f"\nρ {rho:.2f}",
            rank_t.format(seed=t["seed"]) + f"\nτ {tau:.2f}")


def _caption_notes(targets, corr, mode, topk_k, n, ylim, rank_scale) -> list[str]:
    seeds = "; ".join(f"{t['component']}: seed {t['seed']}" for t in targets)
    devices = sorted({t["meta"]["device"] for t in targets})
    notes = [
        f"Metric in use: ρ = {P.metric_label(corr, mode, topk_k)}; τ = Kendall τ between "
        f"166-row rankings ({mode}). Bars: T–R trained vs random (mean ± 1 sample std, "
        "ddof = 1, over 5 seeds), R–R random vs random (10 seed pairs), T–X trained vs input "
        "(single value, no spread), R–X random vs input (5 seeds).",
        P.CAPTION_ABS,
        P.CAPTION_TAU_X,
        f"Row 1 y-labels name the metric only; the mode ({mode}) is the one above. The y-axis "
        "starts at 0.",
        f"Row 3 shows, per target, the random seed whose IG has the highest ρ against the "
        f"trained IG (the worst case): {seeds}. In rows 3–4, ρ against the trained IG is "
        "under the map's title and τ against the trained IG under the ranking's title.",
        f"Maps: the target's own component at t−6h, signed, colour scale from the panel's "
        "own max |value| with the target node excluded from the scale only. "
        + P.map_caption()
        + f" Rankings: top {n} of 166 rows (component × input step), full-grid shares; the "
        "bold row is the slice shown in the map of that row. Row 4: "
        "columns 2 and 4 are identical by construction (same timestep and node).",
        "Row 4 rankings are not attributions: each bar is a row's sum of |x| over all nodes, "
        "divided by the total over the 166 rows (normalized units; x is input − baseline). "
        "After per-feature normalization every row has about the same share (≈ 1/166), so the "
        "ranking is near-flat.",
        f"Device: {', '.join(devices)} (from the store meta).",
    ]
    notes.append("The share axes of the rankings differ between rows: each row (trained, "
                 "random, input) has its own scale, shared by both targets."
                 if rank_scale == "row" else
                 "All ranking panels share one share axis.")
    if mode == "crop":
        notes.append("Rankings are full-grid; τ in the titles is computed in crop mode from "
                     "crop shares, which are not drawn.")
    if ylim[2]:
        notes.append(f"The metric y-axis is extended below 0 to {ylim[0]:g} (the same in "
                     "every panel) so that no value or error bar is clipped; the dashed line "
                     "marks 0.")
    return notes
