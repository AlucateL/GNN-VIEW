"""Builder module behind `figures_sanity_D.ipynb`: options, `configure()`, the waiting note,
file naming and saving.

Design: "Figure notebook" in neurips_review_D_XAI_sanity_checks.md. The notebook's parameter
cell calls `configure(...)` once with every option; each section cell then calls one
`render_*()` function, which reads the current options from here (`opts`, `cfg`,
`output_root`), the way figure3_builder's renderers read its module globals.

Options come in three groups:
- technical (`config`, `corr`, `mode`, `set`, `slice`, `seed_std`, `rank_top_n`, `d4_log`,
  `rank_scale`). All but `config`, `d4_log` and `rank_scale` default to the YAML's `plot:` section; passing None also
  means "the YAML's value";
- layout of this module's own figures (`d1_*`, `d2_*`, `d4_*`, `d4n_*`, `d4nl_*`, `c1_*`, `c2_*`,
  `rank_orient`, ...);
- layout names figure3_builder already has (fonts, colorbar, ranking gutter, DPI).
  They are passed through to `f3.configure` at render time, not copied; None keeps the
  builder's own default.

`configure()` checks the whole new option set before committing any of it, so a rejected
call changes nothing. Nothing is cached across calls: every render re-reads from disk.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

from . import config as C
from . import env_setup  # noqa: F401  (DATA_ROOT, NEURAL_LAM_PATH, sys.path)

REPO_ROOT = env_setup.REPO_ROOT
NOTEBOOKS_DIR = REPO_ROOT / "notebooks"

# ── option names ──────────────────────────────────────────────────────────────

TECH_DEFAULTS = {
    "config": C.DEFAULT_CONFIG_PATH,
    "corr": None,           # None = plot.corr from the YAML
    "mode": None,
    "set": None,
    "slice": None,
    "seed_std": None,
    "rank_top_n": None,
    "d4_log": "off",        # no YAML key, on purpose
    "rank_scale": "row",    # no YAML key, on purpose
}
YAML_BACKED = ("corr", "mode", "set", "slice", "seed_std", "rank_top_n")
CHOICES = {
    "corr": ("spearman", "pearson", "topk"),
    "mode": ("full", "crop"),
    "slice": ("worst", "top"),
    "seed_std": ("off", "on"),
    "d4_log": ("off", "on"),
    "rank_scale": ("row", "figure"),
    "rank_orient": ("vertical", "horizontal"),
}

# Inches unless stated. D2 and D4 defaults are starting points for tasks 12 and 13.
LAYOUT_DEFAULTS = {
    # D1, 4×4: columns map · ranking | map · ranking
    "d1_fig_w": 5.5,                       # figure width
    "d1_width_ratios": (1.0, 1.0, 1.0, 1.0),
    "d1_col_gap": 0.36,                    # map to its ranking (holds the ranking's ticks)
    "d1_group_gap": 0.40,                  # temperature block to precipitation block
    "d1_metric_h": 0.85,                   # row 1 (bar plots)
    "d1_map_h": 0.72,                      # rows 2–4 map height; rankings are as tall
    "d1_row_gap": 0.06,                    # clear space between rows
    # D2, 3×4: ρ (c1–c2) · τ (c3–c4) / map · map · ranking · ranking
    "d2_fig_w": 5.5,
    "d2_width_ratios": (1.0, 1.0, 1.0, 1.0),
    "d2_metric_h": 1.0,
    "d2_map_h": 0.72,                      # rankings are as tall
    # D4, 2 rows × 2 panels, own y-axis each: curves over the paired share
    "d4_fig_w": 5.5,
    "d4_panel_h": 1.8,                     # row 1 (curves)
    "d4_share_h": 0.9,                     # row 2 (paired share)
    # D4_new, 2 rows × 3 panels: single entries · fields · faithfulness correlation
    "d4n_fig_w": 5.5,
    "d4n_panel_h": 1.5,
    # D4_new_laura, 2 rows × 4 panels: temperature entries · fields | precipitation entries · fields
    "d4nl_fig_w": 5.5,
    "d4nl_panel_h": 1.5,
    # C1, 2×4: map · ranking | map · ranking over ρ · τ | ρ · τ (D1's columns)
    "c1_fig_w": 5.5,
    "c1_width_ratios": (1.0, 1.0, 1.0, 1.0),
    "c1_col_gap": 0.36,
    "c1_group_gap": 0.40,
    "c1_map_h": 0.72,                      # row 1 map height; rankings are as tall
    "c1_conv_h": 0.85,                     # row 2 convergence panels
    "c1_row_gap": 0.02,                    # inches; row 2 has one-line titles (2026-10-10)
    "c1_tick_rot": 90,                     # degrees, row 2 one-line tick labels "m (gap %)"
    # C2, 2×3: ρ · τ · completeness gap, one row per set
    "c2_fig_w": 5.5,
    "c2_width_ratios": (1.0, 1.0, 1.0),
    "c2_panel_h": 1.1,
    "c2_row_gap": 0.10,
    # shared
    "rank_orient": "vertical",             # D1/D2 ranking bars: "vertical" | "horizontal"
    "metric_ylab_w": 0.20,                 # D4 y-tick gutter
    "map_extent_km": 3600,                 # D1/D2 maps: height in km of the area drawn
}

# figure3_builder names passed through to f3.configure; None keeps the builder's value.
F3_DEFAULTS = {
    "FONT_S": 6.5, "FONT_XS": 5.0,         # FONT_* fan out to the six roles below
    "TITLE_FS": None, "AXLAB_FS": None, "TICKNUM_FS": None,
    "TICKLAB_FS": None, "LEGEND_FS": None, "CHIP_FS": None,
    "CB_H": None, "CB_GAP": None, "CB_LAB_H": None, "CB_LABELS": None,   # colorbar under a map
    "RANK_LABEL_W": None,                  # ranking row-label gutter; None = widest label
    "TITLE_H": None,                       # height a 2-line panel title takes
    "DISPLAY_DPI": None,                   # inline display
}

NAMES = tuple(TECH_DEFAULTS) + tuple(LAYOUT_DEFAULTS) + tuple(F3_DEFAULTS)

# ── state ─────────────────────────────────────────────────────────────────────

opts: dict = {}            # resolved: YAML-backed options never hold None here
cfg: C.Config | None = None
output_root: Path | None = None


def _check(new: dict, config: C.Config) -> None:
    for k, allowed in CHOICES.items():
        if new[k] not in allowed:
            raise ValueError(f"{k}: {new[k]!r} is not one of {allowed}")
    if new["set"] not in config["active_sets"]:
        raise ValueError(f"set: {new['set']!r} is not an active set of {config.source.name} "
                         f"{tuple(config['active_sets'])}")
    n = new["rank_top_n"]
    if not (isinstance(n, int) and not isinstance(n, bool) and n > 0):
        raise ValueError(f"rank_top_n: expected a positive int, got {n!r}")
    for k, default in LAYOUT_DEFAULTS.items():
        v = new[k]
        if isinstance(default, tuple):
            if not (isinstance(v, (tuple, list)) and len(v) == len(default)
                    and all(isinstance(x, (int, float)) and x > 0 for x in v)):
                raise ValueError(f"{k}: expected {len(default)} positive numbers, got {v!r}")
        elif isinstance(default, (int, float)):
            if not (isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0):
                raise ValueError(f"{k}: expected a non-negative number, got {v!r}")
        elif not isinstance(v, str):
            raise ValueError(f"{k}: expected a string, got {v!r}")
    v = new["map_extent_km"]
    if not (isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0):
        raise ValueError(f"map_extent_km: expected a positive number of km, got {v!r}")


def configure(**kw) -> None:
    """Set options by name. Unknown names and invalid values raise, and then nothing changes.

    Partial calls keep every other value. Setting `config` reloads that YAML and resets
    each YAML-backed option this same call does not set; None for a YAML-backed option
    also means "the YAML's value"."""
    global cfg, output_root
    unknown = sorted(set(kw) - set(NAMES))
    if unknown:
        raise KeyError(f"unknown option name(s): {', '.join(unknown)}; accepted: {', '.join(NAMES)}")
    new = {**opts, **kw}
    config = cfg
    if "config" in kw or config is None:
        if new["config"] is None:
            raise ValueError("config: expected a path to a YAML, got None")
        config = C.load_config(new["config"])
        for k in YAML_BACKED:
            if k not in kw:
                new[k] = None
    for k in YAML_BACKED:
        if new[k] is None:
            new[k] = config["plot"][k]
    _check(new, config)
    opts.clear()
    opts.update(new)
    cfg, output_root = config, config.output_root


def reset() -> None:
    """Every option back to its default (main config, YAML plot defaults)."""
    global cfg
    opts.clear()
    cfg = None
    configure(**TECH_DEFAULTS, **LAYOUT_DEFAULTS, **F3_DEFAULTS)


# ── waiting note, file names, saving ──────────────────────────────────────────

def waiting(section: str, what: str, where: str) -> None:
    """The one line a section prints instead of rendering when its data is missing."""
    print(f"{section}: waiting for {what} ({where})")


_STEMS = {
    "D1": "D1_{corr}-{mode}_top{rank_top_n}_scale-{rank_scale}",
    "D2_rand": "D2_rand_{corr}-{mode}_{slice}_top{rank_top_n}_std-{seed_std}_scale-{rank_scale}",
    "D2_top": "D2_top_{set}_{corr}-{mode}_{slice}_top{rank_top_n}_std-{seed_std}_scale-{rank_scale}",
    "D3_t": "D3_t_{set}_{corr}-{mode}",
    "D4": "D4_{set}_xlog-y{scale}",
    "D4_new": "D4_new_rand-{set}_xlog-y{scale}",
}
ROW1_SUFFIX = "_row1"      # D2's row-1-only companion
ONELINE_SUFFIX = "_oneline"  # D2 combined: the same four panels on one line
# D2's combined strip + box figure (rand on row 1, `set` on row 2): the D2_top `_row1` stem
# with `D2_top_` replaced by `D2_rand-top_`.
D2_COMBINED = "D2_rand-top"
_STEMS[D2_COMBINED] = _STEMS["D2_top"].replace("D2_top_", D2_COMBINED + "_", 1) + ROW1_SUFFIX
# IxG companion (rerun roots only): D2_IxG is the `_oneline` stem with an IxG row,
# `…_row1_oneline_with_IxG` (+ the name suffix); D4_new_IxG is D4_new with trained IxG, and
# carries no name suffix (it uses no IG).
D2_IXG = "D2_IxG"
_STEMS[D2_IXG] = _STEMS[D2_COMBINED] + ONELINE_SUFFIX + "_with_IxG"
D4N_IXG = "D4_new_IxG"
_STEMS[D4N_IXG] = "D4_new_IxG_rand-{set}_xlog-y{scale}"
# D4_new_IG-IxG (task 40): D4_new and D4_new_IxG in one 3 × 4 figure, rerun roots only. A
# linear y-axis only, whatever `d4_log`, and the name suffix (row 1 is IG at m = N).
D4N_IG_IXG = "D4_new_IG-IxG"
_STEMS[D4N_IG_IXG] = "D4_new_IG-IxG_rand-{set}_xlog-ylin"
SEEDMEAN_PART = "_seedmean"  # D4's seed-averaged version, before the axes part
PERTURBATION_DIR = "perturbation"

# IG completeness (neurips_review_IG_completeness.md): C1 and C2 live in
# `completeness/<corr>-<mode>`. `{c1_steps}` and C2's `{set}` come from the config's
# `completeness:` section, never from the options; `{yscale}` is passed by the caller,
# because every render writes all of its section's y-scale files: C1 three, C2 three
# (`_ylin`, `_ylog1m`, and `_ylin_gaplin`: `_ylin` with the gap column on a linear axis).
COMPLETENESS_DIR = "completeness"
COMPLETENESS_SECTIONS = ("C1", "C2")
YSCALES = ("lin", "log1m")                 # C2
C2_GAPLIN = "lin_gaplin"                   # C2's third file: `_ylin`, gap column linear
C2_FILES = (*YSCALES, C2_GAPLIN)
C1_YSCALES = ("lin", "log1m", "log")       # C1 also has `_ylog` (ρ, τ on a log axis)
_STEMS["C1"] = "C1_m{c1_steps}_{corr}-{mode}_y{yscale}"
_STEMS["C2"] = "C2_rand-{set}_{corr}-{mode}_y{yscale}"
CS_SUMMARY = "C_s_summary"

# D4_new_laura: one render writes three versions of the figure, so `{version}` is passed by
# the caller, as C1/C2's `{yscale}`; it is not an option.
D4NL_SECTION = "D4_new_laura"
D4NL_VERSIONS = ("bar", "scatter-lin", "scatter-log")
_STEMS[D4NL_SECTION] = "D4_new_laura_{version}"

# Paper-facing names (figure_renaming.md, D1–D8): (subfolder, code name) → paper label. A mapped
# figure and its caption notes are written as `<label>_<code name>`; everything else, and
# `stem()` itself, keeps the code name. Exact files only: other variants are not mapped.
PAPER_LABELS: dict[tuple[str, str], str] = {
    ("pearson-full", "D1_pearson-full_top10_scale-row"): "Fig_sanity_rand_1",
    ("pearson-full", "D2_rand-top_S2_pearson-full_worst_top10_std-off_scale-row_row1"):
        "Fig_sanity_rand_2",
    (PERTURBATION_DIR, "D4_new_laura_bar"): "Fig_sanity_del_1",
    (PERTURBATION_DIR, "D4_new_rand-S2_xlog-ylin"): "Fig_sanity_del_2",
    ("pearson-full", "D2_rand-top_S2_pearson-full_worst_top10_std-off_scale-row_row1_oneline"):
        "Fig_sanity_rand_2_oneline",
    ("pearson-full",
     "D2_rand-top_S2_pearson-full_worst_top10_std-off_scale-row_row1_oneline_with_IxG"):
        "Fig_sanity_rand_2_oneline_IG_IxG",
    (PERTURBATION_DIR, "D4_new_IG-IxG_rand-S2_xlog-ylin"): "Fig_sanity_del_2_IG_IxG",
    ("completeness/pearson-full", "C1_m64_pearson-full_ylin"): "Fig_complet_1",
    ("completeness/pearson-full", "C2_rand-S2_pearson-full_ylin_gaplin"): "Fig_complet_2",
}
_LABEL_RE = re.compile(r"[A-Za-z0-9_.-]+")


def _check_paper_labels(labels: dict) -> None:
    """The whole mapping: every label non-empty and file-name safe, no two output names equal.
    A bad mapping is a coding error, so it fails every render, naming the label."""
    seen: dict[tuple[str, str], str] = {}
    for (sub, name), label in labels.items():
        if not (isinstance(label, str) and _LABEL_RE.fullmatch(label)):
            raise ValueError(f"paper label {label!r} (for {sub}/{name}): expected letters, "
                             f"digits, '_', '-' or '.' only, non-empty")
        out = (sub, f"{label}_{name}")
        if out in seen:
            raise ValueError(f"paper labels {seen[out]!r} and {label!r} both give "
                             f"{sub}/{out[1]}")
        seen[out] = label


def paper_name(name: str, sub: str) -> str:
    """The file name (no extension) a figure or its caption notes are written under:
    `<label>_<name>` when (sub, name) is in PAPER_LABELS, else `name` unchanged."""
    _check_paper_labels(PAPER_LABELS)
    label = PAPER_LABELS.get((sub, name))
    return name if label is None else f"{label}_{name}"


def stem(section: str, row1: bool = False, seedmean: bool = False, **parts) -> str:
    """Output file stem for a section, from the current options; `parts` override them.
    `row1=True` names D2's row-1-only companion: the full figure's stem + `_row1`.
    `seedmean=True` names D4's seed-averaged version: `D4_<set>_seedmean_xlog-y<scale>`.
    C1 and C2 require `yscale` (C1: one of C1_YSCALES, C2: one of C2_FILES) and refuse a
    `set` part. D4_new_laura
    requires `version` (one of D4NL_VERSIONS); no other section takes it."""
    if section not in _STEMS:
        raise KeyError(f"unknown section {section!r}; expected one of {tuple(_STEMS)}")
    if section in COMPLETENESS_SECTIONS:
        allowed = C1_YSCALES if section == "C1" else C2_FILES
        if "yscale" not in parts:
            raise KeyError(f"{section} needs the yscale part, one of {allowed}")
        if parts["yscale"] not in allowed:
            raise ValueError(f"yscale: {parts['yscale']!r} is not one of {allowed} for {section}")
        if "set" in parts:
            raise KeyError(f"{section} takes its set from completeness.sets, not a set part")
        parts = dict(parts)
        yscale = parts.pop("yscale")
    elif "yscale" in parts:
        raise KeyError(f"{section} has no yscale part; only {COMPLETENESS_SECTIONS} do")
    version = None
    if section == D4NL_SECTION:
        if "version" not in parts:
            raise KeyError(f"{section} needs the version part, one of {D4NL_VERSIONS}")
        if parts["version"] not in D4NL_VERSIONS:
            raise ValueError(f"version: {parts['version']!r} is not one of {D4NL_VERSIONS}")
        parts = dict(parts)
        version = parts.pop("version")
    elif "version" in parts:
        raise KeyError(f"{section} has no version part; only {D4NL_SECTION} does")
    unknown = set(parts) - set(TECH_DEFAULTS)
    if unknown:
        raise KeyError(f"unknown stem part(s) {sorted(unknown)}")
    if row1 and section not in ("D2_rand", "D2_top"):
        raise KeyError(f"{section} has no row-1 companion; only D2_rand and D2_top do")
    if seedmean and section != "D4":
        raise KeyError(f"{section} has no seed-averaged version; only D4 does")
    v = {**opts, **parts}
    v["scale"] = "log" if v["d4_log"] == "on" else "lin"
    if section in COMPLETENESS_SECTIONS:
        comp = cfg["completeness"]
        v.update(yscale=yscale, c1_steps=comp["c1_steps"], set=comp["sets"][1])
    if version is not None:
        v["version"] = version
    out = _STEMS[section].format(**v) + (ROW1_SUFFIX if row1 else "")
    if seedmean:
        out = out.replace("_xlog-", SEEDMEAN_PART + "_xlog-", 1)
    return out


def subdir(section: str, **parts) -> str:
    """Output subfolder of a section: `<corr>-<mode>` for D1, D2, D2_IxG and D3_t (the string
    already in their file names), `perturbation` for D4, D4_new, D4_new_laura, D4_new_IxG and
    D4_new_IG-IxG, which do not depend on the metric,
    and `completeness/<corr>-<mode>` for C1 and C2."""
    if section not in _STEMS:
        raise KeyError(f"unknown section {section!r}; expected one of {tuple(_STEMS)}")
    if section in ("D4", "D4_new", D4NL_SECTION, D4N_IXG, D4N_IG_IXG):
        return PERTURBATION_DIR
    v = {**opts, **parts}
    if section in COMPLETENESS_SECTIONS:
        return f"{COMPLETENESS_DIR}/{v['corr']}-{v['mode']}"
    return f"{v['corr']}-{v['mode']}"


def cs_summary_path(**parts) -> Path:
    """The C_s summary file: `figures/completeness/C_s_summary.txt` for pearson-full, else
    `C_s_summary_<corr>-<mode>.txt` next to it, with the config's name suffix (`_m4`) under a
    rerun config. Only the path; the writer creates the folder."""
    unknown = set(parts) - {"corr", "mode"}
    if unknown:
        raise KeyError(f"unknown part(s) {sorted(unknown)}; only corr and mode")
    v = {**opts, **parts}
    metric = f"{v['corr']}-{v['mode']}"
    name = CS_SUMMARY if metric == "pearson-full" else f"{CS_SUMMARY}_{metric}"
    return figures_dir() / COMPLETENESS_DIR / f"{suffixed(name)}.txt"


def suffixed(name: str, *, suffix: bool = True) -> str:
    """`name` + the config's `name_suffix` (`_m<N>` under a rerun config, "" under the main one).
    The one place the suffix is applied; `suffix=False` opts out (files that carry no IG step
    count). Paper labels are looked up on the unsuffixed name, before this is applied."""
    return name + cfg["name_suffix"] if suffix else name


def steps_line() -> str:
    """The last line of every D caption notes and summary file: the IG step count of the run."""
    return f"IG: m = {cfg['ig']['steps']} steps, midpoint rule."


IXG_STEP_LINE = "IxG: one gradient at x."       # after steps_line() in D2_IxG
IXG_NO_STEPS_LINE = "IxG (no step count)."       # D4_new_IxG's last line: it uses no IG


def ixg_steps_lines() -> list[str]:
    """The last two lines of D2_IxG's caption notes: IG's step count, then IxG's."""
    return [steps_line(), IXG_STEP_LINE]


def figures_dir() -> Path:
    return cfg.figures_dir


def tables_dir() -> Path:
    return cfg.tables_dir


def check_subdir(sub: str) -> str:
    """A relative subfolder of one or two folder names (`pearson-full`, `completeness/pearson-full`)."""
    segs = sub.split("/") if isinstance(sub, str) else []
    if not (1 <= len(segs) <= 2 and all(seg and seg not in (".", "..") for seg in segs)):
        raise ValueError(f"output subfolder: expected one or two folder names, got {sub!r}")
    return sub


def save_figure(fig, name: str, sub: str, *, suffix: bool = True) -> Path:
    """`<output_root>/figures/<sub>/<suffixed(paper_name(name, sub))>.pdf`, cropped to the drawn
    content as figure3_builder does. `sub` (one or two levels) is required, so nothing is written
    to the top level. `name` is the unsuffixed code name."""
    out = figures_dir() / check_subdir(sub) / f"{suffixed(paper_name(name, sub), suffix=suffix)}.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor="white", bbox_inches="tight", pad_inches=0.02)
    print(f"saved {out.relative_to(REPO_ROOT) if out.is_relative_to(REPO_ROOT) else out}")
    return out


def save_table(text: str, name: str, sub: str, *, suffix: bool = True) -> Path:
    """`<output_root>/tables/<sub>/<suffixed(name)>.tex`. `sub` is required, as for figures.
    Tables get no paper label."""
    out = tables_dir() / check_subdir(sub) / f"{suffixed(name, suffix=suffix)}.tex"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(f"saved {out.relative_to(REPO_ROOT) if out.is_relative_to(REPO_ROOT) else out}")
    return out


# ── figure3_builder ───────────────────────────────────────────────────────────

_f3_base: dict = {}        # the builder's own values of the pass-through names, at import


def builder():
    """figure3_builder, loaded, with the pass-through layout names applied.

    Importing it forces `services.inference.DEVICE = "cpu"`, which is why only plotting code
    calls this. Each call first restores the builder's own values, then applies the current
    options, so a name set back to None really goes back."""
    if str(NOTEBOOKS_DIR) not in sys.path:
        sys.path.insert(0, str(NOTEBOOKS_DIR))
    import figure3_builder as f3  # noqa: PLC0415

    if not _f3_base:
        _f3_base.update({k: getattr(f3, k) for k in F3_DEFAULTS})
    f3.configure(**_f3_base)
    f3.configure(**{k: opts[k] for k in F3_DEFAULTS if opts[k] is not None})
    f3.configure(ATTR_SCALE="max", INPUT_STEP="t-6h", CROP_CENTER=None)
    f3.load()
    return f3


reset()
