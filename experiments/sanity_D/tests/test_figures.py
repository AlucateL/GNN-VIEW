"""figures.configure, the waiting note and the stem table (task 06). Nothing here renders."""

import re

import pytest

from sanity_d import config as C
from sanity_d import figures, sec_d2_d3, sec_d4, sec_d4_new, sec_d4_new_laura

DEV = "experiments/sanity_D/config_dev.yaml"


@pytest.fixture(autouse=True)
def _reset():
    figures.reset()
    yield
    figures.reset()


def test_unknown_name_rejected_and_listed():
    with pytest.raises(KeyError, match="corrr.*nope|nope.*corrr"):
        figures.configure(corrr="pearson", nope=1)


@pytest.mark.parametrize("kw", [
    {"corr": "kendall"}, {"mode": "half"}, {"slice": "best"}, {"seed_std": True},
    {"d4_log": "yes"}, {"rank_scale": "column"}, {"rank_top_n": 0}, {"rank_top_n": 2.5}, {"set": "S3"}, {"set": "S9"},
    {"d1_width_ratios": (1, 1)}, {"d1_fig_w": -1}, {"rank_orient": "diagonal"},
])
def test_invalid_value_rejected_and_nothing_changes(kw):
    before = dict(figures.opts)
    with pytest.raises(ValueError):
        figures.configure(**kw)
    assert figures.opts == before


@pytest.mark.parametrize("name", ["d1_rank_h", "d2_rank_h", "legend_loc"])
def test_removed_names_rejected_as_unknown(name):
    with pytest.raises(KeyError, match=name):
        figures.configure(**{name: None})


def test_rank_orient_default_and_not_in_stems():
    assert figures.opts["rank_orient"] == "vertical"
    stems = {s: figures.stem(s) for s in ("D1", "D2_rand", "D2_top", "D3_t", "D4")}
    figures.configure(rank_orient="horizontal")
    assert {s: figures.stem(s) for s in stems} == stems


def test_partial_call_keeps_other_values():
    figures.configure(corr="pearson", rank_top_n=5)
    figures.configure(mode="crop")
    assert (figures.opts["corr"], figures.opts["mode"], figures.opts["rank_top_n"]) == ("pearson", "crop", 5)


def test_none_means_yaml_value():
    figures.configure(corr="topk")
    figures.configure(corr=None)
    assert figures.opts["corr"] == C.load_config()["plot"]["corr"]


def test_setting_config_reloads_yaml_backed_defaults():
    dev = C.load_config(DEV)
    figures.configure(corr="pearson", mode="crop", rank_top_n=7, d1_fig_w=4.0)
    figures.configure(config=DEV, mode="crop")
    assert figures.cfg.source == dev.source
    assert figures.output_root == dev.output_root
    assert figures.opts["corr"] == dev["plot"]["corr"]          # reset from the YAML
    assert figures.opts["rank_top_n"] == dev["plot"]["rank_top_n"]
    assert figures.opts["mode"] == "crop"                       # set in the same call
    assert figures.opts["d1_fig_w"] == 4.0                      # not YAML-backed: kept


def test_exposes_names_cfg_output_root():
    assert {"config", "corr", "mode", "set", "slice", "seed_std", "rank_top_n", "d4_log", "rank_scale"} <= set(figures.NAMES)
    assert "FONT_S" in figures.NAMES and "d1_fig_w" in figures.NAMES
    assert figures.output_root == figures.cfg.output_root


def test_waiting_line_form(capsys):
    figures.waiting("D2_top", "the metrics of S2", "per_target_metrics_spearman-full.csv, Step 6")
    assert capsys.readouterr().out == (
        "D2_top: waiting for the metrics of S2 (per_target_metrics_spearman-full.csv, Step 6)\n")


@pytest.mark.parametrize("section, fn", [
    ("D2_rand", sec_d2_d3.render_d2_rand), ("D2_top", sec_d2_d3.render_d2_top),
    ("D2_rand-top", sec_d2_d3.render_d2_rand_top),
    ("D3_t", sec_d2_d3.render_d3_t), ("D4", sec_d4.render_d4),
    ("D4_new", sec_d4_new.render_d4_new),
    ("D4_new_laura", sec_d4_new_laura.render_d4_new_laura),
])
def test_stub_sections_print_one_waiting_line(capsys, tmp_path, section, fn):
    """Dev config with its output root moved to an empty tmp_path, so every section waits and
    nothing is written under the real root."""
    figures.configure(config=DEV)
    figures.cfg.as_dict()["output_root"] = tmp_path
    assert fn() is None
    out = capsys.readouterr().out.splitlines()
    assert len(out) == 1
    assert re.fullmatch(rf"{section}: waiting for .+ \(.+\)", out[0])


def test_d1_waits_without_data(capsys):
    """Dev root before make_dev_fixture.py: D1 waits instead of raising."""
    from sanity_d import sec_d1
    figures.configure(config=DEV)
    if not (figures.cfg.metrics_dir / "laura_metrics.csv").is_file():
        assert sec_d1.render_d1() is None
        out = capsys.readouterr().out.splitlines()
        assert len(out) == 1
        assert re.fullmatch(r"D1: waiting for .+ \(Step 1, task 05\)", out[0])
    else:
        pytest.skip("dev fixture already built")


def test_stem_table():
    figures.configure(corr="spearman", mode="full", rank_top_n=10, set="S2", slice="worst",
                      seed_std="off", d4_log="off", rank_scale="row")
    assert figures.stem("D1") == "D1_spearman-full_top10_scale-row"
    assert figures.stem("D2_rand") == "D2_rand_spearman-full_worst_top10_std-off_scale-row"
    assert figures.stem("D2_top") == "D2_top_S2_spearman-full_worst_top10_std-off_scale-row"
    assert figures.stem("D3_t") == "D3_t_S2_spearman-full"
    assert figures.stem("D4") == "D4_S2_xlog-ylin"
    assert figures.stem("D2_rand", row1=True) == "D2_rand_spearman-full_worst_top10_std-off_scale-row_row1"
    assert figures.stem("D2_top", row1=True) == "D2_top_S2_spearman-full_worst_top10_std-off_scale-row_row1"
    assert figures.stem("D2_rand-top") == "D2_rand-top_S2_spearman-full_worst_top10_std-off_scale-row_row1"
    assert figures.stem("D2_rand-top") == \
        figures.stem("D2_top", row1=True).replace("D2_top_", "D2_rand-top_")
    assert {s: figures.subdir(s) for s in ("D1", "D2_rand", "D2_top", "D2_rand-top", "D3_t")} == \
        dict.fromkeys(("D1", "D2_rand", "D2_top", "D2_rand-top", "D3_t"), "spearman-full")
    assert figures.subdir("D4") == "perturbation"
    figures.configure(corr="topk", mode="crop", rank_top_n=5, set="S1", slice="top",
                      seed_std="on", d4_log="on", rank_scale="figure")
    assert figures.stem("D1") == "D1_topk-crop_top5_scale-figure"
    assert figures.stem("D2_rand") == "D2_rand_topk-crop_top_top5_std-on_scale-figure"
    assert figures.stem("D2_top") == "D2_top_S1_topk-crop_top_top5_std-on_scale-figure"
    assert figures.stem("D3_t") == "D3_t_S1_topk-crop"
    assert figures.stem("D4") == "D4_S1_xlog-ylog"
    assert figures.stem("D2_top", row1=True) == "D2_top_S1_topk-crop_top_top5_std-on_scale-figure_row1"
    assert figures.stem("D2_rand-top") == "D2_rand-top_S1_topk-crop_top_top5_std-on_scale-figure_row1"
    assert {s: figures.subdir(s) for s in ("D1", "D2_rand", "D2_top", "D3_t")} == dict.fromkeys(
        ("D1", "D2_rand", "D2_top", "D3_t"), "topk-crop")
    assert figures.subdir("D4") == "perturbation"
    assert figures.stem("D1", corr="pearson") == "D1_pearson-crop_top5_scale-figure"   # parts override
    assert figures.subdir("D1", corr="pearson") == "pearson-crop"
    with pytest.raises(KeyError):
        figures.stem("D5")
    with pytest.raises(KeyError):
        figures.subdir("D5")
    for section in ("D1", "D3_t", "D4"):                         # only D2 has a companion
        with pytest.raises(KeyError):
            figures.stem(section, row1=True)


@pytest.mark.parametrize("log, scale", [("off", "lin"), ("on", "log")])
def test_d4_stems_both_versions(log, scale):
    """Task 21: the seed-0 and seed-averaged D4 stems, both in perturbation/."""
    figures.configure(set="S2", d4_log=log)
    assert figures.stem("D4") == f"D4_S2_xlog-y{scale}"
    assert figures.stem("D4", seedmean=True) == f"D4_S2_seedmean_xlog-y{scale}"
    assert figures.stem("D4", seedmean=True, set="S1") == f"D4_S1_seedmean_xlog-y{scale}"
    assert figures.subdir("D4") == "perturbation"
    for section in ("D1", "D2_rand", "D2_top", "D3_t"):          # only D4 has one
        with pytest.raises(KeyError):
            figures.stem(section, seedmean=True)


@pytest.mark.parametrize("log, scale", [("off", "lin"), ("on", "log")])
def test_d4_new_stem_and_folder(log, scale):
    """Task 26: `D4_new_rand-<set>_xlog-y{lin,log}` in perturbation/."""
    figures.configure(set="S2", d4_log=log)
    assert figures.stem("D4_new") == f"D4_new_rand-S2_xlog-y{scale}"
    assert figures.stem("D4_new", set="S1") == f"D4_new_rand-S1_xlog-y{scale}"
    assert figures.subdir("D4_new") == "perturbation"
    for kw in (dict(row1=True), dict(seedmean=True)):
        with pytest.raises(KeyError):
            figures.stem("D4_new", **kw)


def test_d4_new_laura_stems_and_folder():
    """Task 28: `D4_new_laura_{bar,scatter-lin,scatter-log}` in perturbation/, whatever the
    options; `version` is required here and refused everywhere else."""
    for kw in (dict(set="S2", d4_log="off"), dict(set="S1", d4_log="on", corr="topk")):
        figures.configure(**kw)
        for v in ("bar", "scatter-lin", "scatter-log"):
            assert figures.stem("D4_new_laura", version=v) == f"D4_new_laura_{v}"
        assert figures.subdir("D4_new_laura") == "perturbation"
    with pytest.raises(KeyError):
        figures.stem("D4_new_laura")                                # version is required
    for bad in ("scatter", "lin", "", None):
        with pytest.raises(ValueError):
            figures.stem("D4_new_laura", version=bad)
    for section in ("D1", "D2_rand", "D2_top", "D3_t", "D4", "D4_new"):
        with pytest.raises(KeyError):
            figures.stem(section, version="bar")
    for section in ("C1", "C2"):
        with pytest.raises(KeyError):
            figures.stem(section, yscale="lin", version="bar")
    for kw in (dict(row1=True), dict(seedmean=True), dict(yscale="lin")):
        with pytest.raises(KeyError):
            figures.stem("D4_new_laura", version="bar", **kw)
    assert "version" not in figures.NAMES
    with pytest.raises(KeyError):
        figures.configure(version="bar")


def test_d4nl_layout_defaults():
    assert (figures.opts["d4nl_fig_w"], figures.opts["d4nl_panel_h"]) == (5.5, 1.5)
    with pytest.raises(ValueError):
        figures.configure(d4nl_fig_w=-1)


def test_d4n_layout_defaults():
    assert (figures.opts["d4n_fig_w"], figures.opts["d4n_panel_h"]) == (5.5, 1.5)
    with pytest.raises(ValueError):
        figures.configure(d4n_panel_h=-1)


def test_d4_share_h_default_and_validated():
    assert figures.opts["d4_share_h"] == 0.9
    for bad in (-0.1, "1", True):
        with pytest.raises(ValueError):
            figures.configure(d4_share_h=bad)
    figures.configure(d4_share_h=1.2)
    assert figures.opts["d4_share_h"] == 1.2


def test_save_requires_one_subfolder(tmp_path):
    """Nothing can be written to the top level of figures/ or tables/."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures.configure(config=DEV)
    figures.cfg.as_dict()["output_root"] = tmp_path
    fig = plt.figure()
    for bad in BAD_SUBDIRS:
        with pytest.raises(ValueError):
            figures.save_figure(fig, "x", bad)
        with pytest.raises(ValueError):
            figures.save_table("x", "x", bad)
    with pytest.raises(TypeError):
        figures.save_figure(fig, "x")                         # subfolder is required
    assert figures.save_figure(fig, "x", "perturbation") == tmp_path / "figures/perturbation/x.pdf"
    assert figures.save_table("t", "x", "pearson-full") == tmp_path / "tables/pearson-full/x.tex"
    assert figures.save_figure(fig, "x", "completeness/pearson-full") == \
        tmp_path / "figures/completeness/pearson-full/x.pdf"
    plt.close(fig)


# ── IG completeness (neurips_review_IG_completeness task 01) ─────────────────

BAD_SUBDIRS = ("", ".", "..", "/a", "a/", "a//b", "a/b/c", "./a", "a/..", "../a", "/", None, 3)


@pytest.mark.parametrize("sub", ["pearson-full", "perturbation", "completeness/pearson-full", "a/b"])
def test_check_subdir_accepts_one_or_two_levels(sub):
    assert figures.check_subdir(sub) == sub


@pytest.mark.parametrize("sub", BAD_SUBDIRS)
def test_check_subdir_rejects(sub):
    with pytest.raises(ValueError):
        figures.check_subdir(sub)


def test_d_subdirs_still_pass_check_subdir():
    """One-level behaviour is unchanged: every D section's folder still passes."""
    for corr in figures.CHOICES["corr"]:
        for mode in figures.CHOICES["mode"]:
            figures.configure(corr=corr, mode=mode)
            for section in ("D1", "D2_rand", "D2_top", "D2_rand-top", "D3_t", "D4", "D4_new"):
                sub = figures.subdir(section)
                assert "/" not in sub and figures.check_subdir(sub) == sub


@pytest.mark.parametrize("yscale", ["lin", "log1m"])
def test_completeness_stems_main_config(yscale):
    figures.configure(corr="pearson", mode="full", set="S1")      # the notebook's set is not used
    assert figures.stem("C1", yscale=yscale) == f"C1_m64_pearson-full_y{yscale}"
    assert figures.stem("C2", yscale=yscale) == f"C2_rand-S2_pearson-full_y{yscale}"
    assert figures.stem("C1", yscale=yscale, corr="spearman", mode="crop") == \
        f"C1_m64_spearman-crop_y{yscale}"
    assert figures.stem("C2", yscale=yscale, corr="topk") == f"C2_rand-S2_topk-full_y{yscale}"


def test_c1_has_a_log_file_and_c2_does_not():
    figures.configure(corr="pearson", mode="full")
    assert figures.C1_YSCALES == ("lin", "log1m", "log") and figures.YSCALES == ("lin", "log1m")
    assert figures.stem("C1", yscale="log") == "C1_m64_pearson-full_ylog"
    with pytest.raises(ValueError):
        figures.stem("C2", yscale="log")
    assert figures.C2_FILES == ("lin", "log1m", "lin_gaplin")
    assert figures.stem("C2", yscale="lin_gaplin") == "C2_rand-S2_pearson-full_ylin_gaplin"
    with pytest.raises(ValueError):
        figures.stem("C1", yscale="lin_gaplin")


@pytest.mark.parametrize("yscale", ["lin", "log1m"])
def test_completeness_stems_dev_config(yscale):
    figures.configure(config=DEV, corr="pearson", mode="full")
    assert figures.stem("C1", yscale=yscale) == f"C1_m16_pearson-full_y{yscale}"
    assert figures.stem("C2", yscale=yscale) == f"C2_rand-S2_pearson-full_y{yscale}"


def test_completeness_stem_parts_rules():
    for section in ("C1", "C2"):
        with pytest.raises(KeyError):
            figures.stem(section)                                   # yscale is required
        with pytest.raises(ValueError):
            figures.stem(section, yscale="log10")
        with pytest.raises(KeyError):
            figures.stem(section, yscale="lin", set="S2")           # set comes from the config
        with pytest.raises(KeyError):
            figures.stem(section, yscale="lin", c1_steps=32)
        for kw in (dict(row1=True), dict(seedmean=True)):
            with pytest.raises(KeyError):
                figures.stem(section, yscale="lin", **kw)
    for section in ("D1", "D2_rand", "D2_top", "D3_t", "D4", "D4_new"):
        with pytest.raises(KeyError):
            figures.stem(section, yscale="lin")
    assert "yscale" not in figures.NAMES
    with pytest.raises(KeyError):
        figures.configure(yscale="lin")


def test_completeness_subdir():
    figures.configure(corr="pearson", mode="full")
    assert figures.subdir("C1") == figures.subdir("C2") == "completeness/pearson-full"
    assert figures.subdir("C2", corr="spearman", mode="crop") == "completeness/spearman-crop"
    figures.configure(corr="topk", mode="crop")
    assert figures.subdir("C1") == "completeness/topk-crop"
    assert figures.check_subdir(figures.subdir("C1")) == "completeness/topk-crop"


def test_cs_summary_path():
    figures.configure(corr="pearson", mode="full")
    base = figures.cfg.figures_dir / "completeness"
    assert figures.cs_summary_path() == base / "C_s_summary.txt"
    assert figures.cs_summary_path(corr="spearman") == base / "C_s_summary_spearman-full.txt"
    assert figures.cs_summary_path(mode="crop") == base / "C_s_summary_pearson-crop.txt"
    figures.configure(corr="topk", mode="crop")
    assert figures.cs_summary_path() == base / "C_s_summary_topk-crop.txt"
    assert figures.cs_summary_path(corr="pearson", mode="full") == base / "C_s_summary.txt"
    with pytest.raises(KeyError):
        figures.cs_summary_path(set="S2")


def test_cs_summary_path_under_a_rerun_config():
    figures.configure(config="experiments/sanity_D/config_m4.yaml", corr="pearson", mode="full")
    base = figures.cfg.figures_dir / "completeness"
    assert figures.cfg.figures_dir == figures.cfg.output_root / "figures"
    assert figures.cs_summary_path() == base / "C_s_summary_m4.txt"
    assert figures.cs_summary_path(corr="spearman", mode="crop") == base / "C_s_summary_spearman-crop_m4.txt"


# ── paper labels (figure_renaming task 01) ────────────────────────────────────

PAPER_NAMES = {
    ("pearson-full", "D1_pearson-full_top10_scale-row"):
        "Fig_sanity_rand_1_D1_pearson-full_top10_scale-row",
    ("pearson-full", "D2_rand-top_S2_pearson-full_worst_top10_std-off_scale-row_row1"):
        "Fig_sanity_rand_2_D2_rand-top_S2_pearson-full_worst_top10_std-off_scale-row_row1",
    ("perturbation", "D4_new_laura_bar"): "Fig_sanity_del_1_D4_new_laura_bar",
    ("perturbation", "D4_new_rand-S2_xlog-ylin"): "Fig_sanity_del_2_D4_new_rand-S2_xlog-ylin",
    ("pearson-full", "D2_rand-top_S2_pearson-full_worst_top10_std-off_scale-row_row1_oneline"):
        "Fig_sanity_rand_2_oneline_D2_rand-top_S2_pearson-full_worst_top10_std-off_scale-row_row1_oneline",
    ("pearson-full",
     "D2_rand-top_S2_pearson-full_worst_top10_std-off_scale-row_row1_oneline_with_IxG"):
        "Fig_sanity_rand_2_oneline_IG_IxG_D2_rand-top_S2_pearson-full_worst_top10_std-off_scale-row_row1_oneline_with_IxG",
    ("perturbation", "D4_new_IG-IxG_rand-S2_xlog-ylin"):                     # sanity_D task 43
        "Fig_sanity_del_2_IG_IxG_D4_new_IG-IxG_rand-S2_xlog-ylin",
    ("completeness/pearson-full", "C1_m64_pearson-full_ylin"): "Fig_complet_1_C1_m64_pearson-full_ylin",
    ("completeness/pearson-full", "C2_rand-S2_pearson-full_ylin_gaplin"):
        "Fig_complet_2_C2_rand-S2_pearson-full_ylin_gaplin",
}


def test_paper_labels_are_exactly_the_mapped_files():
    assert set(figures.PAPER_LABELS) == set(PAPER_NAMES)
    for (sub, name), want in PAPER_NAMES.items():
        assert figures.paper_name(name, sub) == want


@pytest.mark.parametrize("name, sub", [
    ("D4_new_rand-S2_xlog-ylog", "perturbation"),              # unmapped name, mapped subfolder
    ("D4_new_laura_scatter-lin", "perturbation"),
    ("D4_new_IG-IxG_rand-S1_xlog-ylin", "perturbation"),       # S1: no label (task 43)
    ("D1_pearson-full_top10_scale-row", "spearman-full"),      # mapped name, wrong subfolder
    ("C1_m64_pearson-full_ylin", "pearson-full"),
    ("C1_m16_pearson-full_ylin", "completeness/pearson-full"),
    ("C2_rand-S2_pearson-full_ylin", "completeness/pearson-full"),
    ("D4_new_rand-S2_summary", "perturbation"),                # summaries
    ("D4_new_laura_summary", "perturbation"),
    ("C_s_summary", "completeness"),
])
def test_paper_name_leaves_unmapped_names_unchanged(name, sub):
    assert figures.paper_name(name, sub) == name


def test_stem_still_returns_the_code_name():
    figures.configure(corr="pearson", mode="full", set="S2", d4_log="off")
    assert figures.stem("D4_new") == "D4_new_rand-S2_xlog-ylin"
    assert figures.stem("D4_new_laura", version="bar") == "D4_new_laura_bar"


@pytest.mark.parametrize("bad", ["", "a/b", "a b", "Fig 1", "x\n"])
def test_bad_paper_label_fails_every_render_naming_it(monkeypatch, bad):
    monkeypatch.setattr(figures, "PAPER_LABELS",
                        {**figures.PAPER_LABELS, ("perturbation", "X"): bad})
    for name, sub in (("X", "perturbation"), ("unmapped", "pearson-full")):
        with pytest.raises(ValueError) as e:
            figures.paper_name(name, sub)
        assert repr(bad) in str(e.value)


def test_two_labels_giving_the_same_file_name_fail_naming_both(monkeypatch):
    monkeypatch.setattr(figures, "PAPER_LABELS", {("p", "B_C"): "A", ("p", "C"): "A_B"})
    with pytest.raises(ValueError) as e:
        figures.paper_name("unmapped", "p")
    assert "'A'" in str(e.value) and "'A_B'" in str(e.value) and "A_B_C" in str(e.value)


def test_writers_prefix_mapped_files_only(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sanity_d import plot_common as P

    figures.configure(config=DEV)
    figures.cfg.as_dict()["output_root"] = tmp_path
    fig = plt.figure()
    out = tmp_path / "figures/perturbation"
    mapped, plain = "D4_new_rand-S2_xlog-ylin", "D4_new_rand-S2_xlog-ylog"
    pre = "Fig_sanity_del_2_" + mapped
    assert figures.save_figure(fig, mapped, "perturbation") == out / f"{pre}.pdf"
    assert P.write_caption_notes(mapped, ["a"], "perturbation") == out / f"{pre}_caption_notes.txt"
    assert figures.save_figure(fig, plain, "perturbation") == out / f"{plain}.pdf"
    assert P.write_caption_notes(plain, ["a"], "perturbation") == out / f"{plain}_caption_notes.txt"
    plt.close(fig)
    assert sorted(p.name for p in out.iterdir()) == sorted(
        [f"{pre}.pdf", f"{pre}_caption_notes.txt", f"{plain}.pdf", f"{plain}_caption_notes.txt"])
    assert sorted(p.name for p in tmp_path.rglob("*") if p.is_file()) == sorted(
        p.name for p in out.iterdir())                           # no unprefixed copy anywhere


# ── rerun configs: `_m<N>` names, step-count line, old D4 (sanity_D task 30) ──

M4 = "experiments/sanity_D/config_m4.yaml"
D2C = "D2_rand-top_S2_pearson-full_worst_top10_std-off_scale-row_row1"
D2C_S1 = D2C.replace("_S2_", "_S1_")


def _m6_config(tmp_path):
    """A synthetic config_m6.yaml (6 is not in completeness.steps), rooted under tmp_path/m6."""
    import yaml
    raw = yaml.safe_load((C.REPO_ROOT / M4).read_text())
    raw.update(output_root=str(tmp_path / "m6"), name_suffix="_m6")
    raw["ig"]["steps"] = 6
    path = tmp_path / "config_m6.yaml"
    path.write_text(yaml.safe_dump(raw))
    return str(path)


def _written_names(tmp_path):
    """Every writer once, under the current config, with its output root moved to tmp_path."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sanity_d import plot_common as P

    figures.cfg.as_dict()["output_root"] = tmp_path
    fig = plt.figure()
    names = {}
    for key, name, sub in [
        ("D1", figures.stem("D1"), figures.subdir("D1")),
        ("D2c", figures.stem(figures.D2_COMBINED), figures.subdir(figures.D2_COMBINED)),
        ("oneline", figures.stem(figures.D2_COMBINED) + figures.ONELINE_SUFFIX,
         figures.subdir(figures.D2_COMBINED)),
        ("d2_ixg", figures.stem(figures.D2_IXG), figures.subdir(figures.D2_IXG)),
        ("d2_ixg_S1", figures.stem(figures.D2_IXG, set="S1"), figures.subdir(figures.D2_IXG)),
        ("D4_new", figures.stem("D4_new"), figures.subdir("D4_new")),
        ("D4_new_ylog", figures.stem("D4_new", d4_log="on"), figures.subdir("D4_new")),
        ("igx", figures.stem(figures.D4N_IG_IXG), figures.subdir(figures.D4N_IG_IXG)),
        ("igx_S1", figures.stem(figures.D4N_IG_IXG, set="S1"), figures.subdir(figures.D4N_IG_IXG)),
        ("laura_bar", figures.stem("D4_new_laura", version="bar"), figures.subdir("D4_new_laura")),
    ]:
        names[key] = figures.save_figure(fig, name, sub).name
        names[key + "_notes"] = P.write_caption_notes(name, ["a"], sub).name
    names["D3_t"] = figures.save_table("x", figures.stem("D3_t"), figures.subdir("D3_t")).name
    names["D4_new_summary"] = sec_d4_new.summary_path().name
    names["laura_summary"] = sec_d4_new_laura.summary_path().name
    plt.close(fig)
    return names


def _expected_names(suffix):
    s = suffix
    return {
        "D1": f"Fig_sanity_rand_1_D1_pearson-full_top10_scale-row{s}.pdf",
        "D1_notes": f"Fig_sanity_rand_1_D1_pearson-full_top10_scale-row{s}_caption_notes.txt",
        "D2c": f"Fig_sanity_rand_2_{D2C}{s}.pdf",
        "D2c_notes": f"Fig_sanity_rand_2_{D2C}{s}_caption_notes.txt",
        "oneline": f"Fig_sanity_rand_2_oneline_{D2C}_oneline{s}.pdf",
        "oneline_notes": f"Fig_sanity_rand_2_oneline_{D2C}_oneline{s}_caption_notes.txt",
        "d2_ixg": f"Fig_sanity_rand_2_oneline_IG_IxG_{D2C}_oneline_with_IxG{s}.pdf",
        "d2_ixg_notes": f"Fig_sanity_rand_2_oneline_IG_IxG_{D2C}_oneline_with_IxG{s}_caption_notes.txt",
        "d2_ixg_S1": f"{D2C_S1}_oneline_with_IxG{s}.pdf",                    # S1: no label
        "d2_ixg_S1_notes": f"{D2C_S1}_oneline_with_IxG{s}_caption_notes.txt",
        "D4_new": f"Fig_sanity_del_2_D4_new_rand-S2_xlog-ylin{s}.pdf",
        "D4_new_notes": f"Fig_sanity_del_2_D4_new_rand-S2_xlog-ylin{s}_caption_notes.txt",
        "D4_new_ylog": f"D4_new_rand-S2_xlog-ylog{s}.pdf",                  # unmapped: no label
        "D4_new_ylog_notes": f"D4_new_rand-S2_xlog-ylog{s}_caption_notes.txt",
        "igx": f"Fig_sanity_del_2_IG_IxG_D4_new_IG-IxG_rand-S2_xlog-ylin{s}.pdf",
        "igx_notes": f"Fig_sanity_del_2_IG_IxG_D4_new_IG-IxG_rand-S2_xlog-ylin{s}_caption_notes.txt",
        "igx_S1": f"D4_new_IG-IxG_rand-S1_xlog-ylin{s}.pdf",               # S1: no label
        "igx_S1_notes": f"D4_new_IG-IxG_rand-S1_xlog-ylin{s}_caption_notes.txt",
        "laura_bar": f"Fig_sanity_del_1_D4_new_laura_bar{s}.pdf",
        "laura_bar_notes": f"Fig_sanity_del_1_D4_new_laura_bar{s}_caption_notes.txt",
        "D3_t": f"D3_t_S2_pearson-full{s}.tex",
        "D4_new_summary": f"D4_new_rand-S2_summary{s}.txt",                  # summaries: no label
        "laura_summary": f"D4_new_laura_summary{s}.txt",
    }


def test_main_config_names_unchanged(tmp_path):
    assert figures.cfg["name_suffix"] == ""
    assert _written_names(tmp_path) == _expected_names("")


def test_m4_names_carry_the_suffix_last(tmp_path):
    figures.configure(config=M4)
    names = _written_names(tmp_path)
    assert names == _expected_names("_m4")
    assert names["oneline"].endswith("_row1_oneline_m4.pdf")
    assert names["D4_new_summary"] == "D4_new_rand-S2_summary_m4.txt"
    assert figures.stem("D1") == "D1_pearson-full_top10_scale-row"     # stem() stays unsuffixed


def test_m6_names(tmp_path):
    figures.configure(config=_m6_config(tmp_path))
    assert _written_names(tmp_path / "out") == _expected_names("_m6")


def test_suffix_opt_out(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sanity_d import plot_common as P

    figures.configure(config=M4)
    figures.cfg.as_dict()["output_root"] = tmp_path
    assert figures.suffixed("X") == "X_m4" and figures.suffixed("X", suffix=False) == "X"
    fig = plt.figure()
    mapped = "D4_new_rand-S2_xlog-ylin"                      # the label still applies
    assert figures.save_figure(fig, mapped, "perturbation", suffix=False).name == \
        f"Fig_sanity_del_2_{mapped}.pdf"
    assert P.write_caption_notes(mapped, ["a"], "perturbation", suffix=False).name == \
        f"Fig_sanity_del_2_{mapped}_caption_notes.txt"
    assert figures.save_table("x", "T", "pearson-full", suffix=False).name == "T.tex"
    assert sec_d4_new.summary_path(suffix=False).name == "D4_new_rand-S2_summary.txt"
    assert sec_d4_new_laura.summary_path(suffix=False).name == "D4_new_laura_summary.txt"
    plt.close(fig)


def test_steps_line(tmp_path):
    from sanity_d import plot_common as P

    assert figures.steps_line() == "IG: m = 16 steps, midpoint rule."
    figures.configure(config=M4)
    assert figures.steps_line() == "IG: m = 4 steps, midpoint rule."
    figures.configure(config=_m6_config(tmp_path))
    assert figures.steps_line() == "IG: m = 6 steps, midpoint rule."
    figures.cfg.as_dict()["output_root"] = tmp_path / "out"
    out = P.write_caption_notes("X", ["first note", figures.steps_line()], "perturbation")
    assert out.read_text().rstrip("\n").split("\n")[-1] == "IG: m = 6 steps, midpoint rule."


@pytest.mark.parametrize("which", ["m4", "m6"])
def test_old_d4_is_not_part_of_a_rerun(tmp_path, capsys, which):
    figures.configure(config=M4 if which == "m4" else _m6_config(tmp_path))
    figures.cfg.as_dict()["output_root"] = tmp_path / "out"
    capsys.readouterr()
    assert sec_d4.render_d4() is None
    assert capsys.readouterr().out == f"D4: not part of the {which} run\n"
    assert not (tmp_path / "out").exists()


# ── IxG figures (sanity_D task 35) ────────────────────────────────────────────

def test_ixg_stems_and_folders():
    assert figures.stem(figures.D2_IXG) == f"{D2C}_oneline_with_IxG"     # main config defaults
    assert figures.subdir(figures.D2_IXG) == "pearson-full"
    for log, scale in (("off", "lin"), ("on", "log")):
        assert figures.stem(figures.D4N_IXG, d4_log=log) == f"D4_new_IxG_rand-S2_xlog-y{scale}"
    assert figures.subdir(figures.D4N_IXG) == "perturbation"


def test_ixg_step_lines():
    figures.configure(config=M4)
    assert figures.ixg_steps_lines() == ["IG: m = 4 steps, midpoint rule.", "IxG: one gradient at x."]
    assert figures.IXG_NO_STEPS_LINE == "IxG (no step count)."


@pytest.mark.parametrize("n", [4, 6])
def test_ixg_names_in_rerun_roots(tmp_path, n):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sanity_d import plot_common as P

    figures.configure(config=M4 if n == 4 else _m6_config(tmp_path))
    figures.cfg.as_dict()["output_root"] = tmp_path / "out"
    fig = plt.figure()
    d2, d4 = figures.stem(figures.D2_IXG), figures.stem(figures.D4N_IXG)
    sub = figures.subdir(figures.D2_IXG)
    assert figures.save_figure(fig, d2, sub).name == \
        f"Fig_sanity_rand_2_oneline_IG_IxG_{D2C}_oneline_with_IxG_m{n}.pdf"   # S2: labelled
    assert P.write_caption_notes(d2, ["a"], sub).name == \
        f"Fig_sanity_rand_2_oneline_IG_IxG_{D2C}_oneline_with_IxG_m{n}_caption_notes.txt"
    d2_s1 = figures.stem(figures.D2_IXG, set="S1")
    assert figures.save_figure(fig, d2_s1, sub).name == \
        f"{D2C_S1}_oneline_with_IxG_m{n}.pdf"            # S1: unmapped
    assert P.write_caption_notes(d2_s1, ["a"], sub).name == \
        f"{D2C_S1}_oneline_with_IxG_m{n}_caption_notes.txt"
    assert figures.save_figure(fig, d4, "perturbation", suffix=False).name == \
        "D4_new_IxG_rand-S2_xlog-ylin.pdf"
    assert P.write_caption_notes(d4, ["a"], "perturbation", suffix=False).name == \
        "D4_new_IxG_rand-S2_xlog-ylin_caption_notes.txt"
    assert sec_d4_new.summary_path(att=sec_d4_new.IXG).name == "D4_new_IxG_rand-S2_summary.txt"
    assert sec_d4_new.summary_path().name == f"D4_new_rand-S2_summary_m{n}.txt"
    plt.close(fig)


# sha256 of the notebook's cell sources before task 35: cells 0 and 1, then every other cell.
NB_CELL0_PIN = "e5f8f92e9086b5a56318967f039c810f230b399c5170e48d9e9639fa7202aecd"
NB_CELL1_PIN = "f3ee8f8b9bfa492751eb7301343de764652fecadd28cfe1f121b86e97ca5f8ed"
NB_REST_PIN = "af71b208a26f1a790bca8069683fa7046dcae21b1dde540068f2a133a5ffff3d"


def test_notebook_ixg_cells():
    import hashlib
    import json

    nb = json.loads((C.REPO_ROOT / "experiments/sanity_D/figures_sanity_D.ipynb").read_text())
    src = ["".join(c["source"]) for c in nb["cells"]]
    heads = [s.splitlines()[0] for s in src if s.startswith("## ")]
    i = heads.index("## D2_IxG")
    assert heads[i - 1] == "## D2_rand-top"
    j = heads.index("## D4_new_IxG")
    assert heads[j - 1] == "## D4_new_laura"
    d2, d4 = src.index(next(s for s in src if s.startswith("## D2_IxG"))), \
        src.index(next(s for s in src if s.startswith("## D4_new_IxG")))
    igx = src.index(next(s for s in src if s.startswith("## D4_new_IG-IxG")))   # task 40
    assert src[d2 + 1] == "render_d2_ixg()" and src[d4 + 1] == "render_d4_new_ixg()"
    for k in (d2 + 1, d4 + 1):
        assert nb["cells"][k]["outputs"] == [] and nb["cells"][k]["execution_count"] is None

    def sha(s):
        return hashlib.sha256(s.encode()).hexdigest()
    cell0 = src[0].replace("D3_t and D4, and, in a rerun root, D2_IxG, D4_new_IxG and D4_new_IG-IxG.",
                           "D3_t and D4.")
    assert cell0 != src[0] and sha(cell0) == NB_CELL0_PIN
    cell1 = src[1].replace(
        "from sanity_d.sec_d2_d3 import (render_d2_ixg, render_d2_rand, render_d2_rand_top, "
        "render_d2_top,\n                                render_d3_t)",
        "from sanity_d.sec_d2_d3 import render_d2_rand, render_d2_rand_top, render_d2_top, "
        "render_d3_t").replace("render_d4_new, render_d4_new_ig_ixg, render_d4_new_ixg\n",
                               "render_d4_new\n")
    assert cell1 != src[1] and sha(cell1) == NB_CELL1_PIN
    rest = [s for k, s in enumerate(src)
            if k >= 2 and k not in (d2, d2 + 1, d4, d4 + 1, igx, igx + 1)]
    assert hashlib.sha256(json.dumps(rest).encode()).hexdigest() == NB_REST_PIN


# ── D4_new_IG-IxG (sanity_D task 40) ──────────────────────────────────────────

def test_ig_ixg_stem_folder_and_names(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for log in ("off", "on"):                      # one linear version, whatever d4_log
        assert figures.stem(figures.D4N_IG_IXG, d4_log=log) == "D4_new_IG-IxG_rand-S2_xlog-ylin"
    assert figures.stem(figures.D4N_IG_IXG, set="S1") == "D4_new_IG-IxG_rand-S1_xlog-ylin"
    assert figures.subdir(figures.D4N_IG_IXG) == "perturbation"
    # task 43: S2 only is labelled
    assert [name for _, name in figures.PAPER_LABELS if name.startswith("D4_new_IG-IxG")] == \
        ["D4_new_IG-IxG_rand-S2_xlog-ylin"]
    figures.configure(config=M4)
    figures.cfg.as_dict()["output_root"] = tmp_path / "out"
    fig = plt.figure()
    name = figures.stem(figures.D4N_IG_IXG)
    assert figures.save_figure(fig, name, figures.subdir(figures.D4N_IG_IXG)).name == \
        "Fig_sanity_del_2_IG_IxG_D4_new_IG-IxG_rand-S2_xlog-ylin_m4.pdf"
    s1 = figures.stem(figures.D4N_IG_IXG, set="S1")
    assert figures.save_figure(fig, s1, figures.subdir(figures.D4N_IG_IXG)).name == \
        "D4_new_IG-IxG_rand-S1_xlog-ylin_m4.pdf"
    plt.close(fig)


def test_notebook_ig_ixg_cell():
    import json

    nb = json.loads((C.REPO_ROOT / "experiments/sanity_D/figures_sanity_D.ipynb").read_text())
    src = ["".join(c["source"]) for c in nb["cells"]]
    heads = [s.splitlines()[0] for s in src if s.startswith("## ")]
    assert heads[heads.index("## D4_new_IG-IxG") - 1] == "## D4_new_IxG"
    k = src.index(next(s for s in src if s.startswith("## D4_new_IG-IxG")))
    assert src[k + 1] == "render_d4_new_ig_ixg()"
    assert nb["cells"][k + 1]["outputs"] == [] and nb["cells"][k + 1]["execution_count"] is None
    assert "`d4_log` is ignored" in src[k]
    assert "render_d4_new_ig_ixg" in src[1] and "D4_new_IG-IxG" in src[0]
