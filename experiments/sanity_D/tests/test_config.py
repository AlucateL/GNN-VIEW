"""Validation of the `completeness:` YAML section (neurips_review_IG_completeness task 01)."""

import copy

import pytest
import yaml

from sanity_d.config import OUTPUT_SUBDIRS, REPO_ROOT, ConfigError, load_config

SANITY_D = REPO_ROOT / "experiments/sanity_D"


@pytest.fixture(scope="module")
def raw():
    return yaml.safe_load((SANITY_D / "config.yaml").read_text())


def _load(tmp_path, raw):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw))
    return load_config(path)


@pytest.mark.parametrize("name, steps, c1, fit", [
    ("config", [1, 2, 4, 8, 16, 32, 64, 128], 64, [16, 32, 64, 128]),
    ("config_dev", [1, 2, 4, 8, 16], 16, [4, 8, 16]),
    ("config_dev09", [1, 2, 4, 8, 16], 16, [4, 8, 16]),
    ("config_testrun", [1, 2, 4, 8, 16], 16, [4, 8, 16]),
    ("config_m4", [1, 2, 4, 8, 16, 32, 64, 128], 64, [16, 32, 64, 128]),
])
def test_all_configs_load_with_their_values(name, steps, c1, fit):
    cfg = load_config(f"experiments/sanity_D/{name}.yaml")
    assert cfg["completeness"] == {"steps": steps, "c1_steps": c1, "fig3_steps": 4,
                                   "guide_fit_steps": fit, "sets": ["rand", "S2"]}


def test_completeness_dir():
    assert "completeness" in OUTPUT_SUBDIRS
    cfg = load_config()
    assert cfg.subdir("completeness") == cfg.completeness_dir == cfg.output_root / "completeness"
    assert cfg.completeness_dir == SANITY_D / "completeness"


def test_section_missing(raw, tmp_path):
    r = copy.deepcopy(raw)
    del r["completeness"]
    with pytest.raises(ConfigError, match=r"missing key: completeness$"):
        _load(tmp_path, r)


@pytest.mark.parametrize("key", ["steps", "c1_steps", "fig3_steps", "guide_fit_steps", "sets"])
def test_key_missing(raw, tmp_path, key):
    r = copy.deepcopy(raw)
    del r["completeness"][key]
    with pytest.raises(ConfigError, match=rf"missing key: completeness\.{key}"):
        _load(tmp_path, r)


def test_unknown_key(raw, tmp_path):
    r = copy.deepcopy(raw)
    r["completeness"]["yscale"] = "lin"
    with pytest.raises(ConfigError, match=r"unknown key: completeness\.yscale"):
        _load(tmp_path, r)


def test_section_not_a_mapping(raw, tmp_path):
    r = copy.deepcopy(raw)
    r["completeness"] = [1, 2]
    with pytest.raises(ConfigError, match="completeness"):
        _load(tmp_path, r)


@pytest.mark.parametrize("key, value", [
    ("steps", 16),                                   # not a list
    ("steps", [16]),                                 # fewer than 2
    ("steps", []),
    ("steps", [0, 16, 64]),                          # not positive
    ("steps", [1, 2.0, 16, 64]),                     # not an int
    ("steps", [1, True, 16, 64]),
    ("steps", [1, 4, 2, 16, 64]),                    # not strictly increasing
    ("steps", [1, 2, 2, 16, 64]),
    ("steps", [1, 2, 4, 8, 32, 64]),                 # no ig.steps (16)
    ("steps", [1, 2, 4, 8, 16, 32, 128]),            # no c1_steps (64)
    ("c1_steps", 0),
    ("c1_steps", -64),
    ("c1_steps", 64.0),
    ("c1_steps", "64"),
    ("c1_steps", True),
    ("fig3_steps", 0),
    ("fig3_steps", 4.0),
    ("fig3_steps", "4"),
    ("fig3_steps", True),
    ("sets", "rand"),                                # not a list
    ("sets", ["rand"]),                              # not exactly 2
    ("sets", ["rand", "S2", "S1"]),
    ("sets", ["S2", "rand"]),                        # first is not rand
    ("sets", ["S1", "S2"]),
    ("sets", ["rand", "S3"]),                        # not an active set
    ("sets", ["rand", "S9"]),
    ("sets", ["rand", 2]),
    ("guide_fit_steps", 16),                         # not a list (task 37)
    ("guide_fit_steps", [16]),                       # fewer than 2
    ("guide_fit_steps", []),
    ("guide_fit_steps", [0, 16]),                    # not positive
    ("guide_fit_steps", [16, 32.0]),                 # not an int
    ("guide_fit_steps", [32, 16, 64]),               # not strictly increasing
    ("guide_fit_steps", [16, 16, 64]),
    ("guide_fit_steps", [16, 48, 64]),               # 48 not in completeness.steps
])
def test_rule_broken(raw, tmp_path, key, value):
    r = copy.deepcopy(raw)
    r["completeness"][key] = value
    with pytest.raises(ConfigError, match=rf"completeness\.{key}:"):
        _load(tmp_path, r)


def test_c1_steps_must_be_in_steps(raw, tmp_path):
    r = copy.deepcopy(raw)
    r["completeness"]["c1_steps"] = 48               # a positive int, but not in the m list
    with pytest.raises(ConfigError, match=r"completeness\.steps:.*completeness\.c1_steps"):
        _load(tmp_path, r)


def test_fig3_steps_must_be_in_steps(raw, tmp_path):
    r = copy.deepcopy(raw)
    r["completeness"]["fig3_steps"] = 3              # a positive int, but not in the m list
    with pytest.raises(ConfigError, match=r"completeness\.steps:.*completeness\.fig3_steps"):
        _load(tmp_path, r)


def test_ig_steps_must_be_in_steps(raw, tmp_path):
    r = copy.deepcopy(raw)
    r["ig"]["steps"] = 24
    with pytest.raises(ConfigError, match=r"completeness\.steps:.*ig\.steps"):
        _load(tmp_path, r)


def test_second_set_follows_active_sets(raw, tmp_path):
    r = copy.deepcopy(raw)
    r["completeness"]["sets"] = ["rand", "S1"]       # S1 is active in the main config
    assert _load(tmp_path, r)["completeness"]["sets"] == ["rand", "S1"]
    r["active_sets"] = ["S2"]
    with pytest.raises(ConfigError, match=r"completeness\.sets:.*active_sets"):
        _load(tmp_path, r)


# ── rerun configs: source_root, name_suffix (sanity_D task 30) ───────────────

M4 = "experiments/sanity_D/config_m4.yaml"


def _rerun(raw, tmp_path, n):
    """A synthetic config_m<n>.yaml: config.yaml at ig.steps n, rooted under tmp_path/m<n>."""
    r = copy.deepcopy(raw)
    r.update(output_root=str(tmp_path / f"m{n}"), source_root=str(SANITY_D), name_suffix=f"_m{n}")
    r["ig"]["steps"] = n
    return r


@pytest.mark.parametrize("name", ["config", "config_dev", "config_dev09", "config_testrun"])
def test_existing_configs_are_main_configs(name):
    cfg = load_config(f"experiments/sanity_D/{name}.yaml")
    assert cfg.source_root is None and cfg["name_suffix"] == ""
    assert cfg.read_root == cfg.output_root and not cfg.is_rerun and cfg.run_label == ""


def test_config_m4_values_and_paths():
    cfg, main = load_config(M4), load_config()
    assert cfg["ig"]["steps"] == 4 and cfg["name_suffix"] == "_m4"
    assert cfg.output_root == SANITY_D / "m4" and cfg.source_root == SANITY_D
    assert cfg.read_root == SANITY_D and cfg.is_rerun and cfg.run_label == "m4"
    for name in ("scan", "targets", "completeness"):
        assert cfg.subdir(name) == getattr(cfg, f"{name}_dir") == SANITY_D / name
    for name in ("attributions", "metrics", "perturbation", "figures", "tables"):
        assert cfg.subdir(name) == getattr(cfg, f"{name}_dir") == SANITY_D / "m4" / name
    # every other value is config.yaml's
    a, b = copy.deepcopy(cfg.as_dict()), copy.deepcopy(main.as_dict())
    for r in (a, b):
        for k in ("output_root", "source_root", "name_suffix"):
            del r[k]
        del r["ig"]["steps"]
    assert a == b and cfg["completeness"]["fig3_steps"] == 4


def test_main_config_paths_unchanged():
    cfg = load_config()
    assert cfg.read_root == cfg.output_root == SANITY_D and not cfg.is_rerun
    assert cfg.completeness_dir == SANITY_D / "completeness" and cfg.scan_dir == SANITY_D / "scan"


def test_rerun_at_a_step_count_outside_completeness_steps(raw, tmp_path):
    assert 6 not in raw["completeness"]["steps"]
    cfg = _load(tmp_path, _rerun(raw, tmp_path, 6))
    assert cfg["ig"]["steps"] == 6 and cfg.run_label == "m6" and cfg.read_root == SANITY_D
    assert cfg.attributions_dir == tmp_path / "m6" / "attributions"
    r = copy.deepcopy(raw)
    r["ig"]["steps"] = 6                                   # the main config still needs it
    with pytest.raises(ConfigError, match=r"does not contain ig\.steps = 6"):
        _load(tmp_path, r)


def test_rerun_still_needs_c1_and_fig3_steps_in_steps(raw, tmp_path):
    r = _rerun(raw, tmp_path, 6)
    r["completeness"]["fig3_steps"] = 6
    with pytest.raises(ConfigError, match=r"fig3_steps = 6"):
        _load(tmp_path, r)


@pytest.mark.parametrize("key", ["source_root", "name_suffix"])
def test_rerun_key_missing(raw, tmp_path, key):
    r = copy.deepcopy(raw)
    del r[key]
    with pytest.raises(ConfigError, match=rf"missing key: {key}$"):
        _load(tmp_path, r)


def test_source_root_equal_to_output_root_fails(raw, tmp_path):
    (tmp_path / "m4").mkdir()
    r = _rerun(raw, tmp_path, 4)
    r["source_root"] = str(tmp_path / "m4")
    with pytest.raises(ConfigError, match="same directory as output_root"):
        _load(tmp_path, r)


def test_source_root_must_exist(raw, tmp_path):
    r = _rerun(raw, tmp_path, 4)
    r["source_root"] = str(tmp_path / "nope")
    with pytest.raises(ConfigError, match=r"source_root: .*nope is not an existing directory"):
        _load(tmp_path, r)


def test_suffix_without_source_root_fails(raw, tmp_path):
    r = copy.deepcopy(raw)
    r["name_suffix"] = "_m16"
    with pytest.raises(ConfigError, match="name_suffix: '_m16' is set but source_root is null"):
        _load(tmp_path, r)


def test_source_root_without_suffix_fails(raw, tmp_path):
    r = _rerun(raw, tmp_path, 4)
    r["name_suffix"] = ""
    with pytest.raises(ConfigError, match="source_root: .* is set but name_suffix is empty"):
        _load(tmp_path, r)


@pytest.mark.parametrize("bad", ["m4", "_m-4", "_", 4, None])
def test_bad_suffix_fails(raw, tmp_path, bad):
    r = _rerun(raw, tmp_path, 4)
    r["name_suffix"] = bad
    with pytest.raises(ConfigError, match="name_suffix: expected"):
        _load(tmp_path, r)


def test_suffix_not_matching_steps_fails(raw, tmp_path):
    r = _rerun(raw, tmp_path, 4)
    r["name_suffix"] = "_m8"
    with pytest.raises(ConfigError, match=r"name_suffix: '_m8' does not match ig\.steps = 4 \(expected '_m4'\)"):
        _load(tmp_path, r)


def test_root_not_matching_steps_fails(raw, tmp_path):
    r = _rerun(raw, tmp_path, 4)
    r["output_root"] = str(tmp_path / "m8")
    with pytest.raises(ConfigError, match=r"output_root: .*m8 does not end in 'm4'.*ig\.steps = 4.*'_m4'"):
        _load(tmp_path, r)


@pytest.mark.parametrize("script", ["run_13_completeness.py", "run_14_completeness_metrics.py"])
def test_completeness_runners_refuse_a_rerun_config(script, tmp_path):
    import subprocess
    import sys

    args = [sys.executable, str(SANITY_D / script), "--config", M4]
    if script.startswith("run_14"):
        args += ["--corr", "pearson", "--mode", "full"]
    before = sorted(p for p in SANITY_D.rglob("*") if "__pycache__" not in p.parts)
    r = subprocess.run(args, cwd=REPO_ROOT, capture_output=True, text=True)
    assert r.returncode == 2 and r.stdout == ""
    assert r.stderr.strip().splitlines() == [
        f"{script[:-3]}: completeness data is computed in the main root only; {M4} is a rerun "
        "config (source_root set)"]
    assert sorted(p for p in SANITY_D.rglob("*") if "__pycache__" not in p.parts) == before
