"""`run_16_rerun.py`, the one command for a rerun at m = N (task 38).

The subprocess call and the `render_*` functions are monkeypatched: no model, no GPU, no real
render. Rerun configs and the two roots are synthetic, under tmp_path; nothing reads or
writes the real main root or m4 root.
"""

import copy
import csv
import hashlib
import importlib

import pytest
import yaml

import run_16_rerun as R
from sanity_d import figures, sec_completeness, store
from sanity_d import perturbation as P
from sanity_d.config import REPO_ROOT, load_config
from sanity_d.targets import Target

SANITY_D = REPO_ROOT / "experiments/sanity_D"
MAIN_CONFIG = SANITY_D / "config.yaml"


@pytest.fixture(autouse=True)
def restore_figures():
    yield
    figures.reset()


@pytest.fixture
def raw():
    return yaml.safe_load(MAIN_CONFIG.read_text())


def rerun_cfg(tmp_path, raw, m):
    src = tmp_path / "src"
    src.mkdir(exist_ok=True)
    r = copy.deepcopy(raw)
    r.update(output_root=str(tmp_path / f"m{m}"), source_root=str(src), name_suffix=f"_m{m}",
             device="cpu")
    r["ig"]["steps"] = m
    path = tmp_path / f"config_m{m}.yaml"
    path.write_text(yaml.safe_dump(r))
    return load_config(path)


def no_compute(monkeypatch):
    """Record the step commands and the render step instead of running them."""
    seen = {"cmds": [], "render": 0}

    def run(cmd):
        seen["cmds"].append(cmd)
        return 0

    def render(cfg):
        seen["render"] += 1
        return []

    monkeypatch.setattr(R, "run_command", run)
    monkeypatch.setattr(R, "render_step", render)
    return seen


# ── config and argument checks ────────────────────────────────────────────────

def test_main_config_is_refused_naming_source_root(monkeypatch, capsys):
    seen = no_compute(monkeypatch)
    assert R.main(["--config", str(MAIN_CONFIG)]) == 2
    assert "source_root" in capsys.readouterr().err
    assert seen == {"cmds": [], "render": 0}


def test_config_is_required(monkeypatch):
    no_compute(monkeypatch)
    with pytest.raises(SystemExit) as e:
        R.main([])
    assert e.value.code == 2


def test_unknown_step_is_an_argparse_error_listing_the_names(tmp_path, raw, capsys):
    cfg = rerun_cfg(tmp_path, raw, 4)
    with pytest.raises(SystemExit) as e:
        R.main(["--config", str(cfg.source), "--from-step", "nope"])
    assert e.value.code == 2
    err = capsys.readouterr().err
    assert all(name in err for name in R.STEP_NAMES)


# ── step order, stop at failure, --from-step ──────────────────────────────────

EXPECTED_STEPS = [
    ("run_06_attribute.py", ["--from-stored"]),
    ("run_07_metrics.py", ["--corr", "pearson", "--mode", "full"]),
    ("run_02_laura.py", []),
    ("run_08_perturbation.py", ["--ranked"]),
    ("run_08_perturbation.py", ["--ranked", "--laura"]),
]


def as_steps(cmds, config):
    out = []
    for cmd in cmds:
        assert cmd[2:4] == ["--config", str(config)]
        out.append((cmd[1].rsplit("/", 1)[-1], cmd[4:]))
    return out


def test_steps_run_in_order_with_the_config(tmp_path, raw, monkeypatch):
    cfg = rerun_cfg(tmp_path, raw, 4)
    seen = no_compute(monkeypatch)
    assert R.main(["--config", str(cfg.source)]) == 0
    assert as_steps(seen["cmds"], cfg.source) == EXPECTED_STEPS
    assert seen["render"] == 1


def test_failing_step_stops_the_chain(tmp_path, raw, monkeypatch, capsys):
    cfg = rerun_cfg(tmp_path, raw, 4)
    seen = no_compute(monkeypatch)

    def run(cmd):
        seen["cmds"].append(cmd)
        return 3 if cmd[1].endswith("run_02_laura.py") else 0

    monkeypatch.setattr(R, "run_command", run)
    assert R.main(["--config", str(cfg.source)]) != 0
    assert as_steps(seen["cmds"], cfg.source) == EXPECTED_STEPS[:3]
    assert seen["render"] == 0
    err = capsys.readouterr().err
    assert "laura_metrics" in err and "run_02_laura.py" in err


def test_from_step_deletion(tmp_path, raw, monkeypatch, capsys):
    cfg = rerun_cfg(tmp_path, raw, 4)
    seen = no_compute(monkeypatch)
    assert R.main(["--config", str(cfg.source), "--from-step", "deletion"]) == 0
    assert as_steps(seen["cmds"], cfg.source) == EXPECTED_STEPS[3:]
    assert seen["render"] == 1

    for name in R.DRY:
        monkeypatch.setitem(R.DRY, name, lambda c, name=name: f"dry {name}")
    capsys.readouterr()
    assert R.main(["--config", str(cfg.source), "--from-step", "deletion", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "dry deletion" in out and "dry deletion_laura" in out and "render:" in out
    assert not any(f"dry {n}" in out for n in ("ig", "metrics", "laura_metrics"))
    assert len(seen["cmds"]) == 2                    # the dry run ran nothing


# ── render step ───────────────────────────────────────────────────────────────

FUNCTIONS = {r.function: r.module for r in R.RENDER_TABLE}
OPTION_KEYS = ("corr", "mode", "set", "d4_log", "slice", "rank_top_n", "seed_std", "rank_scale")


def fake_renders(monkeypatch, body=None):
    """Replace every render_* of the table; each records (function, config, options)."""
    calls = []
    for fn, mod in FUNCTIONS.items():
        module = importlib.import_module(f"sanity_d.{mod}")

        def fake(fn=fn):
            calls.append((fn, figures.cfg.source, {k: figures.opts[k] for k in OPTION_KEYS}))
            if body is not None:
                return body(fn)
            return None

        monkeypatch.setattr(module, fn, fake)
    return calls


def only_completeness_expected(monkeypatch):
    """Expected files: the real ones for C1 / C2, none for the other (fake) sections."""
    real = R.expected_outputs
    monkeypatch.setattr(R, "expected_outputs",
                        lambda call: real(call) if call.render.section in ("C1", "C2") else [])


def table_calls(sets):
    """The task's render table, written out independently of the script."""
    pf = {"corr": "pearson", "mode": "full"}
    out = [("render_d1", {"corr": c, "mode": m})
           for c in ("spearman", "pearson", "topk") for m in ("full", "crop")]
    out.append(("render_d2_rand", pf))
    out += [("render_d2_top", {**pf, "set": s}) for s in sets]
    out += [("render_d2_rand_top", {**pf, "set": s}) for s in sets]
    out += [("render_d2_ixg", {**pf, "set": s}) for s in sets]
    out += [("render_d3_t", {**pf, "set": s}) for s in sets]
    out += [("render_d4_new", {"d4_log": lg, "set": s}) for lg in ("off", "on") for s in sets]
    out.append(("render_d4_new_laura", {}))
    out += [("render_d4_new_ixg", {"d4_log": lg, "set": s}) for lg in ("off", "on") for s in sets]
    out += [("render_d4_new_ig_ixg", {"set": s}) for s in sets]
    out += [("render_c1", pf), ("render_c2", pf)]
    return out


@pytest.mark.parametrize("sets", [["S1", "S2"], ["S2"]])
def test_render_calls_are_the_table(tmp_path, raw, monkeypatch, sets):
    raw["active_sets"] = sets
    raw["plot"]["set"] = "S2"
    cfg = rerun_cfg(tmp_path, raw, 4)
    calls = fake_renders(monkeypatch)
    monkeypatch.setattr(R, "expected_outputs", lambda call: [])

    def no_subprocess(*a, **kw):
        raise AssertionError("the render step must not start a process (no notebook run)")

    monkeypatch.setattr(R.subprocess, "run", no_subprocess)
    assert R.render_step(cfg) == []
    defaults = {"corr": "pearson", "mode": "full", "set": "S2", "d4_log": "off", "slice": "worst",
                "rank_top_n": 10, "seed_std": "off", "rank_scale": "row"}
    assert [(fn, src) for fn, src, _ in calls] == [(fn, cfg.source) for fn, _ in table_calls(sets)]
    for (fn, _, opts), (_, want) in zip(calls, table_calls(sets)):
        assert opts == {**defaults, **want}, fn


def test_waiting_line_fails_naming_the_section(tmp_path, raw, monkeypatch, capsys):
    cfg = rerun_cfg(tmp_path, raw, 4)

    def body(fn):
        if fn == "render_d3_t":
            figures.waiting("D3_t", "metrics rows", "task X")

    fake_renders(monkeypatch, body)
    monkeypatch.setattr(R, "expected_outputs", lambda call: [])
    monkeypatch.setattr(R, "run_command", lambda cmd: 0)
    assert R.main(["--config", str(cfg.source), "--from-step", "render"]) == 1
    err = capsys.readouterr().err
    assert "D3_t corr=pearson mode=full set=S1: waiting" in err
    assert "D3_t corr=pearson mode=full set=S2: waiting" in err
    assert figures.waiting.__module__ == "sanity_d.figures"      # restored after the step


def test_render_error_is_collected_and_the_rest_still_render(tmp_path, raw, monkeypatch, capsys):
    cfg = rerun_cfg(tmp_path, raw, 4)

    def body(fn):
        if fn == "render_d2_rand":
            raise ValueError("boom")

    calls = fake_renders(monkeypatch, body)
    monkeypatch.setattr(R, "expected_outputs", lambda call: [])
    assert R.main(["--config", str(cfg.source), "--from-step", "render"]) == 1
    assert "D2_rand corr=pearson mode=full: failed: ValueError: boom" in capsys.readouterr().err
    assert calls[-1][0] == "render_c2"


def test_completeness_skip_line_is_not_a_failure(tmp_path, raw, monkeypatch, capsys):
    """N = 6 is not in completeness.steps: C1 and C2 print their skip line, listed as by design."""
    cfg = rerun_cfg(tmp_path, raw, 6)

    def body(fn):
        if fn in ("render_c1", "render_c2"):
            sec_completeness.rerun_skip(figures.cfg, "C1" if fn == "render_c1" else "C2")

    fake_renders(monkeypatch, body)
    only_completeness_expected(monkeypatch)
    assert R.main(["--config", str(cfg.source), "--from-step", "render"]) == 0
    out = capsys.readouterr().out
    assert "C1: not rendered in the m6 run" in out
    assert "skipped, by design: C1 corr=pearson mode=full" in out
    assert "skipped, by design: C2 corr=pearson mode=full" in out


class DummyFig:
    def savefig(self, path, **kw):
        path.write_bytes(b"%PDF")


def write_completeness(fn):
    sec = "C1" if fn == "render_c1" else "C2"
    files = figures.C1_YSCALES if sec == "C1" else figures.C2_FILES
    for y in files:
        figures.save_figure(DummyFig(), figures.stem(sec, yscale=y), figures.subdir(sec))


def test_completeness_written_at_m4(tmp_path, raw, monkeypatch, capsys):
    cfg = rerun_cfg(tmp_path, raw, 4)
    fake_renders(monkeypatch, lambda fn: write_completeness(fn) if fn in ("render_c1", "render_c2") else None)
    only_completeness_expected(monkeypatch)
    assert R.main(["--config", str(cfg.source), "--from-step", "render"]) == 0
    assert "skipped" not in capsys.readouterr().out
    assert (cfg.figures_dir / "completeness/pearson-full/C1_m64_pearson-full_ylog_m4.pdf").is_file()


def test_completeness_not_written_at_m4_fails(tmp_path, raw, monkeypatch, capsys):
    """N = 4 is in completeness.steps: C1 / C2 must render there; returning without their files
    is a failure, not a skip."""
    cfg = rerun_cfg(tmp_path, raw, 4)
    fake_renders(monkeypatch, lambda fn: write_completeness(fn) if fn == "render_c2" else None)
    only_completeness_expected(monkeypatch)
    assert R.main(["--config", str(cfg.source), "--from-step", "render"]) == 1
    err = capsys.readouterr().err
    assert "C1 corr=pearson mode=full: missing output" in err
    assert "Fig_complet_1_C1_m64_pearson-full_ylin_m4.pdf" in err
    assert "C2" not in err


def test_render_table_defined_once():
    src = (SANITY_D / "run_16_rerun.py").read_text()
    sections = [r.section for r in R.RENDER_TABLE]
    assert sections == ["D1", "D2_rand", "D2_top", "D2_rand-top", "D2_IxG", "D3_t", "D4_new",
                        "D4_new_laura", "D4_new_IxG", "D4_new_IG-IxG", "C1", "C2"]
    for r in R.RENDER_TABLE:
        assert src.count(f'"{r.function}"') == 1, r.function
    assert "render_d4\"" not in src                  # the old D4 is not called


# ── dry run on a synthetic two-root fixture ───────────────────────────────────

LONG = [Target(f"2020-03-0{i}T06_{i}_temperature@850", f"2020-03-0{i}T06", i, 0.0, 0.0,
               "temperature@850", ["S1"]) for i in range(1, 4)]
LAURA = [Target("2020-08-27T12_7_total_precipitation_6hr", "2020-08-27T12", 7, 31.5, -93.0,
                "total_precipitation_6hr", ["laura"])]


def mark_done(attr_dir, tid):
    (attr_dir / tid).mkdir(parents=True, exist_ok=True)
    (attr_dir / tid / store.DONE).write_text("{}")


def write_ranked(cfg, laura, targets):
    n_curves, n_fields = P.rows_per_target_ranked(cfg)
    for path, n in ((P.ranked_curves_path(cfg, laura), n_curves), (P.ranked_fields_path(cfg, laura), n_fields)):
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=P.CURVE_COLUMNS)
            w.writeheader()
            for t in targets:
                w.writerows({"target_id": t.target_id, "condition": "c", "draw": "", "k": i,
                             "change": 0.0, "device": "cpu"} for i in range(n))


def two_roots(tmp_path, raw, m, monkeypatch):
    cfg = rerun_cfg(tmp_path, raw, m)
    for t in LONG + LAURA:
        mark_done(cfg.read_root / "attributions", t.target_id)
    for t in LONG[:2] + LAURA:                       # ig: 3 of 4 done
        mark_done(cfg.attributions_dir, t.target_id)
    write_ranked(cfg, False, LONG[:1])               # deletion: 1 of 3 present
    write_ranked(cfg, True, LAURA)                   # deletion_laura: all present
    monkeypatch.setattr(R, "ig_targets", lambda c: LAURA + LONG)
    monkeypatch.setattr(R, "long_targets", lambda c: LONG)
    monkeypatch.setattr(R, "laura_ids", lambda c: LAURA)
    return cfg


def tree_hash(root):
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file()}


@pytest.mark.parametrize("m", [4, 6])
def test_dry_run_on_two_roots(tmp_path, raw, monkeypatch, capsys, m):
    cfg = two_roots(tmp_path, raw, m, monkeypatch)
    seen = no_compute(monkeypatch)
    before = tree_hash(tmp_path)
    assert R.main(["--config", str(cfg.source), "--dry-run"]) == 0
    assert tree_hash(tmp_path) == before
    assert seen == {"cmds": [], "render": 0}
    out = capsys.readouterr().out
    assert f"N = {m}" in out
    assert f"output root {cfg.output_root}" in out and f"read root {cfg.read_root}" in out
    assert f"name suffix _m{m}" in out
    assert "4 targets, 3 done → work" in out
    assert "always runs (incremental: 0 of 3 complete, read back; 3 to compute;" in out
    assert "always runs (no resume rule; rewrites" in out
    assert "3 targets, 1 in ranked_curves.csv and ranked_fields.csv (1 not done in the output root yet) → work" in out
    assert "1 targets, 1 in laura_ranked_curves.csv and laura_ranked_fields.csv → skip" in out
    pdfs = [line.strip() for line in out.splitlines() if line.strip().endswith((".pdf", ".tex"))]
    assert pdfs and all(p.endswith((f"_m{m}.pdf", f"_m{m}.tex")) or "D4_new_IxG_" in p for p in pdfs)
    assert any(p.endswith(f"D4_new_IG-IxG_rand-S2_xlog-ylin_m{m}.pdf") for p in pdfs)
    assert any(p.endswith(f"tables/pearson-full/D3_t_S1_pearson-full_m{m}.tex") for p in pdfs)
    if m == 4:
        assert any(p.endswith("Fig_complet_2_C2_rand-S2_pearson-full_ylin_gaplin_m4.pdf") for p in pdfs)
        assert "skipped, by design" not in out
    else:
        assert not any("/completeness/" in p for p in pdfs)
        assert out.count("skipped, by design") == 2
