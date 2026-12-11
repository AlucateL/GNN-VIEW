"""
The rerun at m = N in one command (design "Rerun at m = 4", "Any step count, one config").

Given a rerun config `config_m<N>.yaml` (source_root set), runs the rerun chain in order, then
renders the whole rerun set. Each compute step is the existing script, run as a subprocess with
the same --config (GPU memory is released between steps); the chain stops at the first non-zero
exit, naming the step and its command line:

  ig              run_06_attribute.py --from-stored              resumes per target
  metrics         run_07_metrics.py --corr pearson --mode full   incremental (complete targets read back)
  laura_metrics   run_02_laura.py                                rewrites its CSVs every time
  deletion        run_08_perturbation.py --ranked                resumes per target
  deletion_laura  run_08_perturbation.py --ranked --laura        resumes per target
  render          in-process: figures.configure + the render_* calls of RENDER_TABLE

The command adds no logic of its own: resume rules and checks stay in the scripts. The render
step never executes the notebook. A render that prints a waiting line (`figures.waiting`),
raises, or returns without writing a file it should, makes the command exit non-zero after
the render step, listing every such call. C1 / C2 skipped by `sec_completeness.rerun_skip`
(N not in completeness.steps, or its largest m) are listed as "skipped, by design".
Nothing is written outside the output root, and no run log is written.

--dry-run loads and validates the config and prints N, the roots, the name suffix, each step's
command line and what it would do (from the steps' own done markers, files and rules), and
every render call with its options and expected .pdf / .tex names. It runs and writes nothing.
--from-step <name> starts at that step (after a failure); with --dry-run, only it and the
steps after it are listed.

Run (from the repo root; not in parallel with any other GPU job):
    conda run -n cute_GNNs python experiments/sanity_D/run_16_rerun.py --config experiments/sanity_D/config_m4.yaml [--dry-run] [--from-step <name>]
"""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from sanity_d import env_setup  # noqa: F401  (must come before services imports)

from sanity_d import store
from sanity_d.config import REPO_ROOT, load_config

SCRIPT_DIR = Path(__file__).resolve().parent


# ── compute steps ─────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Step:
    name: str
    script: str | None          # None: in-process (render)
    flags: tuple[str, ...] = ()


STEPS = (
    Step("ig", "run_06_attribute.py", ("--from-stored",)),
    Step("metrics", "run_07_metrics.py", ("--corr", "pearson", "--mode", "full")),
    Step("laura_metrics", "run_02_laura.py"),
    Step("deletion", "run_08_perturbation.py", ("--ranked",)),
    Step("deletion_laura", "run_08_perturbation.py", ("--ranked", "--laura")),
    Step("render", None),
)
STEP_NAMES = tuple(s.name for s in STEPS)


def step_command(step: Step, config: Path) -> list[str]:
    return [sys.executable, str(SCRIPT_DIR / step.script), "--config", str(config), *step.flags]


def run_command(cmd: list[str]) -> int:
    """One compute step as a subprocess, from the repo root; its exit code."""
    return subprocess.run(cmd, cwd=REPO_ROOT).returncode


def _rel(path) -> str:
    path = Path(path)
    return str(path.relative_to(REPO_ROOT)) if path.is_relative_to(REPO_ROOT) else str(path)


def _shown(cmd: list[str]) -> str:
    """The command line as printed: `python <repo-relative script> ...`."""
    return shlex.join(["python", _rel(cmd[1]), cmd[2], _rel(cmd[3]), *cmd[4:]])


# ── render table: the only place the render set is defined ────────────────────

PF = {"corr": "pearson", "mode": "full"}


@dataclass(frozen=True)
class Render:
    section: str                # label in the output and in the failure list
    module: str                 # sanity_d.<module>
    function: str
    options: tuple[dict, ...]   # one call per entry (times the sets when per_set)
    per_set: bool               # one call per active set


RENDER_TABLE = (
    Render("D1", "sec_d1", "render_d1",
           tuple({"corr": c, "mode": m} for c in ("spearman", "pearson", "topk") for m in ("full", "crop")),
           False),
    Render("D2_rand", "sec_d2_d3", "render_d2_rand", (PF,), False),
    Render("D2_top", "sec_d2_d3", "render_d2_top", (PF,), True),
    Render("D2_rand-top", "sec_d2_d3", "render_d2_rand_top", (PF,), True),
    Render("D2_IxG", "sec_d2_d3", "render_d2_ixg", (PF,), True),
    Render("D3_t", "sec_d2_d3", "render_d3_t", (PF,), True),
    Render("D4_new", "sec_d4_new", "render_d4_new", ({"d4_log": "off"}, {"d4_log": "on"}), True),
    Render("D4_new_laura", "sec_d4_new_laura", "render_d4_new_laura", ({},), False),
    Render("D4_new_IxG", "sec_d4_new", "render_d4_new_ixg", ({"d4_log": "off"}, {"d4_log": "on"}), True),
    Render("D4_new_IG-IxG", "sec_d4_new", "render_d4_new_ig_ixg", ({},), True),
    Render("C1", "sec_completeness", "render_c1", (PF,), False),
    Render("C2", "sec_completeness", "render_c2", (PF,), False),
)


@dataclass(frozen=True)
class Call:
    render: Render
    options: dict               # the options passed to figures.configure (config excluded)

    @property
    def label(self) -> str:
        return " ".join([self.render.section, *(f"{k}={v}" for k, v in self.options.items())])


def render_calls(cfg) -> list[Call]:
    """Every render call, in table order; `set` from the config's active_sets."""
    calls = []
    for r in RENDER_TABLE:
        for opts in r.options:
            for s in (cfg["active_sets"] if r.per_set else (None,)):
                calls.append(Call(r, {**opts, **({"set": s} if s else {})}))
    return calls


def configure_call(cfg, call: Call) -> None:
    """Every option back to the notebook default, then the rerun config and the call's options."""
    from sanity_d import figures  # noqa: PLC0415

    figures.reset()
    figures.configure(config=cfg.source, **call.options)


def expected_outputs(call: Call) -> list[Path] | None:
    """The .pdf / .tex files the call must write, under the options currently configured; None
    when the section is skipped by design (C1 / C2: `sec_completeness.rerun_skip`)."""
    from sanity_d import figures as F  # noqa: PLC0415

    sec = call.render.section

    def pdf(name, sub, suffix=True):
        return F.figures_dir() / sub / f"{F.suffixed(F.paper_name(name, sub), suffix=suffix)}.pdf"

    if sec in F.COMPLETENESS_SECTIONS:
        from sanity_d import sec_completeness  # noqa: PLC0415

        if sec_completeness.rerun_skip(F.cfg, sec):
            return None
        files = F.C1_YSCALES if sec == "C1" else F.C2_FILES
        return [pdf(F.stem(sec, yscale=y), F.subdir(sec)) for y in files]
    if sec == "D3_t":
        return [F.tables_dir() / F.subdir(sec) / f"{F.suffixed(F.stem(sec))}.tex"]
    if sec == "D4_new_laura":
        return [pdf(F.stem(sec, version=v), F.subdir(sec)) for v in F.D4NL_VERSIONS]
    sub = F.subdir(sec)
    if sec in ("D2_rand", "D2_top"):
        return [pdf(F.stem(sec), sub), pdf(F.stem(sec, row1=True), sub)]
    if sec == F.D2_COMBINED:
        name = F.stem(sec)
        return [pdf(name, sub), pdf(name + F.ONELINE_SUFFIX, sub)]
    return [pdf(F.stem(sec), sub, suffix=sec != F.D4N_IXG)]


# ── render step ───────────────────────────────────────────────────────────────

def render_step(cfg) -> list[tuple[str, str, str]]:
    """Every call of the render table, in-process. Returns (call label, outcome, detail) for
    every call that did not render cleanly: outcome is waiting, failed, missing output or
    skipped (by design)."""
    import importlib  # noqa: PLC0415

    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    from sanity_d import figures  # noqa: PLC0415
    from sanity_d import sec_completeness  # noqa: PLC0415

    waits, writes, skips = [], [], []
    orig = {"waiting": figures.waiting, "save_figure": figures.save_figure,
            "save_table": figures.save_table, "rerun_skip": sec_completeness.rerun_skip}

    def waiting(section, what, where):
        waits.append(f"{section}: waiting for {what} ({where})")
        return orig["waiting"](section, what, where)

    def save_figure(*a, **kw):
        out = orig["save_figure"](*a, **kw)
        writes.append(Path(out))
        return out

    def save_table(*a, **kw):
        out = orig["save_table"](*a, **kw)
        writes.append(Path(out))
        return out

    def rerun_skip(c, section):
        skipped = orig["rerun_skip"](c, section)
        if skipped:
            skips.append(section)
        return skipped

    figures.waiting, figures.save_figure, figures.save_table = waiting, save_figure, save_table
    sec_completeness.rerun_skip = rerun_skip
    problems = []
    try:
        for call in render_calls(cfg):
            print(f"[rerun render] {call.label}")
            waits.clear(), writes.clear(), skips.clear()
            try:
                configure_call(cfg, call)
                fn = getattr(importlib.import_module(f"sanity_d.{call.render.module}"), call.render.function)
                fn()
            except Exception as e:  # noqa: BLE001  (collected, the command exits non-zero)
                problems.append((call.label, "failed", f"{type(e).__name__}: {e}"))
                continue
            finally:
                plt.close("all")
            if waits:
                problems.append((call.label, "waiting", "; ".join(waits)))
                continue
            if skips:
                problems.append((call.label, "skipped", "by design (" + ", ".join(skips) + ")"))
                continue
            # Not skipped, so the expectation's own rerun_skip call records nothing.
            missing = [p for p in expected_outputs(call) if p not in writes or not p.is_file()]
            if missing:
                problems.append((call.label, "missing output", ", ".join(_rel(p) for p in missing)))
    finally:
        figures.waiting, figures.save_figure, figures.save_table = (
            orig["waiting"], orig["save_figure"], orig["save_table"])
        sec_completeness.rerun_skip = orig["rerun_skip"]
    return problems


# ── dry run ───────────────────────────────────────────────────────────────────

def _skip_or_work(todo: int) -> str:
    return "skip" if todo == 0 else "work"


def ig_targets(cfg):
    """run_06 --from-stored's targets: the two Laura targets, then the target list."""
    import run_06_attribute as R06  # noqa: PLC0415

    return R06.stored_targets(cfg)


def long_targets(cfg):
    from sanity_d.targets import target_list  # noqa: PLC0415

    return target_list(cfg)


def laura_ids(cfg) -> list:
    """The two Laura targets as run_06 --from-stored builds them (checked done in the source)."""
    import run_06_attribute as R06  # noqa: PLC0415

    return R06.stored_laura_targets(cfg)


def dry_ig(cfg) -> str:
    targets = ig_targets(cfg)
    done = sum(store.is_done(cfg.attributions_dir, t.target_id) for t in targets)
    return f"{len(targets)} targets, {done} done → {_skip_or_work(len(targets) - done)}"


def dry_metrics(cfg) -> str:
    import run_07_metrics as R07  # noqa: PLC0415

    path = cfg.metrics_dir / "per_target_metrics_pearson-full.csv"
    keys = R07.expected_keys("pearson", "full", cfg["metrics"]["topk_k"])
    by_target: dict[str, list] = {}
    for r in R07.read_rows(path):
        by_target.setdefault(r["target_id"], []).append(r)
    targets = long_targets(cfg)
    complete = [t for t in targets if t.target_id in by_target and R07.is_complete(by_target[t.target_id], keys)]
    todo = len(targets) - len(complete)
    return (f"always runs (incremental: {len(complete)} of {len(targets)} complete, read back; "
            f"{todo} to compute; {_rel(path)})")


def dry_laura_metrics(cfg) -> str:
    return (f"always runs (no resume rule; rewrites {_rel(cfg.metrics_dir / 'laura_metrics.csv')}, "
            f"laura_concentration.csv)")


def dry_deletion(cfg, laura: bool) -> str:
    from sanity_d import perturbation as P  # noqa: PLC0415

    spec_paths = (P.ranked_curves_path(cfg, laura), P.ranked_fields_path(cfg, laura))
    n_curves, n_fields = P.rows_per_target_ranked(cfg)
    in_curves, in_fields = (P.present_targets(P.read_curves(p), n, p)
                            for p, n in zip(spec_paths, (n_curves, n_fields)))
    targets = laura_ids(cfg) if laura else long_targets(cfg)
    todo = [t for t in targets if t.target_id not in in_curves or t.target_id not in in_fields]
    not_done = sum(not store.is_done(cfg.attributions_dir, t.target_id) for t in todo)
    extra = f" ({not_done} not done in the output root yet)" if not_done else ""
    return (f"{len(targets)} targets, {len(targets) - len(todo)} in "
            f"{spec_paths[0].name} and {spec_paths[1].name}{extra} → {_skip_or_work(len(todo))}")


DRY = {"ig": dry_ig, "metrics": dry_metrics, "laura_metrics": dry_laura_metrics,
       "deletion": lambda cfg: dry_deletion(cfg, False),
       "deletion_laura": lambda cfg: dry_deletion(cfg, True)}


def dry_run(cfg, steps: list[Step]) -> int:
    print("[rerun] dry run: nothing is run or written")
    print(f"[rerun] N = {cfg['ig']['steps']}  output root {_rel(cfg.output_root)}  "
          f"read root {_rel(cfg.read_root)}  name suffix {cfg['name_suffix']}")
    for step in steps:
        if step.script is None:
            continue
        print(f"  {step.name}: {_shown(step_command(step, cfg.source))}")
        print(f"      {DRY[step.name](cfg)}")
    calls = render_calls(cfg)
    print(f"  render: in-process, {len(calls)} calls (the notebook is not executed)")
    for call in calls:
        configure_call(cfg, call)
        files = expected_outputs(call)
        print(f"    {call.label}")
        for p in files if files is not None else ():
            print(f"        {_rel(p)}")
        if files is None:
            print("        skipped, by design")
    return 0


# ── main ──────────────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="a rerun config config_m<N>.yaml (source_root set)")
    ap.add_argument("--dry-run", action="store_true",
                    help="print what each step and the render would do; run and write nothing")
    ap.add_argument("--from-step", choices=STEP_NAMES, default=STEP_NAMES[0],
                    help="start at this step (after a failure)")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    if not cfg.is_rerun:
        print(f"[rerun] refusing {cfg.source}: source_root is not set (a rerun config "
              f"config_m<N>.yaml needs source_root)", file=sys.stderr)
        return 2
    steps = list(STEPS[STEP_NAMES.index(args.from_step):])
    if args.dry_run:
        return dry_run(cfg, steps)

    for step in steps:
        if step.script is None:
            continue
        cmd = step_command(step, cfg.source)
        print(f"[rerun] step {step.name}: {_shown(cmd)}", flush=True)
        code = run_command(cmd)
        if code != 0:
            print(f"[rerun] step {step.name} failed (exit {code}): {_shown(cmd)}", file=sys.stderr)
            return code

    print("[rerun] step render", flush=True)
    problems = render_step(cfg)
    skipped = [p for p in problems if p[1] == "skipped"]
    failures = [p for p in problems if p[1] != "skipped"]
    for label, _, detail in skipped:
        print(f"[rerun] skipped, by design: {label}: {detail}")
    if failures:
        print(f"[rerun] render: {len(failures)} call(s) did not render:", file=sys.stderr)
        for label, outcome, detail in failures:
            print(f"  {label}: {outcome}: {detail}", file=sys.stderr)
        return 1
    print(f"[rerun] done: m = {cfg['ig']['steps']} set rendered under {_rel(cfg.output_root)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
