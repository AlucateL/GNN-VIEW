"""
Step 7: perturbation (deletion) test on the random set plus the active sets.

For every done target of `targets.target_list(cfg)`, in that order, the trained re-export's
prediction at the target is recomputed with the top-k entries of X under |T| and |R_0|, and
under 3 uniform draws, reset to 0; plus once with every entry but the identity reset.
Only the stored `input`, `forcing`, `trained` and `random_s0` tensors are read.

Writes under <output_root>/perturbation/:
  per_target_curves.csv   target_id, condition, draw, k, change, device; one write per target
  summary.txt             targets with change at `all` < 0.01 per set, devices, timing,
                          targets skipped as not done; rebuilt from the whole CSV every run

Targets already in per_target_curves.csv are skipped.

With --extra-seeds, only the random-model IG conditions of the other model seeds
(`random_ig_s1..s4` for seeds.models = [0..4]) are run, from the stored `random_s<s>` tensors,
into their own files; the files above are only read:
  per_target_curves_seeds.csv   same columns; one row per (seed, finite k), no `all` row
  summary_seeds.txt             rows, targets, devices, the cross-run check, timing, targets
                                skipped as not done; rebuilt from the whole CSV every run
Each target's trained_ig rows are recomputed in the same batches and must match
per_target_curves.csv within 1e-3 (normalized units); the recomputed rows are not written.
A target missing from per_target_curves.csv is an error. Targets already in
per_target_curves_seeds.csv are skipped.

With --fields (Step 7b, D4_new), only field deletion and single-field removal are run, from
the stored `input`, `forcing` and `trained` tensors, into their own files; the files above are
only read:
  per_target_fields.csv   same columns; per target, field_trained / field_input /
                          field_random (draws 0..draws-1) at each finite perturbation.field_ks,
                          one field_all (k = 166), and one single_field per ranking row
                          (k = the row index in store order, as in rankings.npz)
  summary_fields.txt      run log: rows, targets, devices, the "all" check, timing, targets
                          skipped as not done; rebuilt from the whole CSV every run
Each target's field_all change must match its `all` row in per_target_curves.csv within 1e-3
(normalized units) before the target is written. A target missing from per_target_curves.csv
is an error. Targets already in per_target_fields.csv are skipped. --fields and --extra-seeds
together are an error.

With --laura (Step 7c, D4_new_laura), only the two Laura targets of Step 1b
(`targets.laura_targets`, not part of the target list) are run, from their stored `input`,
`forcing` and `trained` tensors, into their own files; no other file is opened:
  laura_curves.csv   same columns; per target, trained_ig and random_entries at each finite
                     perturbation.ks, plus `all` (per_target_curves.csv's rows minus random_ig_s0)
  laura_fields.csv   same columns and layout as per_target_fields.csv
Per target, single entries first, then fields. Each target's field_all change must match its
`all` row in laura_curves.csv within 1e-3 (normalized units) before its field rows are written.
Both targets must be done. Each file is resumed per target. --laura with --fields or
--extra-seeds is an error.

With --ixg (Step 7d, IxG deletion), only the IxG-ranked conditions are run on the done
targets of the target list (no Laura), ranked by the stored trained-model IxG
(`ixg_trained.npy`, needs `done` and `done_ixg`), from the stored `input` and `forcing`;
`per_target_curves.csv` is only read, every other file is untouched:
  ixg_curves.csv     same columns; per target, trained_ixg at each finite perturbation.ks, plus
                     one all_check row (k = all)
  ixg_fields.csv     same columns; per target, field_trained_ixg at each finite field k
  summary_ixg.txt    run log: rows, targets, devices, the "all" check, timing, targets skipped
                     as not done; rebuilt from both files every run
Each target's all_check change must match its `all` row in per_target_curves.csv within 1e-3
(normalized units) before any of its rows is written. Each file is resumed per target. --ixg
with any other mode flag is an error.

With --ranked (Step 7d at m = N, a rerun config only), only the conditions ranked by trained IG
are run, ranked by the output root's stored `trained` tensor (IG at m = ig.steps), from the
`input` and `forcing` in the same folder; the read root (source_root) is only read, and the
random draws, random field orders, input-only order, `all`, `field_all` and single fields are not
recomputed (D4_new and D4_new_laura read them from the read root):
  ranked_curves.csv    same columns; per target, trained_ig at each finite perturbation.ks, plus
                       one all_check row (k = all)
  ranked_fields.csv    same columns; per target, field_trained at each finite field k
  summary_ranked.txt   run log: rows, targets, devices, the "all" check, timing, targets skipped
                       as not done; rebuilt from both files every run
Each target's all_check change must match its `all` row in the read root's per_target_curves.csv
within 1e-3 (normalized units) before any of its rows is written. With --ranked --laura, the two
Laura targets instead, into laura_ranked_curves.csv and laura_ranked_fields.csv (no summary),
checked against the read root's laura_curves.csv. Each file is resumed per target. --ranked with
--fields, --extra-seeds or --ixg is an error; every other mode refuses a rerun config.

With --input-entries (D4_new input-magnitude order, main config only), only the single-entry
deletion ranked by |X| (the stored `input`) is run on the done targets of the target list, from
the stored `input` and `forcing`; `per_target_curves.csv` is only read, every other file is
untouched:
  input_curves.csv   same columns; per target, input_entries at each finite perturbation.ks,
                     plus one all_check row (k = all)
  summary_input.txt  run log: rows, targets, devices, the "all" check, timing, targets skipped
                     as not done; rebuilt from input_curves.csv every run
With --input-entries --laura, the two Laura targets instead, into laura_input_curves.csv (no
summary), checked against laura_curves.csv. Each target's all_check change must match its `all`
row within 1e-3 (normalized units) before its rows are written. Resumed per target.
--input-entries with --fields, --extra-seeds, --ixg or --ranked is an error.

Run (from the repo root):
    conda run -n cute_GNNs python experiments/sanity_D/run_08_perturbation.py [--config <yaml>] [--extra-seeds | --fields | --laura | --ixg]
    conda run -n cute_GNNs python experiments/sanity_D/run_08_perturbation.py --input-entries [--laura]
    conda run -n cute_GNNs python experiments/sanity_D/run_08_perturbation.py --config <rerun yaml> --ranked [--laura]
"""

import argparse

from sanity_d import env_setup  # noqa: F401  (must come before services imports)

from sanity_d import models as M
from sanity_d import perturbation as P
from sanity_d.config import DEFAULT_CONFIG_PATH, load_config, resolve_device
from sanity_d.targets import laura_targets, target_list


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=DEFAULT_CONFIG_PATH)
    ap.add_argument("--extra-seeds", action="store_true",
                    help="run only random_ig_s<s> for the seeds other than 0, into the seeds file")
    ap.add_argument("--fields", action="store_true",
                    help="run only the D4_new field deletion and single-field removal, into the fields file")
    ap.add_argument("--laura", action="store_true",
                    help="run only D4_new_laura on the two Laura targets, into the laura files")
    ap.add_argument("--ixg", action="store_true",
                    help="run only the IxG-ranked deletion (Step 7d), into the ixg files")
    ap.add_argument("--ranked", action="store_true",
                    help="rerun config only: run only the trained-IG-ranked deletion (Step 7d at m = N), "
                         "into the ranked files; with --laura, on the two Laura targets")
    ap.add_argument("--input-entries", action="store_true",
                    help="run only the single-entry deletion ranked by |X|, into the input files; "
                         "with --laura, on the two Laura targets")
    args = ap.parse_args()
    if args.input_entries and (args.fields or args.extra_seeds or args.ixg or args.ranked):
        ap.error("--input-entries cannot be used with --fields, --extra-seeds, --ixg or --ranked")
    if args.ranked and (args.fields or args.extra_seeds or args.ixg):
        ap.error("--ranked cannot be used with --fields, --extra-seeds or --ixg")
    if args.ixg and (args.fields or args.extra_seeds or args.laura):
        ap.error("--ixg cannot be used with --fields, --extra-seeds or --laura")
    if args.fields and args.extra_seeds:
        ap.error("--fields and --extra-seeds cannot be used together")
    if args.laura and (args.fields or args.extra_seeds):
        ap.error("--laura cannot be used with --fields or --extra-seeds")
    cfg = load_config(args.config)
    if args.ranked and not cfg.is_rerun:
        raise SystemExit(f"[perturbation] --ranked needs a rerun config (source_root set), got {cfg.source}; "
                         f"under the main config the other modes compute every condition")
    if cfg.is_rerun and not args.ranked:
        raise SystemExit(f"[perturbation] refusing a rerun config ({cfg.source}): the default, --extra-seeds, "
                         f"--fields, --laura, --ixg and --input-entries modes run under the main config only (python experiments/"
                         f"sanity_D/run_08_perturbation.py --config experiments/sanity_D/config.yaml ...); "
                         f"a rerun runs only --ranked [--laura]")
    P.finite_ks(cfg["perturbation"]["ks"])          # fail before loading anything
    if args.extra_seeds:
        P.seed_conditions(cfg)
    if args.fields or args.laura or args.ixg or args.ranked or args.input_entries:
        P.finite_field_ks(cfg["perturbation"]["field_ks"])
    device = resolve_device(cfg["device"])
    targets = laura_targets(cfg) if args.laura else target_list(cfg)
    print(f"[perturbation] device={device}  output_root={cfg.output_root}  targets={len(targets)}")

    model = M.load_model(cfg, M.TRAINED, device)
    if args.ixg or args.ranked or args.input_entries:
        if args.ranked:
            spec = P.rerun_ranked_run(cfg, laura=args.laura)
        elif args.input_entries:
            spec = P.input_run(cfg, laura=args.laura)
        else:
            spec = P.ixg_run(cfg)
        info = P.run_ranked(cfg, model, device, targets, spec)
        secs = info["seconds_per_target"]
        mean = f"{sum(secs) / len(secs):.1f} s/target" if secs else "no target computed"
        worst = info["all_check_max"]
        print(f"[perturbation {spec.label}] done: {len(info['computed'])} computed, "
              f"{len(info['skipped_present'])} already present, {len(info['not_done'])} not done; "
              f"{info['total_seconds']:.1f} s total, {mean}; largest 'all' |difference| "
              + (f"{worst[0]:.3g} ({worst[1]})" if worst else "n/a"))
        written = [spec.curves_path, spec.fields_path, spec.summary_path]
        written = [str(p) for p in written if p is not None]
        listed = f"{', '.join(written[:-1])} and {written[-1]}" if len(written) > 1 else written[0]
        print(f"[perturbation {spec.label}] wrote {listed}")
        return 0
    if args.laura:
        info = P.run_laura(cfg, model, device, targets)
        for rec in info["per_target"]:
            secs = [f"{name} " + (f"{rec[key]:.1f} s" if rec[key] is not None else "already present")
                    for name, key in (("curves", "curves_seconds"), ("fields", "fields_seconds"))]
            print(f"[perturbation laura] {rec['target_id']}: {', '.join(secs)}")
        worst = info["all_check_max"]
        print(f"[perturbation laura] done: {info['total_seconds']:.1f} s total on {device}; "
              "largest 'all' |difference| "
              + (f"{worst[0]:.3g} ({worst[1]})" if worst else "n/a (no field rows written)"))
        print(f"[perturbation laura] wrote {P.laura_curves_path(cfg)} and {P.laura_fields_path(cfg)}")
        return 0
    if args.extra_seeds:
        info = P.run_seeds(cfg, model, device, targets)
        secs = info["seconds_per_target"]
        mean = f"{sum(secs) / len(secs):.1f} s/target" if secs else "no target computed"
        worst = info["cross_run_max"]
        print(f"[perturbation seeds] done: {len(info['computed'])} computed, "
              f"{len(info['skipped_present'])} already present, {len(info['not_done'])} not done; "
              f"{info['total_seconds']:.1f} s total, {mean}; largest cross-run |difference| "
              + (f"{worst[0]:.3g} ({worst[1]}, k = {worst[2]})" if worst else "n/a"))
        print(f"[perturbation seeds] wrote {P.seeds_curves_path(cfg)} and "
              f"{cfg.perturbation_dir / 'summary_seeds.txt'}")
        return 0
    if args.fields:
        info = P.run_fields(cfg, model, device, targets)
        secs = info["seconds_per_target"]
        mean = f"{sum(secs) / len(secs):.1f} s/target" if secs else "no target computed"
        worst = info["all_check_max"]
        print(f"[perturbation fields] done: {len(info['computed'])} computed, "
              f"{len(info['skipped_present'])} already present, {len(info['not_done'])} not done; "
              f"{info['total_seconds']:.1f} s total, {mean}; largest 'all' |difference| "
              + (f"{worst[0]:.3g} ({worst[1]})" if worst else "n/a"))
        print(f"[perturbation fields] wrote {P.fields_path(cfg)} and "
              f"{cfg.perturbation_dir / 'summary_fields.txt'}")
        return 0
    info = P.run(cfg, model, device, targets)
    secs = info["seconds_per_target"]
    mean = f"{sum(secs) / len(secs):.1f} s/target" if secs else "no target computed"
    print(f"[perturbation] done: {len(info['computed'])} computed, {len(info['skipped_present'])} "
          f"already present, {len(info['not_done'])} not done; {info['total_seconds']:.1f} s total, {mean}")
    print(f"[perturbation] wrote {P.curves_path(cfg)} and {cfg.perturbation_dir / 'summary.txt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
