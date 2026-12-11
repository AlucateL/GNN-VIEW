# sanity_D — attribution sanity checks (Reviewer #1 point D)

Sanity checks for the attribution methods shown in the paper: model and data randomisation,
input deletion, and Integrated Gradients completeness.

- **Env:** everything runs in the `cute_GNNs` conda env (`conda activate cute_GNNs`, or prefix commands with `conda run -n cute_GNNs`).
- **Scripts:** run from the repo root as `python experiments/sanity_D/<script>.py [--config <yaml>]`.
  `--config` defaults to `experiments/sanity_D/config.yaml`. Each script imports `sanity_d.env_setup`
  first, which sets `DATA_ROOT` and `NEURAL_LAM_PATH` (unless already exported) and the import paths.
- **Configs:** `config.yaml` is the real run, `config_testrun.yaml` the Step 4 test run (writes to `_testrun/`),
  `config_dev.yaml` the dev fixture for the checks of tasks 09–13 (writes to `_dev/`). Relative paths in a
  config resolve against the repo root. A **rerun config** `config_m<N>.yaml` (first: `config_m4.yaml`) is
  `config.yaml` with `ig.steps: N`, `output_root: experiments/sanity_D/m<N>`, and two keys every config has:
  `source_root` (the main root, read for the scan, targets and completeness data; `null` elsewhere) and
  `name_suffix` (`_m<N>`, appended to every figure, table and summary file name; `""` elsewhere). Suffix and
  root must match `ig.steps`. The completeness runners (`run_13`, `run_14`) refuse a rerun config.
- **Rerun at m = N** (`config_m<N>.yaml`; example `config_m4.yaml`): write the config, then from the repo root
  (not in parallel with any other GPU job):
  `python experiments/sanity_D/run_16_rerun.py --config experiments/sanity_D/config_m4.yaml [--dry-run] [--from-step <name>]`.
  It runs the steps below in order as subprocesses (steps `ig`, `metrics`, `laura_metrics`, `deletion`,
  `deletion_laura`), stops at the first non-zero exit naming the step, then renders the whole rerun set in-process
  (`render`: the render table in `run_16_rerun.py`, the only place it is defined; the notebook is not executed).
  A waiting line, a render error or a missing output file makes it exit non-zero after the render, listing every
  such call; C1 / C2 skipped because N is not in `completeness.steps` (or is its largest m) are listed as
  "skipped, by design". `--dry-run` prints N, the roots, the suffix, each step's command line and what it would do
  (work / skip with counts), and every render call with its expected `.pdf` / `.tex` names; it writes nothing.
  `--from-step <name>` restarts at that step after a failure. What the command runs, in this order:
  1. `python experiments/sanity_D/run_06_attribute.py --config experiments/sanity_D/config_m4.yaml --from-stored`
     (add `--dry-run` first to list the targets): IG at m = N for the two Laura targets and the 138 long-run
     targets, from the main root's stored X and forcing (no GCS, no zarr; the main root is only read). Each
     trained tensor is checked against the completeness feature's `ig_m<NNN>.npy` where one exists; results
     in `m<N>/attributions/rerun_checks.txt`. A failing target is not written and the run stops.
  2. `python experiments/sanity_D/run_07_metrics.py --config experiments/sanity_D/config_m4.yaml --corr pearson --mode full`
  3. `python experiments/sanity_D/run_02_laura.py --config experiments/sanity_D/config_m4.yaml`: the Laura
     metrics only (both targets must be done by step 1; `--force` is refused).
  4. `python experiments/sanity_D/run_08_perturbation.py --config experiments/sanity_D/config_m4.yaml --ranked`,
     then the same with `--laura`: deletion for the conditions ranked by trained IG only (single entries and
     fields), ranked by the m = N `trained` tensor, into `m<N>/perturbation/ranked_curves.csv`, `ranked_fields.csv`,
     `summary_ranked.txt` (Laura: `laura_ranked_curves.csv`, `laura_ranked_fields.csv`). Each target's
     `all_check` must match the main root's `all` row within 1e-3. The other conditions are not recomputed:
     D4_new and D4_new_laura read them from the main root's files and the trained-IG rows from these.
  Completeness figures (C1, C2, C_s) render in the rerun root with `_m<N>` names, from the main root's
  completeness data (read only), with the GNN-VIEW line at m = N and C2's 1/m² guide fitted on
  `completeness.guide_fit_steps`; if N is not in `completeness.steps` (or is its largest m) they print one line and skip.
  `run_04_scan.py`, `run_05_select.py` and the other `run_08_perturbation.py` modes refuse a rerun config;
  plain `run_06_attribute.py` (without `--from-stored`) does too.
- **IxG (Step 3e):** `run_15_ixg.py` computes the Input × Gradient tensors of the trained and 5 random models
  for the 138 long-run targets and the two Laura targets, from the stored X and forcing, in the main root only
  (a rerun config is refused). Files sit next to the IG files: `ixg_<model>.npy`, `rankings_ixg.npz` and the
  marker `done_ixg`; plus `attributions/ixg_checks.txt` and `timing_ixg.csv`. **Caveat:** `run_02_laura.py
  --force` clears a done target's whole folder, IxG files included; rerun `run_15_ixg.py` after it.
- **IxG metrics:** `run_07_metrics.py --ixg [--corr …] [--mode …]` runs the randomization metrics on the IxG
  tensors into `metrics/per_target_metrics_ixg_<corr>-<mode>.csv` (main root only; IG metrics files untouched).
- **IxG deletion (Step 7d):** `run_08_perturbation.py --ixg` runs only the IxG-ranked conditions (`trained_ixg`,
  `field_trained_ixg`, plus one `all_check` per target against `per_target_curves.csv`) into
  `perturbation/ixg_curves.csv`, `ixg_fields.csv` and `summary_ixg.txt` (main root only; GPU, not in parallel).
- **Input-magnitude deletion:** `run_08_perturbation.py --input-entries [--laura]` runs only the single-entry deletion ranked by |X| (`input_entries` + one `all_check`) into `perturbation/input_curves.csv` and `summary_input.txt`, or `laura_input_curves.csv` (main root only).
- **Figures and table:** `experiments/sanity_D/figures_sanity_D.ipynb` is the only interface for D1, D2_rand,
  D2_top, D3_t and D4; there is no plotting CLI. Its parameter cell lists every option; set `config` there
  (e.g. `"experiments/sanity_D/config_dev.yaml"`) to render from another run's output root. Sections whose
  data is missing print one `waiting for …` line.
- **Tests:** run from the repo root: `conda run -n cute_GNNs pytest experiments/sanity_D/tests`.
