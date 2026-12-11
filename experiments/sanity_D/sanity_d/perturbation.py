"""Perturbation (deletion) test: how much the trained prediction at a target changes when the
top-k input entries under a ranking are reset to the baseline.

Design: D4 and Step 7 of neurips_review_D_XAI_sanity_checks.md. Only stored tensors and
forward passes of the trained model; no new IG.

Per target, every removal set is a list of flat indices into the `(2, 29040, 83)` input
tensor X, with the identity entry (t-6h, target node, target component) never among them:
  - `trained_ig` / `random_ig_s<s>`: the first k of a stable descending sort of |T| / |R_s|,
    identity entry taken out first, so ties go to the lower flat index;
  - `random_entries`: k flat indices drawn without replacement from the remaining ones, with
    one generator per (k, draw) seeded from SeedSequence([seed, crc32(target_id), k, draw]);
  - `all`: every entry except the identity, once per target.
Removal sets X[entries] = 0 (the baseline). The forcing is never touched.

`change` = |f(x) − f(x with the set removed)| at the target node and component, normalized
units. f(x) is computed in the same batches, on the same device, as the perturbed passes.

Two curves files, each with its own resume, row-count check and summary:
  - `per_target_curves.csv` / `summary.txt`: CONDITIONS, seed 0 only (`run`);
  - `per_target_curves_seeds.csv` / `summary_seeds.txt`: `random_ig_s<s>` for every model
    seed but 0 (`run_seeds`). Each target's `trained_ig` rows are recomputed in the same
    batches and checked against the stored ones within CROSS_RUN_TOL; the recomputed rows
    are not written. The seed run only reads `per_target_curves.csv`.

D4_new field deletion (Step 7b, `run_fields`). A field is one row of the 166-row ranking:
one component at one input step, all 29,040 nodes. Removing it sets those entries to 0,
except the identity entry, which is never removed in any condition. Field shares come from
`field_shares` (identity entry excluded, renormalised), never from `rankings.npz`:
  - `field_trained` / `field_input`: the first k rows of a stable descending sort of the
    `trained` / `input` field shares, ties to the lower row index, k from `perturbation.field_ks`;
  - `field_random`: the first k rows of a random permutation of the 166 rows, one per draw,
    seeded from SeedSequence([seed, crc32(target_id), 0, draw]). D4's draws always carry a
    finite k ≥ 1 in that position, so tag 0 is a stream of its own;
  - `field_all`: all 166 rows, i.e. D4's `all` set, written with k = 166;
  - `single_field`: each row alone. Here the k column holds the ranking row index in store
    order (t-6h components 0-82, then t-12h components 0-82); this order must match the
    rows of `rankings.npz`.
  - `per_target_fields.csv` / `summary_fields.txt`: same columns as the curves files, own
    resume and row-count check. Each target's `field_all` change must equal its `all` row
    in `per_target_curves.csv` within CROSS_RUN_TOL, or the run fails before that target
    is written. The fields run only reads the other perturbation files.

D4_new_laura (Step 7c, `run_laura`), on the two Laura targets of `targets.laura_targets`, from
their stored `input`, `forcing` and `trained` tensors only (no zarr, no GCS):
  - `laura_curves.csv`: single-entry deletion with LAURA_RANKED (trained IG only) passed as
    `ranked`, plus D4's random draws and `all`, unchanged; the long-run rows minus
    `random_ig_s0`;
  - `laura_fields.csv`: `perturb_target_fields` as it is, in task 25's layout.
Per target, single entries first, then fields; each file has its own resume and row-count
check. Each target's `field_all` change must equal its `all` row in `laura_curves.csv` within
CROSS_RUN_TOL before its field rows are written. A Laura target that is not done, or that is in
`laura_fields.csv` but not in `laura_curves.csv`, is an error. No summary file; the long-run
files are never opened.

Ranked-only deletion (Step 7d, `run_ranked`). Only the conditions ranked by one attribution
tensor get new forward passes: single entries by |tensor| through `removal_order` at the finite
`perturbation.ks`, and fields in the tensor's field order (`field_shares` → `field_order` →
`field_entries`) at the finite `perturbation.field_ks`. The random draws, random field orders,
input-only order, `all`, `field_all` and single fields do not depend on the attribution and are
read from the reference files instead. A `RankedRun` names the ranking tensor's loader, the
condition names, the output files and the reference curves file:
  - curves file: the single-entry condition at each finite k, plus one `all_check` row
    (k = `all`) per target, removing every entry but the identity through this code path; its
    change must equal the target's `all` row in the reference file within CROSS_RUN_TOL, or
    the run fails before that target's rows are written. A missing reference file fails
    before any forward pass; a missing reference row is an error;
  - fields file: the field condition at each finite field k.
Each file is resumed on its own; the check pass runs whenever either file is written.
`ixg_run` is the IxG instance (main root only): ranking tensor = trained-model IxG, files
`ixg_curves.csv` / `ixg_fields.csv` / `summary_ixg.txt`, conditions `trained_ixg`,
`all_check`, `field_trained_ixg`, reference `<read_root>/perturbation/per_target_curves.csv`.
A `RankedRun` without a fields condition is entries only: no fields file is read or written.
`input_run` is the input-magnitude instance (main root only, entries only): ranking tensor =
the stored `input` (X), so entries go by |X|; conditions `input_entries` and `all_check`, file
`input_curves.csv` / `summary_input.txt` against `per_target_curves.csv`, or, for the two Laura
targets, `laura_input_curves.csv` (no summary) against `laura_curves.csv`.

Rerun at m = N (`rerun_ranked_run`, rerun config only): the IG instance of the ranked-only run.
Ranking tensor = `trained` of the output root's store (IG at m = `ig.steps`); conditions
`trained_ig`, `all_check`, `field_trained`; files `ranked_curves.csv` / `ranked_fields.csv` /
`summary_ranked.txt` against the read root's `per_target_curves.csv`, or, for the two Laura
targets, `laura_ranked_curves.csv` / `laura_ranked_fields.csv` (no summary) against its
`laura_curves.csv`. `merged_rows` gives D4_new and D4_new_laura their rows: under the main
config the files above as they are; under a rerun config every read-root row except
IG_RANKED_CONDITIONS (`trained_ig`, `random_ig_s0`, `field_trained`) plus every ranked row
except `all_check`. A target in only one file of a pair is an error. `ixg_merged_rows` gives
D4_new_IxG its rows the same way, with the read root's `ixg_curves.csv` / `ixg_fields.csv` in
place of the ranked files (IxG is computed once, in the main root).
"""

from __future__ import annotations

import csv
import io
import time
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from . import store
from .forcing_guard import check_forcing
from .metrics import component_index

CONDITIONS = ("trained_ig", "random_ig_s0", "random_entries", "all")
RANKED = {"trained_ig": "trained", "random_ig_s0": "random_s0"}   # condition -> stored tensor
LAURA_RANKED = {"trained_ig": "trained"}   # Step 7c: no random-model IG condition
CURVE_COLUMNS = ("target_id", "condition", "draw", "k", "change", "device")
ALL = "all"
# Forward-pass batch. Task 03 checked the re-export at batch 4 against batch 1; a last,
# shorter batch is padded to 4 with copies so no other batch size is ever used.
BATCH = 4
N_ENTRIES = int(np.prod(store.TENSOR_SHAPE))
SMALL_CHANGE = 0.01   # σ; targets below this at `all` are counted in the summary
CROSS_RUN_TOL = 1e-3  # σ; seed run: recomputed trained_ig vs the stored rows, absolute;
                      # fields run: field_all vs the stored `all` row
N_FIELDS = store.TENSOR_SHAPE[0] * store.TENSOR_SHAPE[2]   # 166 ranking rows
FIELD_ORDERS = {"field_trained": "trained", "field_input": "input"}   # condition -> stored tensor
FIELD_TAG = 0         # SeedSequence slot that holds k in D4's random_draw; never 0 there


# ── removal sets ──────────────────────────────────────────────────────────────

def identity_flat(target_node: int, target_component: str) -> int:
    """Flat index of (t-6h, target node, target component) in the `(2, N, 83)` tensor."""
    if not 0 <= int(target_node) < store.N_NODES:
        raise ValueError(f"target_node {target_node} outside 0..{store.N_NODES - 1}")
    return int(np.ravel_multi_index((0, int(target_node), component_index(target_component)),
                                    store.TENSOR_SHAPE))


def finite_ks(ks) -> list[int]:
    """The integer k values of `perturbation.ks`, which must end in `all`."""
    ks = list(ks)
    if not ks or ks[-1] != ALL:
        raise ValueError(f"perturbation.ks must end in {ALL!r}, got {ks!r}")
    finite = ks[:-1]
    if any(not isinstance(k, (int, np.integer)) or isinstance(k, bool) or not 0 < k < N_ENTRIES
           for k in finite):
        raise ValueError(f"perturbation.ks: every finite k must be an int in 1..{N_ENTRIES - 1}, got {ks!r}")
    return [int(k) for k in finite]


def removal_order(attribution: np.ndarray, identity: int) -> np.ndarray:
    """Flat indices by descending |attribution|, ties by flat index, identity entry removed."""
    a = np.asarray(attribution)
    if a.shape != store.TENSOR_SHAPE:
        raise ValueError(f"attribution shape {a.shape}, expected {store.TENSOR_SHAPE}")
    flat = np.abs(a.reshape(-1).astype(np.float64))
    if not np.isfinite(flat).all():
        raise ValueError("attribution has non-finite entries")
    order = np.argsort(-flat, kind="stable")
    return order[order != identity]


def target_hash(target_id: str) -> int:
    """Stable per-target hash (crc32 of the UTF-8 id), the same in every process."""
    return zlib.crc32(target_id.encode("utf-8"))


def random_draw(seed: int, target_id: str, k: int, draw: int, identity: int) -> np.ndarray:
    """k distinct flat indices, uniform over all entries except the identity, sorted."""
    ss = np.random.SeedSequence([int(seed), target_hash(target_id), int(k), int(draw)])
    idx = np.random.default_rng(ss).choice(N_ENTRIES - 1, size=int(k), replace=False)
    idx = idx + (idx >= identity)   # skip over the identity entry
    return np.sort(idx)


def seed_conditions(cfg) -> dict[str, str]:
    """{`random_ig_s<s>`: `random_s<s>`} for every seed of `seeds.models` except 0."""
    seeds = [int(s) for s in cfg["seeds"]["models"]]
    if 0 not in seeds:
        raise ValueError(f"seeds.models must contain 0, got {seeds!r}")
    return {f"random_ig_s{s}": f"random_s{s}" for s in seeds if s != 0}


def ranked_sets(tensors: dict, ranked: dict, finite: list[int],
                identity: int) -> list[tuple[str, None, int, np.ndarray]]:
    """(condition, None, k, top-k flat indices) per ranked condition and finite k."""
    out = []
    for cond, name in ranked.items():
        order = removal_order(tensors[name], identity)
        out += [(cond, None, k, order[:k]) for k in finite]
    return out


def all_entries(identity: int) -> np.ndarray:
    """D4's `all` set: every flat index except the identity entry."""
    everything = np.arange(N_ENTRIES)
    return everything[everything != identity]


def removal_sets(tensors: dict, target_id: str, target_node: int, target_component: str,
                 ks, draws: int, seed: int,
                 ranked: dict = RANKED) -> list[tuple[str, int | None, int | str, np.ndarray]]:
    """Every (condition, draw, k, flat indices) of one target, in CSV row order. `ranked` maps
    each ranked condition to its stored tensor; the random draws and `all` do not depend on it."""
    finite = finite_ks(ks)
    identity = identity_flat(target_node, target_component)
    out = ranked_sets(tensors, ranked, finite, identity)
    for k in finite:
        out += [("random_entries", d, k, random_draw(seed, target_id, k, d, identity))
                for d in range(draws)]
    out.append((ALL, None, ALL, all_entries(identity)))
    return out


# ── field removal sets (D4_new) ───────────────────────────────────────────────

def finite_field_ks(ks) -> list[int]:
    """The integer k values of `perturbation.field_ks`, which must end in `all` (= N_FIELDS)."""
    ks = list(ks)
    if not ks or ks[-1] != ALL:
        raise ValueError(f"perturbation.field_ks must end in {ALL!r}, got {ks!r}")
    finite = ks[:-1]
    if any(not isinstance(k, (int, np.integer)) or isinstance(k, bool) or not 0 < k < N_FIELDS
           for k in finite):
        raise ValueError(f"perturbation.field_ks: every finite k must be an int in "
                         f"1..{N_FIELDS - 1}, got {ks!r}")
    return [int(k) for k in finite]


def field_shares(tensor, identity: int) -> np.ndarray:
    """(166,) float64 share of each ranking row: the row's sum of |tensor| over all nodes with
    the identity entry left out, divided by the total over all entries but the identity.
    Rows in store order (t-6h components 0-82, then t-12h 0-82), as in `rankings.npz`.
    Task 26's faithfulness correlation relies on this function, so the field order and the
    correlation share one code path. Raises if the total is 0 or not finite."""
    a = np.abs(np.asarray(tensor, dtype=np.float64))
    if a.shape != store.TENSOR_SHAPE:
        raise ValueError(f"tensor shape {a.shape}, expected {store.TENSOR_SHAPE}")
    a.reshape(-1)[int(identity)] = 0.0
    sums = a.sum(axis=1).reshape(-1)
    total = sums.sum()
    if not (np.isfinite(total) and total > 0):
        raise ValueError(f"field shares undefined: total |value| without the identity entry is {total!r}")
    return sums / total


def field_order(shares: np.ndarray) -> np.ndarray:
    """Row indices by descending share, ties to the lower row index."""
    return np.argsort(-np.asarray(shares, dtype=np.float64), kind="stable")


def field_entries(rows, identity: int) -> np.ndarray:
    """Sorted flat indices of every entry of the given ranking rows, identity entry left out."""
    rows = np.asarray(rows, dtype=np.int64).reshape(-1)
    n_comp = store.TENSOR_SHAPE[2]
    step, comp = rows // n_comp, rows % n_comp
    nodes = np.arange(store.N_NODES, dtype=np.int64)
    idx = ((step[:, None] * store.N_NODES + nodes[None, :]) * n_comp + comp[:, None]).reshape(-1)
    idx = np.sort(idx)
    return idx[idx != identity]


def random_field_order(seed: int, target_id: str, draw: int) -> np.ndarray:
    """A random permutation of the 166 rows, on its own stream (FIELD_TAG in D4's k slot)."""
    ss = np.random.SeedSequence([int(seed), target_hash(target_id), FIELD_TAG, int(draw)])
    return np.random.default_rng(ss).permutation(N_FIELDS)


def field_removal_sets(tensors: dict, target_id: str, target_node: int, target_component: str,
                       field_ks, draws: int, seed: int) -> list[tuple[str, int | None, int, np.ndarray]]:
    """Every (condition, draw, k, flat indices) of one target's fields file, in CSV row order."""
    finite = finite_field_ks(field_ks)
    identity = identity_flat(target_node, target_component)
    out = []
    for cond, name in FIELD_ORDERS.items():
        try:
            order = field_order(field_shares(tensors[name], identity))
        except ValueError as e:
            raise ValueError(f"{target_id}, tensor {name!r}: {e}") from None
        out += [(cond, None, k, field_entries(order[:k], identity)) for k in finite]
    orders = [random_field_order(seed, target_id, d) for d in range(draws)]
    for k in finite:
        out += [("field_random", d, k, field_entries(orders[d][:k], identity)) for d in range(draws)]
    out.append(("field_all", None, N_FIELDS, field_entries(np.arange(N_FIELDS), identity)))
    out += [("single_field", None, r, field_entries([r], identity)) for r in range(N_FIELDS)]
    return out


# ── forward passes ────────────────────────────────────────────────────────────

def _forward(model, x: torch.Tensor, forcing: torch.Tensor) -> torch.Tensor:
    out = model(x[:, 0], x[:, 1], forcing)
    return out[0] if isinstance(out, tuple) else out


def target_predictions(model, x: np.ndarray, forcing: np.ndarray, removals: list[np.ndarray],
                       target_node: int, target_idx: int, device: str) -> tuple[float, np.ndarray]:
    """f(x) and f(x with each removal) at (target_node, target_idx), in batches of BATCH."""
    flat = np.ascontiguousarray(x, dtype=np.float32).reshape(-1)
    inputs = [None] + list(removals)                 # None = unperturbed
    pad = (-len(inputs)) % BATCH
    inputs += [inputs[-1]] * pad
    f = torch.as_tensor(np.asarray(forcing, dtype=np.float32), device=device)
    if f.ndim == 2:
        f = f.unsqueeze(0)
    preds = []
    with torch.no_grad():
        for start in range(0, len(inputs), BATCH):
            batch = np.empty((BATCH, N_ENTRIES), dtype=np.float32)
            for i, idx in enumerate(inputs[start:start + BATCH]):
                batch[i] = flat
                if idx is not None:
                    batch[i, idx] = 0.0
            xb = torch.from_numpy(batch.reshape(BATCH, *store.TENSOR_SHAPE)).to(device)
            pred = _forward(model, xb, f.expand(BATCH, -1, -1))
            preds.append(pred[:, int(target_node), int(target_idx)].cpu().double().numpy())
    values = np.concatenate(preds)[: len(inputs) - pad]
    return float(values[0]), values[1:]


def perturb_target(model, tensors: dict, target, cfg, device: str,
                   ranked: dict = RANKED) -> list[dict]:
    """All CSV rows of one target. `tensors` holds `input`, `forcing` and the tensors of `ranked`
    (by default `trained` and `random_s0`)."""
    check_forcing(tensors["forcing"])
    p = cfg["perturbation"]
    sets = removal_sets(tensors, target.target_id, target.node, target.component,
                        p["ks"], p["draws"], cfg["seeds"]["perturbation"], ranked=ranked)
    base, perturbed = target_predictions(model, tensors["input"], tensors["forcing"],
                                         [s[3] for s in sets], target.node,
                                         component_index(target.component), device)
    return [{"target_id": target.target_id, "condition": cond, "draw": "" if d is None else d,
             "k": k, "change": abs(base - v), "device": device}
            for (cond, d, k, _), v in zip(sets, perturbed)]


def rows_per_target(cfg, ranked: dict = RANKED) -> int:
    p = cfg["perturbation"]
    n = len(finite_ks(p["ks"]))
    return n * len(ranked) + n * p["draws"] + 1


def rows_per_target_fields(cfg) -> int:
    """Rows per target in the fields file: 2 ranked orders and `draws` random orders per
    finite field k, one `field_all`, one `single_field` per ranking row."""
    p = cfg["perturbation"]
    n = len(finite_field_ks(p["field_ks"]))
    return n * (len(FIELD_ORDERS) + p["draws"]) + 1 + N_FIELDS


def perturb_target_fields(model, tensors: dict, target, cfg, device: str) -> list[dict]:
    """All fields-file rows of one target. `tensors` holds `input`, `forcing`, `trained`."""
    check_forcing(tensors["forcing"])
    p = cfg["perturbation"]
    sets = field_removal_sets(tensors, target.target_id, target.node, target.component,
                              p["field_ks"], p["draws"], cfg["seeds"]["perturbation"])
    base, perturbed = target_predictions(model, tensors["input"], tensors["forcing"],
                                         [s[3] for s in sets], target.node,
                                         component_index(target.component), device)
    return [{"target_id": target.target_id, "condition": cond, "draw": "" if d is None else d,
             "k": k, "change": abs(base - v), "device": device}
            for (cond, d, k, _), v in zip(sets, perturbed)]


def stored_all(at_all: dict[str, float], target_id: str, path: Path,
               hint: str = "Run run_08_perturbation.py without --fields first",
               run_name: str = "the fields run") -> float:
    """The target's `all` change from a curves file. A missing target is an error."""
    if target_id not in at_all:
        raise ValueError(f"{target_id}: no {ALL!r} row in {path}; {run_name} cannot check "
                         f"it. {hint}")
    return at_all[target_id]


def check_field_all(target_id: str, rows: list[dict], stored: float,
                    condition: str = "field_all") -> float:
    """|`condition` − stored all| of one target; raises above CROSS_RUN_TOL."""
    got = [float(r["change"]) for r in rows if r["condition"] == condition]
    if len(got) != 1:
        raise RuntimeError(f"{target_id}: {len(got)} {condition} rows, expected 1")
    diff = abs(got[0] - stored)
    if not diff <= CROSS_RUN_TOL:
        raise RuntimeError(f"{target_id}: 'all' check failed: {condition} change {got[0]!r}, "
                           f"stored all change {stored!r}, |difference| {diff:.3g} > {CROSS_RUN_TOL}")
    return diff


def rows_per_target_seeds(cfg) -> int:
    """Rows per target in the seeds file: one per (extra seed, finite k)."""
    return len(seed_conditions(cfg)) * len(finite_ks(cfg["perturbation"]["ks"]))


def stored_trained(rows: list[dict], target_id: str, finite: list[int], path: Path) -> dict[int, float]:
    """{k: stored trained_ig change} of one target from the main curves file. A missing target
    or k is an error: that target cannot be cross-checked."""
    got = {int(r["k"]): float(r["change"]) for r in rows
           if r["target_id"] == target_id and r["condition"] == "trained_ig"}
    missing = [k for k in finite if k not in got]
    if missing:
        raise ValueError(f"{target_id}: no trained_ig row at k = {missing} in {path}; the seed "
                         "run cannot cross-check it. Run run_08_perturbation.py without "
                         "--extra-seeds first")
    return got


def perturb_target_seeds(model, tensors: dict, target, cfg, device: str,
                         stored: dict[int, float]) -> tuple[list[dict], float, int]:
    """The seeds-file rows of one target, plus the cross-run check: (rows, largest
    |recomputed − stored| trained_ig change, the k where it occurs). Raises above CROSS_RUN_TOL.
    `tensors` holds `input`, `forcing`, `trained` and every `random_s<s>` of seed_conditions."""
    check_forcing(tensors["forcing"])
    finite = finite_ks(cfg["perturbation"]["ks"])
    identity = identity_flat(target.node, target.component)
    check = ranked_sets(tensors, {"trained_ig": "trained"}, finite, identity)
    seeds = ranked_sets(tensors, seed_conditions(cfg), finite, identity)
    sets = check + seeds
    base, perturbed = target_predictions(model, tensors["input"], tensors["forcing"],
                                         [s[3] for s in sets], target.node,
                                         component_index(target.component), device)
    changes = np.abs(base - perturbed)
    diffs = [(abs(c - stored[k]), k, c) for (_, _, k, _), c in zip(check, changes[:len(check)])]
    worst, k_worst, recomputed = max(diffs, key=lambda d: d[0])
    if not worst <= CROSS_RUN_TOL:
        raise RuntimeError(f"{target.target_id}: cross-run check failed at k = {k_worst}: "
                           f"recomputed trained_ig change {recomputed!r}, stored "
                           f"{stored[k_worst]!r}, |difference| {worst:.3g} > {CROSS_RUN_TOL}")
    rows = [{"target_id": target.target_id, "condition": cond, "draw": "", "k": k,
             "change": c, "device": device}
            for (cond, _, k, _), c in zip(seeds, changes[len(check):])]
    return rows, float(worst), int(k_worst)


# ── curves file, resume, summary ──────────────────────────────────────────────

def curves_path(cfg) -> Path:
    return Path(cfg.perturbation_dir) / "per_target_curves.csv"


def seeds_curves_path(cfg) -> Path:
    return Path(cfg.perturbation_dir) / "per_target_curves_seeds.csv"


def fields_path(cfg) -> Path:
    return Path(cfg.perturbation_dir) / "per_target_fields.csv"


def laura_curves_path(cfg) -> Path:
    return Path(cfg.perturbation_dir) / "laura_curves.csv"


def laura_fields_path(cfg) -> Path:
    return Path(cfg.perturbation_dir) / "laura_fields.csv"


def read_curves(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with open(path, newline="") as fh:
        reader = csv.DictReader(fh)
        if tuple(reader.fieldnames or ()) != CURVE_COLUMNS:
            raise ValueError(f"{path}: columns {reader.fieldnames}, expected {list(CURVE_COLUMNS)}")
        return list(reader)


def present_targets(rows: list[dict], expected: int, path: Path) -> set[str]:
    """Target ids already in the file. A target with the wrong row count is an error."""
    counts: dict[str, int] = {}
    for r in rows:
        counts[r["target_id"]] = counts.get(r["target_id"], 0) + 1
    bad = {t: n for t, n in counts.items() if n != expected}
    if bad:
        raise ValueError(f"{path}: targets with a row count other than {expected}: {bad}")
    return set(counts)


def append_rows(path: Path, rows: list[dict]) -> None:
    """One write per target, header first if the file is new."""
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=CURVE_COLUMNS, lineterminator="\n")
    new = not path.is_file()
    if new:
        w.writeheader()
    w.writerows({**r, "change": repr(float(r["change"]))} for r in rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", newline="") as fh:
        fh.write(buf.getvalue())


def run(cfg, model, device: str, targets, log=print) -> dict:
    """Perturb every done target of `targets` not yet in the curves file, then rewrite the summary."""
    path = curves_path(cfg)
    expected = rows_per_target(cfg)
    done_ids = present_targets(read_curves(path), expected, path)
    attr = Path(cfg.attributions_dir)

    computed, skipped_present, not_done, seconds = [], [], [], []
    t_run = time.perf_counter()
    for t in targets:
        if t.target_id in done_ids:
            skipped_present.append(t.target_id)
            log(f"[perturbation] {t.target_id}: skipped (already in {path.name})")
            continue
        if not store.is_done(attr, t.target_id):
            not_done.append(t.target_id)
            log(f"[perturbation] {t.target_id}: skipped (attributions not done)")
            continue
        t0 = time.perf_counter()
        tensors = store.load_target(attr, t.target_id, ("input", "forcing", "trained", "random_s0"))
        rows = perturb_target(model, tensors, t, cfg, device)
        if len(rows) != expected:
            raise RuntimeError(f"{t.target_id}: {len(rows)} rows, expected {expected}")
        append_rows(path, rows)
        seconds.append(time.perf_counter() - t0)
        computed.append(t.target_id)
        log(f"[perturbation] {t.target_id}: {expected} rows in {seconds[-1]:.1f} s")
    total = time.perf_counter() - t_run

    info = {"computed": computed, "skipped_present": skipped_present, "not_done": not_done,
            "seconds_per_target": seconds, "total_seconds": total, "device": device}
    write_summary(cfg, targets, info)
    if not_done:
        log(f"[perturbation] {len(not_done)} target(s) skipped as not done: {', '.join(not_done)}")
    return info


def write_summary(cfg, targets, info: dict) -> Path:
    """`summary.txt`, rebuilt from the whole curves file."""
    path = curves_path(cfg)
    rows = read_curves(path)
    at_all = {r["target_id"]: float(r["change"]) for r in rows if r["condition"] == ALL}
    devices = sorted({r["device"] for r in rows})

    sets: dict[str, list[str]] = {}
    for t in targets:
        for s in t.sets:
            sets.setdefault(s, []).append(t.target_id)
    listed = {t.target_id for t in targets}

    secs = info["seconds_per_target"]
    lines = [f"config: {cfg.source}",
             f"curves: {path} ({len(rows)} rows, {len(at_all)} targets)",
             f"seed: {cfg['seeds']['perturbation']}  ks: {cfg['perturbation']['ks']}  "
             f"draws: {cfg['perturbation']['draws']}  batch: {BATCH}",
             f"devices in the curves file: {', '.join(devices) or 'none'}",
             "",
             f"targets with change at all < {SMALL_CHANGE} (normalized units), per set:"]
    for s, ids in sets.items():
        have = [i for i in ids if i in at_all]
        small = sum(at_all[i] < SMALL_CHANGE for i in have)
        lines.append(f"  {s}: {small} of {len(have)}"
                     + (f"  ({len(ids) - len(have)} of the set not in the curves file)"
                        if len(have) < len(ids) else ""))
    stray = sorted(set(at_all) - listed)
    if stray:
        lines.append(f"  not in the current target list: {len(stray)} target(s), not counted above")
    lines += ["",
              f"this run: device {info['device']}, {len(info['computed'])} target(s) computed, "
              f"{len(info['skipped_present'])} already present, total {info['total_seconds']:.1f} s",
              f"mean seconds per computed target: {np.mean(secs):.1f}" if secs
              else "mean seconds per computed target: n/a (none computed)",
              f"skipped as not done: {len(info['not_done'])}"]
    lines += [f"  {tid}" for tid in info["not_done"]]
    out = Path(cfg.perturbation_dir) / "summary.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    return out


# ── seeds file ────────────────────────────────────────────────────────────────

def run_seeds(cfg, model, device: str, targets, log=print) -> dict:
    """Random-model IG for the seeds of `seed_conditions`: every done target of `targets` not
    yet in the seeds file, then rewrite `summary_seeds.txt`. `per_target_curves.csv` is only
    read; a target missing from it is an error."""
    path, main = seeds_curves_path(cfg), curves_path(cfg)
    expected = rows_per_target_seeds(cfg)
    done_ids = present_targets(read_curves(path), expected, path)
    if not main.is_file():
        raise FileNotFoundError(f"{main} is missing; the seed run needs it for the cross-run "
                                "check. Run run_08_perturbation.py without --extra-seeds first")
    main_rows = read_curves(main)
    present_targets(main_rows, rows_per_target(cfg), main)
    finite = finite_ks(cfg["perturbation"]["ks"])
    names = ("input", "forcing", "trained", *seed_conditions(cfg).values())
    attr = Path(cfg.attributions_dir)

    computed, skipped_present, not_done, seconds = [], [], [], []
    worst = None                                     # (|difference|, target_id, k)
    t_run = time.perf_counter()
    for t in targets:
        if t.target_id in done_ids:
            skipped_present.append(t.target_id)
            log(f"[perturbation seeds] {t.target_id}: skipped (already in {path.name})")
            continue
        if not store.is_done(attr, t.target_id):
            not_done.append(t.target_id)
            log(f"[perturbation seeds] {t.target_id}: skipped (attributions not done)")
            continue
        stored = stored_trained(main_rows, t.target_id, finite, main)
        t0 = time.perf_counter()
        tensors = store.load_target(attr, t.target_id, names)
        rows, diff, k = perturb_target_seeds(model, tensors, t, cfg, device, stored)
        if len(rows) != expected:
            raise RuntimeError(f"{t.target_id}: {len(rows)} rows, expected {expected}")
        append_rows(path, rows)
        seconds.append(time.perf_counter() - t0)
        computed.append(t.target_id)
        if worst is None or diff > worst[0]:
            worst = (diff, t.target_id, k)
        log(f"[perturbation seeds] {t.target_id}: {expected} rows in {seconds[-1]:.1f} s, "
            f"cross-run |difference| ≤ {diff:.2g}")
    total = time.perf_counter() - t_run

    info = {"computed": computed, "skipped_present": skipped_present, "not_done": not_done,
            "seconds_per_target": seconds, "total_seconds": total, "device": device,
            "cross_run_max": worst}
    write_summary_seeds(cfg, info)
    if not_done:
        log(f"[perturbation seeds] {len(not_done)} target(s) skipped as not done: "
            f"{', '.join(not_done)}")
    return info


def write_summary_seeds(cfg, info: dict) -> Path:
    """`summary_seeds.txt`, rebuilt from the whole seeds file; the cross-run line covers the
    targets computed in this run."""
    path = seeds_curves_path(cfg)
    rows = read_curves(path)
    n_targets = len({r["target_id"] for r in rows})
    devices = sorted({r["device"] for r in rows})
    worst = info["cross_run_max"]
    secs = info["seconds_per_target"]
    lines = [f"config: {cfg.source}",
             f"curves: {path} ({len(rows)} rows, {n_targets} targets, "
             f"{rows_per_target_seeds(cfg)} rows per target)",
             f"conditions: {', '.join(seed_conditions(cfg))}  ks: {cfg['perturbation']['ks']}  "
             f"batch: {BATCH}",
             f"devices in the curves file: {', '.join(devices) or 'none'}",
             "",
             f"cross-run check, trained_ig recomputed vs {curves_path(cfg).name}, "
             f"tolerance {CROSS_RUN_TOL} (normalized units, absolute):",
             (f"  this run: largest |difference| {worst[0]:.3g} at {worst[1]}, k = {worst[2]} "
              f"({len(info['computed'])} target(s) checked)") if worst
             else "  this run: n/a (no target computed)",
             "  targets written in earlier runs passed the check when they were written "
             "(the run fails otherwise)",
             "",
             f"this run: device {info['device']}, {len(info['computed'])} target(s) computed, "
             f"{len(info['skipped_present'])} already present, total {info['total_seconds']:.1f} s",
             f"mean seconds per computed target: {np.mean(secs):.1f}" if secs
             else "mean seconds per computed target: n/a (none computed)",
             f"skipped as not done: {len(info['not_done'])}"]
    lines += [f"  {tid}" for tid in info["not_done"]]
    out = Path(cfg.perturbation_dir) / "summary_seeds.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    return out


# ── fields file (D4_new, Step 7b) ─────────────────────────────────────────────

def run_fields(cfg, model, device: str, targets, log=print) -> dict:
    """Field deletion and single-field removal for every done target of `targets` not yet in
    the fields file, each checked against its `all` row before it is written; then rewrite
    `summary_fields.txt`. The other perturbation files are only read."""
    path, main = fields_path(cfg), curves_path(cfg)
    expected = rows_per_target_fields(cfg)
    done_ids = present_targets(read_curves(path), expected, path)
    if not main.is_file():
        raise FileNotFoundError(f"{main} is missing; the fields run needs it for the 'all' "
                                "check. Run run_08_perturbation.py without --fields first")
    main_rows = read_curves(main)
    present_targets(main_rows, rows_per_target(cfg), main)
    at_all = {r["target_id"]: float(r["change"]) for r in main_rows if r["condition"] == ALL}
    attr = Path(cfg.attributions_dir)

    computed, skipped_present, not_done, seconds = [], [], [], []
    worst = None                                     # (|difference|, target_id)
    t_run = time.perf_counter()
    for t in targets:
        if t.target_id in done_ids:
            skipped_present.append(t.target_id)
            log(f"[perturbation fields] {t.target_id}: skipped (already in {path.name})")
            continue
        if not store.is_done(attr, t.target_id):
            not_done.append(t.target_id)
            log(f"[perturbation fields] {t.target_id}: skipped (attributions not done)")
            continue
        stored = stored_all(at_all, t.target_id, main)
        t0 = time.perf_counter()
        tensors = store.load_target(attr, t.target_id, ("input", "forcing", "trained"))
        rows = perturb_target_fields(model, tensors, t, cfg, device)
        del tensors
        if len(rows) != expected:
            raise RuntimeError(f"{t.target_id}: {len(rows)} rows, expected {expected}")
        diff = check_field_all(t.target_id, rows, stored)
        append_rows(path, rows)
        seconds.append(time.perf_counter() - t0)
        computed.append(t.target_id)
        if worst is None or diff > worst[0]:
            worst = (diff, t.target_id)
        log(f"[perturbation fields] {t.target_id}: {expected} rows in {seconds[-1]:.1f} s, "
            f"'all' |difference| {diff:.2g}")
    total = time.perf_counter() - t_run

    info = {"computed": computed, "skipped_present": skipped_present, "not_done": not_done,
            "seconds_per_target": seconds, "total_seconds": total, "device": device,
            "all_check_max": worst}
    write_summary_fields(cfg, info)
    if not_done:
        log(f"[perturbation fields] {len(not_done)} target(s) skipped as not done: "
            f"{', '.join(not_done)}")
    return info


def write_summary_fields(cfg, info: dict) -> Path:
    """`summary_fields.txt`, rebuilt from the whole fields file; the 'all' check line covers
    the targets computed in this run."""
    path = fields_path(cfg)
    rows = read_curves(path)
    n_targets = len({r["target_id"] for r in rows})
    devices = sorted({r["device"] for r in rows})
    worst = info["all_check_max"]
    secs = info["seconds_per_target"]
    p = cfg["perturbation"]
    lines = ["Run log of the D4_new field-deletion computation (task 25), not the paper summary; "
             "the paper summary is figures/perturbation/D4_new_rand-<set>_summary.txt (task 26).",
             f"config: {cfg.source}",
             f"fields: {path} ({len(rows)} rows, {n_targets} targets, "
             f"{rows_per_target_fields(cfg)} rows per target)",
             f"seed: {cfg['seeds']['perturbation']}  field ks: {p['field_ks']} (all = {N_FIELDS})  "
             f"draws: {p['draws']}  batch: {BATCH}",
             f"devices in the fields file: {', '.join(devices) or 'none'}",
             "",
             f"'all' check, field_all vs the {ALL!r} row of {curves_path(cfg).name}, "
             f"tolerance {CROSS_RUN_TOL} (normalized units, absolute):",
             (f"  this run: largest |difference| {worst[0]:.3g} at {worst[1]} "
              f"({len(info['computed'])} target(s) checked)") if worst
             else "  this run: n/a (no target computed)",
             "  targets written in earlier runs passed the check when they were written "
             "(the run fails otherwise)",
             "",
             f"this run: device {info['device']}, {len(info['computed'])} target(s) computed, "
             f"{len(info['skipped_present'])} already present, total {info['total_seconds']:.1f} s",
             f"mean seconds per computed target: {np.mean(secs):.1f}" if secs
             else "mean seconds per computed target: n/a (none computed)",
             f"skipped as not done: {len(info['not_done'])}"]
    lines += [f"  {tid}" for tid in info["not_done"]]
    out = Path(cfg.perturbation_dir) / "summary_fields.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    return out


# ── Laura files (D4_new_laura, Step 7c) ───────────────────────────────────────

LAURA_NAMES = ("input", "forcing", "trained")


def run_laura(cfg, model, device: str, targets, log=print) -> dict:
    """Single-entry deletion (LAURA_RANKED, random entries, `all`) into `laura_curves.csv`, then
    field deletion and single-field removal into `laura_fields.csv`, per target of
    `targets.laura_targets`. Each file is resumed on its own; field rows are written only after
    the target's `field_all` matches its `all` row in `laura_curves.csv`. Every target must be
    done. No summary file is written and no other perturbation file is opened."""
    curves, fields = laura_curves_path(cfg), laura_fields_path(cfg)
    n_curves, n_fields = rows_per_target(cfg, LAURA_RANKED), rows_per_target_fields(cfg)
    in_curves = present_targets(read_curves(curves), n_curves, curves)
    in_fields = present_targets(read_curves(fields), n_fields, fields)
    orphans = sorted(in_fields - in_curves)
    if orphans:
        raise ValueError(f"{', '.join(orphans)}: in {fields} but not in {curves}; the 'all' check "
                         f"of their field rows cannot be guaranteed. Remove them from {fields.name}")
    attr = Path(cfg.attributions_dir)
    not_done = [t.target_id for t in targets if not store.is_done(attr, t.target_id)]
    if not_done:
        raise FileNotFoundError(f"Laura target(s) not done in {attr}: {', '.join(not_done)}; "
                                "create them with run_02_laura.py")

    per_target, worst = [], None                     # worst: (|difference|, target_id)
    t_run = time.perf_counter()
    for t in targets:
        rec = {"target_id": t.target_id, "curves_seconds": None, "fields_seconds": None,
               "all_difference": None}
        need_curves, need_fields = t.target_id not in in_curves, t.target_id not in in_fields
        if not (need_curves or need_fields):
            log(f"[perturbation laura] {t.target_id}: skipped (already in {curves.name} and {fields.name})")
            per_target.append(rec)
            continue
        tensors = store.load_target(attr, t.target_id, LAURA_NAMES)
        if need_curves:
            t0 = time.perf_counter()
            rows = perturb_target(model, tensors, t, cfg, device, ranked=LAURA_RANKED)
            if len(rows) != n_curves:
                raise RuntimeError(f"{t.target_id}: {len(rows)} rows, expected {n_curves}")
            append_rows(curves, rows)
            rec["curves_seconds"] = time.perf_counter() - t0
            log(f"[perturbation laura] {t.target_id}: {curves.name} {n_curves} rows in "
                f"{rec['curves_seconds']:.1f} s")
        else:
            log(f"[perturbation laura] {t.target_id}: {curves.name} skipped (already present)")
        if need_fields:
            at_all = {r["target_id"]: float(r["change"]) for r in read_curves(curves)
                      if r["condition"] == ALL}
            stored = stored_all(at_all, t.target_id, curves,
                                hint="Run run_08_perturbation.py --laura on a clean laura_curves.csv")
            t0 = time.perf_counter()
            rows = perturb_target_fields(model, tensors, t, cfg, device)
            if len(rows) != n_fields:
                raise RuntimeError(f"{t.target_id}: {len(rows)} rows, expected {n_fields}")
            diff = check_field_all(t.target_id, rows, stored)
            append_rows(fields, rows)
            rec["fields_seconds"], rec["all_difference"] = time.perf_counter() - t0, diff
            if worst is None or diff > worst[0]:
                worst = (diff, t.target_id)
            log(f"[perturbation laura] {t.target_id}: {fields.name} {n_fields} rows in "
                f"{rec['fields_seconds']:.1f} s, 'all' |difference| {diff:.2g}")
        else:
            log(f"[perturbation laura] {t.target_id}: {fields.name} skipped (already present)")
        del tensors
        per_target.append(rec)
    return {"per_target": per_target, "total_seconds": time.perf_counter() - t_run,
            "device": device, "all_check_max": worst}


# ── ranked-only deletion (Step 7d) ────────────────────────────────────────────

ALL_CHECK = "all_check"


@dataclass(frozen=True)
class RankedRun:
    """One ranked-only deletion run: what ranks, under which condition names, into which files,
    checked against which reference. Inputs come from `store.load_target(attributions, ...)`."""
    label: str                                   # log prefix and summary title, e.g. "IxG"
    entries_condition: str                       # single entries, one row per finite k
    fields_condition: str | None                 # fields, one row per finite field k; None: entries only
    curves_path: Path
    fields_path: Path | None                     # None exactly when fields_condition is None
    reference_path: Path                         # curves file holding each target's `all` row
    reference_rows: int                          # its rows per target
    reference_command: str                       # the command that writes it
    attributions: Path                           # store folder of `input` and `forcing`
    load_ranking: Callable[[str], np.ndarray]    # target_id -> (2, N, 83) ranking tensor
    is_ready: Callable[[str], bool]              # target_id -> inputs and ranking tensor complete
    check_condition: str = ALL_CHECK
    summary_path: Path | None = None

    def __post_init__(self):
        if (self.fields_condition is None) != (self.fields_path is None):
            raise ValueError(f"{self.label}: fields_condition and fields_path must both be set or both None")

    @property
    def has_fields(self) -> bool:
        return self.fields_condition is not None


def rows_per_target_ranked(cfg) -> tuple[int, int]:
    """(curves rows, fields rows) per target: one per finite k plus the check; one per finite
    field k."""
    p = cfg["perturbation"]
    return len(finite_ks(p["ks"])) + 1, len(finite_field_ks(p["field_ks"]))


def ranked_only_sets(ranking: np.ndarray, target_node: int, target_component: str, ks, field_ks,
                     spec: RankedRun, curves: bool = True,
                     fields: bool = True) -> list[tuple[str, None, int | str, np.ndarray]]:
    """(condition, None, k, flat indices) in file order: the single entries (if `curves`), the
    check (always), the fields (if `fields`)."""
    identity = identity_flat(target_node, target_component)
    out = []
    if curves:
        out += ranked_sets({"ranking": ranking}, {spec.entries_condition: "ranking"},
                           finite_ks(ks), identity)
    out.append((spec.check_condition, None, ALL, all_entries(identity)))
    if fields:
        order = field_order(field_shares(ranking, identity))
        out += [(spec.fields_condition, None, k, field_entries(order[:k], identity))
                for k in finite_field_ks(field_ks)]
    return out


def perturb_target_ranked(model, inputs: dict, ranking: np.ndarray, target, cfg, device: str,
                          spec: RankedRun, curves: bool = True,
                          fields: bool = True) -> tuple[list[dict], list[dict]]:
    """(curves rows, fields rows) of one target, from one `target_predictions` call. The curves
    rows always hold the check row; with `curves` False, only it."""
    check_forcing(inputs["forcing"])
    p = cfg["perturbation"]
    sets = ranked_only_sets(ranking, target.node, target.component, p["ks"], p["field_ks"],
                            spec, curves, fields)
    base, perturbed = target_predictions(model, inputs["input"], inputs["forcing"],
                                         [s[3] for s in sets], target.node,
                                         component_index(target.component), device)
    rows = [{"target_id": target.target_id, "condition": cond, "draw": "", "k": k,
             "change": abs(base - v), "device": device}
            for (cond, _, k, _), v in zip(sets, perturbed)]
    field_rows = [r for r in rows if r["condition"] == spec.fields_condition]
    curve_rows = [r for r in rows if r["condition"] != spec.fields_condition]
    return curve_rows, field_rows


def run_ranked(cfg, model, device: str, targets, spec: RankedRun, log=print) -> dict:
    """Ranked-only deletion for every ready target of `targets` missing from either output file,
    each checked against its reference `all` row before anything is written; then rewrite the
    summary (if the spec has one). The reference file is only read."""
    tag = f"[perturbation {spec.label}]"
    n_curves, n_fields = rows_per_target_ranked(cfg)
    in_curves = present_targets(read_curves(spec.curves_path), n_curves, spec.curves_path)
    in_fields = (present_targets(read_curves(spec.fields_path), n_fields, spec.fields_path)
                 if spec.has_fields else set())
    ref = spec.reference_path
    if not ref.is_file():
        raise FileNotFoundError(f"{ref} is missing; the {spec.label} run needs it for the 'all' "
                                f"check. Run {spec.reference_command} first")
    ref_rows = read_curves(ref)
    present_targets(ref_rows, spec.reference_rows, ref)
    at_all = {r["target_id"]: float(r["change"]) for r in ref_rows if r["condition"] == ALL}

    computed, skipped_present, not_done, seconds = [], [], [], []
    worst = None                                     # (|difference|, target_id)
    t_run = time.perf_counter()
    for t in targets:
        need_curves = t.target_id not in in_curves
        need_fields = spec.has_fields and t.target_id not in in_fields
        if not (need_curves or need_fields):
            skipped_present.append(t.target_id)
            names = [p.name for p in (spec.curves_path, spec.fields_path) if p is not None]
            log(f"{tag} {t.target_id}: skipped (already in {' and '.join(names)})")
            continue
        if not spec.is_ready(t.target_id):
            not_done.append(t.target_id)
            log(f"{tag} {t.target_id}: skipped (not done)")
            continue
        stored = stored_all(at_all, t.target_id, ref, hint=f"Run {spec.reference_command} first",
                            run_name=f"the {spec.label} run")
        t0 = time.perf_counter()
        inputs = store.load_target(spec.attributions, t.target_id, ("input", "forcing"))
        ranking = spec.load_ranking(t.target_id)
        curve_rows, field_rows = perturb_target_ranked(model, inputs, ranking, t, cfg, device, spec,
                                                       need_curves, need_fields)
        del inputs, ranking
        if need_curves and len(curve_rows) != n_curves:
            raise RuntimeError(f"{t.target_id}: {len(curve_rows)} curves rows, expected {n_curves}")
        if need_fields and len(field_rows) != n_fields:
            raise RuntimeError(f"{t.target_id}: {len(field_rows)} fields rows, expected {n_fields}")
        diff = check_field_all(t.target_id, curve_rows, stored, condition=spec.check_condition)
        if need_curves:
            append_rows(spec.curves_path, curve_rows)
        if need_fields:
            append_rows(spec.fields_path, field_rows)
        seconds.append(time.perf_counter() - t0)
        computed.append(t.target_id)
        if worst is None or diff > worst[0]:
            worst = (diff, t.target_id)
        written = [p.name for p, need in ((spec.curves_path, need_curves),
                                          (spec.fields_path, need_fields)) if need]
        log(f"{tag} {t.target_id}: {' and '.join(written)} in {seconds[-1]:.1f} s, "
            f"'all' |difference| {diff:.2g}")
    total = time.perf_counter() - t_run

    info = {"computed": computed, "skipped_present": skipped_present, "not_done": not_done,
            "seconds_per_target": seconds, "total_seconds": total, "device": device,
            "all_check_max": worst}
    if spec.summary_path is not None:
        write_summary_ranked(cfg, spec, info)
    if not_done:
        log(f"{tag} {len(not_done)} target(s) skipped as not done: {', '.join(not_done)}")
    return info


def write_summary_ranked(cfg, spec: RankedRun, info: dict) -> Path:
    """The run log of a ranked-only run, rebuilt from its output files; the 'all' check line
    covers the targets computed in this run."""
    n_curves, n_fields = rows_per_target_ranked(cfg)
    curves = read_curves(spec.curves_path)
    fields = read_curves(spec.fields_path) if spec.has_fields else []
    devices = sorted({r["device"] for r in curves + fields})
    worst = info["all_check_max"]
    secs = info["seconds_per_target"]
    p = cfg["perturbation"]
    lines = [f"Run log of the {spec.label} ranked-only deletion computation (Step 7d), not a paper "
             "summary. Only the attribution-ranked conditions are computed; the reference "
             "conditions are read from the D4 / D4_new files.",
             f"config: {cfg.source}",
             f"curves: {spec.curves_path} ({len(curves)} rows, "
             f"{len({r['target_id'] for r in curves})} targets, {n_curves} rows per target: "
             f"{spec.entries_condition} at each finite k + {spec.check_condition})",
             (f"fields: {spec.fields_path} ({len(fields)} rows, "
              f"{len({r['target_id'] for r in fields})} targets, {n_fields} rows per target: "
              f"{spec.fields_condition} at each finite field k)") if spec.has_fields
             else "fields: none (entries only)",
             f"ks: {p['ks']}  field ks: {p['field_ks']}  batch: {BATCH}" if spec.has_fields
             else f"ks: {p['ks']}  batch: {BATCH}",
             f"devices in the files: {', '.join(devices) or 'none'}",
             "",
             f"'all' check, {spec.check_condition} vs the {ALL!r} row of {spec.reference_path}, "
             f"tolerance {CROSS_RUN_TOL} (normalized units, absolute):",
             (f"  this run: largest |difference| {worst[0]:.3g} at {worst[1]} "
              f"({len(info['computed'])} target(s) checked)") if worst
             else "  this run: n/a (no target computed)",
             "  targets written in earlier runs passed the check when they were written "
             "(the run fails otherwise)",
             "",
             f"this run: device {info['device']}, {len(info['computed'])} target(s) computed, "
             f"{len(info['skipped_present'])} already present, total {info['total_seconds']:.1f} s",
             f"mean seconds per computed target: {np.mean(secs):.1f}" if secs
             else "mean seconds per computed target: n/a (none computed)",
             f"skipped as not done: {len(info['not_done'])}"]
    lines += [f"  {tid}" for tid in info["not_done"]]
    out = spec.summary_path
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    return out


def ixg_curves_path(cfg) -> Path:
    return Path(cfg.perturbation_dir) / "ixg_curves.csv"


def ixg_fields_path(cfg) -> Path:
    return Path(cfg.perturbation_dir) / "ixg_fields.csv"


def ixg_summary_path(cfg) -> Path:
    return Path(cfg.perturbation_dir) / "summary_ixg.txt"


def ixg_run(cfg) -> RankedRun:
    """The IxG instance of the ranked-only run (Step 7d): trained-model IxG ranks; a target is
    ready when it has both `done` and `done_ixg`."""
    from . import ixg   # noqa: PLC0415  (ixg imports this module)

    attr = Path(cfg.attributions_dir)
    return RankedRun(
        label="IxG",
        entries_condition="trained_ixg",
        fields_condition="field_trained_ixg",
        curves_path=ixg_curves_path(cfg),
        fields_path=ixg_fields_path(cfg),
        reference_path=Path(cfg.read_root) / "perturbation" / curves_path(cfg).name,
        reference_rows=rows_per_target(cfg),
        reference_command=f"python experiments/sanity_D/run_08_perturbation.py --config {cfg.source}",
        attributions=attr,
        load_ranking=lambda tid: ixg.load_ixg(attr, tid, ["trained"])["trained"],
        is_ready=lambda tid: store.is_done(attr, tid) and ixg.is_done_ixg(attr, tid),
        summary_path=ixg_summary_path(cfg),
    )


def input_curves_path(cfg, laura: bool = False) -> Path:
    return Path(cfg.perturbation_dir) / ("laura_input_curves.csv" if laura else "input_curves.csv")


def input_summary_path(cfg) -> Path:
    return Path(cfg.perturbation_dir) / "summary_input.txt"


def input_run(cfg, laura: bool = False) -> RankedRun:
    """The input-magnitude instance of the ranked-only run, entries only (main config only): the
    stored `input` (X) ranks, by |X| through `removal_order`; reference = the main root's
    `per_target_curves.csv` (or `laura_curves.csv`). Only the long-run pass has a summary."""
    if cfg.is_rerun:
        raise ValueError(f"{cfg.source}: the input-magnitude run does not depend on the attribution; "
                         "it runs under the main config only")
    attr = Path(cfg.attributions_dir)
    return RankedRun(
        label="input" + (" Laura" if laura else ""),
        entries_condition="input_entries",
        fields_condition=None,
        curves_path=input_curves_path(cfg, laura),
        fields_path=None,
        reference_path=(laura_curves_path if laura else curves_path)(cfg),
        reference_rows=rows_per_target(cfg, LAURA_RANKED if laura else RANKED),
        reference_command=(f"python experiments/sanity_D/run_08_perturbation.py --config {cfg.source}"
                           + (" --laura" if laura else "")),
        attributions=attr,
        load_ranking=lambda tid: store.load_target(attr, tid, ("input",))["input"],
        is_ready=lambda tid: store.is_done(attr, tid),
        summary_path=None if laura else input_summary_path(cfg),
    )


# ── rerun at m = N: IG-ranked deletion and the merged rows (Step 7d) ──────────

IG_RANKED_CONDITIONS = ("trained_ig", "random_ig_s0", "field_trained")   # not read from the read root
RUNNER = "run_08_perturbation.py"


def _repo_rel(path: Path) -> str:
    from .config import REPO_ROOT   # noqa: PLC0415

    path = Path(path)
    return str(path.relative_to(REPO_ROOT)) if path.is_relative_to(REPO_ROOT) else str(path)


def ranked_curves_path(cfg, laura: bool = False) -> Path:
    return Path(cfg.perturbation_dir) / ("laura_ranked_curves.csv" if laura else "ranked_curves.csv")


def ranked_fields_path(cfg, laura: bool = False) -> Path:
    return Path(cfg.perturbation_dir) / ("laura_ranked_fields.csv" if laura else "ranked_fields.csv")


def ranked_summary_path(cfg) -> Path:
    return Path(cfg.perturbation_dir) / "summary_ranked.txt"


def reference_curves_path(cfg, laura: bool = False) -> Path:
    """The read root's single-entry file: `per_target_curves.csv`, or `laura_curves.csv`."""
    return Path(cfg.read_root) / "perturbation" / (laura_curves_path if laura else curves_path)(cfg).name


def reference_fields_path(cfg, laura: bool = False) -> Path:
    """The read root's fields file: `per_target_fields.csv`, or `laura_fields.csv`."""
    return Path(cfg.read_root) / "perturbation" / (laura_fields_path if laura else fields_path)(cfg).name


def ranked_command(cfg, laura: bool = False) -> str:
    return f"{RUNNER} --config {_repo_rel(cfg.source)} --ranked" + (" --laura" if laura else "")


def reference_command(cfg, flag: str = "") -> str:
    """The read root's files are written under the main config, whose path a rerun config does
    not know: name the mode and the root."""
    return (f"{RUNNER}{' ' + flag if flag else ''} under the main config "
            f"(output_root {_repo_rel(cfg.read_root)})")


def rerun_sources(cfg, laura: bool = False) -> list[tuple[Path, str]]:
    """(file, the command that writes it) for every file `merged_rows` reads under a rerun
    config: reference curves, ranked curves, reference fields, ranked fields."""
    return [(reference_curves_path(cfg, laura), reference_command(cfg, "--laura" if laura else "")),
            (ranked_curves_path(cfg, laura), ranked_command(cfg, laura)),
            (reference_fields_path(cfg, laura), reference_command(cfg, "--laura" if laura else "--fields")),
            (ranked_fields_path(cfg, laura), ranked_command(cfg, laura))]


def rerun_ranked_run(cfg, laura: bool = False) -> RankedRun:
    """The IG instance of the ranked-only run under a rerun config: the output root's trained IG
    at m = `ig.steps` ranks; inputs from the same store folder; reference = the read root's
    `per_target_curves.csv` (or `laura_curves.csv`). Only the long-run pass has a summary."""
    if not cfg.is_rerun:
        raise ValueError(f"{cfg.source}: the ranked run needs a rerun config (source_root set); "
                         "under the main config the full deletion runs write every condition")
    attr = Path(cfg.attributions_dir)
    return RankedRun(
        label=f"IG m = {cfg['ig']['steps']}" + (" Laura" if laura else ""),
        entries_condition="trained_ig",
        fields_condition="field_trained",
        curves_path=ranked_curves_path(cfg, laura),
        fields_path=ranked_fields_path(cfg, laura),
        reference_path=reference_curves_path(cfg, laura),
        reference_rows=rows_per_target(cfg, LAURA_RANKED if laura else RANKED),
        reference_command=reference_command(cfg, "--laura" if laura else ""),
        attributions=attr,
        load_ranking=lambda tid: store.load_target(attr, tid, ("trained",))["trained"],
        is_ready=lambda tid: store.is_done(attr, tid),
        summary_path=None if laura else ranked_summary_path(cfg),
    )


def merged_rows_per_target(cfg, laura: bool = False) -> tuple[int, int]:
    """(curves rows, fields rows) per target of `merged_rows`. Under a rerun config the long run
    has no `random_ig_s0`, so both pairs have the Laura curves layout."""
    ranked = LAURA_RANKED if (laura or cfg.is_rerun) else RANKED
    return rows_per_target(cfg, ranked), rows_per_target_fields(cfg)


def _merge_pair(cfg, laura: bool, ref: Path, ref_cmd: str, n_ref: int, ranked: Path,
                n_ranked: int, ranked_cmd: str | None = None) -> list[dict]:
    """Reference rows minus IG_RANKED_CONDITIONS plus ranked rows minus `all_check`.
    `ranked_cmd` names the command that writes `ranked` (default: the IG ranked run)."""
    ranked_cmd = ranked_command(cfg, laura) if ranked_cmd is None else ranked_cmd
    for path, cmd in ((ref, ref_cmd), (ranked, ranked_cmd)):
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing; run {cmd}")
    ref_rows, ranked_rows = read_curves(ref), read_curves(ranked)
    in_ref = present_targets(ref_rows, n_ref, ref)
    in_ranked = present_targets(ranked_rows, n_ranked, ranked)
    stray = sorted(in_ranked - in_ref)
    if stray:
        raise ValueError(f"{', '.join(stray)}: rows in {ranked} but none in {ref}; the ranked rows "
                         "of these targets have no reference rows to merge with")
    missing = sorted(in_ref - in_ranked)
    if missing:
        raise ValueError(f"ranked file {ranked} covers {len(in_ranked)} of {len(in_ref)} targets of "
                         f"{ref} (missing: {', '.join(missing)}): finish it with "
                         f"{ranked_cmd}")
    return ([r for r in ref_rows if r["condition"] not in IG_RANKED_CONDITIONS]
            + [r for r in ranked_rows if r["condition"] != ALL_CHECK])


def merged_rows(cfg, laura: bool = False) -> tuple[list[dict], list[dict]]:
    """(curves rows, fields rows) that D4_new (`laura` False) or D4_new_laura reads, in
    CURVE_COLUMNS. Main config: the rows of `per_target_curves.csv` / `per_target_fields.csv`
    (or the Laura pair), as they are. Rerun config: every reference row of the read root except
    IG_RANKED_CONDITIONS, plus every row of the output root's ranked file except `all_check`.
    A target in only one file of a pair is an error."""
    ref_c, ref_f = reference_curves_path(cfg, laura), reference_fields_path(cfg, laura)
    if not cfg.is_rerun:
        return read_curves(ref_c), read_curves(ref_f)
    (_, cmd_c), _, (_, cmd_f), _ = rerun_sources(cfg, laura)
    n_c, n_f = rows_per_target_ranked(cfg)
    curves = _merge_pair(cfg, laura, ref_c, cmd_c,
                         rows_per_target(cfg, LAURA_RANKED if laura else RANKED),
                         ranked_curves_path(cfg, laura), n_c)
    fields = _merge_pair(cfg, laura, ref_f, cmd_f, rows_per_target_fields(cfg),
                         ranked_fields_path(cfg, laura), n_f)
    return curves, fields


# ── IxG: the merged rows of D4_new_IxG (rerun roots read the main root's IxG files) ──

def read_ixg_curves_path(cfg) -> Path:
    """The read root's `ixg_curves.csv` (IxG has no step count, so it is computed once, in the
    main root, and read from there)."""
    return Path(cfg.read_root) / "perturbation" / ixg_curves_path(cfg).name


def read_ixg_fields_path(cfg) -> Path:
    return Path(cfg.read_root) / "perturbation" / ixg_fields_path(cfg).name


def ixg_command(cfg) -> str:
    return reference_command(cfg, "--ixg")


def ixg_sources(cfg) -> list[tuple[Path, str]]:
    """(file, the command that writes it) for every file `ixg_merged_rows` reads: reference
    curves, IxG curves, reference fields, IxG fields, all in the read root."""
    return [(reference_curves_path(cfg), reference_command(cfg)),
            (read_ixg_curves_path(cfg), ixg_command(cfg)),
            (reference_fields_path(cfg), reference_command(cfg, "--fields")),
            (read_ixg_fields_path(cfg), ixg_command(cfg))]


def ixg_merged_rows_per_target(cfg) -> tuple[int, int]:
    """(curves rows, fields rows) per target of `ixg_merged_rows`: the reference layout without
    `trained_ig` / `random_ig_s0` / `field_trained`, plus the IxG-ranked rows."""
    return rows_per_target(cfg, LAURA_RANKED), rows_per_target_fields(cfg)


def ixg_merged_rows(cfg) -> tuple[list[dict], list[dict]]:
    """(curves rows, fields rows) that D4_new_IxG reads, in CURVE_COLUMNS: every row of the read
    root's `per_target_curves.csv` / `per_target_fields.csv` except IG_RANKED_CONDITIONS, plus
    every row of the read root's `ixg_curves.csv` / `ixg_fields.csv` except `all_check`. A
    target in only one file of a pair is an error, as in `merged_rows`."""
    (ref_c, cmd_c), (ixg_c, cmd_i), (ref_f, cmd_f), (ixg_f, _) = ixg_sources(cfg)
    n_c, n_f = rows_per_target_ranked(cfg)
    curves = _merge_pair(cfg, False, ref_c, cmd_c, rows_per_target(cfg, RANKED), ixg_c, n_c,
                         ranked_cmd=cmd_i)
    fields = _merge_pair(cfg, False, ref_f, cmd_f, rows_per_target_fields(cfg), ixg_f, n_f,
                         ranked_cmd=cmd_i)
    return curves, fields
