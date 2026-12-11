"""Load and validate one of the sanity_D YAML configs.

Every key is required and no other key is allowed; a mismatch fails naming the key.
Relative paths resolve against the repo root, never the current directory, so a script
behaves the same wherever it is started from.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .store import TENSOR_SHAPE

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG_PATH = "experiments/sanity_D/config.yaml"

OUTPUT_SUBDIRS = ("scan", "targets", "attributions", "metrics", "figures", "tables", "perturbation",
                  "completeness")
SET_NAMES = ("S1", "S2", "S3", "S4")
DEVICES = ("auto", "cpu", "mps", "cuda")
STEP_HOURS = 6
N_FIELDS = TENSOR_SHAPE[0] * TENSOR_SHAPE[2]   # 166 ranking rows: 2 input steps × 83 components

# Leaf value `None` marks a leaf; a dict marks a nested section.
_SCHEMA: dict[str, Any] = {
    "output_root": None,
    "source_root": None,
    "name_suffix": None,
    "device": None,
    "paths": {k: None for k in (
        "models_dir", "reference_dir", "checkpoint", "reference_model", "timeline", "laura_zarr")},
    "seeds": {k: None for k in ("models", "sampling", "perturbation")},
    "ig": {k: None for k in ("steps", "batch_size")},
    "data": {k: None for k in ("time_start", "time_end", "gcs_chunk")},
    "targets": {k: None for k in (
        "n_random", "n_high_error", "family_cap", "time_location_hours", "time_location_km",
        "rain_thresh_m", "land_sea_threshold")},
    "active_sets": None,
    "extra_targets": None,
    "laura": {k: None for k in ("time", "lat", "lon", "components")},
    "metrics": {k: None for k in ("crop_km", "topk_k", "laura_topk_ks")},
    "perturbation": {k: None for k in ("ks", "draws", "field_ks")},
    "plot": {k: None for k in ("set", "corr", "mode", "seed_std", "slice", "rank_top_n")},
    "completeness": {k: None for k in ("steps", "c1_steps", "fig3_steps", "guide_fit_steps",
                                       "sets")},
}

_HOUR_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}$")          # data window: YYYY-MM-DDTHH
_MINUTE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}$")  # targets: YYYY-MM-DDTHH:MM
_SUFFIX_RE = re.compile(r"^_[A-Za-z0-9]+$")                   # name_suffix: "" or e.g. "_m4"
# Sub-paths a rerun config (source_root set) reads from the main root; every other one is its own.
READ_SUBDIRS = ("scan", "targets", "completeness")


class ConfigError(ValueError):
    pass


def resolve_path(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else (REPO_ROOT / p).resolve()


def resolve_device(device: str) -> str:
    """`auto` → mps if available, else cpu (never cuda). An unavailable explicit device raises."""
    import torch  # noqa: PLC0415

    if device not in DEVICES:
        raise ConfigError(f"device: {device!r} is not one of {DEVICES}")
    if device == "auto":
        return "mps" if torch.backends.mps.is_available() else "cpu"
    if device == "mps" and not torch.backends.mps.is_available():
        raise ConfigError("device: mps requested but not available")
    if device == "cuda" and not torch.cuda.is_available():
        raise ConfigError("device: cuda requested but not available")
    return device


class Config:
    """Validated config. Index like the YAML (`cfg["ig"]["steps"]`); paths are absolute `Path`s."""

    def __init__(self, raw: dict, source: Path):
        self._raw = raw
        self.source = source

    def __getitem__(self, key: str) -> Any:
        return self._raw[key]

    def as_dict(self) -> dict:
        return self._raw

    @property
    def output_root(self) -> Path:
        return self._raw["output_root"]

    @property
    def source_root(self) -> Path | None:
        return self._raw["source_root"]

    @property
    def read_root(self) -> Path:
        """Where reference data is read from: `source_root` under a rerun config, else `output_root`."""
        return self.source_root if self.source_root is not None else self.output_root

    @property
    def is_rerun(self) -> bool:
        return self.source_root is not None

    @property
    def run_label(self) -> str:
        """`name_suffix` without its leading underscore (`m4`); "" under the main config."""
        return self._raw["name_suffix"].removeprefix("_")

    def subdir(self, name: str) -> Path:
        """`scan`, `targets` and `completeness` resolve under `read_root`; the rest under `output_root`."""
        if name not in OUTPUT_SUBDIRS:
            raise KeyError(f"unknown output sub-path {name!r}; expected one of {OUTPUT_SUBDIRS}")
        return (self.read_root if name in READ_SUBDIRS else self.output_root) / name

    scan_dir = property(lambda self: self.subdir("scan"))
    targets_dir = property(lambda self: self.subdir("targets"))
    attributions_dir = property(lambda self: self.subdir("attributions"))
    metrics_dir = property(lambda self: self.subdir("metrics"))
    figures_dir = property(lambda self: self.subdir("figures"))
    tables_dir = property(lambda self: self.subdir("tables"))
    perturbation_dir = property(lambda self: self.subdir("perturbation"))
    completeness_dir = property(lambda self: self.subdir("completeness"))

    # Models and the golden snapshot are shared by every output root.
    models_dir = property(lambda self: self._raw["paths"]["models_dir"])
    reference_dir = property(lambda self: self._raw["paths"]["reference_dir"])

    def data_times(self) -> np.ndarray:
        """Every data step of the window, both ends inclusive, as datetime64[h]."""
        d = self._raw["data"]
        start, end = np.datetime64(d["time_start"], "h"), np.datetime64(d["time_end"], "h")
        return np.arange(start, end + np.timedelta64(STEP_HOURS, "h"), np.timedelta64(STEP_HOURS, "h"))

    def prediction_times(self) -> np.ndarray:
        """Data steps minus the first two, which are only inputs."""
        return self.data_times()[2:]

    def n_chunks(self) -> int:
        return math.ceil(len(self.prediction_times()) / self._raw["data"]["gcs_chunk"])


# ── validation ────────────────────────────────────────────────────────────────

def _check_keys(section: dict, schema: dict, prefix: str) -> None:
    if not isinstance(section, dict):
        raise ConfigError(f"{prefix or '<root>'}: expected a mapping, got {type(section).__name__}")
    for key in schema:
        if key not in section:
            raise ConfigError(f"missing key: {prefix}{key}")
    for key in section:
        if key not in schema:
            raise ConfigError(f"unknown key: {prefix}{key}")
    for key, sub in schema.items():
        if isinstance(sub, dict):
            _check_keys(section[key], sub, f"{prefix}{key}.")


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _pos_int(name: str, v) -> None:
    if not (_is_int(v) and v > 0):
        raise ConfigError(f"{name}: expected a positive int, got {v!r}")


def _pos_num(name: str, v) -> None:
    if not (_is_num(v) and v > 0):
        raise ConfigError(f"{name}: expected a positive number, got {v!r}")


def _one_of(name: str, v, allowed) -> None:
    if v not in allowed:
        raise ConfigError(f"{name}: {v!r} is not one of {tuple(allowed)}")


def _on_step_grid(name: str, t: np.datetime64) -> None:
    minutes = int(t.astype("datetime64[m]").astype(np.int64))
    if minutes % (STEP_HOURS * 60) != 0:
        raise ConfigError(f"{name}: {t} is not on the {STEP_HOURS}-hour grid")


def _check_target_entry(name: str, entry, component_key: str) -> None:
    t = entry["time"]
    if not (isinstance(t, str) and _MINUTE_RE.match(t)):
        raise ConfigError(f"{name}.time: expected 'YYYY-MM-DDTHH:MM', got {t!r}")
    _on_step_grid(f"{name}.time", np.datetime64(t, "m"))
    lat, lon = entry["lat"], entry["lon"]
    if not (_is_num(lat) and -90 <= lat <= 90):
        raise ConfigError(f"{name}.lat: expected degrees in [-90, 90], got {lat!r}")
    if not (_is_num(lon) and -180 <= lon <= 360):
        raise ConfigError(f"{name}.lon: expected degrees in [-180, 360], got {lon!r}")
    if component_key == "components":
        comps = entry["components"]
        if not (isinstance(comps, list) and comps):
            raise ConfigError(f"{name}.components: expected a non-empty list")
    else:
        comps = [entry["component"]]
    for c in comps:
        if not (isinstance(c, str) and c):
            raise ConfigError(f"{name}.{component_key}: expected a state column name, got {c!r}")


def _validate(raw: dict) -> None:
    _check_keys(raw, _SCHEMA, "")

    _one_of("device", raw["device"], DEVICES)
    for k, v in raw["paths"].items():
        if not isinstance(v, str):
            raise ConfigError(f"paths.{k}: expected a path string, got {v!r}")
    if not isinstance(raw["output_root"], str):
        raise ConfigError(f"output_root: expected a path string, got {raw['output_root']!r}")
    _check_rerun_keys(raw)

    s = raw["seeds"]
    if not (isinstance(s["models"], list) and s["models"] and all(_is_int(x) for x in s["models"])):
        raise ConfigError(f"seeds.models: expected a non-empty list of ints, got {s['models']!r}")
    for k in ("sampling", "perturbation"):
        if not _is_int(s[k]):
            raise ConfigError(f"seeds.{k}: expected an int, got {s[k]!r}")

    _pos_int("ig.steps", raw["ig"]["steps"])
    _pos_int("ig.batch_size", raw["ig"]["batch_size"])

    d = raw["data"]
    for k in ("time_start", "time_end"):
        if not (isinstance(d[k], str) and _HOUR_RE.match(d[k])):
            raise ConfigError(f"data.{k}: expected 'YYYY-MM-DDTHH', got {d[k]!r}")
        _on_step_grid(f"data.{k}", np.datetime64(d[k], "h"))
    if not np.datetime64(d["time_start"], "h") < np.datetime64(d["time_end"], "h"):
        raise ConfigError(f"data: time_start {d['time_start']} is not before time_end {d['time_end']}")
    _pos_int("data.gcs_chunk", d["gcs_chunk"])

    t = raw["targets"]
    for k in ("n_random", "n_high_error", "family_cap", "time_location_hours"):
        _pos_int(f"targets.{k}", t[k])
    _pos_num("targets.time_location_km", t["time_location_km"])
    _pos_num("targets.rain_thresh_m", t["rain_thresh_m"])
    if not (_is_num(t["land_sea_threshold"]) and 0 <= t["land_sea_threshold"] <= 1):
        raise ConfigError(f"targets.land_sea_threshold: expected a number in [0, 1], got {t['land_sea_threshold']!r}")

    if not (isinstance(raw["active_sets"], list) and raw["active_sets"]):
        raise ConfigError("active_sets: expected a non-empty list")
    for name in raw["active_sets"]:
        _one_of("active_sets", name, SET_NAMES)

    if not isinstance(raw["extra_targets"], list):
        raise ConfigError("extra_targets: expected a list (use [] for none)")
    for i, e in enumerate(raw["extra_targets"]):
        name = f"extra_targets[{i}]"
        _check_keys(e, {"time": None, "lat": None, "lon": None, "component": None}, f"{name}.")
        _check_target_entry(name, e, "component")

    _check_target_entry("laura", raw["laura"], "components")

    m = raw["metrics"]
    _pos_num("metrics.crop_km", m["crop_km"])
    _pos_int("metrics.topk_k", m["topk_k"])
    if not (isinstance(m["laura_topk_ks"], list) and m["laura_topk_ks"]):
        raise ConfigError("metrics.laura_topk_ks: expected a non-empty list")
    for k in m["laura_topk_ks"]:
        _pos_int("metrics.laura_topk_ks", k)

    ks = raw["perturbation"]["ks"]
    if not (isinstance(ks, list) and ks):
        raise ConfigError("perturbation.ks: expected a non-empty list")
    ints = ks[:-1] if ks[-1] == "all" else ks
    for k in ints:
        if not (_is_int(k) and k > 0):
            raise ConfigError(f"perturbation.ks: {k!r} is not a positive int ('all' is allowed only last)")
    if any(b <= a for a, b in zip(ints, ints[1:])):
        raise ConfigError(f"perturbation.ks: not strictly increasing: {ks!r}")
    _pos_int("perturbation.draws", raw["perturbation"]["draws"])

    fks = raw["perturbation"]["field_ks"]
    if not (isinstance(fks, list) and fks and fks[-1] == "all"):
        raise ConfigError(f"perturbation.field_ks: expected a list ending in 'all', got {fks!r}")
    for k in fks[:-1]:
        if not (_is_int(k) and 0 < k < N_FIELDS):
            raise ConfigError(f"perturbation.field_ks: {k!r} is not an int in 1..{N_FIELDS - 1} "
                              "('all' is allowed only last)")
    if any(b <= a for a, b in zip(fks[:-1], fks[1:-1])):
        raise ConfigError(f"perturbation.field_ks: not strictly increasing: {fks!r}")

    p = raw["plot"]
    _one_of("plot.set", p["set"], SET_NAMES)
    _one_of("plot.corr", p["corr"], ("spearman", "pearson", "topk"))
    _one_of("plot.mode", p["mode"], ("full", "crop"))
    _one_of("plot.seed_std", p["seed_std"], ("off", "on"))
    _one_of("plot.slice", p["slice"], ("worst", "top"))
    _pos_int("plot.rank_top_n", p["rank_top_n"])

    # IG completeness (design_docs/design/neurips_review_IG_completeness/).
    c = raw["completeness"]
    steps = c["steps"]
    if not (isinstance(steps, list) and len(steps) >= 2 and all(_is_int(m) and m > 0 for m in steps)):
        raise ConfigError(f"completeness.steps: expected a list of at least 2 positive ints, got {steps!r}")
    if any(b <= a for a, b in zip(steps, steps[1:])):
        raise ConfigError(f"completeness.steps: not strictly increasing: {steps!r}")
    _pos_int("completeness.c1_steps", c["c1_steps"])
    _pos_int("completeness.fig3_steps", c["fig3_steps"])
    required = [("completeness.c1_steps", c["c1_steps"]), ("completeness.fig3_steps", c["fig3_steps"])]
    if raw["source_root"] is None:     # a rerun may use an m the completeness feature never computed
        required.insert(0, ("ig.steps", raw["ig"]["steps"]))
    for key, m in required:
        if m not in steps:
            raise ConfigError(f"completeness.steps: {steps!r} does not contain {key} = {m}")
    fit = c["guide_fit_steps"]          # C2's fitted 1/m² guide in a rerun root (task 37)
    if not (isinstance(fit, list) and len(fit) >= 2 and all(_is_int(m) and m > 0 for m in fit)):
        raise ConfigError(f"completeness.guide_fit_steps: expected a list of at least 2 positive "
                          f"ints, got {fit!r}")
    if any(b <= a for a, b in zip(fit, fit[1:])):
        raise ConfigError(f"completeness.guide_fit_steps: not strictly increasing: {fit!r}")
    if any(m not in steps for m in fit):
        raise ConfigError(f"completeness.guide_fit_steps: {fit!r} has m not in completeness.steps "
                          f"{steps!r}")
    sets = c["sets"]
    if not (isinstance(sets, list) and len(sets) == 2 and all(isinstance(x, str) for x in sets)):
        raise ConfigError(f"completeness.sets: expected a list of exactly 2 set names, got {sets!r}")
    if sets[0] != "rand":
        raise ConfigError(f"completeness.sets: the first entry must be 'rand', got {sets[0]!r}")
    if sets[1] not in raw["active_sets"]:
        raise ConfigError(f"completeness.sets: {sets[1]!r} is not one of active_sets {tuple(raw['active_sets'])}")


def _check_rerun_keys(raw: dict) -> None:
    """`source_root` and `name_suffix` go together; under a rerun both must match `ig.steps`."""
    src, suffix = raw["source_root"], raw["name_suffix"]
    if not (src is None or isinstance(src, str)):
        raise ConfigError(f"source_root: expected null or a path string, got {src!r}")
    if not (isinstance(suffix, str) and (suffix == "" or _SUFFIX_RE.match(suffix))):
        raise ConfigError(f"name_suffix: expected \"\" or '_' followed by letters and digits, got {suffix!r}")
    if src is None and suffix:
        raise ConfigError(f"name_suffix: {suffix!r} is set but source_root is null; "
                          "a suffix belongs to a rerun config only")
    if src is not None and not suffix:
        raise ConfigError(f"source_root: {src!r} is set but name_suffix is empty; "
                          "a rerun config needs the suffix _m<ig.steps>")
    if src is None:
        return
    out, read = resolve_path(raw["output_root"]), resolve_path(src)
    if out == read:
        raise ConfigError(f"source_root: {read} is the same directory as output_root")
    if not read.is_dir():
        raise ConfigError(f"source_root: {read} is not an existing directory")
    steps = raw["ig"]["steps"]
    expected = f"m{steps}"
    if suffix != f"_{expected}":
        raise ConfigError(f"name_suffix: {suffix!r} does not match ig.steps = {steps} "
                          f"(expected '_{expected}')")
    if out.name != expected:
        raise ConfigError(f"output_root: {out} does not end in {expected!r}, as ig.steps = {steps} "
                          f"requires (name_suffix {suffix!r})")


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> Config:
    """Load, validate, and resolve every path against the repo root."""
    source = resolve_path(path)
    with open(source) as f:
        raw = yaml.safe_load(f)
    try:
        _validate(raw)
    except ConfigError as e:
        raise ConfigError(f"{source}: {e}") from None
    raw["output_root"] = resolve_path(raw["output_root"])
    if raw["source_root"] is not None:
        raw["source_root"] = resolve_path(raw["source_root"])
    raw["paths"] = {k: resolve_path(v) for k, v in raw["paths"].items()}
    return Config(raw, source)
