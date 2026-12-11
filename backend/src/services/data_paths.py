"""
Fixed locations of the datasets, checkpoints and grids the backend reads.

Everything derives from the roots resolved in core/settings.py. Swap the values here when
upgrading a dataset or a model.
"""
from __future__ import annotations

import json
from pathlib import Path

from core import settings

# ---------------------------------------------------------------------------
# Project-relative paths
# ---------------------------------------------------------------------------

# Resolved in core/settings.py. The underscore names are kept because scripts and
# notebooks outside the backend read them.
_PROJECT_ROOT    = settings.PROJECT_ROOT
_MODEL_ROOT      = settings.MODEL_ROOT
_NEURAL_LAM_PATH = settings.NEURAL_LAM_PATH
_DATA_ROOT: Path = settings.DATA_ROOT
_GRAPHS_BASE     = settings.GRAPHS_DIR
_GRAPH_FALLBACKS = ("global_multiscale", "global_hierarchical")

# Per-checkpoint inference overrides (flags not reliably stored in ckpt hparams).
# Canonical source: model_configs.json co-located with the paper checkpoints.
_MODEL_CONFIGS_PATH = _DATA_ROOT / "paper_checkpoints" / "model_configs.json"

def _load_model_configs() -> dict:
    if _MODEL_CONFIGS_PATH.exists():
        with open(_MODEL_CONFIGS_PATH) as f:
            cfg = json.load(f)
        return {k: v for k, v in cfg.items() if not k.startswith("_")}
    return {}

_MODEL_CONFIGS: dict = _load_model_configs()

# ── Configuration — swap these when upgrading datasets or models ──────────────
MODEL_PATH: Path = _DATA_ROOT / "paper_checkpoints" / "graphcast_scripted.pt"
# Switch to .ckpt to use the full PL checkpoint instead:
# MODEL_PATH: Path = _DATA_ROOT / "paper_checkpoints" / "graphcast.ckpt"

# Preset models available for selection in the UI
PRESET_MODELS: dict[str, Path] = {
    "graphcast":    _DATA_ROOT / "paper_checkpoints" / "graphcast_scripted.pt",
    "hierarchical": _DATA_ROOT / "paper_checkpoints" / "graph_fm_scripted.pt",
}

FIELDS_ZARR_PATH: Path = _DATA_ROOT / "era5_datasets" / "aug2020.zarr"
STATIC_FILES_PATH: Path = _DATA_ROOT / "era5_datasets" / "static"
# Global TOA normalization constant recovered from forcing.zarr.
# None → fall back to local-window normalization (incorrect for short subsets).
TOA_NORM_PATH: Path | None = _DATA_ROOT / "era5_datasets" / "forcing" / "toa_solar_radiation_max.pt"

GRID_LAT_LON_PATH: Path = _DATA_ROOT / "grid" / "grid_lat_lon.pt"
_PRECOMPUTED_DIR:  Path = _DATA_ROOT / "precomputed"
