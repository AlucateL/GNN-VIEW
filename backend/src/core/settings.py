"""
Every environment variable and filesystem location the backend reads, in one place.

Values are resolved once, at import. Code that needs a path or a tunable imports it from
here instead of calling os.environ, so there is a single answer to "where does this come
from" and a single list of what a deployment can configure.

Layout this module assumes:

    Container   /usr/src/app/core/settings.py   DATA_ROOT=/usr/data, MODEL_ROOT=/models
                (both set in backend/Dockerfile and docker-compose.yml)
    Bare repo   <repo>/backend/src/core/settings.py, no variables set
                PROJECT_ROOT = <repo>, DATA_ROOT = <repo>/data

PROJECT_ROOT's default is three folders above this file. That count is why this module
must stay exactly one package below the import root.
"""

from __future__ import annotations

import os
from pathlib import Path


def _env_path(name: str, default: Path) -> Path:
    return Path(os.environ[name]) if name in os.environ else default


def _env_flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


# ── Locations ────────────────────────────────────────────────────────────────

PROJECT_ROOT: Path = _env_path("PROJECT_ROOT", Path(__file__).resolve().parents[3])

# Everything the tool reads at runtime: graphs, datasets, checkpoints, uploads.
DATA_ROOT: Path = _env_path("DATA_ROOT", PROJECT_ROOT / "data")

# neural-lam source, needed only to rebuild a model from a raw Lightning checkpoint.
MODEL_ROOT: Path = _env_path("MODEL_ROOT", PROJECT_ROOT / "models")
NEURAL_LAM_PATH: Path = _env_path("NEURAL_LAM_PATH", MODEL_ROOT / "neural-lam")

# Graph folders, presets and uploads alike. GRAPHS_ROOT and GRAPHS_BASE_DIR are the two
# historical names for this override; either is honoured.
GRAPHS_DIR: Path = _env_path("GRAPHS_ROOT", _env_path("GRAPHS_BASE_DIR", DATA_ROOT / "graphs"))

CHECKPOINTS_DIR: Path = DATA_ROOT / "paper_checkpoints"
UPLOADED_MODELS_DIR: Path = _env_path("MODELS_BASE_DIR", DATA_ROOT / "uploaded_models")

ERA5_DIR: Path = DATA_ROOT / "era5_datasets"
OCEAN_DIR: Path = DATA_ROOT / "ocean_datasets"
GRID_DIR: Path = DATA_ROOT / "grid"
PRECOMPUTED_DIR: Path = DATA_ROOT / "precomputed"

# Timeline artifacts baked into the production image (see backend/Dockerfile). Unset
# elsewhere, where they sit next to their checkpoints.
BUNDLED_TIMELINE_DIR: Path | None = (
    Path(os.environ["BUNDLED_TIMELINE_DIR"]) if os.environ.get("BUNDLED_TIMELINE_DIR") else None
)

# Scratch caches. Deliberately outside DATA_ROOT: they are disposable and must not land
# on the persistent volume.
ERA5_CACHE_DIR: Path = Path("/tmp/era5_cache")
IG_DISK_CACHE_DIR: Path = Path("/tmp/ig_cache")

# ── HTTP ─────────────────────────────────────────────────────────────────────

CORS_ORIGINS: list[str] = [
    o.strip()
    for o in os.getenv("CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000").split(",")
    if o.strip()
]


def debug_errors() -> bool:
    """Whether 500 responses carry a traceback. Read per request so it can be toggled live."""
    return os.getenv("DEBUG_ERRORS", "").strip().lower() in ("1", "true", "yes", "on")


# ── Compute ──────────────────────────────────────────────────────────────────
# The reasoning behind each default lives next to the code that uses it
# (services/ocean.py, routes/inference.py, services/inference.py).

OCEAN_DEVICE_OVERRIDE: str | None = os.environ.get("OCEAN_DEVICE")
VRAM_LIMIT_MIB: int = int(os.environ.get("VRAM_LIMIT_MIB", "16384"))
OCEAN_STATE_LRU: int = int(os.environ.get("OCEAN_STATE_LRU", "5"))
OCEAN_ATTRIBUTION_ENABLED: bool = _env_flag("OCEAN_ATTRIBUTION", True)
INFERENCE_CACHE_MB: int = int(os.environ.get("INFERENCE_CACHE_MB", "480"))
