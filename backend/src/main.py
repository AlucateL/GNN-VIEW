"""
Application entry point: builds the FastAPI app, its middleware and routers, and runs the
startup sequence (database, models, data window).
"""

import os
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware import Middleware
from starlette.middleware.gzip import GZipMiddleware

from core import settings
from core.errors import register_exception_handlers
from db.seed import init_db
from routes.graph import router as graph_router
from routes.health import router as health_router
from routes.inference import router as inference_router
from routes.integrated_gradients import router as integrated_gradients_router
from routes.model import router as model_router
from services.era5_window_manager import manager as era5_manager
from services.inference import PRESET_MODELS, load_timeline, resolve_timeline_path
from services.runtime import initialize_inference_runtime


def _startup() -> None:
    # §2k diagnostic: torch sizes its CPU thread pool from hardware_concurrency(),
    # which does not read the container's cgroup quota. Zero behaviour change —
    # just logs whether torch_threads is oversized relative to the cgroup limit.
    cpu_max = Path("/sys/fs/cgroup/cpu.max")
    print(f"[startup] torch_threads={torch.get_num_threads()} cpu_count={os.cpu_count()} "
          f"cpu.max={cpu_max.read_text().strip() if cpu_max.exists() else 'n/a'}", flush=True)

    init_db()
    initialize_inference_runtime()
    try:
        default_model_path = next(iter(PRESET_MODELS.values()))
        timeline_path = resolve_timeline_path(default_model_path)
        era5_manager.initialize(load_timeline(timeline_path))
    except Exception as e:
        print(f"[startup] ERA5WindowManager: load_timeline() failed — manager not initialized: {e}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    _startup()
    yield


cors_middleware = Middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

# CORS must stay outermost so its headers land on every response, including ones
# gzip never touches (e.g. small/error responses below minimum_size).
# compresslevel=1: Starlette defaults to 9, which costs ~255 ms of event-loop time
# on a ~950 KB payload for ~10% fewer bytes than level 1 (~11 ms). Compression runs
# in the ASGI send path, so that time blocks every other in-flight request.
gzip_middleware = Middleware(GZipMiddleware, minimum_size=1024, compresslevel=1)

app = FastAPI(
    title="GNN-VIEW Backend API",
    version="1.0.0",
    middleware=[cors_middleware, gzip_middleware],
    lifespan=lifespan,
)

register_exception_handlers(app)

app.include_router(graph_router)
app.include_router(model_router)
app.include_router(inference_router)
app.include_router(integrated_gradients_router)
app.include_router(health_router)
