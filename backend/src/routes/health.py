from __future__ import annotations

from pathlib import Path

import torch
from fastapi import APIRouter

router = APIRouter()


@router.get("/health", tags=["Monitoring"])
async def health():
    """
    Liveness plus the runtime facts that are otherwise invisible from outside the pod.

    `device`/`ocean_device` are the ones worth watching: torch falls back to CPU silently
    when no GPU is attached, so a cluster that was allocated one but never requests it in
    the pod spec looks identical to a CPU-only deployment — except that a forward pass takes
    ~30 s instead of ~1 s. Reading this over HTTP avoids needing cluster credentials.
    """
    from services.inference import DEVICE  # noqa: PLC0415
    from services.ocean import OCEAN_DEVICE, VRAM_LIMIT_MIB  # noqa: PLC0415

    # Container memory, read from the cgroup rather than the host: inside a pod, psutil and
    # /proc/meminfo report the NODE's memory, not the limit the container is held to, so they
    # cannot tell you whether a forward pass will fit. "max" means no limit is set.
    def _cgroup(name: str) -> str:
        for base in ("/sys/fs/cgroup", "/sys/fs/cgroup/memory"):
            try:
                return Path(f"{base}/{name}").read_text().strip()
            except OSError:
                continue
        return "unavailable"

    limit = _cgroup("memory.max")
    if limit == "unavailable":
        limit = _cgroup("memory.limit_in_bytes")
    current = _cgroup("memory.current")
    if current == "unavailable":
        current = _cgroup("memory.usage_in_bytes")

    def _gb(v: str) -> str:
        try:
            return f"{int(v) / 1_073_741_824:.2f} GB"
        except ValueError:
            return v          # "max" (no limit) or "unavailable"

    return {
        "status": "ok",
        "memory_limit": _gb(limit),
        "memory_in_use": _gb(current),
        "device": DEVICE,
        "ocean_device": OCEAN_DEVICE,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": torch.cuda.device_count(),
        # Reported so the VRAM ceiling can be confirmed from outside the cluster: the shared-GPU
        # reservation in helm/values.yaml is a promise, and this is the evidence we keep it.
        "vram_limit_mib": VRAM_LIMIT_MIB if torch.cuda.is_available() else None,
        "cuda_devices": [
            {
                "name": torch.cuda.get_device_properties(i).name,
                "total_mib": round(torch.cuda.get_device_properties(i).total_memory / (1024 ** 2)),
                "allocated_mib": round(torch.cuda.memory_allocated(i) / (1024 ** 2)),
                "reserved_mib": round(torch.cuda.memory_reserved(i) / (1024 ** 2)),
                # High-water marks since process start. allocated_mib/reserved_mib are
                # sampled between requests and so never show what a pass actually costs --
                # an ocean attribution peaks for under a second and frees on the way out.
                # These are the only figures that reveal the real requirement, and they are
                # what a successful pass leaves behind.
                "peak_allocated_mib": round(torch.cuda.max_memory_allocated(i) / (1024 ** 2)),
                "peak_reserved_mib": round(torch.cuda.max_memory_reserved(i) / (1024 ** 2)),
            }
            for i in range(torch.cuda.device_count())
        ],
        "torch_version": torch.__version__,
        "torch_threads": torch.get_num_threads(),
    }
