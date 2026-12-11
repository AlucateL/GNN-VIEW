"""Attribute one target: X, forcing and the IG tensors of the trained and 5 random models.

Design: Steps 1b and 3d of neurips_review_D_XAI_sanity_checks.md. Shared by the Laura run
(task 05, local zarr) and the multi-target runner (task 09, GCS); the caller builds the
inputs and checks the forcing environment, this module only attributes.

Output layout is the store's (task 01): tensors `(2, 29040, 83)` float32 with [0] = t-6h
(`prev`) and [1] = t-12h (`prev_prev`); forcing `(29040, 15)` float32.
"""

from __future__ import annotations

import numpy as np
import torch

from . import env_setup  # noqa: F401  (must come before services imports)
from .config import resolve_device
from .forcing_guard import check_forcing
from .metrics import component_index, ranking_shares
from .store import FORCING_SHAPE, TENSOR_NAMES, TENSOR_SHAPE

MODEL_NAMES = TENSOR_NAMES[:-1]   # trained, random_s0..s4


def _as_window(x, name: str) -> torch.Tensor:
    t = torch.as_tensor(x)
    if t.ndim == 2:
        t = t.unsqueeze(0)
    if t.ndim != 3 or t.shape[0] != 1:
        raise ValueError(f"{name}: shape {tuple(t.shape)}, expected (1, N, d) or (N, d)")
    return t


def attribute_target(models: dict, prev, prev_prev, forcing, target_node: int,
                     target_component: str, cfg) -> dict[str, np.ndarray]:
    """IG of every model in `models` (trained, random_s0..s4) for one target, plus X and forcing.

    `prev`, `prev_prev`: normalized states at t-6h and t-12h, `(1, N, 83)` or `(N, 83)`.
    `forcing`: the model's 3-step forcing window, `(1, N, 15)` or `(N, 15)`; it is checked
    for the zero-TOA fallback here. The models must already be on `cfg["device"]`.
    """
    missing = [n for n in MODEL_NAMES if n not in models]
    if missing:
        raise ValueError(f"models missing {missing}")
    device = resolve_device(cfg["device"])
    target_idx = component_index(target_component)

    prev, prev_prev, forcing = (_as_window(x, n) for x, n in
                                ((prev, "prev"), (prev_prev, "prev_prev"), (forcing, "forcing")))
    check_forcing(forcing.detach().cpu().numpy())

    from services.integrated_gradients import integrated_gradients_from_inputs  # noqa: PLC0415

    inputs = tuple(x.to(device=device, dtype=torch.float32) for x in (prev, prev_prev, forcing))
    out = {}
    for name in MODEL_NAMES:
        out[name] = integrated_gradients_from_inputs(
            models[name], *inputs, target_idx=target_idx, target_node=int(target_node),
            steps=cfg["ig"]["steps"], batch_size=cfg["ig"]["batch_size"], device=device)
    # Zero baseline: X is also input − baseline.
    out["input"] = torch.cat([prev, prev_prev]).detach().cpu().numpy().astype(np.float32)
    out["forcing"] = forcing[0].detach().cpu().numpy().astype(np.float32)

    for name, arr in out.items():
        shape = FORCING_SHAPE if name == "forcing" else TENSOR_SHAPE
        if arr.shape != shape or arr.dtype != np.float32:
            raise RuntimeError(f"{name}: {arr.dtype}{arr.shape}, expected float32{shape}")
    return out


def rankings_for(tensors: dict) -> dict[str, np.ndarray]:
    """Full-grid 166-row shares for the 7 tensors, identity entry kept."""
    return {name: ranking_shares(tensors[name]) for name in TENSOR_NAMES}
