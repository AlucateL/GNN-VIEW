"""The trained GraphCast, its 5 random-weight copies, and loaders for the exported models.

Design: Step 1a of neurips_review_D_XAI_sanity_checks.md.
Exported models live in `cfg.models_dir`: `graphcast_trained_reexport.pt` and
`graphcast_random_s{n}.pt`, all traced through `export_torchscript.trace_model`.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import sys
from pathlib import Path

import torch
from torch import nn

from . import env_setup  # noqa: F401  (DATA_ROOT, NEURAL_LAM_PATH, sys.path)

REPO_ROOT = env_setup.REPO_ROOT
EXPORT_SCRIPT = REPO_ROOT / "backend" / "data" / "paper_checkpoints" / "export_torchscript.py"

TRAINED = "trained"
RANDOM_PREFIX = "random_s"
RESET_TYPES = {nn.Linear, nn.LayerNorm}

INIT_TRAINED = "trained (graphcast.ckpt)"
INIT_RANDOM = ("PyTorch default reset_parameters: Linear kaiming_uniform(a=sqrt(5)) + uniform bias; "
               "LayerNorm weight=1, bias=0")


def export_module():
    """`export_torchscript.py`, loaded by file path (backend/data is not a package)."""
    name = "export_torchscript"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, EXPORT_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    # No __pycache__ inside the tracked backend/data/paper_checkpoints/.
    dont_write, sys.dont_write_bytecode = sys.dont_write_bytecode, True
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.dont_write_bytecode = dont_write
    return mod


def random_name(seed: int) -> str:
    return f"{RANDOM_PREFIX}{seed}"


def model_filename(name: str) -> str:
    if name == TRAINED:
        return "graphcast_trained_reexport.pt"
    if name.startswith(RANDOM_PREFIX) and name[len(RANDOM_PREFIX):].isdigit():
        return f"graphcast_{name}.pt"
    raise ValueError(f"unknown model name {name!r}; expected {TRAINED!r} or '{RANDOM_PREFIX}<n>'")


# ── eager models ──────────────────────────────────────────────────────────────

def load_trained_eager(cfg) -> nn.Module:
    """The trained checkpoint, on CPU, via `services.inference.load_checkpoint`.

    `load_checkpoint` caches the model by path, so the returned object is shared:
    callers must deep-copy it before modifying it in any way.
    """
    from services.inference import load_checkpoint  # noqa: PLC0415

    return load_checkpoint(cfg["paths"]["checkpoint"], model_name="graphcast", device="cpu")


def _modules_owning_params(model: nn.Module) -> list[tuple[str, nn.Module]]:
    return [(n, m) for n, m in model.named_modules() if any(True for _ in m.parameters(recurse=False))]


def make_random(trained: nn.Module, seed: int) -> nn.Module:
    """A deep copy of `trained` with every learnable parameter re-initialized under `seed`.

    Resets exactly the modules that directly own parameters (asserted to be only Linear and
    LayerNorm), and checks that every parameter was covered and every buffer is unchanged.
    `trained` itself is never modified.
    """
    model = copy.deepcopy(trained)
    owners = _modules_owning_params(model)
    types = {type(m) for _, m in owners}
    if types != RESET_TYPES:
        raise RuntimeError(f"modules owning parameters have types {sorted(t.__name__ for t in types)}; "
                           f"expected exactly {sorted(t.__name__ for t in RESET_TYPES)}")

    torch.manual_seed(seed)
    reset_ids = set()
    for _, m in owners:
        m.reset_parameters()
        reset_ids.update(id(p) for p in m.parameters(recurse=False))

    missed = [n for n, p in model.named_parameters() if id(p) not in reset_ids]
    if missed:
        raise RuntimeError(f"{len(missed)} parameters not covered by a reset module, e.g. {missed[:3]}")
    check_buffers_identical(trained, model)
    return model


def check_buffers_identical(a: nn.Module, b: nn.Module) -> int:
    """Raise unless both models hold the same buffers with identical values. Returns the count."""
    ba, bb = dict(a.named_buffers()), dict(b.named_buffers())
    if ba.keys() != bb.keys():
        raise RuntimeError(f"buffer names differ: {sorted(ba.keys() ^ bb.keys())[:5]}")
    changed = [n for n in ba if not torch.equal(ba[n], bb[n])]
    if changed:
        raise RuntimeError(f"{len(changed)} buffers changed, e.g. {changed[:3]}")
    return len(ba)


def params_equal_to(trained: nn.Module, other: nn.Module) -> list[str]:
    """Names of the parameter tensors of `other` that are exactly equal to the trained ones."""
    tp = dict(trained.named_parameters())
    return [n for n, p in other.named_parameters() if torch.equal(p, tp[n])]


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def _sha256(tensors) -> str:
    h = hashlib.sha256()
    for t in tensors:
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def first_linear_sha256(model: nn.Module) -> str:
    return _sha256([next(m for m in model.modules() if isinstance(m, nn.Linear)).weight])


def layernorm_sha256(model: nn.Module) -> str:
    """All LayerNorm parameters, in module order, concatenated."""
    return _sha256(p for m in model.modules() if isinstance(m, nn.LayerNorm)
                   for p in m.parameters(recurse=False))


# ── exported models ───────────────────────────────────────────────────────────

def _load_jit(path: Path, device: str) -> torch.jit.ScriptModule:
    # Plain torch.jit.load, no cache: services.inference.load_torchscript caches by path.
    if not path.exists():
        raise FileNotFoundError(f"TorchScript model not found: {path}")
    model = torch.jit.load(str(path), map_location=device)
    model.eval()
    return model


def load_model(cfg, name: str, device: str) -> torch.jit.ScriptModule:
    """An exported model from `cfg.models_dir`; `name` is `trained` or `random_s{n}`."""
    return _load_jit(Path(cfg.models_dir) / model_filename(name), device)


def load_reference(cfg, device: str) -> torch.jit.ScriptModule:
    """The Fig. 3 reference model, `graphcast_scripted.pt`."""
    return _load_jit(Path(cfg["paths"]["reference_model"]), device)
