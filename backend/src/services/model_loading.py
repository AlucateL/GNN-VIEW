"""
Model loaders for neural-lam inference.

Two entry points:
  load_torchscript(pt_path)   — loads a TorchScript .pt export, no neural_lam needed.
  load_checkpoint(ckpt_path)  — loads a PL .ckpt, reconstructs the full nn.Module from neural-lam/neural_lam/model

Both functions cache on the resolved path so repeated calls are free.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

from services.data_paths import (
    _GRAPH_FALLBACKS,
    _GRAPHS_BASE,
    _MODEL_CONFIGS,
    _NEURAL_LAM_PATH,
    STATIC_FILES_PATH,
)

_MODEL_CLASSES: dict | None = None   # populated lazily on first checkpoint load


# ---------------------------------------------------------------------------
# Module-level caches
# ---------------------------------------------------------------------------

_jit_cache:  dict[str, torch.jit.ScriptModule] = {}
_ckpt_cache: dict[str, torch.nn.Module]         = {}


# ---------------------------------------------------------------------------
# TorchScript loader
# ---------------------------------------------------------------------------

def load_torchscript(
    pt_path: str | Path,
    device: str | None = None,
) -> torch.jit.ScriptModule:
    """
    Load a TorchScript .pt model exported from a neural-lam checkpoint.

    The returned module is callable as:
        pred = model(prev_state, prev_prev_state, forcing)  # (B, N_grid, d_state)

    No neural_lam imports are required. Input gradients flow through the traced
    graph normally, so saliency maps and integrated gradients work as expected.

    Args:
        pt_path: Path to the .pt file produced by export_torchscript.py.
        device:  'cpu', 'cuda', etc. Defaults to cuda if available.

    Returns:
        torch.jit.ScriptModule in eval mode on the requested device.
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    pt_path = Path(pt_path).resolve()
    cache_key = f"{pt_path}|{device}"

    if cache_key in _jit_cache:
        return _jit_cache[cache_key]

    if not pt_path.exists():
        raise FileNotFoundError(f"TorchScript model not found: {pt_path}")

    model = torch.jit.load(str(pt_path), map_location=device)
    model.eval()
    _jit_cache[cache_key] = model
    return model


# ---------------------------------------------------------------------------
# Checkpoint loader helpers
# ---------------------------------------------------------------------------

class _ModelArgs:
    """Plain namespace for model constructor args — module-level so it's picklable."""
    pass


def _ensure_neural_lam() -> dict:
    """Lazily import neural_lam model classes, adding the submodule to sys.path once."""
    global _MODEL_CLASSES
    if _MODEL_CLASSES is not None:
        return _MODEL_CLASSES

    candidates = [
        _NEURAL_LAM_PATH,
    ]
    nl_path = next((p for p in candidates if p.exists()), None)
    if nl_path is None:
        raise ModuleNotFoundError(
            "neural_lam sources not found. Expected a 'neural-lam' directory under a "
            "model root (e.g. /models/neural-lam or <repo>/models/neural-lam). "
            "Mount the models folder into the container or set NEURAL_LAM_PATH/MODEL_ROOT."
        )

    nl_path_str = str(nl_path)
    if nl_path_str not in sys.path:
        sys.path.insert(0, nl_path_str)

    from neural_lam.models.graph_efm import GraphEFM  # noqa: PLC0415
    from neural_lam.models.graph_fm import GraphFM  # noqa: PLC0415
    from neural_lam.models.graphcast import GraphCast  # noqa: PLC0415

    _MODEL_CLASSES = {
        "graphcast": GraphCast,
        "graph_fm":  GraphFM,
        "graph_efm": GraphEFM,
    }
    return _MODEL_CLASSES


def _read_hparams(ckpt_path: str | Path) -> object:
    """
    Return the hparams namespace stored in a PL checkpoint.
    PL nests them under hp["args"] when save_hyperparameters() receives an
    argparse Namespace; falls back to a flat dict otherwise.
    """
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    hp = ckpt.get("hyper_parameters", {})
    return hp.get("args", hp)


def _get(hp: object, key: str, default):
    """Fetch a value from either a namespace or a dict."""
    if hasattr(hp, key):
        return getattr(hp, key)
    if isinstance(hp, dict):
        return hp.get(key, default)
    return default


def _build_args(model_name: str, ckpt_path: str | Path) -> _ModelArgs:
    hp   = _read_hparams(ckpt_path)
    cfg  = _MODEL_CONFIGS.get(model_name, {})  # overrides from model_configs.json

    def _cfg_or_hp(key, default):
        if key in cfg:
            return cfg[key]
        return _get(hp, key, default)

    args = _ModelArgs()
    args.model                    = model_name
    args.dataset                  = ""   # overridden in load_checkpoint from STATIC_FILES_PATH
    args.graph                    = _cfg_or_hp("graph", "global_multiscale")
    args.hidden_dim               = _cfg_or_hp("hidden_dim", 64)
    args.hidden_layers            = _cfg_or_hp("hidden_layers", 1)
    args.processor_layers         = _cfg_or_hp("processor_layers", 4)
    args.prior_processor_layers   = _cfg_or_hp("prior_processor_layers", 2)
    args.encoder_processor_layers = _cfg_or_hp("encoder_processor_layers", 2)
    args.mesh_aggr                = _cfg_or_hp("mesh_aggr", "sum")
    args.ar_steps                 = _cfg_or_hp("ar_steps", 1)
    args.lr                       = _cfg_or_hp("lr", 1e-3)
    args.loss                     = _cfg_or_hp("loss", "mse")
    args.step_length              = _cfg_or_hp("step_length", 6)
    args.num_past_forcing_steps   = _cfg_or_hp("num_past_forcing_steps", 1)
    args.num_future_forcing_steps = _cfg_or_hp("num_future_forcing_steps", 1)
    args.eval_leads               = _cfg_or_hp("eval_leads", 1)
    args.vertical_propnets        = _cfg_or_hp("vertical_propnets", False)
    args.output_std               = _cfg_or_hp("output_std", False)
    args.ensemble_size            = _cfg_or_hp("ensemble_size", 1)
    args.eval                     = None
    args.n_example_pred           = 0
    args.batch_size               = 1
    args.restore_opt              = False
    args.load                     = None
    args.save_forecasts           = False
    args.n_workers                = 0
    args.seed                     = 42
    return args


def _resolve_graph(args: _ModelArgs) -> None:
    """
    Replace args.graph with a graph directory that exists under _GRAPHS_BASE.
    Checkpoints store the training-time name (e.g. 'global_ms4') which may not
    match any local directory.
    """
    if (_GRAPHS_BASE / args.graph).exists():
        return
    for candidate in _GRAPH_FALLBACKS:
        if (_GRAPHS_BASE / candidate).exists():
            print(f"[inference] Graph '{args.graph}' not found — using '{candidate}'")
            args.graph = candidate
            return
    raise FileNotFoundError(
        f"No graph directory found under {_GRAPHS_BASE}. "
        f"Tried '{args.graph}' and fallbacks {_GRAPH_FALLBACKS}."
    )


def _detect_model_name(ckpt_path: str | Path, model_classes: dict) -> str:
    """Infer the model type from the checkpoint's stored hparams or filename."""
    hp   = _read_hparams(ckpt_path)
    name = _get(hp, "model", None)
    if name and name in model_classes:
        return name
    stem = Path(ckpt_path).stem.lower()
    for key in model_classes:
        if key in stem:
            return key
    raise ValueError(
        f"Could not detect model type from checkpoint. "
        f"Stored name: '{name}'. Known types: {list(model_classes)}. "
        f"Pass model_name explicitly to load_checkpoint()."
    )


# ---------------------------------------------------------------------------
# Checkpoint loader
# ---------------------------------------------------------------------------

def load_checkpoint(
    ckpt_path: str | Path,
    model_name: str | None = None,
    device: str | None = None,
) -> torch.nn.Module:
    """
    Load a neural-lam PL checkpoint and return a ready-to-use nn.Module.

    The returned model:
      - is in eval() mode with gradients enabled (suitable for saliency / IG)
      - has the correct architecture reconstructed from the checkpoint's own
        stored hyperparameters (hidden_dim, graph, etc.)
      - uses normalization stats from STATIC_FILES_PATH (set at the top of this file)

    Usage:
        model = load_checkpoint("data/paper_checkpoints/graphcast.ckpt")
        pred, _ = model.predict_step(prev_state, prev_prev_state, forcing)

        # gradient-based attribution
        prev_state.requires_grad_(True)
        pred, _ = model.predict_step(prev_state, prev_prev_state, forcing)
        grad = torch.autograd.grad(pred.sum(), prev_state)[0]

    Args:
        ckpt_path:   Path to the .ckpt file.
        model_name:  Model architecture ('graphcast', 'graph_fm', 'graph_efm').
                     Auto-detected from the checkpoint if omitted.
        device:      'cpu', 'cuda', etc. Defaults to cuda if available.

    Returns:
        nn.Module in eval() mode, gradients enabled, on the requested device.
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    ckpt_path = Path(ckpt_path).resolve()
    cache_key = f"{ckpt_path}|{model_name}|{device}"

    if cache_key in _ckpt_cache:
        return _ckpt_cache[cache_key]

    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    model_classes = _ensure_neural_lam()

    if model_name is None:
        model_name = _detect_model_name(ckpt_path, model_classes)
        print(f"[inference] Detected model type: '{model_name}'")

    if model_name not in model_classes:
        raise ValueError(
            f"Unknown model '{model_name}'. Choose from {list(model_classes)}."
        )

    # neural_lam resolves both graph and dataset paths relative to CWD via
    # os.path.join("graphs", name) and os.path.join("data", name, "static").
    # Injecting an absolute path as the middle component causes Python to drop
    # the preceding segment, making resolution CWD-independent.
    args = _build_args(model_name, ckpt_path)
    _resolve_graph(args)
    args.graph   = str(_GRAPHS_BASE / args.graph)   # absolute, CWD-independent
    # neural_lam resolves os.path.join("data", dataset, "static"); injecting an
    # absolute path as the middle component makes Python drop the "data/" prefix.
    args.dataset = str(STATIC_FILES_PATH.parent)    # → STATIC_FILES_PATH/static

    model_cls = model_classes[model_name]
    model = model_cls.load_from_checkpoint(
        str(ckpt_path), args=args, strict=True, map_location=device
    )
    model.eval()
    # Do NOT call requires_grad_(False) — gradients through the model are needed
    # for saliency maps and integrated gradients.

    _ckpt_cache[cache_key] = model
    return model
