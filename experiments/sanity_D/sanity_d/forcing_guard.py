"""Turn the silent fallbacks of `services.inference._compute_forcing` into errors.

Each fallback gives forcing that still has the right shape, so a 2-step fetch and a
40-step chunk could differ without anyone noticing:
  - no global TOA normalization  → TOA normalized by the local window's min/max;
  - `graphcast.solar_radiation` missing → TOA written as zeros;
  - `graphcast.data_utils` missing → year/day progress computed by a different formula.

Every path that builds forcing calls `check_forcing_environment` before and
`check_forcing` after.
"""

from __future__ import annotations

import importlib

import numpy as np

N_FORCING_FEATURES = 5   # [cos_day, cos_year, sin_day, sin_year, toa], per step
TOA_CHANNEL = 4


class ForcingFallbackError(RuntimeError):
    pass


def check_forcing_environment(toa_norm) -> None:
    """Raise if `_compute_forcing` would take any of its three fallbacks."""
    if toa_norm is None:
        raise ForcingFallbackError(
            "toa_norm is None: _compute_forcing would normalize TOA by the local window's "
            "min/max instead of the global TOA normalization (is TOA_NORM_PATH missing?)")
    try:
        importlib.import_module("graphcast.solar_radiation")
    except Exception as e:
        raise ForcingFallbackError(
            "graphcast.solar_radiation cannot be imported: _compute_forcing would write "
            f"TOA as zeros ({type(e).__name__}: {e})") from e
    try:
        importlib.import_module("graphcast.data_utils")
    except Exception as e:
        raise ForcingFallbackError(
            "graphcast.data_utils cannot be imported: _compute_forcing would compute the "
            f"year/day progress features with its own fallback formula ({type(e).__name__}: {e})") from e


def check_forcing(forcing) -> None:
    """Raise if any single step's TOA channel is zero over the whole grid.

    Accepts `_compute_forcing`'s per-step layout (last dim 5, TOA = channel 4, any leading
    dims) and the model window (…, N, 15): 3 steps × 5, TOA = channels 4, 9, 14. Half the
    globe is always lit, so an all-zero step can only be the zero-TOA fallback.
    """
    f = np.asarray(forcing)
    if f.ndim < 2 or f.shape[-1] not in (N_FORCING_FEATURES, 3 * N_FORCING_FEATURES):
        raise ForcingFallbackError(
            f"forcing has shape {f.shape}; expected (…, N, 5) per step or (…, N, 15) 3-step window")
    n_nodes = f.shape[-2]
    chans = list(range(TOA_CHANNEL, f.shape[-1], N_FORCING_FEATURES))   # [4] or [4, 9, 14]
    # One row per step: (leading..., N, steps) → (leading..., steps, N) → (n_steps, N).
    toa = np.moveaxis(f[..., chans], -1, -2).reshape(-1, n_nodes)
    zero_steps = np.flatnonzero(~np.any(toa != 0, axis=-1))
    if zero_steps.size:
        raise ForcingFallbackError(
            f"TOA is zero over the whole grid for {zero_steps.size} of {toa.shape[0]} step(s) "
            f"(first: {int(zero_steps[0])}): _compute_forcing took the zero-TOA fallback "
            "(graphcast.solar_radiation failed to import)")
