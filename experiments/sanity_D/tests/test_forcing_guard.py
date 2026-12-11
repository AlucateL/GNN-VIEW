import importlib

import numpy as np
import pytest

import sanity_d.env_setup  # noqa: F401  (DATA_ROOT before services.inference is imported)
from sanity_d.forcing_guard import ForcingFallbackError, check_forcing, check_forcing_environment

N = 29040


def _block_import(monkeypatch, blocked):
    """Make `blocked` fail to import, as if graphcast were installed without it."""
    real_import_module = importlib.import_module

    def fake_import_module(name, *args, **kwargs):
        if name == blocked:
            raise ImportError(f"simulated: no module {blocked}")
        return real_import_module(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", fake_import_module)


def test_toa_norm_none_raises():
    with pytest.raises(ForcingFallbackError, match="local window"):
        check_forcing_environment(None)


def test_missing_solar_radiation_raises(monkeypatch):
    _block_import(monkeypatch, "graphcast.solar_radiation")
    with pytest.raises(ForcingFallbackError, match="TOA as zeros"):
        check_forcing_environment((0.0, 1.0))


def test_missing_data_utils_raises(monkeypatch):
    _block_import(monkeypatch, "graphcast.data_utils")
    with pytest.raises(ForcingFallbackError, match="year/day"):
        check_forcing_environment((0.0, 1.0))


def test_real_environment_passes():
    from services import inference

    toa_norm = inference._load_toa_normalization(inference.TOA_NORM_PATH)
    assert toa_norm is not None, f"TOA normalization missing at {inference.TOA_NORM_PATH}"
    check_forcing_environment(toa_norm)


def _forcing(last, lead=()):
    f = np.full(lead + (N, last), 0.5, dtype=np.float32)
    f[..., N // 2:, 4::5] = 0.0   # half the globe dark: still fine
    return f


@pytest.mark.parametrize("shape", [((), 15), ((1,), 15), ((), 5), ((3,), 5), ((2, 4), 5)])
def test_valid_forcing_passes(shape):
    lead, last = shape
    check_forcing(_forcing(last, lead))


@pytest.mark.parametrize("last, channel", [(15, 4), (15, 9), (15, 14), (5, 4)])
def test_one_zero_toa_step_raises(last, channel):
    f = _forcing(last, (3,))
    f[1, :, channel] = 0.0
    with pytest.raises(ForcingFallbackError, match="zero-TOA fallback"):
        check_forcing(f)


def test_zero_non_toa_channel_is_fine():
    f = _forcing(15)
    f[:, 3] = 0.0
    check_forcing(f)


@pytest.mark.parametrize("shape", [(N, 6), (N, 10), (15,)])
def test_other_shapes_raise(shape):
    with pytest.raises(ForcingFallbackError, match="shape"):
        check_forcing(np.ones(shape, dtype=np.float32))


def test_real_compute_forcing_passes():
    """End to end on the real code path: the global normalization and graphcast imports hold."""
    import pandas as pd
    import xarray as xr

    from services import inference

    toa_norm = inference._load_toa_normalization(inference.TOA_NORM_PATH)
    check_forcing_environment(toa_norm)
    ds = xr.Dataset(coords={
        "time": pd.date_range("2020-08-27T00", periods=3, freq="6h"),
        "longitude": np.arange(0, 360, 1.5, dtype=np.float32),
        "latitude": np.arange(-90, 90.1, 1.5, dtype=np.float32),
    })
    f = inference._compute_forcing(ds, toa_norm)
    check_forcing(f)
    check_forcing(np.concatenate([f[0], f[1], f[2]], axis=-1))
