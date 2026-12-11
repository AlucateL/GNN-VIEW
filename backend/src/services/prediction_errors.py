"""
Per-node prediction errors, raw prediction fields and colour-scale ranges for Explain mode.

The forward pass itself is services.inference.run_inference_cached. It is imported inside
the functions that need it, because services.inference re-exports this module's names for
callers outside the backend and a top-level import would be circular.
"""
from __future__ import annotations

import numpy as np
import torch

from services.era5_data import get_era5_normalized_state, resolve_pred_idx

# ---------------------------------------------------------------------------
# Error computation
# ---------------------------------------------------------------------------

def state_column_names(era5_cache: dict) -> list[str]:
    """
    Names of the d_state columns, in the cache's own channel order.

    ERA5 stacks atmospheric variables x pressure levels first, then surface variables, so a
    column is addressed as "var@level" or "var". The ocean datastore instead carries fully
    qualified names ("thetao_47m") in an order of its own. Both layouts are dense and neither
    errors when indexed with the other's arithmetic, so the two must never be mixed.
    """
    if era5_cache.get("_ocean"):
        return list(era5_cache["state_features"])
    atm_vars = era5_cache["atm_vars"]
    surf_vars = era5_cache["surf_vars"]
    levels = era5_cache["levels"]
    return [f"{v}@{lv}" for v in atm_vars for lv in levels] + list(surf_vars)


def resolve_state_columns(
    era5_cache: dict, variable: str | None, z_level: str | int | None
) -> list[int]:
    """
    Columns of d_state selected by (variable, z_level), for either domain.

    Returns the indices only; how they are aggregated is the caller's business. "total" in
    either position means "every value along that axis". Ocean features carry their depth in
    the name and have no separate level axis, so z_level is accepted only as "total"/None
    there -- silently ignoring a real level would hand back the surface field labelled as
    depth.
    """
    if variable is None:
        variable = "total"
    if z_level is None:
        z_level = "total"

    if era5_cache.get("_ocean"):
        names = era5_cache["state_features"]
        if z_level != "total":
            raise ValueError(
                f"Ocean features have no separate level axis -- depth is part of the name "
                f"(e.g. 'thetao_47m'). Got z_level={z_level!r}."
            )
        if variable == "total":
            return list(range(len(names)))
        if variable in names:
            return [names.index(variable)]
        raise ValueError(f"Unknown ocean feature '{variable}'. Available: {names}")

    atm_vars = era5_cache["atm_vars"]
    surf_vars = era5_cache["surf_vars"]
    levels = era5_cache["levels"]
    n_levels = len(levels)
    n_atm = len(atm_vars)

    if variable in surf_vars:
        return [n_atm * n_levels + surf_vars.index(variable)]
    if variable in atm_vars:
        i = atm_vars.index(variable)
        if z_level == "total":
            return list(range(i * n_levels, (i + 1) * n_levels))
        return [i * n_levels + levels.index(int(z_level))]
    if variable == "total":
        if z_level == "total":
            return list(range(n_atm * n_levels + len(surf_vars)))
        # All atmospheric variables at one level. Surface variables have no level, so they
        # are excluded rather than folded in at an arbitrary one.
        li = levels.index(int(z_level))
        return [v * n_levels + li for v in range(n_atm)]

    raise ValueError(
        f"Invalid variable='{variable}' or z_level='{z_level}'. "
        f"Atmospheric vars: {atm_vars}. Surface vars: {surf_vars}. Levels: {levels}."
    )


def compute_prediction_errors(
    model: torch.nn.Module,
    era5_cache: dict,
    pred_time: str,
    variable: str | None = None,
    z_level: str | int | None = None,
    model_cache_key: str = "default",
    device: str | None = None,
) -> np.ndarray:
    """
    Run inference and return normalised error per node.

    Uses run_inference_cached for the underlying inference, so switching variables
    for the same pred_time does NOT re-run the model — all cases slice from the
    same cached prediction tensor.

    variable: Variable name or "total" (default: "total").
    z_level:  Pressure level (as string, e.g. "500") or "total" (default: "total").
              Ignored for surface variables.

    Cases:
      1. variable=<specific>, z_level=<specific>
         → |truth - pred| per node (absolute error, no averaging)
      2. variable=<specific>, z_level="total"
         → √(mean((truth - pred)² over all levels)) per node
      3. variable="total", z_level=<specific>
         → √(mean((truth - pred)² over all variables at that level)) per node
      4. variable="total", z_level="total"
         → √(mean((truth - pred)² over all variables+levels)) per node
      5. variable=<surface>, z_level=<ignored>
         → |truth - pred| per node (surface has no levels)

    Returns:
        np.ndarray of length N_grid — error per node.
    """
    from services.inference import run_inference_cached  # noqa: PLC0415

    if variable is None:
        variable = "total"
    if z_level is None:
        z_level = "total"

    # Use cached inference keyed on (model, pred_time, device).
    pred_norm = run_inference_cached(
        model=model,
        era5_cache=era5_cache,
        pred_time=pred_time,
        model_cache_key=model_cache_key,
        device=device,
    )[0]  # (N_grid, d_state)

    idx        = resolve_pred_idx(era5_cache, pred_time=pred_time, nearest=False)
    truth_norm = get_era5_normalized_state(era5_cache, idx, device=device) # (N_grid, d_state)

    # Absolute error (dimensionless, in normalized space)
    error = torch.abs(pred_norm - truth_norm)  # (N_grid, d_state)

    # All five cases above are one operation: select the columns the (variable, z_level) pair
    # names, then take the per-node RMSE across them. For a single column that reduces to
    # |pred - truth| exactly, which is what cases 1 and 5 asked for, so the aggregation is
    # written once and the domain difference lives entirely in resolve_state_columns.
    cols = resolve_state_columns(era5_cache, variable, z_level)
    sq = error[:, cols] ** 2                             # (N_grid, len(cols))

    if era5_cache.get("_ocean"):
        # Divide by each node's OWN count of valid channels, not by len(cols).
        #
        # Ocean channels die off with depth: a node in 30 m of water has real data in ~7 of
        # 27 channels, the rest being below the seafloor and zeroed to the training mean.
        # Averaging over all 27 counts those dead cells as near-perfect predictions, so a
        # shallow node's error is divided by 27 while a deep node's is divided by 27 real
        # values. The map then shades coastlines and shelf seas cool -- reading as "well
        # predicted" when it actually means "little here to predict".
        #
        # This is the same valid_mask the timeline RMSE and the colorbar ranges already use;
        # applying it here makes the three consistent. ERA5 is untouched: it has no dead
        # cells, so masking there would be a no-op anyway.
        valid = era5_cache["valid_mask"][:, cols].to(sq.device)     # (N_grid, len(cols))
        count = valid.sum(dim=-1)
        result = (sq * valid).sum(dim=-1) / count.clamp(min=1)
        # A node with no valid channel in the selection (e.g. thetao_541m where the water is
        # shallower than 541 m) has nothing to score. Both sides were zeroed to the training
        # mean there, so the computed value is ~0 -- indistinguishable from a perfect
        # prediction, and the map shaded whole shelf seas as if the model nailed them.
        # NaN marks it as absent instead; orjson serialises NaN to JSON null, so this needs no
        # change to the wire format and the frontend can tell "no data" from "no error".
        # Only reachable when a single deep channel is selected: every node is valid at the
        # surface, so "total" and zos always have at least one live channel.
        result = result.masked_fill(count == 0, float("nan"))
    else:
        result = sq.mean(dim=-1)

    return result.sqrt().detach().cpu().contiguous().numpy()


# ---------------------------------------------------------------------------
# Prediction field (raw pred + truth slices for the frontend)
# ---------------------------------------------------------------------------

def _resolve_component_idx(era5_cache: dict, variable: str, z_level: str | int | None) -> int:
    """Map (variable, level) → column index into d_state.

    Matches the encoding used by `_stack_state`: atmospheric vars come first, indexed
    `var_idx * n_levels + level_idx`, then surface vars in their list order.

    z_level is ignored for surface variables. For atmospheric vars, must be an int
    or numeric string; "total" is not valid here (use `compute_prediction_errors`
    for aggregated views).
    """
    if era5_cache.get("_ocean"):
        # Ocean features carry their depth in the name, so there is nothing to combine.
        cols = resolve_state_columns(era5_cache, variable, z_level)
        if len(cols) != 1:
            raise ValueError(
                f"'{variable}' selects {len(cols)} ocean features; a prediction field needs "
                "exactly one. Name the feature including its depth, e.g. 'thetao_47m'."
            )
        return cols[0]

    atm_vars  = era5_cache["atm_vars"]
    surf_vars = era5_cache["surf_vars"]
    levels    = era5_cache["levels"]
    n_levels  = len(levels)

    if variable in surf_vars:
        return len(atm_vars) * n_levels + surf_vars.index(variable)
    if variable in atm_vars:
        if z_level in (None, "total"):
            raise ValueError(
                f"Atmospheric variable '{variable}' requires an explicit pressure level "
                f"(one of {levels}); got z_level={z_level!r}."
            )
        try:
            level = int(z_level)
        except (TypeError, ValueError):
            raise ValueError(f"z_level must be an integer hPa value, got {z_level!r}.")
        if level not in levels:
            raise ValueError(f"Level {level} not in available levels {levels}.")
        return atm_vars.index(variable) * n_levels + levels.index(level)
    raise ValueError(
        f"Unknown variable '{variable}'. Atm: {atm_vars}. Surf: {surf_vars}."
    )


def get_prediction_field(
    model: torch.nn.Module,
    era5_cache: dict,
    pred_time: str,
    variable: str,
    z_level: str | int | None = None,
    model_cache_key: str = "default",
    device: str | None = None,
) -> dict:
    """Return raw pred + truth slices for a single (variable, level) in **normalized** space.

    The frontend denormalizes to physical units using the (mean, std) it fetched
    once from `/inference/normalization`. Both arrays are length N_grid.

    Reuses `run_inference_cached`, so calling this for different (variable, level)
    at the same pred_time does not re-run the model.

    Returns:
        {
            "pred":  list[float],  # length N_grid, normalized
            "truth": list[float],  # length N_grid, normalized
            "component_idx": int,  # column index into d_state, useful for debugging
        }
    """
    from services.inference import run_inference_cached  # noqa: PLC0415

    pred_norm = run_inference_cached(
        model=model,
        era5_cache=era5_cache,
        pred_time=pred_time,
        model_cache_key=model_cache_key,
        device=device,
    )[0]  # (N_grid, d_state)

    idx = resolve_pred_idx(era5_cache, pred_time=pred_time, nearest=False)
    truth_norm = get_era5_normalized_state(era5_cache, idx, device=device)  # (N_grid, d_state)

    c_idx = _resolve_component_idx(era5_cache, variable, z_level)
    pred_col  = pred_norm[:, c_idx]
    truth_col = truth_norm[:, c_idx]

    if era5_cache.get("_ocean"):
        # Below-seafloor cells were zeroed *after* standardising, so they sit at exactly 0 in
        # normalized space and denormalize to the training mean -- displayed as a perfectly
        # plausible temperature or salinity for water that isn't there. Mark them absent so
        # the frontend paints no-data instead; orjson writes NaN as JSON null.
        valid = era5_cache["valid_mask"][:, c_idx].to(pred_col.device)
        pred_col  = pred_col.masked_fill(~valid, float("nan"))
        truth_col = truth_col.masked_fill(~valid, float("nan"))

    return {
        "pred":          pred_col.detach().cpu().contiguous().numpy(),
        "truth":         truth_col.detach().cpu().contiguous().numpy(),
        "component_idx": c_idx,
    }


def compute_physical_scales(era5_cache: dict) -> dict[str, list[float]]:
    """Per-feature physical [min, max] across the loaded ERA5 window.

    Keys are `"{variable}@{level}"` for atmospheric variables and `"{variable}"` for
    surface ones. Values are `[min, max]` in physical units, suitable as a fixed
    colorbar range when the frontend displays predictions (or truth) for a given
    feature across the timeline.

    Cached on `era5_cache["physical_scales"]` after first computation. The cache is
    discarded automatically when the ERA5 window is reloaded (the whole `era5_cache`
    dict is rebuilt).

    First call in lazy mode triggers a window-wide zarr scan (one xarray reduction
    per (variable, level) — chunked, but not free). Subsequent calls hit the cache.
    """
    cached = era5_cache.get("physical_scales")
    if cached is not None:
        return cached

    if era5_cache.get("_ocean"):
        # Ocean state is a flat list of features (zos, thetao_47m, ...) with no
        # variable/level split, so the "var@level" key scheme does not apply -- the feature
        # name already carries its depth. The density channel is dropped: it is an input
        # construct with no physical units, and the model does not emit it as state.
        from services.ocean import ocean_state_at  # noqa: PLC0415

        names = era5_cache["state_features"]
        data_mean = era5_cache["data_mean"].detach().cpu().numpy().reshape(-1)
        data_std = era5_cache["data_std"].detach().cpu().numpy().reshape(-1)
        # Land and below-seafloor cells were zeroed after standardising, so they sit at the
        # training mean rather than at a real value. Including them would drag every range
        # toward the mean; the valid mask is the same one the error metrics use.
        # Runs on the cache's own device. Forcing CPU here does not work: ocean_state_at
        # normalises the step against _land, data_mean, data_std and _ref_idx, which are cache
        # constants living wherever the cache was built -- so a CPU step meets CUDA constants
        # and raises "Expected all tensors to be on the same device". Device is a property of
        # the cache, not a choice this function gets to make.
        valid = era5_cache["valid_mask"]
        dev = valid.device
        n_feat = len(names)
        # Streamed one timestep at a time rather than over a (T, N, 27) array: the lazy cache
        # has no such array, and materialising one here would reintroduce the ~900 MB the
        # lazy path exists to avoid. Running min/max is exact, not an approximation. One step
        # at a time is also why this is affordable on the GPU -- 76 MB resident, not the whole
        # window.
        mins = torch.full((n_feat,), float("inf"), device=dev)
        maxs = torch.full((n_feat,), float("-inf"), device=dev)
        for t in range(len(era5_cache["time"])):
            step = ocean_state_at(era5_cache, t)[..., :n_feat]   # (N_grid, 27) on `dev`
            for i in range(n_feat):
                col = step[:, i][valid[:, i]]
                if col.numel() == 0:
                    continue
                mins[i] = torch.minimum(mins[i], col.min())
                maxs[i] = torch.maximum(maxs[i], col.max())

        scales: dict[str, list[float]] = {}
        for i, name in enumerate(names):
            if not torch.isfinite(mins[i]):
                continue
            # float() must wrap the whole expression, not just the tensor element: a Python
            # float times a numpy float32 is a numpy float32, which jsonable_encoder cannot
            # serialize -- and the resulting 500 escapes before CORS headers are attached,
            # so the browser reports it as an origin error rather than a server fault.
            scales[name] = [
                float(mins[i] * data_std[i] + data_mean[i]),
                float(maxs[i] * data_std[i] + data_mean[i]),
            ]
        era5_cache["physical_scales"] = scales
        return scales

    atm_vars  = era5_cache["atm_vars"]
    surf_vars = era5_cache["surf_vars"]
    levels    = era5_cache["levels"]
    n_levels  = len(levels)

    state_norm = era5_cache.get("state_normalized")
    if state_norm is not None:
        # Eager path: actual window min/max in normalized space, convert back to physical.
        data_mean = era5_cache["data_mean"].detach().cpu().numpy()
        data_std  = era5_cache["data_std"].detach().cpu().numpy()
        sn = state_norm.detach().cpu().numpy()  # (T, N_grid, d_state)
        mins = sn.min(axis=(0, 1)) * data_std + data_mean
        maxs = sn.max(axis=(0, 1)) * data_std + data_mean
        scales: dict[str, list[float]] = {}
        for vi, var in enumerate(atm_vars):
            for li, level in enumerate(levels):
                idx = vi * n_levels + li
                scales[f"{var}@{level}"] = [float(mins[idx]), float(maxs[idx])]
        for si, var in enumerate(surf_vars):
            idx = len(atm_vars) * n_levels + si
            scales[var] = [float(mins[idx]), float(maxs[idx])]
        era5_cache["physical_scales"] = scales
        return scales

    # Lazy path: walk the open xarray Dataset and compute true min/max per (var, level).
    # Atmospheric vars have dims (time, longitude, latitude, level); surface vars omit level.
    ds = era5_cache["ds"]
    scales = {}
    for var in atm_vars:
        if var not in ds.data_vars:
            continue
        da = ds[var]
        for level in levels:
            slc = da.sel(level=level)
            scales[f"{var}@{level}"] = [float(slc.min().values), float(slc.max().values)]
    for var in surf_vars:
        if var not in ds.data_vars:
            continue
        da = ds[var]
        scales[var] = [float(da.min().values), float(da.max().values)]

    era5_cache["physical_scales"] = scales
    return scales


def compute_error_range(
    model: torch.nn.Module,
    era5_cache: dict,
    pred_time: str,
    model_cache_key: str = "default",
    device: str | None = None,
) -> dict[str, float]:
    """
    Compute four colormap scale maxes for the error heatmap at a given timestep.

    One inference call (cached), four tensor reductions.  The four values are used
    by the frontend to fix the colormap scale per aggregation mode so that switching
    variables/levels within a mode does not rescale the colorbar.

    Returns:
        {
            "single_component": float,   # max |pred−truth| over all 83 components × nodes
            "variable_total":   float,   # max per-variable RMSE-over-levels, over (atm_vars × nodes)
            "total_by_level":   float,   # max per-level RMSE-over-atm-vars, over (levels × nodes)
            "global_total":     float,   # max per-node RMSE over all 83 components
        }
    """
    from services.inference import run_inference_cached  # noqa: PLC0415

    pred_norm = run_inference_cached(
        model=model,
        era5_cache=era5_cache,
        pred_time=pred_time,
        model_cache_key=model_cache_key,
        device=device,
    )[0]  # (N_grid, d_state)

    idx        = resolve_pred_idx(era5_cache, pred_time=pred_time, nearest=False)
    truth_norm = get_era5_normalized_state(era5_cache, idx, device=device)  # (N_grid, d_state)

    error = torch.abs(pred_norm - truth_norm)  # (N_grid, d_state)

    # single_component: max absolute error across all nodes and all state dimensions
    single_component = float(error.max())

    if era5_cache.get("_ocean"):
        # Ocean state has no variable x level grid: each feature already names its depth, so
        # there is nothing to aggregate *within* a variable or *across* a level. Both grouped
        # bounds therefore collapse onto the ungrouped ones rather than being invented. The
        # response keeps all four keys so the frontend's colorbar logic is unchanged.
        return {
            "single_component": single_component,
            "variable_total":   single_component,
            "total_by_level":   float((error ** 2).mean(dim=-1).sqrt().max()),
            "global_total":     float((error ** 2).mean(dim=-1).sqrt().max()),
        }

    atm_vars = era5_cache["atm_vars"]
    n_levels = len(era5_cache["levels"])
    n_atm    = len(atm_vars)

    # variable_total: for each atm var, RMSE over its 13 levels per node → max over (vars × nodes)
    var_rmses = []
    for v in range(n_atm):
        var_slice = error[:, v * n_levels : (v + 1) * n_levels]  # (N_grid, n_levels)
        var_rmses.append((var_slice ** 2).mean(dim=-1).sqrt())    # (N_grid,)
    variable_total = float(torch.stack(var_rmses).max())

    # total_by_level: for each level, RMSE over all atm vars per node → max over (levels × nodes)
    level_rmses = []
    for l in range(n_levels):
        level_indices = [v * n_levels + l for v in range(n_atm)]
        level_slice = error[:, level_indices]                       # (N_grid, n_atm)
        level_rmses.append((level_slice ** 2).mean(dim=-1).sqrt()) # (N_grid,)
    total_by_level = float(torch.stack(level_rmses).max())

    # global_total: per-node RMSE over all 83 components → scalar max
    global_total = float((error ** 2).mean(dim=-1).sqrt().max())

    return {
        "single_component": single_component,
        "variable_total":   variable_total,
        "total_by_level":   total_by_level,
        "global_total":     global_total,
    }
