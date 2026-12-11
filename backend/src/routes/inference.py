from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel
from sqlalchemy.orm import Session

from db.session import get_db
from services.domains import DOMAIN_ERA5, DOMAIN_OCEAN
from services.era5_window_manager import WindowAlreadyLoadingError, derive_month_bands, manager
from services.graph import grid_spacing_deg
from services.inference import (
    MODEL_PATH,
    PRESET_MODELS,
    compute_error_range,
    compute_physical_scales,
    compute_prediction_errors,
    get_prediction_field,
    load_timeline,
    resolve_timeline_path,
)
from services.json_response import ORJSONResponse
from services.runtime import (
    _attribution_available,
    _check_ready,
    _device_for,
    _era5_grid_spacing,
    _model_domain,
    _resolve_model_record,
    _window_for_model,
    get_explain_context,
    state,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/inference", tags=["Inference"], default_response_class=ORJSONResponse)



class _LoadWindowRequest(BaseModel):
    start: str
    end: str


























@router.get("/{model_id}/model_info")
def get_model_info():
    """Return info about the currently active model."""
    path = PRESET_MODELS.get(state.active_model_key, MODEL_PATH)
    return {
        "name": path.stem,
        "path": str(path),
        "key": state.active_model_key,
    }


@router.get("/{model_id}/variables")
def list_variables(model_id: str | None = None, db: Session = Depends(get_db)):
    """
    Return the variable names this model predicts.

    ERA5 splits them into atmospheric variables x pressure levels plus surface variables.
    Ocean state has no level axis -- each feature carries its own depth ("thetao_47m") -- so
    they are reported as surface variables with an empty level list, which is what the
    frontend already does for 2m_temperature and friends. Serving the ERA5 list for an ocean
    model would offer variables it does not predict.
    """
    model_record = _resolve_model_record(db, model_id)
    domain = _model_domain(model_record)
    _check_ready()

    if domain == DOMAIN_OCEAN:
        try:
            manager.ensure_domain(domain)
        except Exception as e:
            raise HTTPException(status_code=503, detail=f"Ocean variables unavailable: {e}")
        # `is_ocean` + `state_vars` are what the right panel keys off to switch to the
        # ocean variable list and its depth-aware labels ("thetao_47m" -> "Temperature
        # (47m)"). `surf_vars` carries the same names so anything reading the ERA5 shape
        # still works -- ocean channels behave like surface variables, having no level.
        state_vars = list(manager.get_current_cache(domain)["state_features"])
        return {
            "is_ocean": True,
            "state_vars": state_vars,
            "atm_vars": [],
            "surf_vars": state_vars,
            "levels": [],
            "attribution_available": _attribution_available(domain),
        }

    return {
        "is_ocean": False,
        "atm_vars": state.era5_cache["atm_vars"],
        "surf_vars": state.era5_cache["surf_vars"],
        "levels": state.era5_cache["levels"],
        "attribution_available": _attribution_available(domain),
    }


@router.get("/{model_id}/cached_timestamps")
def get_cached_timestamps(model_id: str | None = None, db: Session = Depends(get_db)):
    """
    Return all prediction-valid timestamps from every zarr in the local ERA5 cache dir.

    ERA5-only, and empty for every other domain: the cache dir holds GCS-fetched ERA5
    windows. The ocean window is whatever is on disk and is already reported in full by
    /loaded_window, so there is nothing additional to advertise -- and returning ERA5's 2020
    timestamps here would merge them into an October 2024 ocean timeline, marking dates as
    available that the ocean model cannot predict.
    """
    model_record = _resolve_model_record(db, model_id)
    if _model_domain(model_record) != DOMAIN_ERA5:
        return {"timestamps": []}
    if not manager.is_initialized():
        raise HTTPException(status_code=503, detail="ERA5WindowManager not initialized")
    return {"timestamps": manager.get_all_cached_timestamps()}


@router.get("/{model_id}/loaded_window")
def get_loaded_window(model_id: str | None = None, db: Session = Depends(get_db)):
    """Return the active window's range and prediction-valid timestamps, for this model's domain."""
    window = _window_for_model(db, model_id)
    return {
        "range_start": window.range_start,
        "range_end": window.range_end,
        "timestamps": list(window.timestamps),
    }


@router.post("/{model_id}/load_window")
def load_window(body: _LoadWindowRequest, model_id: str | None = None, db: Session = Depends(get_db)):
    """Download (or reuse cached) ERA5 data for the given month band and swap the active window."""
    _resolve_model_record(db, model_id)
    if not manager.is_initialized():
        raise HTTPException(status_code=503, detail="ERA5WindowManager not initialized")
    try:
        result = manager.load_window(body.start, body.end)
    except WindowAlreadyLoadingError:
        raise HTTPException(status_code=409, detail="A window load is already in progress")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return result


@router.get("/{model_id}/timestamps")
def list_prediction_timestamps(model_id: str | None = None, db: Session = Depends(get_db)):
    """Return the valid prediction timestamps from the active window, for this model's domain."""
    timestamps = list(_window_for_model(db, model_id).timestamps)
    return {"timestamps": timestamps, "count": len(timestamps)}


@router.get("/{model_id}/grid")
def get_grid(model_id: str | None = None, db: Session = Depends(get_db)):
    """
    Return the inference grid positions for this model's domain.

    Response: { lat: [...], lon: [...], grid_spacing_deg: float } — one entry per grid node.
    Longitude is normalised to [-180, 180]. Index i pairs with errors[i] and attribution[i]
    from all other Explain mode endpoints.

    MUST follow the model's domain. ERA5 has 29,040 nodes at 1.5 deg, the ocean grid 675,219
    at 0.25 deg, and the frontend places value i at position i -- so serving the ERA5 grid for
    an ocean model paints 29,040 of 675,219 values onto the wrong coordinates and silently
    draws a thin strip near the dateline instead of a global field.

    `grid_spacing_deg` is reported for the same reason the graph endpoint reports it: cell
    size is a property of the grid, and a constant tuned for one is wrong for the other by 6x.
    """
    model_record = _resolve_model_record(db, model_id)
    domain = _model_domain(model_record)

    if domain == DOMAIN_OCEAN:
        try:
            manager.ensure_domain(domain)
        except Exception as e:
            raise HTTPException(status_code=503, detail=f"Ocean grid unavailable: {e}")
        gll = manager.get_current_cache(domain)["grid_lat_lon"]
        return ORJSONResponse(content={
            "lat": gll[:, 0].contiguous().numpy(),
            "lon": gll[:, 1].contiguous().numpy(),
            "grid_spacing_deg": grid_spacing_deg(gll),
        })

    if state.grid is None:
        raise HTTPException(status_code=503, detail="Grid file not found — check data/grid/grid_lat_lon.pt")
    # Returning a Response directly bypasses FastAPI's default jsonable_encoder pass,
    # which does not know how to handle numpy arrays — required for OPT_SERIALIZE_NUMPY
    # passthrough to actually apply instead of erroring or silently falling back.
    return ORJSONResponse(content={**state.grid, "grid_spacing_deg": _era5_grid_spacing()})


@router.get("/{model_id}/prediction_errors")
def predict_errors(
    pred_time: str,
    variable: str = Query("total", description="Variable name or 'total'"),
    z_level: str = Query("total", description="Pressure level (e.g. '500') or 'total'"),
    with_field: bool = Query(False, description="Also include the pred slice (only meaningful for single-component cases 1 and 5)"),
    model_id: str | None = None,
    db: Session = Depends(get_db),
):
    """
    Run one-step inference and return normalised error (RMSE or absolute) per node.

    Query parameters:
      pred_time:  ISO timestamp (e.g. "2020-06-01T12:00")
      variable:   Variable name, "total" (default: "total")
      z_level:    Pressure level as string (e.g. "500") or "total" (default: "total")
                  Ignored for surface variables.
      with_field: If true, also returns the underlying `pred` slice (normalized)
                  so the frontend can show the prediction map. Only populated for
                  single-component cases (1 and 5); aggregated cases return
                  `pred=null` because a per-node "average prediction across levels"
                  has no physical meaning.

                  The matching `truth` slice is deliberately NOT bundled here. It is
                  a third of the payload and nothing in the frontend reads it -- the
                  error map is served by `errors` and the prediction map by `pred`.
                  `/prediction_field` still returns it for callers that want to
                  recompute `|pred - truth|` themselves.

    Response:
      with_field=false (default, backwards compatible):
        list[float] of length N_grid = 29,040 — error per node.
      with_field=true:
        {
          "errors":         list[float],  # length N_grid, same as default response
          "pred":           list[float] | null,  # length N_grid (cases 1, 5) else null
          "component_idx":  int | null,
        }

    Cases:
      1. variable=<specific atm_var>, z_level=<specific hPa>
         → |truth - pred| per node (absolute error, no averaging)
      2. variable=<specific atm_var>, z_level="total"
         → √(mean((truth - pred)² over all levels)) per node
      3. variable="total", z_level=<specific hPa>
         → √(mean((truth - pred)² over all variables at that level)) per node
      4. variable="total", z_level="total"
         → √(mean((truth - pred)² over all variables+levels)) per node
      5. variable=<surface_var>, z_level=<ignored>
         → |truth - pred| per node (surface has no levels)
    """
    resolved_model_id, model, domain, era5_cache = get_explain_context(db, model_id)
    if not manager.is_in_window(pred_time, domain):
        raise HTTPException(
            status_code=404,
            detail=f"pred_time '{pred_time}' is outside the active '{domain}' window",
        )
    try:
        errors = compute_prediction_errors(
            model=model,
            era5_cache=era5_cache,
            pred_time=pred_time,
            variable=variable,
            z_level=z_level,
            model_cache_key=resolved_model_id,
            device=_device_for(domain),
        )
        if not with_field:
            # See get_grid above: explicit Response bypasses jsonable_encoder so the
            # numpy array reaches orjson's OPT_SERIALIZE_NUMPY passthrough untouched.
            return ORJSONResponse(content=errors)

        # Single-component cases only — aggregated cases (2, 3, 4) have no meaningful
        # single pred/truth slice to attach.
        if era5_cache.get("_ocean"):
            # The ocean cache has no surf_vars/atm_vars keys at all: its features are flat,
            # with depth carried in the name, so there is no level axis to disambiguate and
            # any named feature is already a single component. Reading the ERA5 keys here
            # raised KeyError, which `except ValueError` below does not catch — so it escaped
            # as a 500 on every with_field=true request, before CORS headers were attached.
            is_single_component = variable in era5_cache["state_features"]
        else:
            is_single_component = (
                variable in era5_cache["surf_vars"]
                or (variable in era5_cache["atm_vars"] and z_level not in (None, "total"))
            )
        if is_single_component:
            field = get_prediction_field(
                model=model,
                era5_cache=era5_cache,
                pred_time=pred_time,
                variable=variable,
                z_level=z_level,
                model_cache_key=resolved_model_id,
                # Must match the model's own device, as the errors call above does. DEVICE is
                # the ERA5 device; using it for an ocean model puts the inputs somewhere the
                # loaded module is not.
                device=_device_for(domain),
            )
            # field["truth"] is computed but not forwarded -- see the with_field note
            # in the docstring. Dropping it here rather than teaching
            # get_prediction_field to skip it keeps /prediction_field's contract intact;
            # the discarded work is one column copy, well under a millisecond.
            return ORJSONResponse(content={
                "errors":        errors,
                "pred":          field["pred"],
                "component_idx": field["component_idx"],
            })
        return ORJSONResponse(content={
            "errors":        errors,
            "pred":          None,
            "component_idx": None,
        })
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/{model_id}/prediction_errors/range")
def predict_errors_range(pred_time: str, model_id: str | None = None, db: Session = Depends(get_db)):
    """
    Compute the four colormap scale maxes for a given prediction timestep.

    One inference call (served from cache if already computed), four tensor reductions.
    The frontend fetches this once per pred_time and caches it locally; the colormap
    scale is held fixed when the user switches variables or levels within the same
    aggregation mode.

    Response:
      {
        "single_component": float,   # max |pred−truth| over all 83 components × nodes
        "variable_total":   float,   # max per-variable RMSE-over-levels, over atm_vars × nodes
        "total_by_level":   float,   # max per-level RMSE-over-atm-vars, over levels × nodes
        "global_total":     float,   # max per-node RMSE over all 83 components
      }
    """
    resolved_model_id, model, domain, era5_cache = get_explain_context(db, model_id)
    try:
        return compute_error_range(
            model=model,
            era5_cache=era5_cache,
            pred_time=pred_time,
            model_cache_key=resolved_model_id,
            device=_device_for(domain),
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/{model_id}/normalization")
def get_normalization(model_id: str | None = None, db: Session = Depends(get_db)):
    """Return per-component normalization stats + per-feature physical colorbar ranges.

    Meant to be fetched once on app load and cached client-side. The frontend uses
    `mean`/`std` to denormalize any `pred`/`truth` array returned by
    `/prediction_field`. `physical_scales` gives a stable [min, max] per feature
    across the loaded ERA5 window, so the colorbar doesn't rescale as the user
    scrubs the timeline.

    Response:
      {
        "mean": float[d_state],                   # 83 entries — one per stacked component
        "std":  float[d_state],
        "physical_scales": { "<key>": [min, max] },  # key is "var@level" or "var" (surface)
      }
    """
    _, _, domain, era5_cache = get_explain_context(db, model_id)
    return {
        "domain":          domain,
        "mean":            era5_cache["data_mean"].detach().cpu().numpy().reshape(-1).tolist(),
        "std":             era5_cache["data_std"].detach().cpu().numpy().reshape(-1).tolist(),
        "physical_scales": compute_physical_scales(era5_cache),
    }


@router.get("/{model_id}/prediction_field")
def get_prediction_field_route(
    pred_time: str,
    variable: str,
    z_level: str | None = Query(None, description="Pressure level (e.g. '500'); omit for surface vars"),
    model_id: str | None = None,
    db: Session = Depends(get_db),
):
    """Return raw `pred` + `truth` slices for one (variable, level) in normalized space.

    Frontend denormalizes locally with the (mean, std) from `/normalization`,
    computes `|pred - truth|` for error display, or shows pred / truth directly.

    Inference is reused via `run_inference_cached`, so calling this for many
    (variable, level) at the same pred_time costs zero extra forward passes.

    Response:
      {
        "pred":          float[N_grid],   # 29040, normalized
        "truth":         float[N_grid],   # 29040, normalized
        "component_idx": int,             # column index into d_state (debug aid)
      }
    """
    resolved_model_id, model, domain, era5_cache = get_explain_context(db, model_id)
    if not manager.is_in_window(pred_time, domain):
        raise HTTPException(
            status_code=404,
            detail=f"pred_time '{pred_time}' is outside the active '{domain}' window",
        )
    try:
        field = get_prediction_field(
            model=model,
            era5_cache=era5_cache,
            pred_time=pred_time,
            variable=variable,
            z_level=z_level,
            model_cache_key=resolved_model_id,
            device=_device_for(domain),
        )
        return ORJSONResponse(content=field)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/{model_id}/prediction_errors/timeline")
def get_errors_timeline(model_id: str, db: Session = Depends(get_db)):
    """
    Return the precomputed per-timestep error series for the timeline bar.

    Looks up the model by DB model_id, then loads
    <model_dir>/<model_stem>_timeline_errors.npy. Results are cached after first load.

    Response: { range_start, range_end, timestamps: [...ISO], mean_error: [...float],
                peak_error, error_concentration, covered_timestamps, stale, month_bands }

    peak_error and error_concentration are null for artifacts written before they
    existed; the frontend disables their chips and falls back to mean_error rather
    than blanking the chart. `rmse` is kept as an alias of mean_error for one release
    in case anything else still reads it.

    The timeline is a precomputed artifact and the loaded data window is not; nothing keeps
    them in step. Re-download a different window and the file still describes the old dates,
    the chart renders happily, and every scrub 404s against a window that does not contain
    them. So the two are compared here and the overlap is reported rather than assumed --
    `covered_timestamps` is the subset that is actually scrubbable, and `stale` is True when
    the file and the window are disjoint, which means the artifact needs regenerating.
    """
    model_record = _resolve_model_record(db, model_id)
    domain = _model_domain(model_record)
    cache_key = str(model_record.model_id)

    if cache_key not in state.timelines:
        model_pt_path = Path(model_record.model_path)
        timeline_path = resolve_timeline_path(model_pt_path)
        try:
            state.timelines[cache_key] = load_timeline(timeline_path)
        except FileNotFoundError as e:
            raise HTTPException(status_code=503, detail=str(e))

    timeline = state.timelines[cache_key]
    stamps = [str(np.datetime64(t, "s")) for t in timeline["timestamps"]]

    # Intersect against the window this model's domain actually has loaded. Building the
    # domain would be wasteful for a chart, so an unbuilt one reports no coverage rather
    # than paying to find out -- the frontend refetches once the window is up.
    covered: list[str] = []
    if manager.is_initialized(domain):
        window = set(manager.get_current_window(domain).timestamps)
        covered = [s for s in stamps if s in window]
    stale = bool(stamps) and not covered and manager.is_initialized(domain)
    if stale:
        logger.warning(
            "[timeline] '%s' covers %s..%s but the loaded '%s' window shares none of it — "
            "the precomputed file is for a different dataset and needs regenerating.",
            model_record.name, stamps[0], stamps[-1], domain,
        )

    return {
        "range_start": str(np.datetime64(timeline["range_start"], "s")),
        "range_end": str(np.datetime64(timeline["range_end"], "s")),
        "timestamps": stamps,
        "mean_error": timeline["mean_error"],
        "peak_error": timeline["peak_error"],
        "error_concentration": timeline["error_concentration"],
        # Deprecated alias of mean_error, kept for one release.
        "rmse": timeline["mean_error"],
        # Which of the above can actually be scrubbed to, and whether the artifact is stale.
        "covered_timestamps": covered,
        "stale": stale,
        # Derived from the timeline actually being served, not from manager state. The bands
        # describe this series, and taking them from the manager would attach ERA5's 2020
        # bands to an October 2024 ocean series -- every band would miss and the frontend
        # would silently drop it (ExplainTimeline.tsx guards on indexOf < 0). Equivalent to
        # the old behaviour for ERA5, whose manager bands come from this same timeline.
        # Derived from `stamps`, NOT from timeline["timestamps"]. The frontend locates a
        # band with timestamps.indexOf(band.start) and silently drops it on a miss
        # (ExplainTimeline.tsx guards on indexOf < 0), so the bands must be built from the
        # exact strings served above. The raw artifact timestamps carry nanosecond precision
        # ("2020-01-01T06:00:00.000000000") while `stamps` are normalised to seconds, so
        # deriving from the raw list dropped every ERA5 band. The window manager always
        # normalised first (era5_window_manager.py:108); this is what "equivalent to the old
        # behaviour for ERA5" was meant to mean. Ocean was unaffected only because
        # _run_ocean already writes second-precision timestamps.
        "month_bands": [
            {"label": b.label, "start": b.start, "end": b.end, "count": b.count}
            for b in derive_month_bands(stamps)
        ],
    }


@router.get("/{model_id}/prediction_errors/timeline/components")
def get_errors_timeline_components(model_id: str, db: Session = Depends(get_db)):
    """
    Per-timestep top-3 peak components, for marking them in the right panel.

    Served separately from the timeline itself because it is only needed once a user
    looks at the Peak error series, and it is the one part of the artifact that scales
    with d_state rather than being three floats.

    Response: { timestamps, peak_top3: [[i, j, k], ...], column_names: [...] }

    peak_top3 holds indices into column_names; -1 pads a domain with fewer than three
    components. Names follow the domain's own layout -- "vertical_velocity@150" for an
    ERA5 atmospheric column, a bare name for an ERA5 surface variable, and a fully
    qualified "thetao_47m" for the ocean, whose channels carry their depth and have no
    separate level axis. Splitting on "@" is therefore the only decoding needed, and it
    yields no level for exactly the columns that have none.

    404s when the artifact predates peak_top3, rather than returning empty arrays that
    the caller would have to tell apart from "no peaks".
    """
    model_record = _resolve_model_record(db, model_id)
    cache_key = str(model_record.model_id)

    if cache_key not in state.timelines:
        model_pt_path = Path(model_record.model_path)
        timeline_path = resolve_timeline_path(model_pt_path)
        try:
            state.timelines[cache_key] = load_timeline(timeline_path)
        except FileNotFoundError as e:
            raise HTTPException(status_code=503, detail=str(e))

    timeline = state.timelines[cache_key]
    if timeline["peak_top3"] is None or timeline["column_names"] is None:
        raise HTTPException(
            status_code=404,
            detail=(
                f"'{model_record.name}' has no peak component data. Its timeline artifact "
                "predates peak_top3 — re-run scripts/precompute_timeline.py for this model."
            ),
        )

    return {
        "timestamps": [str(np.datetime64(t, "s")) for t in timeline["timestamps"]],
        "peak_top3": timeline["peak_top3"],
        "column_names": timeline["column_names"],
    }
