"use client";

import React, { useEffect, useMemo, useRef, useState, type ChangeEvent, type Dispatch, type SetStateAction } from "react";
import { GCS_FETCH_ENABLED } from '../../lib/config';
import { buildPanelSourceParams } from "./ExplainDrawer";
import { clearFieldCache } from "./ExplainMap";
import { type MonthBand } from "./ExplainTimeline";
import { buildSavedExplainLabel } from "../../lib/explainFormat";
import { MAX_SAVED_EXPLAIN_CONFIGS, SURF_VARS } from "../../lib/explorerConstants";
import type { AttributionResponse, ComponentPeaks, GridData, LoadedWindow, ModelInfo, SavedExplainConfig, TimelineData, VariablesMeta } from "../../types/explorer";
import { rt } from "../../explorer/runtime";
import { ExST, attrCache, decodePeakMarks, isAttrBCurrent, isAttrCurrent, isSurfaceVar, writeExplainUrl } from "../../explorer/explainState";
import { rebuildExplainLayers } from "../../explorer/layers";
import { attributionsUrl, fetchJsonOrNull, inferenceUrl, modelsUrl } from "../../api/endpoints";
import { ui } from "../../explorer/bridges";

/**
 * Explain mode: its React state, the attribution requests, the model upload dialog, and
 * every handler the Explain panels, timeline and drawer call.
 *
 * ExST (explorer/explainState.ts) stays the authoritative runtime object; the state here
 * mirrors it so the Explain components re-render. Called once by GNNExplorer, at the same
 * point in its hook order as the code it replaced, so effects run in the original order.
 */
type UseExplainModeArgs = {
  selectedExplainModelId: string;
  setSelectedExplainModelId: Dispatch<SetStateAction<string>>;
};

export function useExplainMode({ selectedExplainModelId, setSelectedExplainModelId }: UseExplainModeArgs) {
  // ExST remains the authoritative runtime object; these mirror it for rendering.
  const [explainV1, setExplainV1] = useState<string>(ExST.v1);
  const [explainZ1, setExplainZ1] = useState<string | null>(ExST.z1);
  const [explainNode, setExplainNode] = useState<number | null>(ExST.node);
  const [explainDrawerOpen, setExplainDrawerOpen] = useState<boolean>(ExST.drawerOpen);
  const [explainDrawerHeaderOnly, setExplainDrawerHeaderOnly] = useState<boolean>(ExST.drawerHeaderOnly);
  const [explainCompareMode, setExplainCompareMode] = useState<"timestamps" | "variables">(ExST.compareMode);
  const [explainMethod, setExplainMethod] = useState<"ixg" | "ig">(ExST.method);
  const [explainT, setExplainT] = useState<string>(ExST.t);
  // Setter only: model_info is still fetched and cached on ExST for the URL/debug paths,
  // but the left panel now renders from the /models catalogue instead.
  const [explainModelSwitching, setExplainModelSwitching] = useState<string | null>(null);
  const [explainSwitchPending, setExplainSwitchPending] = useState<boolean>(false);
  const [explainRefetchTrigger, setExplainRefetchTrigger] = useState(0);
  const [explainGrid, setExplainGrid] = useState<GridData | null>(ExST.grid);
  const [explainVariablesMeta, setExplainVariablesMeta] = useState<VariablesMeta | null>(ExST.variablesMeta);

  // ── Model upload modal ──────────────────────────────────────────────────────
  const [modelUploadOpen, setModelUploadOpen] = useState(false);
  const [modelUploadDomain, setModelUploadDomain] = useState<"era5" | "ocean">("era5");
  const [modelUploadName, setModelUploadName] = useState("");
  const [modelUploadFile, setModelUploadFile] = useState<File | null>(null);
  const [modelUploadSubmitting, setModelUploadSubmitting] = useState(false);
  const [modelUploadError, setModelUploadError] = useState<string | null>(null);
  const [explainTimelineData, setExplainTimelineData] = useState<TimelineData | null>(ExST.timelineData);
  const [explainComponentPeaks, setExplainComponentPeaks] = useState<ComponentPeaks | null>(null);

  // Which variables/levels carry the largest component errors at the displayed timestep.
  // Empty when the model's artifact has no peak data, which the panel renders as no marks.
  const explainPeakMarks = useMemo(
    () => decodePeakMarks(explainComponentPeaks, explainT),
    [explainComponentPeaks, explainT],
  );
  const [explainAvailableTimestamps, setExplainAvailableTimestamps] = useState<Set<string> | null>(ExST.availableTimestamps);
  // Median gap between consecutive window timestamps, in hours. Median rather than first-two,
  // so a single irregular step (a gap in the shipped data) cannot skew it. Falls back to the
  // ERA5 cadence when the window is not loaded yet.
  const explainStepHours = React.useMemo(() => {
    const ts = [...(explainAvailableTimestamps ?? [])].sort();
    if (ts.length < 2) return 6;
    const gaps = ts.slice(1).map((t, i) => (Date.parse(t) - Date.parse(ts[i])) / 3_600_000);
    gaps.sort((a, b) => a - b);
    return gaps[Math.floor(gaps.length / 2)] || 6;
  }, [explainAvailableTimestamps]);

  // ── GCS window state ────────────────────────────────────────────────────────
  const [windowLoading, setWindowLoading] = useState(false);
  const [loadingBand, setLoadingBand] = useState<string | null>(null);
  const [era5InitError, setEra5InitError] = useState(false);
  const bandClickAbortRef = useRef<AbortController | null>(null);
  const [downloadedBandStarts, setDownloadedBandStarts] = useState<Set<string>>(new Set());
  const [allDownloadedTimestamps, setAllDownloadedTimestamps] = useState<Set<string>>(new Set());

  // ── Colorbar state — fed by ExplainMap via onColorbarUpdate, consumed by ExplainLeftPanel ──
  // null entries = no data for that node in the selected channel (below the seafloor at that
  // depth), as distinct from a zero error. Consumers must skip them, not coerce to 0.
  const [explainColorbarErrors, setExplainColorbarErrors] = useState<(number | null)[] | null>(null);
  const [explainColorbarMax, setExplainColorbarMax] = useState<number>(0);
  const [explainColorbarMin, setExplainColorbarMin] = useState<number>(0); // pred mode: lower bound; defaults to 0 (error mode)
  const [explainColorbarBackendMax, setExplainColorbarBackendMax] = useState<number>(0); // Store the shared max from backend
  const [explainColorbarPhase, setExplainColorbarPhase] = useState<"skeleton" | "ready">("skeleton");
  const [explainLogScale, setExplainLogScale] = useState(false);
  const [explainSharedColorbar, setExplainSharedColorbar] = useState(false);

  // ── Saved xai configurations — in-memory only, cleared on reload alongside
  // the IG cache. FIFO eviction beyond MAX_SAVED_EXPLAIN_CONFIGS. ─────────────
  const [explainSavedConfigs, setExplainSavedConfigs] = useState<SavedExplainConfig[]>([]);

  // ── Display mode + normalization stats (fetched once for prediction mode) ──
  const [explainDisplayMode, setExplainDisplayMode] = useState<"error" | "prediction">("error");
  type NormalizationStats = {
    mean: number[];
    std: number[];
    physical_scales: Record<string, [number, number]>;
  };
  const [explainNormStats, setExplainNormStats] = useState<NormalizationStats | null>(null);

  // Fetch normalization once on mount. Tiny payload (~few KB) — needed for the
  // Prediction display mode so the frontend can denormalize and pick a fixed
  // physical [min, max] colorbar per (variable, level).
  // Refetched per model, not once on mount: the stats are per-domain (ERA5 has 83
  // components, ocean 27), and the un-prefixed route resolves to the active ERA5 preset.
  useEffect(() => {
    let cancelled = false;
    if (!selectedExplainModelId) return;
    fetch(inferenceUrl(rt.API, selectedExplainModelId, "normalization"))
      .then((r) => (r.ok ? r.json() : Promise.reject(`HTTP ${r.status}`)))
      .then((data: NormalizationStats) => { if (!cancelled) setExplainNormStats(data); })
      .catch((err) => console.warn("[Explain] normalization fetch failed:", err));
    return () => { cancelled = true; };
  }, [selectedExplainModelId]);

  // ── F5: attribution drawer state ────────────────────────────────────────────
  const [explainAttributionData, setExplainAttributionData] = useState<AttributionResponse | null>(null);
  const [explainAttrLoadingA, setExplainAttrLoadingA] = useState(false);
  const [explainAttrLoadingB, setExplainAttrLoadingB] = useState(false);
  const [explainAttrErrorA, setExplainAttrErrorA] = useState<string | null>(null);
  const [explainAttrErrorB, setExplainAttrErrorB] = useState<string | null>(null);
  const [explainCoastlineGeoJson, setExplainCoastlineGeoJson] = useState<unknown>(null);
  const [explainPAV2, setExplainPAV2] = useState<string | null>(null);
  const [explainPAZ2, setExplainPAZ2] = useState<string | null>(null);
  // ── F7: Variables mode Panel B state ───────────────────────────────────────
  const [explainAttributionDataB, setExplainAttributionDataB] = useState<AttributionResponse | null>(null);
  const [explainPBV2, setExplainPBV2] = useState<string | null>(null);
  const [explainPBZ2, setExplainPBZ2] = useState<string | null>(null);
  const [explainZ2Locked, setExplainZ2Locked] = useState<boolean>(false);

  // ── F5/F7: attribution fetch ────────────────────────────────────────────────
  // Helpers that build the shared target params on the URL.
  const _buildAttrBaseUrl = (): URL => {
    // The model id is part of the path: an ocean target such as "thetao_0m" only resolves
    // against that model's own variable list.
    const url = new URL(attributionsUrl(rt.API, rt.activeExplainModelId));
    url.searchParams.set("pred_time", ExST.t);
    url.searchParams.set("target_node", String(ExST.node!));
    url.searchParams.set("target_variable", ExST.v1);
    if (!isSurfaceVar(ExST.v1) && ExST.z1 !== null) {
      url.searchParams.set("target_level", ExST.z1);
    }
    url.searchParams.set("method", ExST.method);
    return url;
  };

  // Builds the source query-parameter value for a given panel (v2 + z2 pair).
  const _buildPanelSource = (v2: string | null, z2: string | null): string => {
    const v = v2 ?? ExST.v1;
    const z = z2 ?? ExST.z1;
    return isSurfaceVar(v) ? v : `${v}@${z}`;
  };

  // Fires Panel A (and also Panel B loading in Timestamps mode — one shared response).
  // Callers must have already written ExST.pA_v2/pA_z2 before calling.
  // Returns a Promise that resolves once the fetch chain settles, so callers can
  // chain a follow-up request (e.g. fireAttrB) — useful for serializing same-target
  // requests so they hit the backend cache instead of duplicating compute.
  // The backend decides whether attribution is affordable for the active model and reports it
  // as `attribution_available` on /variables — an ocean pass is a 9-30 GB backward pass, which
  // a deployment without the memory (or without CUDA, where an over-allocation is catchable)
  // cannot absorb. Asking the backend rather than hardcoding it means a workstation with room
  // to spare gets the feature, and a constrained deployment turns it off with an env var,
  // without a frontend change either way.
  const OCEAN_ATTR_DISABLED_MSG =
    "Attribution is unavailable for this model on the current deployment: one pass needs far more memory than is available here. It is enabled automatically where the backend has the capacity.";
  const attrBlocked = (): boolean => ExST.variablesMeta?.attribution_available === false;

  const fireAttrA = (): Promise<void> => {
    if (ExST.node === null || !ExST.t) return Promise.resolve();
    if (ExST.v1 === "total" || ExST.z1 === "sum") return Promise.resolve();
    if (attrBlocked()) {
      setExplainAttrLoadingA(false);
      setExplainAttrErrorA(OCEAN_ATTR_DISABLED_MSG);
      if (ExST.compareMode === "timestamps") {
        setExplainAttrLoadingB(false);
        setExplainAttrErrorB(OCEAN_ATTR_DISABLED_MSG);
      }
      return Promise.resolve();
    }

    rt.attributionAbortA?.abort();
    rt.attributionAbortA = null;
    setExplainAttrLoadingA(true);
    setExplainAttrErrorA(null);
    if (ExST.compareMode === "timestamps") {
      // Both panels share one fetch
      rt.attributionAbortB?.abort();
      rt.attributionAbortB = null;
      setExplainAttrLoadingB(true);
      setExplainAttrErrorB(null);
    }

    const v2 = ExST.pA_v2 ?? ExST.v1;
    const z2 = isSurfaceVar(v2) ? null : (ExST.pA_z2 ?? ExST.z1 ?? "50");
    // Canonical source string used for dedup comparison (never sent to API directly).
    const sourceParam = isSurfaceVar(v2) ? v2 : `${v2}@${z2}`;

    // Snapshot critical state so .then() can detect stale responses.
    const snapNode     = ExST.node;
    const snapT        = ExST.t;
    const snapMethod   = ExST.method;
    const snapMode     = ExST.compareMode;
    // Capture Panel B source for dedup: if B still uses the same source as A when
    // A resolves, reuse A's response for B instead of waiting on a duplicate request.
    const snapPBSource = _buildPanelSource(ExST.pB_v2, ExST.pB_z2);

    const url = _buildAttrBaseUrl();
    // When z2 = "sum", appends 13 repeated source= params (one per pressure level).
    buildPanelSourceParams(url, v2, z2);

    const ctrl = new AbortController();
    rt.attributionAbortA = ctrl;
    if (ExST.compareMode === "timestamps") rt.attributionAbortB = ctrl;

    console.log(`[attr A] FIRED ${snapMethod} target=${ExST.v1}${ExST.z1 && ExST.z1 !== "sum" ? "@" + ExST.z1 : ""} src=${sourceParam}`);
    const tStart = performance.now();
    // Serve from the front-end LRU when this exact request (URL) was fetched
    // before; otherwise fetch and populate the cache. The rest of the chain
    // (staleness guards, Panel B dedup, loading state) is identical either way.
    const urlStrA = url.toString();
    const cachedA = attrCache.get(urlStrA);
    const acquireA: Promise<AttributionResponse> = cachedA
      ? Promise.resolve(cachedA)
      : fetch(urlStrA, { signal: ctrl.signal }).then(async (r) => {
          if (!r.ok) throw new Error(`HTTP ${r.status}`);
          const buf = await r.arrayBuffer();
          const data = JSON.parse(new TextDecoder().decode(buf)) as AttributionResponse;
          attrCache.set(urlStrA, data);
          console.log(
            `[attr A] ${snapMethod} ${(performance.now() - tStart).toFixed(0)}ms ` +
            `cache=${data.cache_status ?? "?"} ` +
            `bytes=${buf.byteLength} ` +
            `target=${ExST.v1}${ExST.z1 && ExST.z1 !== "sum" ? "@" + ExST.z1 : ""} ` +
            `src=${sourceParam} ` +
            `keys=${Object.keys(data.attributions_prev).join(",")}`,
          );
          return data;
        });
    if (cachedA) console.log(`[attr A] front-cache hit src=${sourceParam}`);
    return acquireA
      .then((data) => {
        // Discard if node, timestep, or method changed while the request was in-flight.
        // Clear loading if no newer fetch took over (otherwise the spinner sticks forever).
        if (ExST.node !== snapNode || ExST.t !== snapT || ExST.method !== snapMethod) {
          if (rt.attributionAbortA === ctrl) { setExplainAttrLoadingA(false); setExplainAttrLoadingB(false); }
          return;
        }
        ExST.attributionData = data;
        setExplainAttributionData(data);
        setExplainAttrLoadingA(false);
        if (snapMode === "timestamps") {
          setExplainAttrLoadingB(false);
        } else if (snapMode === "variables") {
          // Dedup: if Panel B source hasn't changed and still equals Panel A source,
          // reuse this response — no second IG computation needed.
          if (_buildPanelSource(ExST.pB_v2, ExST.pB_z2) === snapPBSource && snapPBSource === sourceParam) {
            ExST.attributionDataB = data;
            setExplainAttributionDataB(data);
            setExplainAttrLoadingB(false);
          }
        }
      })
      .catch((err: unknown) => {
        if (err instanceof Error && err.name === "AbortError") return;
        if (ExST.node !== snapNode || ExST.t !== snapT || ExST.method !== snapMethod) {
          if (rt.attributionAbortA === ctrl) { setExplainAttrLoadingA(false); setExplainAttrLoadingB(false); }
          return;
        }
        const msg = err instanceof Error ? err.message : "Attribution failed";
        setExplainAttrLoadingA(false);
        setExplainAttrErrorA(msg);
        if (snapMode === "timestamps") { setExplainAttrLoadingB(false); setExplainAttrErrorB(msg); }
      });
  };

  // Fires Panel B independently (Variables mode only).
  // Callers must have already written ExST.pB_v2/pB_z2 before calling.
  const fireAttrB = (): void => {
    if (ExST.node === null || !ExST.t) return;
    if (ExST.v1 === "total" || ExST.z1 === "sum") return;
    if (attrBlocked()) {
      setExplainAttrLoadingB(false);
      setExplainAttrErrorB(OCEAN_ATTR_DISABLED_MSG);
      return;
    }

    rt.attributionAbortB?.abort();
    rt.attributionAbortB = null;
    setExplainAttrLoadingB(true);
    setExplainAttrErrorB(null);

    const v2 = ExST.pB_v2 ?? ExST.v1;
    const z2 = isSurfaceVar(v2) ? null : (ExST.pB_z2 ?? ExST.z1 ?? "50");
    const sourceParam = isSurfaceVar(v2) ? v2 : `${v2}@${z2}`;

    // Snapshot critical state so .then() can detect stale responses.
    const snapNode   = ExST.node;
    const snapT      = ExST.t;
    const snapMethod = ExST.method;
    const snapMode   = ExST.compareMode;

    const url = _buildAttrBaseUrl();
    // When z2 = "sum", appends 13 repeated source= params (one per pressure level).
    buildPanelSourceParams(url, v2, z2);

    const ctrl = new AbortController();
    rt.attributionAbortB = ctrl;

    console.log(`[attr B] FIRED ${snapMethod} target=${ExST.v1}${ExST.z1 && ExST.z1 !== "sum" ? "@" + ExST.z1 : ""} src=${sourceParam}`);
    const tStart = performance.now();
    const urlStrB = url.toString();
    const cachedB = attrCache.get(urlStrB);
    const acquireB: Promise<AttributionResponse> = cachedB
      ? Promise.resolve(cachedB)
      : fetch(urlStrB, { signal: ctrl.signal }).then(async (r) => {
          if (!r.ok) throw new Error(`HTTP ${r.status}`);
          const buf = await r.arrayBuffer();
          const data = JSON.parse(new TextDecoder().decode(buf)) as AttributionResponse;
          attrCache.set(urlStrB, data);
          console.log(
            `[attr B] ${snapMethod} ${(performance.now() - tStart).toFixed(0)}ms ` +
            `cache=${data.cache_status ?? "?"} ` +
            `bytes=${buf.byteLength} ` +
            `target=${ExST.v1}${ExST.z1 && ExST.z1 !== "sum" ? "@" + ExST.z1 : ""} ` +
            `src=${sourceParam} ` +
            `keys=${Object.keys(data.attributions_prev).join(",")}`,
          );
          return data;
        });
    if (cachedB) console.log(`[attr B] front-cache hit src=${sourceParam}`);
    acquireB
      .then((data) => {
        // Discard if node, timestep, method, or compare mode changed while in-flight.
        // Clear loading if no newer fetch took over (otherwise the spinner sticks forever).
        if (ExST.node !== snapNode || ExST.t !== snapT || ExST.method !== snapMethod || ExST.compareMode !== snapMode) {
          if (rt.attributionAbortB === ctrl) setExplainAttrLoadingB(false);
          return;
        }
        ExST.attributionDataB = data;
        setExplainAttributionDataB(data);
        setExplainAttrLoadingB(false);
      })
      .catch((err: unknown) => {
        if (err instanceof Error && err.name === "AbortError") return;
        if (ExST.node !== snapNode || ExST.t !== snapT || ExST.method !== snapMethod || ExST.compareMode !== snapMode) {
          if (rt.attributionAbortB === ctrl) setExplainAttrLoadingB(false);
          return;
        }
        const msg = err instanceof Error ? err.message : "Attribution failed";
        setExplainAttrLoadingB(false);
        setExplainAttrErrorB(msg);
      });
  };

  // Fires the appropriate fetches for the current compareMode.
  // In Variables mode deduplicates when Panel A and Panel B use the same source:
  // a single request fires and its response is reused for both panels.
  const fireAttributionFetch = (): void => {
    if (ExST.compareMode === "variables") {
      const pASource = _buildPanelSource(ExST.pA_v2, ExST.pA_z2);
      const pBSource = _buildPanelSource(ExST.pB_v2, ExST.pB_z2);
      if (pASource === pBSource) {
        // Same source: abort any stale Panel B request, put Panel B into loading,
        // and let fireAttrA's .then() copy its response to Panel B.
        rt.attributionAbortB?.abort();
        rt.attributionAbortB = null;
        setExplainAttrLoadingB(true);
        setExplainAttrErrorB(null);
        fireAttrA();
      } else {
        // Different sources, but same backend cache key (target). Serialize A → B so
        // B hits the cache instead of duplicating the cold compute. Panel B's spinner
        // still appears immediately; only its fetch is deferred until A's response lands.
        setExplainAttrLoadingB(true);
        setExplainAttrErrorB(null);
        rt.attributionAbortB?.abort();
        rt.attributionAbortB = null;
        fireAttrA().then(() => fireAttrB());
      }
    } else {
      fireAttrA(); // timestamps mode: fireAttrA handles both panels
    }
  };

  // ── Model upload ─────────────────────────────────────────────────────────────
  // Ocean checkpoints ship as TorchScript exports only (SeaCast has no Lightning
  // checkpoint variant); weather models may be either. Mirrors
  // routes/model.py:ALLOWED_EXTENSIONS_BY_TYPE — keep both in sync.
  // Ocean checkpoints ship as TorchScript only; ERA5 models may also be Lightning
  // checkpoints. Mirrors ALLOWED_EXTENSIONS_BY_DOMAIN in routes/model.py.
  const MODEL_UPLOAD_ACCEPT: Record<"era5" | "ocean", string> = {
    era5: ".pt,.ckpt",
    ocean: ".pt",
  };

  const openModelUploadModal = (): void => {
    setModelUploadDomain("era5");
    setModelUploadName("");
    setModelUploadFile(null);
    setModelUploadError(null);
    setModelUploadOpen(true);
  };

  const closeModelUploadModal = (): void => {
    if (modelUploadSubmitting) return;
    setModelUploadOpen(false);
  };

  const handleModelUploadFileChange = (event: ChangeEvent<HTMLInputElement>): void => {
    const file = event.currentTarget.files?.[0] ?? null;
    setModelUploadFile(file);
    if (file && !modelUploadName) {
      setModelUploadName(file.name.replace(/\.(pt|ckpt)$/i, ""));
    }
  };

  const handleModelUploadSubmit = async (): Promise<void> => {
    if (!modelUploadFile) {
      setModelUploadError("Choose a checkpoint file to upload.");
      return;
    }
    const suffix = modelUploadFile.name.toLowerCase().slice(modelUploadFile.name.lastIndexOf("."));
    const allowed = MODEL_UPLOAD_ACCEPT[modelUploadDomain].split(",");
    if (!allowed.includes(suffix)) {
      setModelUploadError(
        modelUploadDomain === "ocean"
          ? "Ocean checkpoints are TorchScript-only — select a .pt file."
          : `Weather checkpoints must be one of ${allowed.join(", ")}.`
      );
      return;
    }
    setModelUploadSubmitting(true);
    setModelUploadError(null);
    try {
      const formData = new FormData();
      formData.append("name", modelUploadName || modelUploadFile.name);
      formData.append("domain", modelUploadDomain);
      formData.append("file", modelUploadFile, modelUploadFile.name);
      const response = await fetch(modelsUrl(rt.API), { method: "POST", body: formData });
      if (!response.ok) {
        const detail = await response.json().catch(() => null);
        throw new Error(detail?.detail ?? `Upload failed: ${response.status}`);
      }
      setModelUploadOpen(false);
      // The preset dropdown only lists the fixed presets above, not the DB model
      // catalog — the upload is registered and loadable by model_id, but isn't
      // auto-added to that selector yet.
      window.alert(
        `Model "${modelUploadName || modelUploadFile.name}" uploaded and registered. ` +
        "It isn't in the preset dropdown yet — switch to it by model_id, or wire it into " +
        "the catalog dropdown."
      );
    } catch (err) {
      setModelUploadError(err instanceof Error ? err.message : "Upload failed.");
    } finally {
      setModelUploadSubmitting(false);
    }
  };

  // ── Model selection ────────────────────────────────────────────────────────

  // Selects by DB model_id rather than by preset key. POST /inference/switch_model only
  // accepts the two ERA5 preset keys and would reject any ocean model, and the endpoints it
  // sets up are resolved without a model_id, which the backend short-circuits to the ERA5
  // domain. Every /inference/{model_id}/... route resolves the model's own domain, cache and
  // device, so going through model_id is what makes non-ERA5 models work at all.
  const handleExplainModelSelect = (modelId: string): void => {
    if (explainModelSwitching || !modelId) return;
    if (modelId === rt.activeExplainModelId) return;
    setExplainModelSwitching(modelId);
    setExplainSwitchPending(true);
    ExST.timelineData = null;
    setExplainTimelineData(null);
    setExplainComponentPeaks(null);

    // Invalidate the front-end caches: their keys (field: (t,v1,z1); attr: request URL)
    // don't encode the model, so entries from the previous model would otherwise be served
    // for the new one.
    clearFieldCache();
    attrCache.clear();

    void loadExplainModelRuntime(modelId)
      .then(() => {
        // Reset the target. The variable set is per-domain — ERA5 has atmospheric variables
        // across pressure levels, the ocean 27 flat features — so a selection carried across
        // a switch can name something the new model does not predict, and the drawer's node
        // index refers to a grid that may no longer exist.
        const isOcean = !!ExST.variablesMeta?.is_ocean;
        ExST.v1 = "total";
        setExplainV1("total");
        ExST.z1 = isOcean ? null : "sum";
        setExplainZ1(ExST.z1);
        ExST.node = null;
        setExplainNode(null);
        ExST.drawerOpen = false;
        setExplainDrawerOpen(false);
        writeExplainUrl();
        // Trigger ExplainMap to re-fetch prediction_errors and range for the new model.
        setExplainRefetchTrigger((n) => n + 1);
        if (ExST.drawerOpen && ExST.node !== null) {
          fireAttrA();
          if (ExST.compareMode === "variables") fireAttrB();
        }
      })
      .catch((err) => { console.error("[model switch]", err); })
      .finally(() => { setExplainModelSwitching(null); });
  };

  // ── Display mode toggle (Error ↔ Prediction) ──────────────────────────────
  // Switching to Prediction redirects v1 from "total" → first atm var, and z1 from
  // "sum" → "500", because aggregated cases have no physical meaning for predictions.
  const handleExplainDisplayModeChange = (newMode: "error" | "prediction"): void => {
    if (newMode === explainDisplayMode) return;
    setExplainDisplayMode(newMode);
    if (newMode === "prediction") {
      const isOcean = !!ExST.variablesMeta?.is_ocean;
      if (ExST.v1 === "total") {
        const fallbackV1 = isOcean ? (ExST.variablesMeta?.state_vars?.[0] ?? "total") : "temperature";
        ExST.v1 = fallbackV1;
        setExplainV1(fallbackV1);
        if (!isOcean && (ExST.z1 === null || ExST.z1 === "sum")) {
          ExST.z1 = "500";
          setExplainZ1("500");
        }
      } else if (!isOcean && ExST.z1 === "sum") {
        ExST.z1 = "500";
        setExplainZ1("500");
      }
      writeExplainUrl();
    }
  };

  // ── F1: ExplainLeftPanel callbacks ─────────────────────────────────────────

  const handleExplainV1Change = (newV1: string): void => {
    ExST.v1 = newV1;
    setExplainV1(newV1);

    if ((SURF_VARS as readonly string[]).includes(newV1) || ExST.variablesMeta?.is_ocean) {
      // Surface variables (and every ocean state channel — no pressure levels): no z1
      ExST.z1 = null;
      setExplainZ1(null);
    } else if (newV1 === "total") {
      // "total": keep current z1 unchanged
    } else {
      // Atmospheric variable: keep current z1 if set, otherwise default to 500
      if (ExST.z1 === null) {
        ExST.z1 = "500";
        setExplainZ1("500");
      }
    }

    // Auto-close drawer when attribution is now blocked
    if (newV1 === "total" && ExST.drawerOpen) {
      ExST.drawerOpen = false;
      setExplainDrawerOpen(false);
    }
    // Target variable change invalidates the cached attribution. Clear so the
    // drawer mini-maps + ranking sidebar show loading state during refetch instead
    // of briefly displaying the previous variable's attribution.
    ExST.attributionData = null;
    ExST.attributionDataB = null;
    setExplainAttributionData(null);
    setExplainAttributionDataB(null);
    writeExplainUrl();
    // Re-fetch if drawer is still open with a valid target (source follows target)
    if (ExST.drawerOpen && ExST.node !== null) {
      ExST.pA_v2 = ExST.v1;
      ExST.pA_z2 = ExST.z1;
      setExplainPAV2(ExST.v1);
      setExplainPAZ2(ExST.z1);
      fireAttributionFetch();
    }
  };

  const handleExplainZ1Change = (newZ1: string): void => {
    ExST.z1 = newZ1;
    setExplainZ1(newZ1);
    // Auto-close drawer when Σ levels selected
    if (newZ1 === "sum" && ExST.drawerOpen) {
      ExST.drawerOpen = false;
      setExplainDrawerOpen(false);
    }
    // Target level change invalidates the cached attribution. Clear so the
    // ranking sidebar shows loading state during refetch.
    ExST.attributionData = null;
    ExST.attributionDataB = null;
    setExplainAttributionData(null);
    setExplainAttributionDataB(null);
    writeExplainUrl();
    // Re-fetch if drawer is still open with a specific level (source follows target)
    if (ExST.drawerOpen && ExST.node !== null) {
      ExST.pA_v2 = ExST.v1;
      ExST.pA_z2 = ExST.z1;
      setExplainPAV2(ExST.v1);
      setExplainPAZ2(ExST.z1);
      fireAttributionFetch();
    }
  };

  // Combined (v1, z1) target change fired by the drawer's "Compute" button — a
  // single atomic update + single attribution refetch, rather than the two
  // separate fetches that handleExplainV1Change + handleExplainZ1Change would
  // trigger back to back. Only reachable with a specific variable + specific
  // level (the drawer's target selector never offers "total" / "sum").
  const handleExplainComputeTarget = (newV1: string, newZ1: string | null): void => {
    if (newV1 === ExST.v1 && newZ1 === ExST.z1) return;
    ExST.v1 = newV1;
    setExplainV1(newV1);
    ExST.z1 = newZ1;
    setExplainZ1(newZ1);
    ExST.attributionData = null;
    ExST.attributionDataB = null;
    setExplainAttributionData(null);
    setExplainAttributionDataB(null);
    writeExplainUrl();
    // Node selection is unaffected — always refetch against the current
    // (applied) node, never a pending/uncommitted one, so a node change on
    // the main map is never blocked by an in-progress target edit here.
    if (ExST.drawerOpen && ExST.node !== null) {
      ExST.pA_v2 = newV1;
      ExST.pA_z2 = newZ1;
      setExplainPAV2(newV1);
      setExplainPAZ2(newZ1);
      if (ExST.compareMode === "variables") {
        ExST.pB_v2 = newV1;
        ExST.pB_z2 = newZ1;
        setExplainPBV2(newV1);
        setExplainPBZ2(newZ1);
      }
      fireAttributionFetch();
    }
  };

  // "Flag" the current (target v1@z1, node, t) as a saved config chip. In-memory
  // only, FIFO-evicted beyond MAX_SAVED_EXPLAIN_CONFIGS, cleared on reload
  // alongside the IG cache and everything else in ExST.
  const handleExplainSaveConfig = (): void => {
    if (ExST.node === null || ExST.v1 === "total" || ExST.z1 === "sum") return;
    const { v1, z1, node, t } = ExST;
    const label = buildSavedExplainLabel(v1, z1, node, t, explainGrid);
    const id = `${v1}|${z1}|${node}|${t}|${Date.now()}`;
    setExplainSavedConfigs((prev) => {
      const next = [...prev, { id, v1, z1, node, t, label }];
      return next.length > MAX_SAVED_EXPLAIN_CONFIGS
        ? next.slice(next.length - MAX_SAVED_EXPLAIN_CONFIGS)
        : next;
    });
  };

  // Restore a saved config: jumps timestep, target, and node in one shot, then
  // fires a single attribution refetch against the restored state.
  const handleExplainRestoreConfig = (cfg: SavedExplainConfig): void => {
    if (ExST.t !== cfg.t) {
      ExST.t = cfg.t;
      setExplainT(cfg.t);
    }
    ExST.v1 = cfg.v1;
    setExplainV1(cfg.v1);
    ExST.z1 = cfg.z1;
    setExplainZ1(cfg.z1);
    ExST.node = cfg.node;
    setExplainNode(cfg.node);

    ExST.attributionData = null;
    ExST.attributionDataB = null;
    setExplainAttributionData(null);
    setExplainAttributionDataB(null);

    if (!ExST.drawerOpen) {
      ExST.drawerOpen = true;
      setExplainDrawerOpen(true);
    }
    if (ExST.drawerHeaderOnly) {
      ExST.drawerHeaderOnly = false;
      setExplainDrawerHeaderOnly(false);
    }
    ExST.pA_v2 = cfg.v1;
    ExST.pA_z2 = cfg.z1;
    setExplainPAV2(cfg.v1);
    setExplainPAZ2(cfg.z1);
    if (ExST.compareMode === "variables") {
      ExST.pB_v2 = cfg.v1;
      ExST.pB_z2 = cfg.z1;
      setExplainPBV2(cfg.v1);
      setExplainPBZ2(cfg.z1);
    }
    writeExplainUrl();
    rebuildExplainLayers();
    fireAttributionFetch();
  };

  const handleExplainTChange = (newT: string): void => {
    ExST.t = newT;
    setExplainT(newT);
    // Timestep change invalidates the cached attribution (cache key includes pred_time).
    // Clear it so the drawer mini-maps shimmer and the ranking sidebar shows its
    // loading spinner while the new data is fetched, rather than briefly displaying
    // the previous timestep's attribution as if it were current.
    ExST.attributionData = null;
    ExST.attributionDataB = null;
    setExplainAttributionData(null);
    setExplainAttributionDataB(null);
    writeExplainUrl();
    // Re-fetch with new timestep when drawer is open
    if (ExST.drawerOpen && ExST.node !== null) {
      fireAttributionFetch();
    }
  };

  const handleBandClick = (band: MonthBand): void => {
    if (!GCS_FETCH_ENABLED) return;
    // Cancel any in-flight request; navigation intent is always "show me THIS month"
    bandClickAbortRef.current?.abort();
    const ctrl = new AbortController();
    bandClickAbortRef.current = ctrl;
    setWindowLoading(true);
    setLoadingBand(band.start);

    const run = async () => {
      for (let attempt = 0; attempt < 36; attempt++) {
        if (ctrl.signal.aborted) return;
        try {
          const r = await fetch(inferenceUrl(rt.API, rt.activeExplainModelId, "load_window"), {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ start: band.start, end: band.end }),
            signal: ctrl.signal,
          });
          if (ctrl.signal.aborted) return;
          if (r.ok) {
            const data: LoadedWindow = await r.json();
            if (ctrl.signal.aborted) return;
            const s = new Set(data.timestamps);
            ExST.availableTimestamps = s;
            setExplainAvailableTimestamps(s);
            setAllDownloadedTimestamps(prev => { const n = new Set(prev); data.timestamps.forEach(t => n.add(t)); return n; });
            setDownloadedBandStarts(prev => new Set([...prev, band.start]));
            setWindowLoading(false);
            setLoadingBand(null);
            if (data.timestamps.length > 0) {
              handleExplainTChange(data.timestamps[0]);
            }
            return;
          } else if (r.status === 409) {
            // Backend lock held by previous download; retry after 5s
            if (attempt < 35) {
              await new Promise<void>(res => setTimeout(res, 5000));
            } else {
              setWindowLoading(false);
              setLoadingBand(null);
              console.error("load_window: max 409 retries exceeded");
            }
          } else if (r.status === 503) {
            setWindowLoading(false);
            setLoadingBand(null);
            console.error("load_window: manager not initialized (503)");
            return;
          } else if (r.status === 400) {
            setWindowLoading(false);
            setLoadingBand(null);
            console.error("load_window: band start/end not in timeline (400)");
            return;
          } else if (r.status === 404) {
            // Unreachable in normal flow per spec — availableTimestamps guards navigation
            console.warn("load_window: 404, ignoring");
            setWindowLoading(false);
            setLoadingBand(null);
            return;
          } else {
            setWindowLoading(false);
            setLoadingBand(null);
            console.error("load_window: unexpected status", r.status);
            return;
          }
        } catch (err) {
          if (ctrl.signal.aborted) return;
          setWindowLoading(false);
          setLoadingBand(null);
          console.error("load_window: network error", err);
          return;
        }
      }
    };
    void run();
  };

  const handleExplainNodeClear = (): void => {
    ExST.node = null;
    setExplainNode(null);
    // Abort in-flight fetches
    rt.attributionAbortA?.abort();
    rt.attributionAbortA = null;
    rt.attributionAbortB?.abort();
    rt.attributionAbortB = null;
    // Clear attribution state
    ExST.attributionData = null;
    ExST.attributionDataB = null;
    setExplainAttributionData(null);
    setExplainAttributionDataB(null);
    setExplainAttrLoadingA(false);
    setExplainAttrLoadingB(false);
    setExplainAttrErrorA(null);
    setExplainAttrErrorB(null);
    ExST.pA_v2 = null;
    ExST.pA_z2 = null;
    ExST.pB_v2 = null;
    ExST.pB_z2 = null;
    setExplainPAV2(null);
    setExplainPAZ2(null);
    setExplainPBV2(null);
    setExplainPBZ2(null);
    if (ExST.drawerOpen) {
      ExST.drawerOpen = false;
      setExplainDrawerOpen(false);
    }
    writeExplainUrl();
    rebuildExplainLayers();
  };

  const handleOpenAttribution = (): void => {
    if (!ExST.drawerOpen) {
      ExST.drawerOpen = true;
      setExplainDrawerOpen(true);
    }
    if (ExST.drawerHeaderOnly) {
      ExST.drawerHeaderOnly = false;
      setExplainDrawerHeaderOnly(false);
    }
    if (ExST.node === null) return;
    if (!isAttrCurrent()) {
      ExST.pA_v2 = ExST.v1;
      ExST.pA_z2 = ExST.z1;
      setExplainPAV2(ExST.v1);
      setExplainPAZ2(ExST.z1);
      fireAttrA();
    }
    if (ExST.compareMode === "variables" && !isAttrBCurrent()) {
      const initV2 = ExST.pB_v2 ?? ExST.v1;
      const initZ2 = ExST.pB_z2 ?? ExST.z1;
      ExST.pB_v2 = initV2;
      ExST.pB_z2 = initZ2;
      setExplainPBV2(initV2);
      setExplainPBZ2(initZ2);
      fireAttrB();
    }
  };

  const handleExplainNodeClick = (nodeIndex: number): void => {
    ExST.node = nodeIndex;
    setExplainNode(nodeIndex);

    const blocked = ExST.v1 === "total" || ExST.z1 === "sum";
    if (!blocked) {
      // Open drawer on first node click; if already open it will re-fetch in F5
      if (!ExST.drawerOpen) {
        ExST.drawerOpen = true;
        setExplainDrawerOpen(true);
      }
      // Set source defaults to current target, then fire the attribution fetch.
      // fireAttributionFetch handles aborting any in-flight requests.
      ExST.pA_v2 = ExST.v1;
      ExST.pA_z2 = ExST.z1;
      setExplainPAV2(ExST.v1);
      setExplainPAZ2(ExST.z1);
      if (ExST.compareMode === "variables") {
        ExST.pB_v2 = ExST.v1;
        ExST.pB_z2 = ExST.z1;
        setExplainPBV2(ExST.v1);
        setExplainPBZ2(ExST.z1);
      }
      fireAttributionFetch();
    }

    // Rebuild layers so the selection ring moves to the new cell immediately
    rebuildExplainLayers();
    writeExplainUrl();
  };

  // Keep bridge in sync on every render so clickHandler always calls the latest closure
  ui.onExplainNodeClick = handleExplainNodeClick;

  // ── F5: drawer shell handlers ───────────────────────────────────────────────

  const handleExplainHide = (): void => {
    if (ExST.drawerHeaderOnly) {
      // Second press (while header-only): fully close
      ExST.drawerHeaderOnly = false;
      ExST.drawerOpen = false;
      setExplainDrawerHeaderOnly(false);
      setExplainDrawerOpen(false);
    } else {
      // First press: collapse to header-only strip
      ExST.drawerHeaderOnly = true;
      setExplainDrawerHeaderOnly(true);
    }
    writeExplainUrl();
  };

  const handleExplainExpand = (): void => {
    if (!ExST.drawerHeaderOnly) return;
    ExST.drawerHeaderOnly = false;
    setExplainDrawerHeaderOnly(false);
    writeExplainUrl();
  };

  const handleExplainMethodChange = (newMethod: "ixg" | "ig"): void => {
    if (newMethod === ExST.method) return;
    ExST.method = newMethod;
    setExplainMethod(newMethod);
    // Clear both panels' cached responses so the map cells, colorbar, and ranking
    // sidebar don't show stale data from the previous method while the new one computes.
    ExST.attributionData = null;
    ExST.attributionDataB = null;
    setExplainAttributionData(null);
    setExplainAttributionDataB(null);
    writeExplainUrl();
    if (ExST.drawerOpen && ExST.node !== null) {
      fireAttributionFetch();
    }
  };

  const handleExplainCompareModeChange = (newMode: "timestamps" | "variables"): void => {
    if (newMode === ExST.compareMode) return;
    ExST.compareMode = newMode;
    setExplainCompareMode(newMode);
    writeExplainUrl();
    if (!ExST.drawerOpen || ExST.node === null) return;
    if (newMode === "variables") {
      // Default Panel B to same source as Panel A on first entry
      const initV2 = ExST.pA_v2 ?? ExST.v1;
      const initZ2 = ExST.pA_z2 ?? ExST.z1;
      ExST.pB_v2 = initV2;
      ExST.pB_z2 = initZ2;
      setExplainPBV2(initV2);
      setExplainPBZ2(initZ2);
      // Panel B starts with the same source as Panel A. Panel A's cached response
      // already contains that source key — reuse it directly, no second request needed.
      if (ExST.attributionData !== null) {
        ExST.attributionDataB = ExST.attributionData;
        setExplainAttributionDataB(ExST.attributionData);
      } else {
        fireAttrB();
      }
    } else {
      // Back to timestamps — clear stale Panel B data, Panel A re-fetches
      ExST.attributionDataB = null;
      setExplainAttributionDataB(null);
      fireAttrA();
    }
  };

  // ── F7: per-panel source variable handlers ─────────────────────────────────

  const handleExplainPAV2Change = (newV2: string): void => {
    ExST.pA_v2 = newV2;
    ExST.pA_z2 = isSurfaceVar(newV2) ? null : (ExST.pA_z2 ?? ExST.z1 ?? "50");
    setExplainPAV2(newV2);
    setExplainPAZ2(ExST.pA_z2);
    writeExplainUrl();
    if (ExST.drawerOpen && ExST.node !== null) fireAttrA();
  };

  const handleExplainPAZ2Change = (newZ2: string): void => {
    ExST.pA_z2 = newZ2;
    setExplainPAZ2(newZ2);
    if (ExST.z2Locked) {
      ExST.pB_z2 = newZ2;
      setExplainPBZ2(newZ2);
    }
    writeExplainUrl();
    if (ExST.drawerOpen && ExST.node !== null) {
      fireAttrA();
      if (ExST.z2Locked && ExST.compareMode === "variables") fireAttrB();
    }
  };

  const handleExplainPBV2Change = (newV2: string): void => {
    ExST.pB_v2 = newV2;
    ExST.pB_z2 = isSurfaceVar(newV2) ? null : (ExST.pB_z2 ?? ExST.z1 ?? "50");
    setExplainPBV2(newV2);
    setExplainPBZ2(ExST.pB_z2);
    writeExplainUrl();
    if (ExST.drawerOpen && ExST.node !== null) fireAttrB();
  };

  const handleExplainPBZ2Change = (newZ2: string): void => {
    ExST.pB_z2 = newZ2;
    setExplainPBZ2(newZ2);
    if (ExST.z2Locked) {
      ExST.pA_z2 = newZ2;
      setExplainPAZ2(newZ2);
    }
    writeExplainUrl();
    if (ExST.drawerOpen && ExST.node !== null) {
      fireAttrB();
      if (ExST.z2Locked && ExST.compareMode === "variables") fireAttrA();
    }
  };

  const handleExplainZ2LockChange = (locked: boolean): void => {
    ExST.z2Locked = locked;
    setExplainZ2Locked(locked);
    if (locked) {
      // Sync Panel B z2 to Panel A on lock
      const syncZ2 = ExST.pA_z2 ?? ExST.z1;
      if (ExST.pB_z2 !== syncZ2) {
        ExST.pB_z2 = syncZ2;
        setExplainPBZ2(syncZ2);
        writeExplainUrl();
        if (ExST.drawerOpen && ExST.node !== null && ExST.compareMode === "variables") fireAttrB();
        return;
      }
    }
    writeExplainUrl();
  };

  const handleDrawerTransitionEnd = (): void => {
    // Called by ExplainDrawer at its CSS transform transitionend.
    // The main Leaflet map needs invalidateSize after its container height settles.
    rt.leafMap?.invalidateSize();
  };

  const loadExplainModelRuntime = async (modelId: string): Promise<void> => {
    ExST.timelineData = null;
    setExplainTimelineData(null);
    setExplainComponentPeaks(null);
    const [modelInfoRes, variablesRes, gridRes, timelineRes, componentsRes, loadedWindowRes, cachedRes] = await Promise.all([
      fetchJsonOrNull(inferenceUrl(rt.API, modelId, "model_info")),
      fetchJsonOrNull(inferenceUrl(rt.API, modelId, "variables")),
      fetchJsonOrNull(inferenceUrl(rt.API, modelId, "grid")),
      fetchJsonOrNull(inferenceUrl(rt.API, modelId, "prediction_errors/timeline")),
      // 404s for models whose artifact predates peak_top3 — the panel just shows no marks.
      fetchJsonOrNull(inferenceUrl(rt.API, modelId, "prediction_errors/timeline/components")),
      fetchJsonOrNull(inferenceUrl(rt.API, modelId, "loaded_window")),
      fetchJsonOrNull(inferenceUrl(rt.API, modelId, "cached_timestamps")),
    ]);

    const modelInfoData = modelInfoRes as ModelInfo | null;
    const variablesData = variablesRes as VariablesMeta | null;
    const gridData = gridRes as GridData | null;
    const timelineData = timelineRes as TimelineData | null;
    const componentPeaks = componentsRes as ComponentPeaks | null;
    const loadedWindowData = loadedWindowRes as LoadedWindow | null;
    const cachedData = cachedRes as { timestamps?: string[] } | null;

    if (modelInfoData) {
      ExST.modelInfo = modelInfoData;
    }
    if (variablesData) {
      ExST.variablesMeta = variablesData;
      setExplainVariablesMeta(variablesData);
    }
    if (gridData) {
      ExST.grid = gridData;
      setExplainGrid(gridData);
    }
    if (timelineData) {
      ExST.timelineData = timelineData;
      setExplainTimelineData(timelineData);
    }
    setExplainComponentPeaks(componentPeaks);

    // `covered_timestamps` is the same set /loaded_window returns, carried on the timeline
    // response. Falling back to it matters because availability drives which points are
    // clickable: with neither source, ExplainTimeline treats every scored date as available
    // and a click lands outside the window.
    const windowTimestamps =
      loadedWindowData?.timestamps ?? timelineData?.covered_timestamps ?? null;

    if (windowTimestamps) {
      const available = new Set(windowTimestamps);
      ExST.availableTimestamps = available;
      setExplainAvailableTimestamps(available);

      const merged = new Set(windowTimestamps);
      if (cachedData?.timestamps) {
        cachedData.timestamps.forEach((ts) => merged.add(ts));
      }
      setAllDownloadedTimestamps(merged);

      const fallbackT = windowTimestamps[0] ?? "";
      const nextT = (ExST.t && available.has(ExST.t)) ? ExST.t : fallbackT;
      ExST.t = nextT;
      setExplainT(nextT);
    }

    // Publish the model id HERE, in the same tick as the timestamp, so the two always change
    // together. Setting it earlier (when the user clicks) leaves a render where the new
    // model is paired with the previous domain's timestamp, and the fetches 404 against a
    // window that does not contain it -- in whichever direction the switch went.
    rt.activeExplainModelId = modelId;
    setSelectedExplainModelId(modelId);

    ExST.attributionData = null;
    ExST.attributionDataB = null;
    setExplainAttributionData(null);
    setExplainAttributionDataB(null);
    setExplainAttrErrorA(null);
    setExplainAttrErrorB(null);
    setExplainNode(null);
    ExST.node = null;
    rebuildExplainLayers();
  };

  return {
    MODEL_UPLOAD_ACCEPT,
    allDownloadedTimestamps,
    closeModelUploadModal,
    downloadedBandStarts,
    era5InitError,
    explainAttrErrorA,
    explainAttrErrorB,
    explainAttrLoadingA,
    explainAttrLoadingB,
    explainAttributionData,
    explainAttributionDataB,
    explainAvailableTimestamps,
    explainCoastlineGeoJson,
    explainColorbarBackendMax,
    explainColorbarErrors,
    explainColorbarMax,
    explainColorbarMin,
    explainColorbarPhase,
    explainCompareMode,
    explainDisplayMode,
    explainDrawerHeaderOnly,
    explainDrawerOpen,
    explainGrid,
    explainLogScale,
    explainMethod,
    explainModelSwitching,
    explainNode,
    explainNormStats,
    explainPAV2,
    explainPAZ2,
    explainPBV2,
    explainPBZ2,
    explainPeakMarks,
    explainRefetchTrigger,
    explainSavedConfigs,
    explainSharedColorbar,
    explainStepHours,
    explainSwitchPending,
    explainT,
    explainTimelineData,
    explainV1,
    explainVariablesMeta,
    explainZ1,
    explainZ2Locked,
    handleBandClick,
    handleDrawerTransitionEnd,
    handleExplainCompareModeChange,
    handleExplainComputeTarget,
    handleExplainDisplayModeChange,
    handleExplainExpand,
    handleExplainHide,
    handleExplainMethodChange,
    handleExplainModelSelect,
    handleExplainNodeClear,
    handleExplainPAV2Change,
    handleExplainPAZ2Change,
    handleExplainPBV2Change,
    handleExplainPBZ2Change,
    handleExplainRestoreConfig,
    handleExplainSaveConfig,
    handleExplainTChange,
    handleExplainV1Change,
    handleExplainZ1Change,
    handleExplainZ2LockChange,
    handleModelUploadFileChange,
    handleModelUploadSubmit,
    handleOpenAttribution,
    loadExplainModelRuntime,
    loadingBand,
    modelUploadDomain,
    modelUploadError,
    modelUploadFile,
    modelUploadName,
    modelUploadOpen,
    modelUploadSubmitting,
    openModelUploadModal,
    setAllDownloadedTimestamps,
    setEra5InitError,
    setExplainAvailableTimestamps,
    setExplainCoastlineGeoJson,
    setExplainColorbarBackendMax,
    setExplainColorbarErrors,
    setExplainColorbarMax,
    setExplainColorbarMin,
    setExplainColorbarPhase,
    setExplainCompareMode,
    setExplainDrawerHeaderOnly,
    setExplainDrawerOpen,
    setExplainLogScale,
    setExplainMethod,
    setExplainNode,
    setExplainPAV2,
    setExplainPAZ2,
    setExplainPBV2,
    setExplainPBZ2,
    setExplainSharedColorbar,
    setExplainSwitchPending,
    setExplainT,
    setExplainV1,
    setExplainZ1,
    setExplainZ2Locked,
    setModelUploadDomain,
    setModelUploadError,
    setModelUploadName,
    windowLoading,
  };
}
