"use client";

import "leaflet/dist/leaflet.css";
import "./GNNExplorer.css";
import React, { useCallback, useEffect, useRef, useState, type ChangeEvent } from "react";
import { NODE_GRID, NODE_MESH, EDGE_DECODER, EDGE_MESH, MINIMAP_ACCENT } from '../../lib/colors';
import { ONBOARD_STEPS, EXPLORE_STEPS, INSPECT_STEPS, EXPLAIN_STEPS } from '../../lib/tourSteps';
import { UPLOADS_ENABLED } from '../../lib/config';
import { StackedSidebar } from "./LeftPanel";
import ExplainDrawer from "./ExplainDrawer";
import ExplainLeftPanel from "./ExplainLeftPanel";
import ExplainRightPanel from "./ExplainRightPanel";
import ExplainMap from "./ExplainMap";
import ExplainTimeline from "./ExplainTimeline";
import TourOverlay from "./TourOverlay";
import { useTours } from "./useTours";
import { useExplainMode } from "./useExplainMode";
import L from "leaflet";
import { DEFAULT_EXPLAIN_MODEL_ID, GRAPH_ID, MAP_TYPES } from "../../lib/explorerConstants";
import { maxOfArray } from "../../lib/stats";
import type { ExplainModelRecord, GNNExplorerProps, GraphRecord, LoadedWindow, NodeType, SubgraphKey } from "../../types/explorer";
import { rt } from "../../explorer/runtime";
import { getEl, loadLenPlotCookie, setLoading, setLoadingText, showToast } from "../../explorer/dom";
import { ExST, decodeExplainState, isSurfaceVar } from "../../explorer/explainState";
import { fetchGraphCatalog, fetchModelCatalog, reloadActiveGraphData, uploadGraphFolder } from "../../explorer/graphData";
import { bindMapHandlers, bindPanelInteractions, bindUIHandlers, boot, resetState } from "../../explorer/handlers";
import { buildIcons } from "../../explorer/icons";
import { buildViolationHistograms, setViolGraphType, updateLenSliders, updateSrcDegSliders, updateTgtDegSliders } from "../../explorer/inspect";
import { rebuildExplainLayers, renderLayers, resolveMapUrl } from "../../explorer/layers";
import { updateGraphNameDisplay, updateGraphStats, updateInfoPanel } from "../../explorer/statsPanel";
import InspectPanel from "./InspectPanel";
import { inferenceUrl } from "../../api/endpoints";
import { ui } from "../../explorer/bridges";

export default function GNNExplorer({ apiBaseUrl, cartoApiKey: cartoApiKeyProp }: GNNExplorerProps) {
  const uploadInputRef = useRef<HTMLInputElement | null>(null);
  const modelUploadInputRef = useRef<HTMLInputElement | null>(null);

  // ── LeftPanel / StackedSidebar React state ─────────────────────────────────
  const [metaLevels, setMetaLevels] = useState(1);
  const [metaNodeCounts, setMetaNodeCounts] = useState<Record<string, number>>({});
  const [activeInspectSubgraph, setActiveInspectSubgraph] = useState<SubgraphKey>("g2m");
  const [currentAppMode, setCurrentAppMode] = useState<string>("explore");

  const handlePanelStateChange = useCallback(
    (uiSubs: Set<string>, uiNodes: Set<string>) => {
      const apiSubs = new Set<SubgraphKey>();
      for (const key of uiSubs) {
        if (key === "g2m") apiSubs.add("g2m");
        else if (key === "m2g") apiSubs.add("m2g");
        else if (key.startsWith("m2m-")) {
          const i = key.slice(4);
          apiSubs.add(rt.graphMeta.is_hierarchical ? `m2m_${i}` : "m2m");
        } else if (key.startsWith("up-")) {
          apiSubs.add(`mesh_up_${key.slice(3)}`);
        } else if (key.startsWith("dn-")) {
          apiSubs.add(`mesh_down_${key.slice(3)}`);
        }
      }

      // In inspect mode the sidebar is radio — route through setViolGraphType.
      // Always return here so sidebar mode-transition resets (e.g. defaults firing
      // with empty apiSubs) never overwrite ST.activeNodeTypes with stale values.
      if (rt.currentMode === "inspect") {
        if (apiSubs.size > 0) {
          const [firstSub] = apiSubs;
          setViolGraphType(firstSub);
        }
        return;
      }

      const apiNodes = new Set<NodeType>();
      for (const key of uiNodes) {
        if (key === "grid") apiNodes.add("grid");
        else if (key.startsWith("mesh-")) {
          const i = key.slice(5);
          apiNodes.add(rt.graphMeta.is_hierarchical ? `mesh_${i}` : "mesh");
        }
      }
      rt.ST.activeSubgraphs = apiSubs;
      rt.ST.activeNodeTypes = apiNodes;
      rt.ST.showGrid = apiNodes.has("grid");
      rt.ST.showMesh = [...apiNodes].some((k) => k === "mesh" || k.startsWith("mesh_"));
      rt.ST.showG2M = apiSubs.has("g2m");
      rt.ST.showM2M = [...apiSubs].some((k) => k === "m2m" || k.startsWith("m2m_"));
      rt.ST.showM2G = apiSubs.has("m2g");
      rt._savedExploreSubgraphs = new Set(apiSubs);
      rt._savedExploreNodeTypes = new Set(apiNodes);
      renderLayers();
      if (rt.ST.violation) buildViolationHistograms();
    },
    [],
  );

  const [isUploading, setIsUploading] = useState(false);
  const [isSwitchingGraph, setIsSwitchingGraph] = useState(false);
  const [graphOptions, setGraphOptions] = useState<GraphRecord[]>([]);
  const [selectedGraphId, setSelectedGraphId] = useState(GRAPH_ID);
  const [explainModelOptions, setExplainModelOptions] = useState<ExplainModelRecord[]>([]);
  const [selectedExplainModelId, setSelectedExplainModelId] = useState(DEFAULT_EXPLAIN_MODEL_ID);

  // ── Explain mode React state (drives JSX re-renders in F1–F5 sub-components) ──
  const [rightPanelCollapsed, setRightPanelCollapsed] = useState(false);
  const [leftPanelCollapsed, setLeftPanelCollapsed] = useState(false);
  const [explainRightPanelCollapsed, setExplainRightPanelCollapsed] = useState(false);

  const {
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
  } = useExplainMode({ selectedExplainModelId, setSelectedExplainModelId });

  const {
    showIntro,
    introStep,
    setIntroStep,
    spotlightRect,
    dismissIntro,
    showExploreTour,
    exploreTourStep,
    setExploreTourStep,
    exploreSpotlightRect,
    dismissExploreTour,
    openExploreTour,
    showExplainTour,
    explainTourStep,
    setExplainTourStep,
    explainSpotlightRect,
    dismissExplainTour,
    openExplainTour,
    showInspectTour,
    inspectTourStep,
    setInspectTourStep,
    inspectSpotlightRect,
    dismissInspectTour,
    openInspectTour,
  } = useTours({ explainDrawerOpen, explainDrawerHeaderOnly, setExplainDrawerOpen, setExplainDrawerHeaderOnly });

  useEffect(() => {
    const lp = loadLenPlotCookie();
    const binsEl = document.getElementById("len-bins") as HTMLInputElement | null;
    if (binsEl) binsEl.value = String(lp.bins);
  }, []);

  // Sync explain-drawer-open / explain-drawer-header classes on #app so CSS layout rules can react
  useEffect(() => {
    const app = document.getElementById("app");
    if (!app) return;
    const isFullOpen = explainDrawerOpen && !explainDrawerHeaderOnly;
    const isHeaderOnly = explainDrawerOpen && explainDrawerHeaderOnly;
    app.classList.toggle("explain-drawer-open", isFullOpen);
    app.classList.toggle("explain-drawer-header", isHeaderOnly);
  }, [explainDrawerOpen, explainDrawerHeaderOnly]);

  // Recalculate colorbar max when shared colorbar toggle changes.
  // Don't call rebuildExplainLayers() here — ExplainMap's own colorbarMax effect
  // will fire once the new prop propagates and call onRebuildLayers() with the
  // correct currentScaleMax. A direct call here would race against that update.
  useEffect(() => {
    if (explainColorbarErrors && explainColorbarErrors.length > 0) {
      if (explainSharedColorbar) {
        setExplainColorbarMax(explainColorbarBackendMax);
      } else {
        setExplainColorbarMax(maxOfArray(explainColorbarErrors));
      }
    }
  }, [explainSharedColorbar, explainColorbarErrors, explainColorbarBackendMax, setExplainColorbarMax]);

  rt.API = apiBaseUrl.replace(/\/+$/, "") || "http://localhost:8080";
  rt.cartoApiKey = cartoApiKeyProp?.trim() ?? "";

  const formatGraphLastModified = (graph: GraphRecord): string => {
    const stamp = graph.updated_at ?? graph.created_at;
    if (!stamp) return "n/a";
    const parsed = new Date(stamp);
    if (Number.isNaN(parsed.getTime())) return "n/a";
    return new Intl.DateTimeFormat("en-CH", {
      year: "numeric",
      month: "2-digit",
      day: "2-digit",
      hour: "2-digit",
      minute: "2-digit",
    }).format(parsed);
  };

  const refreshGraphOptions = async (preferredGraphId?: string): Promise<string | null> => {
    const graphs = await fetchGraphCatalog();
    rt.graphCatalog = graphs;
    setGraphOptions(graphs);
    if (!graphs.length) return null;

    const preferred = preferredGraphId ?? rt.activeGraphId;
    const hasPreferred = graphs.some((g) => g.graph_id === preferred);
    const target = hasPreferred ? preferred : graphs[0].graph_id;
    rt.activeGraphId = target;
    setSelectedGraphId(target);
    updateGraphNameDisplay();
    return target;
  };

  const refreshExplainModelOptions = async (preferredModelId?: string): Promise<string | null> => {
    const models = await fetchModelCatalog();
    setExplainModelOptions(models);
    if (!models.length) return null;

    const preferred = preferredModelId ?? rt.activeExplainModelId;
    const hasPreferred = models.some((m) => m.model_id === preferred);
    const target = hasPreferred ? preferred : models[0].model_id;
    rt.activeExplainModelId = target;
    setSelectedExplainModelId(target);
    return target;
  };



  useEffect(() => {
    if (!UPLOADS_ENABLED) return;
    if (!uploadInputRef.current) return;
    // Try to enable folder selection with webkitdirectory for better neural-lam UX
    // On browsers/OS without folder picker support, falls back to file selection
    uploadInputRef.current.setAttribute("webkitdirectory", "");
    uploadInputRef.current.setAttribute("directory", "");
    uploadInputRef.current.setAttribute("multiple", "");
  }, []);

  // ── On mount: fetch the active loaded window from the manager ────────────────
  // Populates availableTimestamps immediately (seed zarr is always ready at startup).
  // On 503 (manager init failed), retries every 5s up to 6 times then shows a banner.
  useEffect(() => {
    let cancelled = false;
    const run = async () => {
      for (let attempt = 0; attempt < 6; attempt++) {
        if (cancelled) return;
        try {
          const r = await fetch(inferenceUrl(rt.API, rt.activeExplainModelId, "loaded_window"));
          if (cancelled) return;
          if (r.ok) {
            const data: LoadedWindow = await r.json();
            if (cancelled) return;
            const s = new Set(data.timestamps);
            ExST.availableTimestamps = s;
            setExplainAvailableTimestamps(s);
            // Seed allDownloadedTimestamps with the active window, then merge all local-cache zarrs
            const accumulated = new Set(data.timestamps);
            try {
              const rc = await fetch(inferenceUrl(rt.API, rt.activeExplainModelId, "cached_timestamps"));
              if (!cancelled && rc.ok) {
                const cd: { timestamps: string[] } = await rc.json();
                cd.timestamps.forEach(t => accumulated.add(t));
              }
            } catch { /* non-fatal */ }
            if (!cancelled) setAllDownloadedTimestamps(accumulated);
            if (!ExST.t && data.timestamps.length > 0) {
              ExST.t = data.timestamps[0];
              setExplainT(ExST.t);
            }
            return;
          } else if (r.status === 503) {
            if (attempt < 5) {
              await new Promise<void>(res => setTimeout(res, 5000));
            } else {
              if (!cancelled) setEra5InitError(true);
            }
          } else {
            if (!cancelled) setEra5InitError(true);
            return;
          }
        } catch {
          if (!cancelled) setEra5InitError(true);
          return;
        }
      }
    };
    void run();
    return () => { cancelled = true; };
  }, [setAllDownloadedTimestamps, setEra5InitError, setExplainAvailableTimestamps, setExplainT]);

  const openUploadPicker = (): void => {
    if (!UPLOADS_ENABLED) { window.alert("Graph uploads are disabled by configuration."); return; }
    if (isUploading || isSwitchingGraph) return;
    uploadInputRef.current?.click();
  };

  const handleUploadChange = async (event: ChangeEvent<HTMLInputElement>): Promise<void> => {
    if (!UPLOADS_ENABLED) { event.currentTarget.value = ""; return; }
    const selectedFiles = Array.from(event.currentTarget.files ?? []);
    event.currentTarget.value = "";
    if (!selectedFiles.length || isUploading || isSwitchingGraph) return;

    setIsUploading(true);
    try {
      const created = await uploadGraphFolder(selectedFiles);
      await refreshGraphOptions(created.graph_id);
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      setLoadingText("Upload failed");
      setLoading(false);
      window.alert(`Unable to upload graph: ${message}`);
    } finally {
      setIsUploading(false);
      setLoading(false);
      setLoadingText("Loading...");
    }
  };

  const handleGraphSelectChange = async (event: ChangeEvent<HTMLSelectElement>): Promise<void> => {
    const nextGraphId = event.currentTarget.value;
    if (!nextGraphId || nextGraphId === rt.activeGraphId || isUploading || isSwitchingGraph) return;

    const previousGraphId = rt.activeGraphId;
    setSelectedGraphId(nextGraphId);
    setIsSwitchingGraph(true);
    setLoadingText("Loading...");
    setLoading(true);

    try {
      rt.activeGraphId = nextGraphId;
      updateGraphNameDisplay();
      await reloadActiveGraphData();
    } catch (err) {
      rt.activeGraphId = previousGraphId;
      setSelectedGraphId(previousGraphId);
      updateGraphNameDisplay();
      const message = err instanceof Error ? err.message : String(err);
      // reloadActiveGraphData clears the previous graph's tensors before it fetches, so simply
      // restoring the id would leave the picker pointing at a graph whose data is no longer on
      // screen. Reload it. A second failure means the previous graph is unservable too; report
      // the original failure and leave the map empty rather than looping.
      try {
        await reloadActiveGraphData();
      } catch (restoreErr) {
        console.warn("Unable to restore the previous graph after a failed switch:", restoreErr);
      }
      window.alert(`Unable to switch graph: ${message}`);
    } finally {
      setIsSwitchingGraph(false);
      setLoading(false);
      setLoadingText("Loading...");
    }
  };

  useEffect(() => {
    resetState();
    buildIcons();

    const mapEl = getEl<HTMLDivElement>("map");
    const miniMapEl = getEl<HTMLDivElement>("minimap-map");

    rt.leafMap = L.map(mapEl, { center: [20, 0], zoom: 4, minZoom: 1, maxZoom: 8, maxBounds: [[-85.05, -100000], [85.05, 100000]], maxBoundsViscosity: 1.0, zoomControl: false, attributionControl: true });
    rt.activeTileLayer = L.tileLayer(resolveMapUrl(MAP_TYPES.map.url), { attribution: MAP_TYPES.map.attr, ...MAP_TYPES.map.opts }).addTo(rt.leafMap);
    document.getElementById("zoom-in-btn")?.addEventListener("click", () => rt.leafMap.zoomIn());
    document.getElementById("zoom-out-btn")?.addEventListener("click", () => rt.leafMap.zoomOut());

    // Keep minZoom in sync with container height so the world edges never
    // leave the viewport (no white margins at max zoom-out).
    let mapMinZoomActive = true;
    const updateMapMinZoom = (): void => {
      if (!mapMinZoomActive) return;
      const h = mapEl.clientHeight;
      if (h === 0) return;
      const minZ = Math.log2(h / 256);
      rt.leafMap.setMinZoom(minZ);
      if (rt.leafMap.getZoom() < minZ) rt.leafMap.setZoom(minZ, { animate: false });
    };
    const mapSizeObserver = new ResizeObserver(updateMapMinZoom);
    mapSizeObserver.observe(mapEl);
    updateMapMinZoom();

    rt.miniMap = L.map(miniMapEl, {
      center: [0, 0],
      zoom: 0,
      minZoom: 0,
      maxZoom: 0,
      zoomControl: false,
      attributionControl: false,
      dragging: false,
      touchZoom: false,
      scrollWheelZoom: false,
      doubleClickZoom: false,
      boxZoom: false,
      keyboard: false,
    });
    rt.activeMiniTileLayer = L.tileLayer(resolveMapUrl(MAP_TYPES.map.url), { ...MAP_TYPES.map.opts }).addTo(rt.miniMap);
    const rectStyle = { color: MINIMAP_ACCENT, weight: 2, fillColor: MINIMAP_ACCENT, fillOpacity: 0.12, interactive: false };
    rt.viewRect = L.rectangle([[0, 0], [0, 0]], rectStyle).addTo(rt.miniMap);
    rt.viewRectWrap = L.rectangle([[0, 0], [0, 0]], rectStyle).addTo(rt.miniMap);

    rt.deckCanvas = document.createElement("canvas");
    rt.deckCanvas.style.cssText = "position:absolute;top:0;left:0;pointer-events:none;z-index:500;";
    getEl<HTMLDivElement>("map-wrap").appendChild(rt.deckCanvas);

    updateGraphStats();
    updateSrcDegSliders(false);
    updateTgtDegSliders(false);
    updateLenSliders(false);
    updateInfoPanel();

    // Give the engine its way into React state (see explorer/bridges.ts).
    Object.assign(ui, {
      setMetaLevels,
      setMetaNodeCounts,
      setActiveInspectSubgraph,
      setCurrentAppMode,
      setCoastline: setExplainCoastlineGeoJson,
      setDrawerOpen: setExplainDrawerOpen,
      setDrawerHeaderOnly: setExplainDrawerHeaderOnly,
      loadExplainModel: loadExplainModelRuntime,
      openExplainTour,
      openInspectTour,
    });

    const offUI = bindUIHandlers();
    const offMap = bindMapHandlers();
    const offPanels = bindPanelInteractions();

    // ── URL restore on mount ───────────────────────────────
    const urlParams = new URLSearchParams(window.location.search);
    if (urlParams.get("mode") === "explain") {
      const decoded = decodeExplainState(urlParams);
      // Apply decoded state to ExST
      ExST.t = decoded.t;
      ExST.v1 = decoded.v1;
      ExST.z1 = decoded.z1;
      ExST.node = decoded.node;
      ExST.compareMode = decoded.compareMode;
      ExST.pA_v2 = decoded.pA_v2;
      ExST.pA_z2 = decoded.pA_z2;
      ExST.pB_v2 = decoded.pB_v2;
      ExST.pB_z2 = decoded.pB_z2;
      ExST.z2Locked = decoded.z2Locked;
      ExST.method = decoded.method;
      ExST.drawerHeaderOnly = decoded.drawerHeaderOnly;
      // Mirror to React state so controlled components render correctly
      setExplainV1(decoded.v1);
      setExplainZ1(decoded.z1);
      setExplainNode(decoded.node);
      setExplainCompareMode(decoded.compareMode);
      setExplainMethod(decoded.method);
      setExplainT(decoded.t);
      if (decoded.pA_v2) { setExplainPAV2(decoded.pA_v2); setExplainPAZ2(decoded.pA_z2); }
      if (decoded.pB_v2) { setExplainPBV2(decoded.pB_v2); setExplainPBZ2(decoded.pB_z2); }
      setExplainZ2Locked(decoded.z2Locked);
      if (decoded.drawerHeaderOnly) setExplainDrawerHeaderOnly(true);
      // Restore z1 memory for the decoded variable
      if (!isSurfaceVar(decoded.v1) && decoded.z1 !== null) {
        ExST.z1MemoryByVar[decoded.v1] = decoded.z1;
      }
      if (decoded.hadInvalidParams) {
        showToast("Some URL parameters were invalid and have been reset to defaults.", true);
      }
      rt._setAppMode?.("explain");
    }

    rt.leafMap.whenReady(() => {
      setTimeout(() => {
        void (async () => {
          try {
            await refreshGraphOptions(rt.activeGraphId);
            await refreshExplainModelOptions(rt.activeExplainModelId);
          } catch (err) {
            const message = err instanceof Error ? err.message : String(err);
            console.warn("Unable to load graph/model catalog:", message);
          }
          try {
            await boot();
          } catch (err) {
            // fetchGraphMeta now throws when the selected graph cannot be served. On startup
            // there is no previous selection to fall back to, so surface it and leave the map
            // empty — silently swallowing it is the blank-map failure this guard exists for.
            const message = err instanceof Error ? err.message : String(err);
            console.warn("Unable to load the initial graph:", message);
            showToast(`Unable to load graph: ${message}`);
          }
        })();
      }, 200);
    });

    return () => {
      ui.loadExplainModel = undefined;
      offUI();
      offMap();
      offPanels();
      mapMinZoomActive = false;
      mapSizeObserver.disconnect();
      if (rt.deckInstance) {
        rt.deckInstance.finalize();
        rt.deckInstance = null;
      }
      if (rt.leafMap) rt.leafMap.remove();
      if (rt.miniMap) rt.miniMap.remove();
      if (rt.deckCanvas && rt.deckCanvas.parentNode) rt.deckCanvas.parentNode.removeChild(rt.deckCanvas);
    };
    // Mount-only, as before the Explain logic moved into useExplainMode: the setters it uses are
    // stable, and loadExplainModelRuntime is captured once and handed to the engine (ui bridge).
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [openExplainTour, openInspectTour]);

  return (
    <div id="app">
      {/* Full-screen map */}
      <div id="map-wrap">
        <div id="map" />
        <div id="minimap-container">
          <div id="map-type-switcher">
            <button className="mt-btn active" data-type="map" type="button" title="Street map">
              <span className="mt-preview mt-preview-map" />
              <span className="mt-label">Map</span>
            </button>
            <button className="mt-btn" data-type="satellite" type="button" title="Satellite imagery">
              <span className="mt-preview mt-preview-sat" />
              <span className="mt-label">Satellite</span>
            </button>
            <button className="mt-btn" data-type="terrain" type="button" title="Terrain map">
              <span className="mt-preview mt-preview-terrain" />
              <span className="mt-label">Terrain</span>
            </button>
          </div>
          <div id="minimap-clip">
            <div id="minimap-map" />
          </div>
          <div id="zoom-ctrl">
            <button className="zoom-btn" id="zoom-in-btn" type="button" title="Zoom in">+</button>
            <button className="zoom-btn" id="zoom-out-btn" type="button" title="Zoom out">−</button>
          </div>
        </div>

        <div id="tip">
          <div className="tip-title" id="tip-title" />
          <div id="tip-body" />
        </div>

        {/* Colorbar — position:absolute within #map-wrap; hidden outside explain mode via CSS */}
        <ExplainMap
          v1={explainV1}
          z1={explainZ1}
          t={explainT}
          grid={explainGrid}
          apiBaseUrl={rt.API}
          modelId={selectedExplainModelId}
          availableTimestamps={explainAvailableTimestamps}
          refetchTrigger={explainRefetchTrigger}
          logScale={explainLogScale}
          colorbarMax={explainColorbarMax}
          displayMode={explainDisplayMode}
          normStats={explainNormStats}
          onRebuildLayers={rebuildExplainLayers}
          onColorbarUpdate={(errors, max, phase, min) => {
            setExplainColorbarErrors(errors);
            // Store the backend max (shared scale) always
            setExplainColorbarBackendMax(max);
            // In prediction mode, the [min, max] is the physical range — use as-is so
            // the colorbar matches what's painted on the map. In error mode keep the
            // existing per-variable vs shared logic.
            if (explainDisplayMode === "prediction") {
              setExplainColorbarMin(min ?? 0);
              setExplainColorbarMax(max);
            } else {
              setExplainColorbarMin(0);
              const displayMax = explainSharedColorbar ? max : (errors && errors.length > 0 ? maxOfArray(errors) : max);
              setExplainColorbarMax(displayMax);
            }
            setExplainColorbarPhase(phase);
            // Clear pending model-switch spinner once backend reports ready
            if (phase === "ready") setExplainSwitchPending(false);
          }}
        />
        {currentAppMode === "explain" && explainColorbarPhase === "skeleton" && (
          <div className="heatmap-loading-overlay">
            <div className="ex-spinner ex-spinner--sm" />
            <span className="heatmap-loading-label">Heatmap is loading…</span>
          </div>
        )}
      </div>

      {/* Explain mode timeline bar */}
      <div id="explain-timeline">
        {era5InitError ? (
          <div style={{ padding: "8px 12px", border: "1px solid var(--border)", color: "var(--text-muted)", fontSize: 11 }}>
            ERA5 data unavailable — restart the server.
          </div>
        ) : (
          <ExplainTimeline
            key={explainTimelineData ? `${explainTimelineData.range_start}|${explainTimelineData.range_end}|${explainTimelineData.timestamps.length}` : "loading"}
            timelineData={explainTimelineData}
            availableTimestamps={explainAvailableTimestamps}
            currentT={explainT}
            onTimestepChange={handleExplainTChange}
            monthBands={explainTimelineData?.month_bands ?? []}
            downloadedBandStarts={downloadedBandStarts}
            allDownloadedTimestamps={allDownloadedTimestamps}
            windowLoading={windowLoading}
            loadingBand={loadingBand}
            onBandClick={handleBandClick}
          />
        )}
      </div>

      {/* Top-center mode nav */}
      <div id="mode-nav">
        <button className="mode-tab active" id="mode-explore" type="button" title="Browse and filter graph structure">Explore</button>
        <div className="mode-nav-sep" />
        <button className="mode-tab" id="mode-inspect" type="button" title="Check degree and edge-length violations">Inspect</button>
        <div className="mode-nav-sep" />
        <button className="mode-tab" id="mode-explain" type="button" title="Analyse prediction errors and input attributions">Explain</button>
      </div>

      {/* Left floating panel */}
      <div
        id="panel-left"
        className={[
          (isSwitchingGraph || explainModelSwitching || explainSwitchPending || explainColorbarPhase === "skeleton" || explainAttrLoadingA || explainAttrLoadingB) ? "loading-dim" : "",
          leftPanelCollapsed ? "panel--collapsed" : "",
        ].filter(Boolean).join(" ")}
        onClick={explainDrawerOpen && !explainDrawerHeaderOnly ? handleExplainHide : undefined}
        title={explainDrawerOpen && !explainDrawerHeaderOnly ? "Click to collapse attribution drawer" : undefined}
      >
        <button
          className="panel-edge-tab"
          type="button"
          title={leftPanelCollapsed ? "Expand panel" : "Collapse panel"}
          onClick={(e) => { e.stopPropagation(); setLeftPanelCollapsed((v) => !v); }}
        >
          <span className={`chevron${leftPanelCollapsed ? " chevron--right" : " chevron--left"}`}>{"<"}</span>
        </button>
        <div className="panel-header" id="panel-left-header">
          <div className="panel-header-top">
            <div className="logo">
              <span className="logo-icon">
                <svg width="20" height="20" viewBox="0 0 20 20" fill="none" aria-hidden="true">
                  <line x1="10" y1="2"  x2="18" y2="7"  stroke={EDGE_MESH} strokeWidth="1.1" strokeLinecap="round"/>
                  <line x1="18" y1="7"  x2="18" y2="13" stroke={EDGE_MESH} strokeWidth="1.1" strokeLinecap="round"/>
                  <line x1="18" y1="13" x2="10" y2="18" stroke={EDGE_MESH} strokeWidth="1.1" strokeLinecap="round"/>
                  <line x1="10" y1="18" x2="2"  y2="13" stroke={EDGE_MESH} strokeWidth="1.1" strokeLinecap="round"/>
                  <line x1="2"  y1="13" x2="2"  y2="7"  stroke={EDGE_MESH} strokeWidth="1.1" strokeLinecap="round"/>
                  <line x1="2"  y1="7"  x2="10" y2="2"  stroke={EDGE_MESH} strokeWidth="1.1" strokeLinecap="round"/>
                  <line x1="10" y1="10" x2="10" y2="2"  stroke={EDGE_DECODER} strokeWidth="1.1" strokeLinecap="round"/>
                  <line x1="10" y1="10" x2="18" y2="7"  stroke={EDGE_DECODER} strokeWidth="1.1" strokeLinecap="round"/>
                  <line x1="10" y1="10" x2="18" y2="13" stroke={EDGE_DECODER} strokeWidth="1.1" strokeLinecap="round"/>
                  <line x1="10" y1="10" x2="10" y2="18" stroke={EDGE_DECODER} strokeWidth="1.1" strokeLinecap="round"/>
                  <line x1="10" y1="10" x2="2"  y2="13" stroke={EDGE_DECODER} strokeWidth="1.1" strokeLinecap="round"/>
                  <line x1="10" y1="10" x2="2"  y2="7"  stroke={EDGE_DECODER} strokeWidth="1.1" strokeLinecap="round"/>
                  <circle cx="10" cy="2"  r="2" fill={NODE_MESH}/>
                  <circle cx="18" cy="7"  r="2" fill={NODE_MESH}/>
                  <circle cx="18" cy="13" r="2" fill={NODE_MESH}/>
                  <circle cx="10" cy="18" r="2" fill={NODE_MESH}/>
                  <circle cx="2"  cy="13" r="2" fill={NODE_MESH}/>
                  <circle cx="2"  cy="7"  r="2" fill={NODE_MESH}/>
                  <circle cx="10" cy="10" r="2.2" fill={NODE_GRID}/>
                </svg>
              </span>
              <span className="logo-text">
                <span className="logo-title"><span className="mesh-col">V.I.E.W.</span></span>
              </span>
              <span id="loading-badge" className={(isSwitchingGraph || explainModelSwitching || explainSwitchPending || explainColorbarPhase === "skeleton" || explainAttrLoadingA || explainAttrLoadingB) ? "active" : ""} />
            </div>
            <div className="theme-switcher" id="theme-switcher">
              <span id="theme-buttons" style={{ display: "contents" }}>
                <button className="theme-btn" data-theme="light" type="button" title="Light mode">☀</button>
                <button className="theme-btn active" data-theme="auto" type="button" title="Follow system">◑</button>
                <button className="theme-btn" data-theme="dark" type="button" title="Dark mode">☾</button>
              </span>
              <button className="theme-btn help-btn" id="explain-help-btn" type="button" title="Explain mode guide" style={{ display: "none" }} onClick={openExplainTour}>?</button>
              <button className="theme-btn help-btn" id="inspect-help-btn" type="button" title="Inspect mode guide" style={{ display: "none" }} onClick={openInspectTour}>?</button>
              <button className="theme-btn help-btn" id="help-btn" type="button" title="Explore mode guide" onClick={openExploreTour}>?</button>
            </div>
          </div>
          <div className="logo-sub"><strong>V</strong>isual <strong>I</strong>nspection and <strong>E</strong>xplanation of graph <strong>W</strong>eather models</div>
        </div>

        <div className="sb-sec" id="upload-sec">
          {UPLOADS_ENABLED ? (
            <>
              <div className="h-upload-row">
                <button className="upload-btn" type="button" title="Upload a graph file (.npz)" onClick={openUploadPicker} disabled={isUploading || isSwitchingGraph}>
                  {isUploading ? "Uploading…" : "Upload GNN"}
                </button>
                <input
                  ref={uploadInputRef}
                  className="upload-input"
                  type="file"
                  multiple
                  onChange={handleUploadChange}
                  aria-label="Upload a graph folder"
                />
                <select
                  className="graph-select"
                  value={graphOptions.length === 0 ? "" : selectedGraphId}
                  onChange={(event) => { void handleGraphSelectChange(event); }}
                  disabled={isUploading || isSwitchingGraph || graphOptions.length === 0}
                  aria-label="Select graph"
                >
                  {graphOptions.length === 0 ? (
                    <option value="">No graphs</option>
                  ) : (
                    graphOptions.map((graph) => {
                      const isPreset = graph.folder_path.startsWith("/usr/data/graphs/");
                      const label = isPreset ? graph.name : `${graph.name} | ${graph.graph_id} | ${formatGraphLastModified(graph)}`;
                      return (
                        <option key={graph.graph_id} value={graph.graph_id}>{label}</option>
                      );
                    })
                  )}
                </select>
              </div>
              <div className="graph-name-row" id="graph-name-display" />
              <div className="h-meta">
                <span><strong id="hdr-node-count">–</strong> nodes &nbsp;·&nbsp; <strong id="hdr-edge-count">–</strong> edges</span>
              </div>
            </>
          ) : (
            <>
              <div className="h-upload-row">
                <button className="upload-btn" type="button" title="Graph uploads disabled" disabled style={{ cursor: "not-allowed" }}>
                  Upload GNN
                </button>
                <select
                  className="graph-select"
                  value={graphOptions.length === 0 ? "" : selectedGraphId}
                  onChange={(event) => { void handleGraphSelectChange(event); }}
                  disabled={isSwitchingGraph || graphOptions.length === 0}
                  aria-label="Select graph"
                >
                  {graphOptions.length === 0 ? (
                    <option value="">No graphs</option>
                  ) : (
                    graphOptions.map((graph) => {
                      const isPreset = graph.folder_path.startsWith("/usr/data/graphs/");
                      const label = isPreset ? graph.name : `${graph.name} | ${graph.graph_id} | ${formatGraphLastModified(graph)}`;
                      return (
                        <option key={graph.graph_id} value={graph.graph_id}>{label}</option>
                      );
                    })
                  )}
                </select>
              </div>
              <div className="graph-name-row" id="graph-name-display" />
              <div className="h-meta">
                <span><strong id="hdr-node-count">–</strong> nodes &nbsp;·&nbsp; <strong id="hdr-edge-count">–</strong> edges</span>
              </div>
            </>
          )}
        </div>

        <div className="sidebar-main" id="panel-legend-sec">
          <StackedSidebar
            L={metaLevels}
            mode={currentAppMode === "inspect" ? "radio" : "check"}
            nodeCounts={metaNodeCounts}
            value={currentAppMode === "inspect" ? activeInspectSubgraph : undefined}
            onStateChange={handlePanelStateChange}
          />
        </div>

        {/* Explain mode left panel — Model section only */}
        <div id="explain-panel-content">
          <ExplainLeftPanel
            modelSwitching={explainModelSwitching}
            models={explainModelOptions}
            selectedModelId={selectedExplainModelId}
            onModelSelect={handleExplainModelSelect}
            onModelUpload={openModelUploadModal}
          />
        </div>

        <div className="resize-handle" id="panel-left-resize" />
      </div>

      {/* Explain mode right panel — Colorbar + Prediction Target + Node readout + Attribution */}
      <div
        id="explain-panel-right"
        className={explainRightPanelCollapsed ? "panel--collapsed" : undefined}
        onClick={!explainRightPanelCollapsed && explainDrawerOpen && !explainDrawerHeaderOnly ? handleExplainHide : undefined}
        title={!explainRightPanelCollapsed && explainDrawerOpen && !explainDrawerHeaderOnly ? "Click to collapse attribution drawer" : undefined}
      >
        <ExplainRightPanel
          peakMarks={explainPeakMarks}
          v1={explainV1}
          z1={explainZ1}
          node={explainNode}
          drawerOpen={explainDrawerOpen}
          errors={explainColorbarErrors}
          colorbarMax={explainColorbarMax}
          colorbarMin={explainColorbarMin}
          colorbarPhase={explainColorbarPhase}
          grid={ExST.grid}
          displayMode={explainDisplayMode}
          onDisplayModeChange={handleExplainDisplayModeChange}
          onV1Change={handleExplainV1Change}
          onZ1Change={handleExplainZ1Change}
          onNodeClear={handleExplainNodeClear}
          onOpenAttribution={handleOpenAttribution}
          onLogScaleChange={(v) => setExplainLogScale(v)}
          sharedColorbar={explainSharedColorbar}
          onSharedColorbarChange={(v) => setExplainSharedColorbar(v)}
          onOpenTour={openExplainTour}
          collapsed={explainRightPanelCollapsed}
          onToggleCollapse={() => setExplainRightPanelCollapsed((v) => !v)}
          oceanVars={explainVariablesMeta?.is_ocean ? explainVariablesMeta.state_vars ?? null : null}
        />
        <div className="resize-handle-left" id="explain-panel-right-resize" />
      </div>

      {/* Right floating panel */}
      <div id="panel-right" className={rightPanelCollapsed ? "panel--collapsed" : undefined}>
        <button
          className="panel-edge-tab"
          id="panel-right-header"
          type="button"
          title={rightPanelCollapsed ? "Expand panel" : "Collapse panel"}
          onClick={() => setRightPanelCollapsed((v) => !v)}
        >
          <span className={`chevron${rightPanelCollapsed ? " chevron--left" : " chevron--right"}`}>{"<"}</span>
        </button>
        <InspectPanel />
        <div className="resize-handle-left" id="panel-right-resize" />
      </div>

      {/* Attribution drawer — always in DOM, slides up/down via CSS transform */}
      <ExplainDrawer
        open={explainDrawerOpen}
        headerOnly={explainDrawerHeaderOnly}
        // Measured from the loaded window rather than assumed: ERA5 steps 6 hourly, the ocean
        // daily, and the drawer labels its two input steps from this.
        stepHours={explainStepHours}
        oceanVars={explainVariablesMeta?.is_ocean ? explainVariablesMeta.state_vars ?? null : null}
        node={explainNode}
        v1={explainV1}
        z1={explainZ1}
        t={explainT}
        grid={explainGrid}
        attributionData={explainAttributionData}
        attributionDataB={explainAttributionDataB}
        loadingA={explainAttrLoadingA}
        loadingB={explainAttrLoadingB}
        errorA={explainAttrErrorA}
        errorB={explainAttrErrorB}
        compareMode={explainCompareMode}
        method={explainMethod}
        pA_v2={explainPAV2}
        pA_z2={explainPAZ2}
        pB_v2={explainPBV2}
        pB_z2={explainPBZ2}
        z2Locked={explainZ2Locked}
        coastlineGeoJson={explainCoastlineGeoJson}
        onHide={handleExplainHide}
        onExpand={handleExplainExpand}
        onCompareModeChange={handleExplainCompareModeChange}
        onMethodChange={handleExplainMethodChange}
        onPAV2Change={handleExplainPAV2Change}
        onPAZ2Change={handleExplainPAZ2Change}
        onPBV2Change={handleExplainPBV2Change}
        onPBZ2Change={handleExplainPBZ2Change}
        onZ2LockChange={handleExplainZ2LockChange}
        onComputeTarget={handleExplainComputeTarget}
        savedConfigs={explainSavedConfigs}
        onSaveConfig={handleExplainSaveConfig}
        onRestoreConfig={handleExplainRestoreConfig}
        onTransitionEnd={handleDrawerTransitionEnd}
        onDrawerResize={() => rt.leafMap.invalidateSize()}
        openRankingSidebar={showExplainTour && EXPLAIN_STEPS[explainTourStep]?.targetId === "ex-ranking-wrap"}
        closeSidebarForTour={showExplainTour && EXPLAIN_STEPS[explainTourStep]?.targetId === "explain-help-btn"}
      />

      {showIntro && (
        <TourOverlay steps={ONBOARD_STEPS} step={introStep} setStep={setIntroStep} spotlightRect={spotlightRect}
          onDismiss={dismissIntro} doneLabel="Start Explore tour" onDone={() => { dismissIntro(); openExploreTour(); }} />
      )}
      {showExplainTour && (
        <TourOverlay steps={EXPLAIN_STEPS} step={explainTourStep} setStep={setExplainTourStep} spotlightRect={explainSpotlightRect}
          onDismiss={dismissExplainTour} doneLabel="Start exploring" onDone={dismissExplainTour} />
      )}
      {showInspectTour && (
        <TourOverlay steps={INSPECT_STEPS} step={inspectTourStep} setStep={setInspectTourStep} spotlightRect={inspectSpotlightRect}
          onDismiss={dismissInspectTour} doneLabel="Done" onDone={dismissInspectTour} />
      )}
      {showExploreTour && (
        <TourOverlay steps={EXPLORE_STEPS} step={exploreTourStep} setStep={setExploreTourStep} spotlightRect={exploreSpotlightRect}
          onDismiss={dismissExploreTour} doneLabel="Start exploring" onDone={dismissExploreTour} />
      )}


      {modelUploadOpen && (
        <div className="intro-modal-wrap" onClick={closeModelUploadModal}>
          <div className="intro-modal model-upload-modal" onClick={(e) => e.stopPropagation()}>
            <div className="intro-title">Upload Model</div>
            <div className="model-upload-field">
              <label className="model-upload-label" htmlFor="model-upload-type">Type</label>
              <select
                id="model-upload-type"
                className="graph-select"
                value={modelUploadDomain}
                onChange={(e) => {
                  setModelUploadDomain(e.target.value as "era5" | "ocean");
                  setModelUploadError(null);
                }}
              >
                <option value="era5">Weather (ERA5)</option>
                <option value="ocean">Ocean (OceanBench)</option>
              </select>
            </div>
            {modelUploadDomain === "ocean" && (
              <p className="ex-total-note">Ocean checkpoints are TorchScript-only (.pt) — SeaCast has no Lightning checkpoint export.</p>
            )}
            <div className="model-upload-field">
              <label className="model-upload-label" htmlFor="model-upload-name">Name</label>
              <input
                id="model-upload-name"
                className="hist-bins-input model-upload-name-input"
                type="text"
                value={modelUploadName}
                onChange={(e) => setModelUploadName(e.target.value)}
                placeholder="Display name"
              />
            </div>
            <div className="model-upload-field">
              <button
                type="button"
                className="upload-btn"
                onClick={() => modelUploadInputRef.current?.click()}
              >
                {modelUploadFile ? modelUploadFile.name : "Choose file…"}
              </button>
              <input
                ref={modelUploadInputRef}
                className="upload-input"
                type="file"
                accept={MODEL_UPLOAD_ACCEPT[modelUploadDomain]}
                onChange={handleModelUploadFileChange}
                aria-label="Select a model checkpoint file"
              />
            </div>
            {modelUploadError && <p className="ex-total-note" style={{ color: "var(--viol-hi)" }}>{modelUploadError}</p>}
            <div className="intro-actions">
              <button className="intro-btn intro-btn-skip" type="button" onClick={closeModelUploadModal} disabled={modelUploadSubmitting}>
                Cancel
              </button>
              <button
                className="intro-btn intro-btn-done"
                type="button"
                onClick={() => { void handleModelUploadSubmit(); }}
                disabled={modelUploadSubmitting || !modelUploadFile}
              >
                {modelUploadSubmitting ? "Uploading…" : "Upload"}
              </button>
            </div>
          </div>
        </div>
      )}

    </div>
  );
}
