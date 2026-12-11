import { getEl, saveLenPlotCookie, showNodeTooltip, updatePill } from "./dom";
import { ExST } from "./explainState";
import { bumpCacheEpoch, fetchAndRender, fetchGraphMeta, scheduleFetch } from "./graphData";
import { buildViolationHistograms, setViolGraphType, toggleLenLogScaleX, toggleLenLogScaleY, toggleSrcDegLogScaleX, toggleSrcDegLogScaleY, toggleTgtDegLogScaleX, toggleTgtDegLogScaleY, updateLenSliders, updateSrcDegSliders, updateTgtDegSliders } from "./inspect";
import { clipCoastlineToMercator, initDeck, readLeafletProxyScale, rebuildExplainLayers, renderLayers, resizeDeck, syncDeckView } from "./layers";
import { rt } from "./runtime";
import { updateInfoPanel } from "./statsPanel";
import { applyTheme, setMapType, setThemeMode } from "./theme";
import { GRAPH_ID } from "../lib/explorerConstants";
import { EXPLAIN_COOKIE, INSPECT_COOKIE } from "../lib/tourSteps";
import type { NodeDatum, ThemeMode } from "../types/explorer";
/** Event wiring for the map, the panels and the controls, plus boot and reset. */

import L from "leaflet";
import { ui } from "./bridges";

export const boot = async (): Promise<void> => {
  initDeck();
  syncDeckView();
  await fetchGraphMeta();
  await fetchAndRender();
};

export const bindUIHandlers = (): (() => void) => {
  const listeners: Array<() => void> = [];

  const on = <K extends keyof HTMLElementEventMap>(
    el: HTMLElement,
    type: K,
    fn: (ev: HTMLElementEventMap[K]) => void,
  ): void => {
    const handler = fn as EventListener;
    el.addEventListener(type, handler);
    listeners.push(() => el.removeEventListener(type, handler));
  };

  const setAppMode = (mode: "explore" | "inspect" | "explain") => {
    const wasExplain = rt.currentMode === "explain";
    rt.currentMode = mode;

    // ── mode tab active state ──────────────────────────────
    getEl("mode-explore").classList.toggle("active", mode === "explore");
    getEl("mode-inspect").classList.toggle("active", mode === "inspect");
    getEl("mode-explain").classList.toggle("active", mode === "explain");
    getEl("explain-help-btn").style.display = mode === "explain" ? "" : "none";
    getEl("inspect-help-btn").style.display = mode === "inspect" ? "" : "none";
    getEl("help-btn").style.display = mode === "explore" ? "" : "none";

    // ── mode class on #app (used for per-mode accent colour + explain layout) ──
    const appEl = document.getElementById("app");
    appEl?.classList.toggle("explore", mode === "explore");
    appEl?.classList.toggle("inspect", mode === "inspect");
    appEl?.classList.toggle("explain", mode === "explain");

    if (mode === "inspect") {
      if (!document.cookie.includes(INSPECT_COOKIE)) {
        setTimeout(() => ui.openInspectTour?.(), 400);
      }
    }

    if (mode === "explain") {
      // Save map view for restoration on explain exit (session-only, no cookie)
      if (!wasExplain) {
        rt.savedExploreMapView = { center: rt.leafMap.getCenter(), zoom: rt.leafMap.getZoom() };
        // Show explain tour on first ever visit to explain mode
        if (!document.cookie.includes(EXPLAIN_COOKIE)) {
          setTimeout(() => ui.openExplainTour?.(), 400);
        }
      }
      rt.leafMap.setView([20, 0], 2, { animate: false });
      // Ensure deck canvas matches the (possibly resized) map and viewport matches
      // the new view before layers are built.
      resizeDeck();
      syncDeckView();

      // Fetch coastline once; rebuild explain layers when it arrives
      if (!rt.coastlineFetched) {
        rt.coastlineFetched = true;
        fetch("/geojson/coastline-50m.geojson")
          .then((r) => r.json())
          .then((g: unknown) => { rt.coastlineGeoJsonClipped = clipCoastlineToMercator(g); ui.setCoastline?.(rt.coastlineGeoJsonClipped); rebuildExplainLayers(); })
          .catch(() => console.log("[Explain] coastline GeoJSON missing — continuing without"));
      }

      // Reset drawer on explain re-entry from another mode
      if (!wasExplain) {
        ExST.drawerOpen = false;
        ui.setDrawerOpen?.(false);
      }

      // Leaving GNN view: freeze violation state so re-entry restores correctly
      rt.ST.selected = null;
      updateInfoPanel();
      rebuildExplainLayers();

      // Fire startup fetches on first Explain entry
      if (!rt.explainInitialized) {
        rt.explainInitialized = true;
        void ui.loadExplainModel?.(rt.activeExplainModelId).catch(() => {});
      }
    } else {
      // Returning to GNN view
      if (wasExplain) {
        document.getElementById("app")?.classList.remove("explain-drawer-open", "explain-drawer-header");
        // Close drawer and clear header-only state on mode exit (R3.3)
        ExST.drawerOpen = false;
        ExST.drawerHeaderOnly = false;
        ui.setDrawerOpen?.(false);
        ui.setDrawerHeaderOnly?.(false);
        // Restore map view saved on explain entry
        if (rt.savedExploreMapView) {
          rt.leafMap.setView(rt.savedExploreMapView.center, rt.savedExploreMapView.zoom, { animate: false });
          rt.savedExploreMapView = null;
        }
        // Reset animation flag in case a zoom was in progress when mode switched
        rt.isZoomAnimating = false;
        if (rt.zoomRafId) { cancelAnimationFrame(rt.zoomRafId); rt.zoomRafId = 0; }
        rt.deckCanvas.style.transform = "";
        rt.deckCanvas.style.transformOrigin = "";
        // Force layout refresh so map wrapping and tile positions reset correctly
        rt.leafMap.invalidateSize();
        resizeDeck();
        syncDeckView();
        history.replaceState(null, "", window.location.pathname);
        rt.ST.violation = mode === "inspect";
        getEl("pnl-graph").style.display = rt.ST.violation ? "none" : "block";
        getEl("pnl-viol").style.display = rt.ST.violation ? "block" : "none";
        if (rt.ST.violation) {
          const validKeys = new Set(rt.graphMeta.subgraphs.map((s) => s.key));
          if (!rt.ST.activeInspectSubgraph || !validKeys.has(rt.ST.activeInspectSubgraph)) {
            rt.ST.activeInspectSubgraph = rt.graphMeta.subgraphs.find((s) => s.edge === "g2m")?.key ?? rt.graphMeta.subgraphs[0]?.key ?? "g2m";
          }
          setViolGraphType(rt.ST.activeInspectSubgraph);
        } else {
          if (rt._savedExploreSubgraphs) {
            rt.ST.activeSubgraphs = new Set(rt._savedExploreSubgraphs);
            rt.ST.activeNodeTypes = new Set(rt._savedExploreNodeTypes ?? []);
            rt.ST.showGrid = rt.ST.activeNodeTypes.has("grid");
            rt.ST.showMesh = [...rt.ST.activeNodeTypes].some((k) => k === "mesh" || k.startsWith("mesh_"));
            rt.ST.showG2M = rt.ST.activeSubgraphs.has("g2m");
            rt.ST.showM2M = [...rt.ST.activeSubgraphs].some((k) => k === "m2m" || k.startsWith("m2m_"));
            rt.ST.showM2G = rt.ST.activeSubgraphs.has("m2g");
          }
          renderLayers();
          rt.prevBbox = null;
          scheduleFetch();
        }
      } else {
        // Normal explore/inspect transition (existing behaviour)
        rt.ST.violation = mode === "inspect";
        getEl("pnl-graph").style.display = rt.ST.violation ? "none" : "block";
        getEl("pnl-viol").style.display = rt.ST.violation ? "block" : "none";
        rt.ST.selected = null;
        updateInfoPanel();
        if (rt.ST.violation) {
          const validKeys = new Set(rt.graphMeta.subgraphs.map((s) => s.key));
          if (!rt.ST.activeInspectSubgraph || !validKeys.has(rt.ST.activeInspectSubgraph)) {
            rt.ST.activeInspectSubgraph = rt.graphMeta.subgraphs.find((s) => s.edge === "g2m")?.key ?? rt.graphMeta.subgraphs[0]?.key ?? "g2m";
          }
          setViolGraphType(rt.ST.activeInspectSubgraph);
        } else {
          if (rt._savedExploreSubgraphs) {
            rt.ST.activeSubgraphs = new Set(rt._savedExploreSubgraphs);
            rt.ST.activeNodeTypes = new Set(rt._savedExploreNodeTypes ?? []);
            rt.ST.showGrid = rt.ST.activeNodeTypes.has("grid");
            rt.ST.showMesh = [...rt.ST.activeNodeTypes].some((k) => k === "mesh" || k.startsWith("mesh_"));
            rt.ST.showG2M = rt.ST.activeSubgraphs.has("g2m");
            rt.ST.showM2M = [...rt.ST.activeSubgraphs].some((k) => k === "m2m" || k.startsWith("m2m_"));
            rt.ST.showM2G = rt.ST.activeSubgraphs.has("m2g");
          }
          renderLayers();
          rt.prevBbox = null;
          scheduleFetch();
        }
      }
    }
    ui.setCurrentAppMode?.(mode);
  };
  rt._setAppMode = setAppMode;
  on(getEl("mode-explore"), "click", () => setAppMode("explore"));
  on(getEl("mode-inspect"), "click", () => setAppMode("inspect"));
  on(getEl("mode-explain"), "click", () => setAppMode("explain"));

  on(getEl("src-deg-min-sl"), "input", () => updateSrcDegSliders());
  on(getEl("src-deg-max-sl"), "input", () => updateSrcDegSliders());
  on(getEl("tgt-deg-min-sl"), "input", () => updateTgtDegSliders());
  on(getEl("tgt-deg-max-sl"), "input", () => updateTgtDegSliders());
  on(getEl("len-min-sl"), "input", () => updateLenSliders());
  on(getEl("len-max-sl"), "input", () => updateLenSliders());
  // Bins input removed from JSX; reading falls back to default 15. Wiring kept
  // conditional so re-adding the input later restores the handler automatically.
  const lenBinsEl = document.getElementById("len-bins") as HTMLInputElement | null;
  if (lenBinsEl) on(lenBinsEl, "input", () => { buildViolationHistograms(); saveLenPlotCookie(); });

  on(getEl("src-deg-logx-btn"), "click", () => toggleSrcDegLogScaleX());
  on(getEl("src-deg-logy-btn"), "click", () => toggleSrcDegLogScaleY());
  on(getEl("tgt-deg-logx-btn"), "click", () => toggleTgtDegLogScaleX());
  on(getEl("tgt-deg-logy-btn"), "click", () => toggleTgtDegLogScaleY());
  on(getEl("len-logx-btn"), "click", () => toggleLenLogScaleX());
  on(getEl("len-logy-btn"), "click", () => toggleLenLogScaleY());

  const bindClick = (id: string, fn: () => void): void => {
    on(getEl(id), "click", () => fn());
  };

  bindClick("toggle-scale-fade", () => {
    rt.ST.zoomFade = !rt.ST.zoomFade;
    updatePill("pe-scale-fade", rt.ST.zoomFade);
    renderLayers();
  });

  document.querySelectorAll<HTMLButtonElement>(".mt-btn").forEach((btn) => {
    on(btn, "click", () => {
      const type = btn.dataset.type;
      if (type) setMapType(type);
    });
  });

  document.querySelectorAll<HTMLButtonElement>(".theme-btn[data-theme]").forEach((btn) => {
    on(btn, "click", () => {
      const mode = btn.dataset.theme as ThemeMode;
      if (mode) setThemeMode(mode);
    });
  });

  return () => {
    listeners.forEach((off) => off());
  };
};

export const bindMapHandlers = (): (() => void) => {
  const mapWrap = getEl<HTMLDivElement>("map-wrap");
  const tip = getEl<HTMLDivElement>("tip");

  const onNodeHover = (info: { object: NodeDatum | null; x: number; y: number }): void => {
    if (info.object) {
      const r = mapWrap.getBoundingClientRect();
      showNodeTooltip(r.left + info.x, r.top + info.y, info.object);
      mapWrap.style.cursor = "pointer";
    } else {
      tip.style.display = "none";
      mapWrap.style.cursor = "";
    }
  };

  const onNodeClick = (info: { object: NodeDatum | null }): void => {
    if (info.object) {
      rt.ST.selected = rt.ST.selected && rt.ST.selected.id === info.object.id ? null : info.object;
      updateInfoPanel();
      renderLayers();
    }
  };

  const clickHandler = (e: L.LeafletMouseEvent): void => {
    if (!rt.deckInstance || !rt.deckReady) return;
    if (rt.currentMode === "explain") {
      const info = rt.deckInstance.pickObject({ x: e.containerPoint.x, y: e.containerPoint.y, radius: 1 });
      const nodeIndex = (info?.object as { nodeIndex?: number } | null)?.nodeIndex;
      if (nodeIndex !== undefined) ui.onExplainNodeClick?.(nodeIndex);
      return;
    }
    const info = rt.deckInstance.pickObject({ x: e.containerPoint.x, y: e.containerPoint.y, radius: 5 }) as {
      object?: NodeDatum;
    } | null;
    if (info?.object) {
      onNodeClick({ object: info.object });
    } else {
      rt.ST.selected = null;
      updateInfoPanel();
      renderLayers();
    }
  };

  // Hover picking is coalesced to one pick per animation frame.
  //
  // deckInstance.pickObject is not a lookup — it re-renders every pickable layer into the
  // picking framebuffer and then blocks on readPixels to get the result back off the GPU. At
  // ERA5 size that is invisible; with the ocean graph's 675,219 pickable grid icons and
  // millions of edge segments it is tens of milliseconds, and mousemove fires far faster than
  // that. The events then queue up and the cursor visibly lags the pointer.
  //
  // Only the newest pointer position can matter for a hover, so intermediate events are
  // dropped rather than queued: store the latest point, pick once per frame. Picking is also
  // skipped mid-zoom-animation, where the deck view and Leaflet's transform disagree anyway
  // (the same condition syncDeckView already guards on).
  let pendingHover: { x: number; y: number } | null = null;
  let hoverRaf: number | null = null;

  const runHoverPick = (): void => {
    hoverRaf = null;
    const pt = pendingHover;
    pendingHover = null;
    if (!pt || !rt.deckInstance || !rt.deckReady) return;
    const info = rt.deckInstance.pickObject({ x: pt.x, y: pt.y, radius: 5 }) as {
      object?: NodeDatum;
    } | null;
    onNodeHover({ object: info?.object ?? null, x: pt.x, y: pt.y });
  };

  const cancelHoverPick = (): void => {
    if (hoverRaf !== null) cancelAnimationFrame(hoverRaf);
    hoverRaf = null;
    pendingHover = null;
  };

  const moveHandler = (e: L.LeafletMouseEvent): void => {
    if (!rt.deckInstance || !rt.deckReady) return;
    if (rt.currentMode === "explain") {
      // Explain mode is deliberately left on the immediate path — out of scope here.
      const info = rt.deckInstance.pickObject({ x: e.containerPoint.x, y: e.containerPoint.y, radius: 1 });
      const nodeIndex = (info?.object as { nodeIndex?: number } | null)?.nodeIndex ?? null;
      if (nodeIndex !== rt.currentExplainHoveredNode) {
        rt.currentExplainHoveredNode = nodeIndex;
        rebuildExplainLayers();
      }
      return;
    }
    if (rt.isZoomAnimating) { cancelHoverPick(); return; }
    pendingHover = { x: e.containerPoint.x, y: e.containerPoint.y };
    if (hoverRaf === null) hoverRaf = requestAnimationFrame(runHoverPick);
  };

  const outHandler = (): void => {
    cancelHoverPick();
    tip.style.display = "none";
    mapWrap.style.cursor = "";
    if (rt.currentMode === "explain" && rt.currentExplainHoveredNode !== null) {
      rt.currentExplainHoveredNode = null;
      rebuildExplainLayers();
    }
  };

  const scheduleHandler = (): void => scheduleFetch();

  const updateMinimap = (): void => {
    const b = rt.leafMap.getBounds();
    const s = Math.max(b.getSouth(), -85);
    const n = Math.min(b.getNorth(), 85);
    let w = b.getWest();
    let e = b.getEast();
    // Normalise west to [-180, 180)
    while (w > 180) { w -= 360; e -= 360; }
    while (w < -180) { w += 360; e += 360; }

    if (e - w >= 360) {
      // Full world visible
      rt.viewRect.setBounds([[s, -180], [n, 180]]);
      rt.viewRectWrap.setBounds([[s, -180], [n, 180]]);
    } else if (e > 180) {
      // Wraps past right edge → split into right fragment + left re-entry
      rt.viewRect.setBounds([[s, w], [n, 180]]);
      rt.viewRectWrap.setBounds([[s, -180], [n, e - 360]]);
    } else if (w < -180) {
      // Wraps past left edge → split into left fragment + right re-entry
      rt.viewRect.setBounds([[s, -180], [n, e]]);
      rt.viewRectWrap.setBounds([[s, w + 360], [n, 180]]);
    } else {
      rt.viewRect.setBounds([[s, w], [n, e]]);
      rt.viewRectWrap.setBounds([[s, w], [n, e]]);
    }
  };

  // Leaflet's zoomanim event only carries { center, zoom } — there is no scale.
  // We keep the deck overlay glued to the tiles by scaling the deck canvas about
  // the zoom's fixed screen anchor, sampling the true interpolated scale from
  // Leaflet's proxy element every frame (readLeafletProxyScale). The anchor is
  // computed once at animation start, when getZoom()/the projection still
  // reflect the source view (Leaflet applies the target via _move *after* the
  // event fires).
  const zoomanimHandler = (event: L.LeafletEvent): void => {
    if (rt.isZoomAnimating) return; // one setup per animation (continuous zoom refires)
    rt.isZoomAnimating = true;

    const e = event as L.LeafletEvent & { zoom: number; center: L.LatLng };
    const fromZoom = rt.leafMap.getZoom();
    const s = Math.pow(2, e.zoom - fromZoom); // final zoom scale factor
    const start = readLeafletProxyScale();
    rt.zoomStartProxyScale = start && start > 0 ? start : 1;

    // Fixed screen anchor p: the point that stays put through the zoom, derived
    // so the target centre lands at the viewport centre under scale-about-p.
    if (Math.abs(s - 1) > 1e-6) {
      const sz = rt.leafMap.getSize();
      const C = rt.leafMap.latLngToContainerPoint(e.center);
      const px = (s * C.x - sz.x / 2) / (s - 1);
      const py = (s * C.y - sz.y / 2) / (s - 1);
      rt.deckCanvas.style.transformOrigin = `${px}px ${py}px`;
    }

    const tick = (): void => {
      const now = readLeafletProxyScale();
      if (now != null && rt.zoomStartProxyScale > 0) {
        // now/start is the deck bitmap's scale relative to its rendered zoom.
        rt.deckCanvas.style.transform = `scale(${now / rt.zoomStartProxyScale})`;
      }
      rt.zoomRafId = requestAnimationFrame(tick);
    };
    rt.zoomRafId = requestAnimationFrame(tick);
  };

  const zoomendHandler = (): void => {
    rt.isZoomAnimating = false;
    if (rt.zoomRafId) { cancelAnimationFrame(rt.zoomRafId); rt.zoomRafId = 0; }
    rt.deckCanvas.style.transform = "";
    rt.deckCanvas.style.transformOrigin = "";
    syncDeckView();
    renderLayers();
  };

  rt.leafMap.on("click", clickHandler);
  rt.leafMap.on("mousemove", moveHandler);
  rt.leafMap.on("mouseout", outHandler);
  rt.leafMap.on("move", syncDeckView);
  rt.leafMap.on("moveend", scheduleHandler);
  rt.leafMap.on("zoomend", scheduleHandler);
  rt.leafMap.on("zoomanim", zoomanimHandler);
  rt.leafMap.on("zoomend", zoomendHandler);
  rt.leafMap.on("move", updateMinimap);
  rt.leafMap.on("zoom", updateMinimap);
  rt.leafMap.on("moveend", updateMinimap);
  rt.leafMap.on("zoomend", updateMinimap);
  updateMinimap();

  const resizeHandler = (): void => {
    if (!rt.deckInstance) return;
    resizeDeck();
    syncDeckView();
    renderLayers();
  };

  window.addEventListener("resize", resizeHandler);

  rt.systemDarkMq = window.matchMedia("(prefers-color-scheme: dark)");
  const onSystemTheme = (): void => {
    if (rt.currentThemeMode === "auto") applyTheme(rt.systemDarkMq !== null ? rt.systemDarkMq.matches : false);
  };
  rt.systemDarkMq.addEventListener("change", onSystemTheme);
  setThemeMode(rt.currentThemeMode);

  return () => {
    rt.leafMap.off("click", clickHandler);
    cancelHoverPick();
    rt.leafMap.off("mousemove", moveHandler);
    rt.leafMap.off("mouseout", outHandler);
    rt.leafMap.off("move", syncDeckView);
    rt.leafMap.off("moveend", scheduleHandler);
    rt.leafMap.off("zoomend", scheduleHandler);
    rt.leafMap.off("zoomanim", zoomanimHandler);
    rt.leafMap.off("zoomend", zoomendHandler);
    rt.leafMap.off("move", updateMinimap);
    rt.leafMap.off("zoom", updateMinimap);
    rt.leafMap.off("moveend", updateMinimap);
    rt.leafMap.off("zoomend", updateMinimap);
    if (rt.zoomRafId) { cancelAnimationFrame(rt.zoomRafId); rt.zoomRafId = 0; }
    window.removeEventListener("resize", resizeHandler);
    rt.systemDarkMq?.removeEventListener("change", onSystemTheme);
  };
};

export const bindPanelInteractions = (): (() => void) => {
  const cleanup: Array<() => void> = [];

  const initPanel = (panelId: string, _dragHandleId: string, resizeHandleId: string, minW: number, resizeFromLeft = false, onChange?: () => void): void => {
    const panel = getEl<HTMLDivElement>(panelId);
    const resizeHandle = getEl<HTMLDivElement>(resizeHandleId);

    let rStartX = 0, rStartY = 0, rStartW = 0, rStartH = 0, rStartL = 0;
    const onResizeMove = (e: PointerEvent): void => {
      if (resizeFromLeft) {
        const newW = Math.max(minW, rStartW - (e.clientX - rStartX));
        panel.style.left = `${rStartL + rStartW - newW}px`;
        panel.style.width = `${newW}px`;
      } else {
        panel.style.width = `${Math.max(minW, rStartW + e.clientX - rStartX)}px`;
      }
      panel.style.height = `${Math.max(120, rStartH + e.clientY - rStartY)}px`;
      onChange?.();
    };
    const onResizeUp = (): void => {
      document.removeEventListener("pointermove", onResizeMove);
      document.removeEventListener("pointerup", onResizeUp);
      document.body.style.userSelect = "";
    };
    const onResizeDown = (e: PointerEvent): void => {
      e.preventDefault(); e.stopPropagation();
      rStartX = e.clientX; rStartY = e.clientY;
      const r = panel.getBoundingClientRect();
      rStartW = r.width; rStartH = r.height; rStartL = r.left;
      document.body.style.userSelect = "none";
      document.addEventListener("pointermove", onResizeMove);
      document.addEventListener("pointerup", onResizeUp);
    };
    resizeHandle.addEventListener("pointerdown", onResizeDown);
    cleanup.push(() => resizeHandle.removeEventListener("pointerdown", onResizeDown));
  };


  const minimapEl = document.getElementById("minimap-container") as HTMLDivElement | null;
  if (minimapEl) {
    let mStartX = 0, mStartY = 0, mStartL = 0, mStartT = 0;
    const onMinimapMove = (e: PointerEvent): void => {
      minimapEl.style.left = `${Math.max(0, mStartL + e.clientX - mStartX)}px`;
      minimapEl.style.top = `${Math.max(0, mStartT + e.clientY - mStartY)}px`;
    };
    const onMinimapUp = (): void => {
      document.removeEventListener("pointermove", onMinimapMove);
      document.removeEventListener("pointerup", onMinimapUp);
      document.body.style.userSelect = "";
    };
    const onMinimapDown = (e: PointerEvent): void => {
      e.preventDefault();

      const r = minimapEl.getBoundingClientRect();
      mStartX = e.clientX; mStartY = e.clientY;
      mStartL = r.left; mStartT = r.top;
      minimapEl.style.right = "auto";
      minimapEl.style.left = `${r.left}px`;
      minimapEl.style.top = `${r.top}px`;
      document.body.style.userSelect = "none";
      document.addEventListener("pointermove", onMinimapMove);
      document.addEventListener("pointerup", onMinimapUp);
    };
    minimapEl.addEventListener("pointerdown", onMinimapDown);
    cleanup.push(() => minimapEl.removeEventListener("pointerdown", onMinimapDown));
  }

  initPanel("panel-left", "panel-left-header", "panel-left-resize", 340);
  initPanel("panel-right", "panel-right-header", "panel-right-resize", 240, true);
  initPanel("explain-panel-right", "explain-panel-right-header", "explain-panel-right-resize", 260, true);

  return () => cleanup.forEach((fn) => fn());
};

export const resetState = (): void => {
  rt.activeGraphId = GRAPH_ID;
  rt.currentThemeMode = "auto";

  rt.systemDarkMq = null;
  rt.gridNodes = [];
  rt.meshNodes = [];
  rt.gridById = {};
  rt.meshById = {};
  rt.edgesStore = {};
  rt.edgesCache = {};
  rt.cachedGridById = {};
  rt.cachedMeshByKey = {};
  rt.fetchedBboxes = [];
  bumpCacheEpoch();
  rt.prevBbox = null;

  rt.ST = {
    showGrid: true,
    showMesh: true,
    showG2M: true,
    showM2M: true,
    showM2G: true,
    selected: null,
    violation: false,
    activeInspectSubgraph: "g2m",
    srcDegMin: 0,
    srcDegMax: 30,
    tgtDegMin: 0,
    tgtDegMax: 30,
    lenSliderMax: 600,
    srcDegLogScaleX: false,
    srcDegLogScaleY: false,
    tgtDegLogScaleX: false,
    tgtDegLogScaleY: false,
    lenLogScaleX: false,
    lenLogScaleY: false,
    zoomFade: true,
    activeSubgraphs: new Set(),
    activeNodeTypes: new Set(),
  };

  rt.fullGraphSrcDeg = new Uint16Array(0);
  rt.fullGraphTgtDeg = new Uint16Array(0);
  rt.fullGraphLengths = new Float32Array(0);
  rt.fullGraphBounds = { srcDegMin: 0, srcDegMax: 0, tgtDegMin: 0, tgtDegMax: 0, lengthMin: 0, lengthMax: 0 };
  rt.derivedMetrics = null;
  rt.graphMeta = { n_grid: 0, grid_spacing_deg: 0, n_mesh: 0, n_edges_g2m: 0, n_edges_m2m: 0, n_edges_m2g: 0, is_hierarchical: false, n_levels: 1, node_types: [], node_counts: {}, subgraphs: [] };
  rt.violTotals = { srcLo: 0, srcHi: 0, tgtLo: 0, tgtHi: 0, edgeLo: 0, edgeHi: 0 };
  rt.violMetricsReady = false;
  rt.currentMapType = "map";

  rt.fetchGen = 0;
  rt.deckReady = false;

  if (rt.fetchTimer) {
    clearTimeout(rt.fetchTimer);
    rt.fetchTimer = null;
  }
};
