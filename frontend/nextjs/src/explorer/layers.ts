import { buildHeatmapLayer, buildHoverRingLayer, buildSelectionRingLayer } from "../components/gnn/ExplainMap";
import { nodeLevelBoost, strokeForLevel } from "../components/gnn/LeftPanel";
import { ExST } from "./explainState";
import { getConnectedGridNodeIds, getConnectedMeshNodeIds, getMeshNeighborIds, longestFirst } from "./graphData";
import { ARROW_ICON_MAPPING, GRID_ICON_MAPPING, NODE_MAX_PX, adjustedEndpoint, nodeBorderMerc, nodeSizeM } from "./icons";
import { getLenThresholds, getSrcDegThresholds, getTgtDegThresholds } from "./inspect";
import { rt } from "./runtime";
import { EDGE_DECODER, EDGE_ENCODER, EDGE_MESH, NODE_MESH, TEXT, VIOL_ABOVE, VIOL_BELOW, VIOL_NEUTRAL } from "../lib/colors";
import { EDGE_ALPHA_NORMAL, EDGE_ALPHA_VIOL_NEUTRAL, MESH_SIZE_SCALE, NODE_BORDER_DIVISOR, NODE_ICON_ALPHA, ZOOM_FADE_FLOOR, ZOOM_FADE_MAX_ALPHA, ZOOM_FADE_POWER, ZOOM_FADE_THRESHOLD_FRAC } from "../lib/explorerConstants";
import { clampLat, mercYdeg } from "../lib/geo";
import { hexToGrayRgba, hexToRgba } from "../lib/rgba";
import type { EdgeDatum, NodeDatum } from "../types/explorer";
/** deck.gl overlay: view sync with Leaflet, layer construction, rendering. */

import { Deck, MapView } from "@deck.gl/core";
import { GeoJsonLayer, IconLayer, LineLayer, ScatterplotLayer } from "@deck.gl/layers";
import { TEXT_DIM } from "../lib/colors";

export const resolveMapUrl = (url: string): string => {
  if (!rt.cartoApiKey || !url.includes("basemaps.cartocdn.com")) return url;
  return `${url}?key=${encodeURIComponent(rt.cartoApiKey)}`;
};

export function clipCoastlineToMercator(geojson: unknown): unknown {
  const MAX_LAT = 85.05;

  function clipLine(coords: number[][]): number[][][] {
    const segments: number[][][] = [];
    let seg: number[][] = [];
    for (const c of coords) {
      if (Math.abs(c[1]) <= MAX_LAT) {
        seg.push(c);
      } else {
        if (seg.length > 1) segments.push(seg);
        seg = [];
      }
    }
    if (seg.length > 1) segments.push(seg);
    return segments;
  }

  const fc = geojson as { type: string; features: { type: string; geometry: { type: string; coordinates: unknown } }[] };
  const newFeatures: unknown[] = [];
  for (const f of fc.features) {
    if (f.geometry.type === "LineString") {
      const segs = clipLine(f.geometry.coordinates as number[][]);
      for (const s of segs)
        newFeatures.push({ ...f, geometry: { type: "LineString", coordinates: s } });
    } else if (f.geometry.type === "MultiLineString") {
      const allSegs: number[][][] = [];
      for (const line of f.geometry.coordinates as number[][][])
        allSegs.push(...clipLine(line));
      if (allSegs.length) newFeatures.push({ ...f, geometry: { type: "MultiLineString", coordinates: allSegs } });
    } else {
      newFeatures.push(f);
    }
  }
  return { ...fc, features: newFeatures };
}

export const resizeDeck = (): void => {
  const sz = rt.leafMap.getSize();
  const w = sz.x;
  const h = sz.y;
  rt.deckCanvas.style.width = `${w}px`;
  rt.deckCanvas.style.height = `${h}px`;
  if (rt.deckInstance) rt.deckInstance.setProps({ width: w, height: h });
};

// Reads the live scale factor of Leaflet's internal zoom-animation proxy.
// Leaflet drives its entire zoom animation by CSS-transitioning a single
// `.leaflet-proxy` element (see L.Map._createAnimProxy). Sampling that element's
// computed scale each frame gives the true, in-progress interpolated zoom with
// no risk of a drifting parallel animation. Returns null if the proxy can't be
// read (e.g. animation disabled), signalling callers to skip mirroring.
export const readLeafletProxyScale = (): number | null => {
  const proxy = rt.leafMap.getContainer().querySelector(".leaflet-proxy") as HTMLElement | null;
  if (!proxy) return null;
  const t = getComputedStyle(proxy).transform;
  if (!t || t === "none") return 1;
  try {
    const m = new DOMMatrixReadOnly(t);
    return Math.hypot(m.a, m.b);
  } catch {
    return null;
  }
};

export const syncDeckView = (): void => {
  if (!rt.deckInstance || !rt.deckReady || rt.isZoomAnimating) return;
  const c = rt.leafMap.getCenter();
  // deck.gl uses 512px tiles; Leaflet reports zoom for 256px tiles → always subtract 1
  const zoom = rt.leafMap.getZoom() - 1;
  rt.deckInstance.setProps({
    viewState: {
      map: {
        longitude: c.lng,
        latitude: c.lat,
        zoom,
        pitch: 0,
        bearing: 0,
        transitionDuration: 0,
      },
    },
  });
  rt.deckInstance.redraw();
};

export const buildLayers = (): unknown[] => {
  const isViol = rt.ST.violation && rt.violMetricsReady;
  const srcDeg = getSrcDegThresholds();
  const tgtDeg = getTgtDegThresholds();
  const lenThresh = getLenThresholds();
  // e.len is in meters (haversineM uses R=6371000); lenThresh is in km — convert once here.
  const lenThreshM = { lo: lenThresh.lo * 1000, hi: lenThresh.hi * 1000 };
  const sg = rt.graphMeta.subgraphs.find((s) => s.key === rt.ST.activeInspectSubgraph);

  // Determine which degree array and thresholds apply to each node type.
  const gridIsSource = sg ? sg.src === "grid" : true;
  const gridDegArr   = gridIsSource ? rt.fullGraphSrcDeg : rt.fullGraphTgtDeg;
  const gridDegLo    = gridIsSource ? srcDeg.lo : tgtDeg.lo;
  const gridDegHi    = gridIsSource ? srcDeg.hi : tgtDeg.hi;
  const meshIsSource = sg ? sg.src !== "grid" : false;
  const meshDegArr   = meshIsSource ? rt.fullGraphSrcDeg : rt.fullGraphTgtDeg;
  const meshDegLo    = meshIsSource ? srcDeg.lo : tgtDeg.lo;
  const meshDegHi    = meshIsSource ? srcDeg.hi : tgtDeg.hi;

  const violHash = [isViol, srcDeg.lo, srcDeg.hi, tgtDeg.lo, tgtDeg.hi, lenThresh.lo, lenThresh.hi].join(":");

  const isMeshSelected = rt.ST.selected !== null && rt.ST.selected.id in rt.meshById;
  const isGridSelected = rt.ST.selected !== null && rt.ST.selected.id in rt.gridById;
  const meshNeighborIds = isMeshSelected ? getMeshNeighborIds(rt.ST.selected!.id) : null;
  const selectedMeshId = isMeshSelected ? rt.ST.selected!.id : null;
  const selectedGridId = isGridSelected ? rt.ST.selected!.id : null;
  const selectionHash = selectedMeshId !== null ? `m${selectedMeshId}` : selectedGridId !== null ? `g${selectedGridId}` : "none";

  const connectedGridIds = isMeshSelected ? getConnectedGridNodeIds(rt.ST.selected!.id) : null;
  const connectedMeshIds = isGridSelected ? getConnectedMeshNodeIds(rt.ST.selected!.id) : null;

  const meshHighlighted = (id: number): boolean => {
    if (meshNeighborIds !== null) return id === selectedMeshId || meshNeighborIds.has(id);
    if (connectedMeshIds !== null) return connectedMeshIds.has(id);
    return true;
  };
  const gridHighlighted = (id: number): boolean => {
    if (connectedGridIds !== null) return connectedGridIds.has(id);
    if (selectedGridId !== null) return id === selectedGridId;
    return true;
  };

  const layers: unknown[] = [];

  const b = rt.leafMap.getBounds();
  const c = rt.leafMap.getCenter();
  // Antimeridian-safe width; lat clamped at 60° so polar viewports don't collapse the threshold.
  let dLon = b.getEast() - b.getWest();
  if (dLon <= 0) dLon += 360;
  dLon = Math.min(360, dLon);
  const windowWidthM = dLon * 111320 * Math.cos(Math.min(60, Math.abs(c.lat)) * Math.PI / 180);

  const zoomFadeFactor = (len: number): number => {
    if (!rt.ST.zoomFade || windowWidthM <= 0) return 1;
    const threshold = windowWidthM * ZOOM_FADE_THRESHOLD_FRAC;
    if (len >= threshold) return 1;
    return ZOOM_FADE_FLOOR + (1 - ZOOM_FADE_FLOOR) * Math.pow(len / threshold, ZOOM_FADE_POWER);
  };

  const eColor = (e: EdgeDatum, normalHex: string): [number, number, number, number] => {
    const fade = zoomFadeFactor(e.len); // 1.0 when zoom fade is off
    const baseAlpha = rt.ST.zoomFade ? ZOOM_FADE_MAX_ALPHA : EDGE_ALPHA_NORMAL;
    if (isViol && e.len >= lenThreshM.hi) return hexToRgba(VIOL_ABOVE, 230);
    if (isViol && e.len <= lenThreshM.lo) return hexToRgba(VIOL_BELOW, 230);
    const greyAlpha = isViol ? (rt.ST.zoomFade ? ZOOM_FADE_MAX_ALPHA : EDGE_ALPHA_VIOL_NEUTRAL) : baseAlpha;
    return hexToRgba(isViol ? VIOL_NEUTRAL : normalHex, Math.round(greyAlpha * fade));
  };

  const arrowIcon = (e: EdgeDatum, normalIcon: string): string => {
    if (!isViol) return normalIcon;
    if (e.len >= lenThreshM.hi) return "arrow_hi";
    if (e.len <= lenThreshM.lo) return "arrow_lo";
    return "arrow_grey";
  };

  // M2M: both endpoints are mesh ids — check either side.
  const meshEdgeDimmed = (e: EdgeDatum): boolean => {
    if (selectedMeshId !== null) return e.source !== selectedMeshId && e.target !== selectedMeshId;
    if (selectedGridId !== null) return true; // M2M edges are outside a grid node's 1-hop
    return false;
  };
  // G2M: source = grid id, target = mesh id.
  const g2mEdgeDimmed = (e: EdgeDatum): boolean => {
    if (selectedMeshId !== null) return e.target !== selectedMeshId;
    if (selectedGridId !== null) return e.source !== selectedGridId;
    return false;
  };
  // M2G: source = mesh id, target = grid id.
  const m2gEdgeDimmed = (e: EdgeDatum): boolean => {
    if (selectedMeshId !== null) return e.source !== selectedMeshId;
    if (selectedGridId !== null) return e.target !== selectedGridId;
    return false;
  };

  const grayEdgeColor = (color: [number, number, number, number]): [number, number, number, number] => {
    const lum = Math.round(0.299 * color[0] + 0.587 * color[1] + 0.114 * color[2]);
    return [lum, lum, lum, color[3]];
  };

  const edgeAngle = (e: EdgeDatum): number =>
    (Math.atan2(mercYdeg(e.tgt.lat) - mercYdeg(e.src.lat), e.tgt.lon - e.src.lon) * 180) / Math.PI;
  const srcPos = (e: EdgeDatum): [number, number] => [e.src.lon, clampLat(e.src.lat)];

  const addDirectedEdges = (
    id: string,
    data: EdgeDatum[],
    normalColor: string,
    normalArrow: string,
    tgtIsSquare: boolean,
    baseWidth = 1.8,
    tgtRadiusScale = 1.0,
    arrowSizeScale = 1.0,
    dimFn?: (e: EdgeDatum) => boolean,
  ): void => {
    if (!data.length) return;
    const tgtPos = (e: EdgeDatum): [number, number] =>
      adjustedEndpoint(srcPos(e), [e.tgt.lon, clampLat(e.tgt.lat)], tgtIsSquare, tgtRadiusScale);
    // Only show arrowheads on edges long enough for the head to clear the target node boundary.
    // For circle targets: minimum is 2×borderMerc so the arrow body doesn't bleed outside the node icon.
    const minLenMerc = tgtIsSquare ? 0 : 2 * nodeBorderMerc() * tgtRadiusScale;
    const arrowData = minLenMerc > 0
      ? data.filter((e) => {
          const dx = e.tgt.lon - e.src.lon;
          const dy = mercYdeg(clampLat(e.tgt.lat)) - mercYdeg(clampLat(e.src.lat));
          return Math.hypot(dx, dy) > minLenMerc;
        })
      : data;
    layers.push(
      new LineLayer<EdgeDatum>({
        id: `${id}-edges`,
        data,
        getSourcePosition: srcPos,
        getTargetPosition: tgtPos,
        getColor: (e) => {
          const color = eColor(e, normalColor);
          if (dimFn?.(e)) return grayEdgeColor(color);
          if (selectedMeshId !== null || selectedGridId !== null) return [color[0], color[1], color[2], 255] as [number, number, number, number];
          return color;
        },
        getWidth: (e) => (!isViol || e.len <= lenThreshM.lo || e.len >= lenThreshM.hi ? baseWidth : baseWidth * 0.55),
        widthUnits: "pixels",
        wrapLongitude: true,
        updateTriggers: { getColor: [violHash, windowWidthM, rt.ST.zoomFade, selectionHash], getWidth: violHash },
      }),
    );
    layers.push(
      new IconLayer<EdgeDatum>({
        id: `${id}-arrows`,
        data: arrowData,
        iconAtlas: rt.ARROW_ICON_ATLAS! as unknown as string,
        iconMapping: ARROW_ICON_MAPPING,
        getPosition: tgtPos,
        getIcon: (e) => dimFn?.(e) ? "arrow_grey" : arrowIcon(e, normalArrow),
        getAngle: edgeAngle,
        getSize: (e) => nodeSizeM() * 0.7 * arrowSizeScale * Math.cos(clampLat(e.tgt.lat) * Math.PI / 180),
        sizeUnits: "meters",
        sizeMinPixels: 0,
        getColor: (e) => {
          const [,,, a] = eColor(e, normalColor);
          const alpha = ((selectedMeshId !== null || selectedGridId !== null) && !dimFn?.(e)) ? 255 : a;
          return [255, 255, 255, alpha];
        },
        wrapLongitude: true,
        updateTriggers: { getIcon: [violHash, selectionHash], getColor: [violHash, windowWidthM, rt.ST.zoomFade, selectionHash] },
      }),
    );
  };

  // Layer order: G2M (bottom) → mesh/bridge edges → M2G (top)
  if (rt.ST.showG2M && rt.ST.activeSubgraphs.has("g2m")) {
    addDirectedEdges("g2m", rt.edgesStore["g2m"] ?? [], EDGE_ENCODER, "arrow_g2m", false, 1.8, 1.0, 1.0, g2mEdgeDimmed);
  }
  for (const key of Object.keys(rt.edgesStore).sort()) {
    if (key === "g2m" || key === "m2g") continue;
    if (!rt.ST.activeSubgraphs.has(key)) continue;
    const edges = rt.edgesStore[key];
    if (!edges?.length) continue;
    if (key.startsWith("mesh_up_") || key.startsWith("mesh_down_")) {
      // Directed inter-level edges — finer level index is the suffix (e.g. "mesh_up_1" → lvl 1)
      const finerLvl = parseInt(key.split("_")[2] ?? "0", 10);
      const baseW = strokeForLevel(finerLvl, rt.graphMeta.n_levels);
      // Target level: mesh_up goes src=finer→tgt=coarser(+1); mesh_down goes src=coarser→tgt=finer
      const tgtLvl = key.startsWith("mesh_up_") ? finerLvl + 1 : finerLvl;
      const tgtRadiusScale = MESH_SIZE_SCALE * nodeLevelBoost(`mesh_${tgtLvl}`, rt.graphMeta.n_levels);
      addDirectedEdges(key, edges, EDGE_MESH, "arrow_m2m", false, baseW, tgtRadiusScale, tgtRadiusScale, meshEdgeDimmed);
    } else {
      // M2M intra-level edges — level index is the suffix (e.g. "m2m_2" → lvl 2)
      const lvl = parseInt(key.split("_")[1] ?? "0", 10);
      const baseW = key.startsWith("m2m_") ? strokeForLevel(lvl, rt.graphMeta.n_levels) : 1.5;
      const sorted = longestFirst(key, edges);
      layers.push(
        new LineLayer<EdgeDatum>({
          id: `edges-${key}`,
          data: sorted,
          getSourcePosition: srcPos,
          getTargetPosition: (e) => [e.tgt.lon, clampLat(e.tgt.lat)],
          getColor: (e) => {
            const color = eColor(e, EDGE_MESH);
            if (meshEdgeDimmed(e)) return grayEdgeColor(color);
            if (selectedMeshId !== null) return [color[0], color[1], color[2], 255] as [number, number, number, number];
            return color;
          },
          getWidth: (e) => (!isViol || e.len <= lenThreshM.lo || e.len >= lenThreshM.hi ? baseW : baseW * 0.55),
          widthUnits: "pixels",
          wrapLongitude: true,
          updateTriggers: { getColor: [violHash, windowWidthM, rt.ST.zoomFade, selectionHash], getWidth: violHash },
        }),
      );
    }
  }
  if (rt.ST.showM2G && rt.ST.activeSubgraphs.has("m2g")) {
    addDirectedEdges("m2g", rt.edgesStore["m2g"] ?? [], EDGE_DECODER, "arrow_m2g", true, 1.8, 1.0, 1.0, m2gEdgeDimmed);
  }

  if (rt.ST.showGrid && rt.gridNodes.length) {
    layers.push(
      new IconLayer<NodeDatum>({
        id: "grid-nodes",
        data: rt.gridNodes,
        iconAtlas: rt.GRID_ICON_ATLAS! as unknown as string,
        iconMapping: GRID_ICON_MAPPING,
        getPosition: (n) => [n.lon, clampLat(n.lat)],
        getIcon: (n) => {
          if (!isViol) return "grid_normal";
          const d = gridDegArr[n.id] ?? 0;
          if (d >= gridDegHi) return "grid_hi";
          if (d <= gridDegLo) return "grid_lo";
          return "grid_grey";
        },
        getColor: (n) => gridHighlighted(n.id)
          ? [255, 255, 255, isViol ? 230 : NODE_ICON_ALPHA] as [number, number, number, number]
          : [160, 160, 160, 80] as [number, number, number, number],
        getSize: (n) => nodeSizeM() * Math.cos(clampLat(n.lat) * Math.PI / 180),
        sizeUnits: "meters",
        sizeMinPixels: 0,
        sizeMaxPixels: NODE_MAX_PX * 2,
        pickable: true,
        wrapLongitude: true,
        updateTriggers: { getIcon: violHash, getColor: [violHash, selectionHash] },
      }),
    );
  }

  if (rt.ST.showMesh && rt.meshNodes.length) {
    // In inspect mode for hierarchical graphs derive the relevant node types directly
    // from the active subgraph definition — ST.activeNodeTypes can be stale during
    // async mode transitions, causing the filter to produce an empty array.
    let meshTypeFilter: Set<string>;
    if (rt.graphMeta.is_hierarchical) {
      if (rt.ST.violation) {
        const sg = rt.graphMeta.subgraphs.find((s) => s.key === rt.ST.activeInspectSubgraph);
        meshTypeFilter = sg ? new Set([sg.src, sg.tgt]) : rt.ST.activeNodeTypes;
      } else {
        meshTypeFilter = rt.ST.activeNodeTypes;
      }
    } else {
      meshTypeFilter = new Set<string>(); // unused — non-hierarchical skips filter
    }
    const visibleMesh = rt.graphMeta.is_hierarchical
      ? rt.meshNodes.filter((n) => meshTypeFilter.has(n.type))
      : rt.meshNodes;

    const meshNodeFillColor = (id: number): [number, number, number, number] =>
      meshHighlighted(id)
        ? hexToRgba(NODE_MESH, NODE_ICON_ALPHA) as [number, number, number, number]
        : hexToGrayRgba(NODE_MESH, 150);

    const meshNodeLineColor = (id: number): [number, number, number, number] =>
      meshHighlighted(id)
        ? hexToRgba(TEXT, NODE_ICON_ALPHA) as [number, number, number, number]
        : hexToGrayRgba(TEXT, 150);

    if (!isViol) {
      layers.push(
        new ScatterplotLayer<NodeDatum>({
          id: "mesh-nodes",
          data: visibleMesh,
          getPosition: (n) => [n.lon, clampLat(n.lat)],
          getRadius: (n) => nodeSizeM() * MESH_SIZE_SCALE * 0.5 * Math.cos(clampLat(n.lat) * Math.PI / 180) * nodeLevelBoost(n.type, rt.graphMeta.n_levels),
          radiusUnits: "meters",
          radiusMinPixels: 0,
          radiusMaxPixels: NODE_MAX_PX,
          stroked: true,
          filled: true,
          getLineWidth: (n) => nodeSizeM() * MESH_SIZE_SCALE * (1 / NODE_BORDER_DIVISOR) * Math.cos(clampLat(n.lat) * Math.PI / 180) * nodeLevelBoost(n.type, rt.graphMeta.n_levels),
          lineWidthUnits: "meters",
          getFillColor: (n) => meshNodeFillColor(n.id),
          getLineColor: (n) => meshNodeLineColor(n.id),
          pickable: true,
          wrapLongitude: true,
          updateTriggers: { getFillColor: selectionHash, getLineColor: selectionHash },
        }),
      );
    } else {
      layers.push(
        new ScatterplotLayer<NodeDatum>({
          id: "mesh-nodes-inspect",
          data: visibleMesh,
          getPosition: (n) => [n.lon, clampLat(n.lat)],
          getRadius: (n) => nodeSizeM() * MESH_SIZE_SCALE * 0.5 * Math.cos(clampLat(n.lat) * Math.PI / 180) * nodeLevelBoost(n.type, rt.graphMeta.n_levels),
          radiusUnits: "meters",
          radiusMinPixels: 0,
          radiusMaxPixels: NODE_MAX_PX,
          stroked: true,
          filled: true,
          getLineWidth: (n) => nodeSizeM() * MESH_SIZE_SCALE * (1 / NODE_BORDER_DIVISOR) * Math.cos(clampLat(n.lat) * Math.PI / 180) * nodeLevelBoost(n.type, rt.graphMeta.n_levels),
          lineWidthUnits: "meters",
          getLineColor: (n) => meshNodeLineColor(n.id),
          getFillColor: (n) => {
            if (!meshHighlighted(n.id)) return hexToGrayRgba(NODE_MESH, 150);
            const d = meshDegArr[n.id] ?? 0;
            if (d >= meshDegHi) return hexToRgba(VIOL_ABOVE, 230) as [number, number, number, number];
            if (d <= meshDegLo) return hexToRgba(VIOL_BELOW, 230) as [number, number, number, number];
            return hexToRgba(VIOL_NEUTRAL, 180) as [number, number, number, number];
          },
          pickable: true,
          wrapLongitude: true,
          updateTriggers: { getFillColor: [violHash, selectionHash], getLineColor: selectionHash },
        }),
      );
    }
  }


  return layers;
};

export const buildCoastlineLayer = (): GeoJsonLayer | null => {
  if (!rt.coastlineGeoJsonClipped) return null;
  const stroke = getComputedStyle(document.documentElement)
    .getPropertyValue("--text-dim").trim() || TEXT_DIM;
  return new GeoJsonLayer({
    id: "explain-coastline",
    data: rt.coastlineGeoJsonClipped as GeoJSON.FeatureCollection,
    stroked: true,
    filled: false,
    lineWidthMinPixels: 1,
    getLineColor: hexToRgba(stroke, 255),
    pickable: false,
    parameters: { depthTest: false },
  });
};

export const rebuildExplainLayers = (): void => {
  if (!rt.deckInstance || !rt.deckReady) { console.log("[Explain] rebuildExplainLayers skipped — deck not ready", { deckInstance: !!rt.deckInstance, deckReady: rt.deckReady }); return; }
  if (rt.currentMode !== "explain") return;
  const layers: unknown[] = [];
  const heatmap = buildHeatmapLayer();
  if (heatmap) layers.push(heatmap);
  const coastline = buildCoastlineLayer();
  if (coastline) layers.push(coastline);
  const hoverRing = buildHoverRingLayer(rt.currentExplainHoveredNode);
  if (hoverRing) layers.push(hoverRing);
  const ring = buildSelectionRingLayer(ExST.node);
  if (ring) layers.push(ring);
  console.log("[Explain] rebuildExplainLayers → layer ids:", layers.map((l: unknown) => (l as { id: string }).id));
  rt.deckInstance.setProps({ layers: layers as never[] });
};

/** @param force draw even while violation thresholds are still loading. Only fetchGraphMetrics
 *  should pass this, once it knows whether thresholds arrived. */
export const renderLayers = (force = false): void => {
  if (!rt.deckInstance || !rt.deckReady) return;
  // Switching subgraphs clears violMetricsReady and refetches. In that gap buildLayers falls
  // back to explore colouring, which is indistinguishable from a genuine "nothing violates"
  // result — the most misleading thing this view can show, and it fires on every switch
  // because pan/zoom and the geometry fetch both render before the metrics land. Hold the
  // previous frame instead; fetchGraphMetrics forces a draw as soon as it settles.
  if (!force && rt.currentMode !== "explain" && rt.ST.violation && !rt.violMetricsReady) return;
  if (rt.currentMode === "explain") {
    rebuildExplainLayers();
  } else {
    rt.deckInstance.setProps({ layers: buildLayers() as never[] });
  }
};

export const initDeck = (): void => {
  const c = rt.leafMap.getCenter();
  const sz = rt.leafMap.getSize();
  rt.deckInstance = new Deck({
    canvas: rt.deckCanvas,
    width: sz.x,
    height: sz.y,
    controller: false,
    deviceProps: { type: "webgl" },
    views: [new MapView({ id: "map", repeat: true })],
    initialViewState: {
      map: {
        longitude: c.lng,
        latitude: c.lat,
        zoom: rt.leafMap.getZoom() - 1,
        pitch: 0,
        bearing: 0,
      },
    },
    layers: [],
    onLoad: () => {
      resizeDeck();
      rt.deckReady = true;
      syncDeckView();
      renderLayers();
    },
  });
};
