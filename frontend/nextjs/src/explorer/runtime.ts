/**
 * Mutable runtime state of the explorer engine.
 *
 * The map, the deck.gl overlay and the graph caches are driven imperatively, outside
 * React's render cycle, because they update on every pan and zoom frame. Everything
 * those modules share lives on this one object, so any engine module can read and
 * assign it. React components do not read it directly; they are notified through the
 * bridges registered by the explorer shell.
 */

import type { Bbox, DegreeArray, DerivedMetrics, EdgeDatum, GraphRecord, GraphStatsMeta, NodeDatum, NodeType, STType, SubgraphKey, ThemeMode } from "../types/explorer";
import type { Deck, MapView } from "@deck.gl/core";
import { DEFAULT_EXPLAIN_MODEL_ID, GRAPH_ID } from "../lib/explorerConstants";
import type L from "leaflet";

export const rt = {
  cartoApiKey: "",
  API: "http://localhost:8080",
  gridNodes: [] as NodeDatum[],
  meshNodes: [] as NodeDatum[],
  gridById: {} as Record<number, NodeDatum>,
  meshById: {} as Record<number, NodeDatum>,
  edgesStore: {} as Record<SubgraphKey, EdgeDatum[]>,
  edgesCache: {} as Record<SubgraphKey, Record<string, EdgeDatum>>,
  cachedGridById: {} as Record<number, NodeDatum>,
  cachedMeshByKey: {} as Record<string, NodeDatum>,
  fetchedBboxes: [] as Array<{ min_lat: number; max_lat: number; min_lon: number; max_lon: number }>,
  prevBbox: null as Bbox | null,
  fetchGen: 0,
  activeGraphId: GRAPH_ID,
  activeExplainModelId: DEFAULT_EXPLAIN_MODEL_ID,
  ST: {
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
  } as STType,
  currentMode: "explore" as "explore" | "inspect" | "explain",
  // Snapshot of the explore-mode panel state, saved whenever handlePanelStateChange runs
  // outside inspect mode. Restored when switching back from inspect to explore so that
  // renderLayers() sees the correct active sets instead of the stale inspect-mode ones.
  _savedExploreSubgraphs: null as Set<SubgraphKey> | null,
  _savedExploreNodeTypes: null as Set<NodeType> | null,
  explainInitialized: false,
  // Set by bindUIHandlers so the useEffect URL restore can call setAppMode without coupling to its closure.
  _setAppMode: null as (((mode: "explore" | "inspect" | "explain") => void) | null),
  savedExploreMapView: null as { center: L.LatLng; zoom: number } | null,
  fullGraphSrcDeg: new Uint16Array(0) as DegreeArray,
  fullGraphTgtDeg: new Uint16Array(0) as DegreeArray,
  fullGraphLengths: new Float32Array(0) as Float32Array,
  // Scalars the backend reports alongside the arrays, so nothing has to scan for a min or max.
  fullGraphBounds: {
    srcDegMin: 0, srcDegMax: 0,
    tgtDegMin: 0, tgtDegMax: 0,
    lengthMin: 0, lengthMax: 0,
  },
  graphMeta: { n_grid: 0, grid_spacing_deg: 0, n_mesh: 0, n_edges_g2m: 0, n_edges_m2m: 0, n_edges_m2g: 0, is_hierarchical: false, n_levels: 1, node_types: [], node_counts: {}, subgraphs: [] } as GraphStatsMeta,
  violTotals: { srcLo: 0, srcHi: 0, tgtLo: 0, tgtHi: 0, edgeLo: 0, edgeHi: 0 },
  // True only after fetchGraphMetrics has completed for ST.activeInspectSubgraph.
  // Guards the early renderLayers() in setViolGraphType from applying stale thresholds.
  violMetricsReady: false,
  graphCatalog: [] as GraphRecord[],
  leafMap: undefined as unknown as L.Map,
  miniMap: undefined as unknown as L.Map,
  viewRect: undefined as unknown as L.Rectangle,
  viewRectWrap: undefined as unknown as L.Rectangle,
  activeTileLayer: undefined as unknown as L.TileLayer,
  activeMiniTileLayer: undefined as unknown as L.TileLayer,
  currentMapType: "map",
  currentThemeMode: "auto" as ThemeMode,
  systemDarkMq: null as MediaQueryList | null,
  deckCanvas: undefined as unknown as HTMLCanvasElement,
  deckInstance: null as Deck<MapView[]> | null,
  deckReady: false,
  isZoomAnimating: false,
  // rAF loop that mirrors Leaflet's live zoom transform onto the deck canvas.
  zoomRafId: 0,
  // Leaflet proxy scale captured at zoom-animation start; the deck canvas scale
  // is the current proxy scale divided by this baseline.
  zoomStartProxyScale: 1,
  fetchTimer: null as ReturnType<typeof setTimeout> | null,
  coastlineGeoJsonClipped: null as unknown | null,
  coastlineFetched: false,
  // Attribution fetch AbortControllers — A = Panel A (t-12h), B = Panel B (t-6h).
  // Both are aborted on any new node click. In "Compare variables" mode (F5/F6),
  // panel-specific V2/z2 changes abort only the corresponding controller.
  attributionAbortA: null as AbortController | null,
  attributionAbortB: null as AbortController | null,
  // Hovered grid-cell index in Explain mode — set by moveHandler, read by rebuildExplainLayers.
  currentExplainHoveredNode: null as number | null,
  GRID_ICON_ATLAS: null as HTMLCanvasElement | null,
  ARROW_ICON_ATLAS: null as HTMLCanvasElement | null,
  _toastShown: false,
  // Bumped whenever the node/edge caches are written or cleared. Pairs with the bbox below so a
  // rescan is skipped only when neither the viewport nor the cache contents have moved.
  cacheEpoch: 0,
  _lastRefresh: null as { bbox: Bbox; epoch: number } | null,
  // Degree map over the visible edges, memoized.
  //
  // Rebuilt by walking every edge in every active subgraph, and called from showNodeTooltip and
  // updateInfoPanel — so once per hover and once per selection. With the ocean graph that is a
  // multi-hundred-thousand-edge walk per mouse move. The result depends only on the visible edge
  // sets and the active subgraph selection, both of which change far less often than the cursor.
  _degreeCache: null as { token: number; subgraphs: string; deg: Record<number, number> } | null,
  // Bumped by refreshVisibleDataFromCache — the single place the visible edge/node sets change.
  visibleDataToken: 0,
  derivedMetrics: null as DerivedMetrics | null,
  // Commit the active subgraph's thresholds after a user edit, so they survive leaving
  // inspect mode and (via localStorage) a reload. Slider drags fire an event per pixel,
  // so the in-memory cache updates immediately while the storage write is debounced.
  thresholdPersistTimer: null as ReturnType<typeof setTimeout> | null,
};
