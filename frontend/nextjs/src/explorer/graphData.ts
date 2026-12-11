import { setLoading, setLoadingText } from "./dom";
import { computeViolationTotals, fetchGraphMetrics, thresholdCache } from "./inspect";
import { renderLayers } from "./layers";
import { rt } from "./runtime";
import { updateGraphStats, updateHeaderCounts, updateInfoPanel, updateViolationStats } from "./statsPanel";
import { FETCH_DEBOUNCE_MS } from "../lib/explorerConstants";
import { MERC_MAX, bboxContains, haversineM, lonInRange } from "../lib/geo";
import { UPLOAD_FILE_SCHEMAS, inferGraphNameFromFiles, normalizeExplainModelRecord, normalizeGraphRecord, readUploadError } from "../lib/graphCatalog";
import type { ApiEdge, EdgeDatum, ExplainModelRecord, GraphRecord, GraphStatsMeta, NodeDatum, SubgraphKey, ViolGraphType } from "../types/explorer";
import { graphEdgesUrl, graphMetaUrl, graphNodesUrl, graphsUrl, modelsUrl } from "../api/endpoints";
import { ui } from "./bridges";
/** Graph data: viewport-bounded fetching, the bbox cache, neighbour lookups, uploads. */

export const getBbox = (): { min_lat: number; max_lat: number; min_lon: number; max_lon: number } => {
  const b = rt.leafMap.getBounds();
  const min_lat = b.getSouth() <= -(MERC_MAX - 1) ? -90 : b.getSouth();
  const max_lat = b.getNorth() >= (MERC_MAX - 1) ? 90 : b.getNorth();
  return { min_lat, max_lat, min_lon: b.getWest(), max_lon: b.getEast() };
};

export const bboxParams = (
  bbox: ReturnType<typeof getBbox>,
  prev: ReturnType<typeof getBbox> | null,
): URLSearchParams => {
  const p: Record<string, number> = {
    min_lat: bbox.min_lat,
    max_lat: bbox.max_lat,
    min_lon: bbox.min_lon,
    max_lon: bbox.max_lon,
  };
  if (prev) {
    p.prev_min_lat = prev.min_lat;
    p.prev_max_lat = prev.max_lat;
    p.prev_min_lon = prev.min_lon;
    p.prev_max_lon = prev.max_lon;
  }
  const stringParams: Record<string, string> = {};
  Object.entries(p).forEach(([k, v]) => { stringParams[k] = String(v); });
  return new URLSearchParams(stringParams);
};

export const inBbox = (node: { lat: number; lon: number }, bbox: ReturnType<typeof getBbox>): boolean =>
  node.lat >= bbox.min_lat && node.lat <= bbox.max_lat && lonInRange(node.lon, bbox.min_lon, bbox.max_lon);

export const edgeKey = (e: EdgeDatum): string => `${e.source}:${e.target}`;

export const isBboxCoveredByCache = (bbox: ReturnType<typeof getBbox>): boolean =>
  rt.fetchedBboxes.some((cached) => bboxContains(cached, bbox));

export const bumpCacheEpoch = (): void => { rt.cacheEpoch++; };

export const sameBbox = (
  a: ReturnType<typeof getBbox>, b: ReturnType<typeof getBbox>,
): boolean =>
  a.min_lat === b.min_lat && a.max_lat === b.max_lat &&
  a.min_lon === b.min_lon && a.max_lon === b.max_lon;

// Materialises the visible node/edge sets out of the full caches.
//
// This is O(everything cached), not O(visible): Object.values over each cache allocates an
// array of every entry before filtering it. Because every edge must remain visible at every
// zoom, those caches converge on the whole graph — 675k grid nodes and 2M m2g edges — so this
// is the most expensive thing on the pan path, and it is on the "cache hit" fast path too.
//
// It cannot be made cheaper without a spatial index (see LARGE_GRAPH_PERFORMANCE.md), but it
// can be skipped: the result is a pure function of (bbox, cache contents), so a repeat call
// with both unchanged returns the arrays already in hand. That also preserves array identity,
// which is what keeps the longestFirst and computeDegrees memos warm across redraws.
export const refreshVisibleDataFromCache = (bbox: ReturnType<typeof getBbox>): void => {
  if (rt._lastRefresh && rt._lastRefresh.epoch === rt.cacheEpoch && sameBbox(rt._lastRefresh.bbox, bbox)) return;
  rt._lastRefresh = { bbox, epoch: rt.cacheEpoch };
  rt.visibleDataToken++;
  rt.gridNodes = Object.values(rt.cachedGridById).filter((n) => inBbox(n, bbox));
  rt.meshNodes = Object.values(rt.cachedMeshByKey).filter((n) => inBbox(n, bbox));

  rt.gridById = {};
  rt.meshById = {};
  rt.gridNodes.forEach((n) => { rt.gridById[n.id] = n; });
  rt.meshNodes.forEach((n) => { rt.meshById[n.id] = n; });

  for (const key of Object.keys(rt.edgesCache)) {
    rt.edgesStore[key] = Object.values(rt.edgesCache[key]).filter((e) => inBbox(e.src, bbox) || inBbox(e.tgt, bbox));
  }
};

export const buildEdges = (apiEdges: ApiEdge[]): EdgeDatum[] =>
  apiEdges.map((e) => ({
    src: { id: e.source, lat: e.src_lat, lon: e.src_lon },
    tgt: { id: e.target, lat: e.tgt_lat, lon: e.tgt_lon },
    source: e.source,
    target: e.target,
    len: haversineM(e.src_lat, e.src_lon, e.tgt_lat, e.tgt_lon),
  }));

// Longest-first draw order for M2M edges, memoized per subgraph.
//
// The order only matters so that long edges are drawn under short ones, and it depends solely
// on the edge set — but it sat inside buildLayers, which reruns on every pan, zoom, selection
// and slider move. On the ocean graph's 166k-edge m2m_0 that was a copy plus a comparator
// sort of 166k objects per render. Keyed on the array identity: refreshVisibleDataFromCache
// assigns a fresh array whenever the visible set changes, so identity is exactly the right
// invalidation signal.
export const _sortedEdgeCache = new Map<string, { src: EdgeDatum[]; sorted: EdgeDatum[] }>();

export const longestFirst = (key: string, edges: EdgeDatum[]): EdgeDatum[] => {
  const hit = _sortedEdgeCache.get(key);
  if (hit && hit.src === edges) return hit.sorted;
  const sorted = [...edges].sort((a, b) => b.len - a.len);
  _sortedEdgeCache.set(key, { src: edges, sorted });
  return sorted;
};

export const getMeshNeighborIds = (selectedId: number): Set<number> => {
  const neighbors = new Set<number>();
  for (const key of Object.keys(rt.edgesStore)) {
    if (key !== "m2m" && !key.startsWith("m2m_")) continue;
    for (const edge of rt.edgesStore[key]) {
      if (edge.source === selectedId) neighbors.add(edge.target);
      else if (edge.target === selectedId) neighbors.add(edge.source);
    }
  }
  return neighbors;
};

export const getConnectedGridNodeIds = (selectedId: number): Set<number> => {
  const connected = new Set<number>();
  for (const edge of rt.edgesStore["g2m"] ?? []) {
    if (edge.target === selectedId) connected.add(edge.source);
  }
  for (const edge of rt.edgesStore["m2g"] ?? []) {
    if (edge.source === selectedId) connected.add(edge.target);
  }
  return connected;
};

export const getConnectedMeshNodeIds = (selectedId: number): Set<number> => {
  const connected = new Set<number>();
  for (const edge of rt.edgesStore["g2m"] ?? []) {
    if (edge.source === selectedId) connected.add(edge.target);
  }
  for (const edge of rt.edgesStore["m2g"] ?? []) {
    if (edge.target === selectedId) connected.add(edge.source);
  }
  return connected;
};

export const computeDegrees = (): Record<number, number> => {
  const subgraphs = [...rt.ST.activeSubgraphs].sort().join(",");
  if (rt._degreeCache && rt._degreeCache.token === rt.visibleDataToken && rt._degreeCache.subgraphs === subgraphs) {
    return rt._degreeCache.deg;
  }
  const deg = computeDegreesUncached();
  rt._degreeCache = { token: rt.visibleDataToken, subgraphs, deg };
  return deg;
};

export const computeDegreesUncached = (): Record<number, number> => {
  const deg: Record<number, number> = {};
  rt.gridNodes.forEach((n) => { deg[n.id] = 0; });
  rt.meshNodes.forEach((n) => { deg[n.id] = 0; });
  const inc = (id: number): void => { if (id in deg) deg[id] += 1; };
  for (const key of Object.keys(rt.edgesStore)) {
    if (!rt.ST.activeSubgraphs.has(key)) continue;
    // Symmetric subgraphs (e.g. M2M) store both A→B and B→A. Only count the
    // source side so each node is counted once per unique neighbor, not twice.
    const sg = rt.graphMeta.subgraphs.find((s) => s.key === key);
    const isSymmetric = sg ? sg.src === sg.tgt : false;
    rt.edgesStore[key].forEach((e) => {
      inc(e.source);
      if (!isSymmetric) inc(e.target);
    });
  }
  return deg;
};

export const fetchGraphCatalog = async (): Promise<GraphRecord[]> => {
  const response = await fetch(graphsUrl(rt.API));
  if (!response.ok) {
    throw new Error(await readUploadError(response));
  }

  const payload = (await response.json()) as unknown;
  const rows = Array.isArray(payload)
    ? payload
    : payload && typeof payload === "object" && Array.isArray((payload as { graphs?: unknown[] }).graphs)
      ? (payload as { graphs: unknown[] }).graphs
      : [];

  return rows
    .map((item) => normalizeGraphRecord(item))
    .filter((item): item is GraphRecord => item != null)
    .sort((a, b) => {
      const aT = Date.parse(a.updated_at ?? a.created_at ?? "") || 0;
      const bT = Date.parse(b.updated_at ?? b.created_at ?? "") || 0;
      if (aT !== bT) return bT - aT;
      return a.name.localeCompare(b.name);
    });
};

export const fetchModelCatalog = async (): Promise<ExplainModelRecord[]> => {
  const response = await fetch(modelsUrl(rt.API));
  if (!response.ok) {
    throw new Error(await readUploadError(response));
  }

  const payload = (await response.json()) as unknown;
  const rows = Array.isArray(payload)
    ? payload
    : payload && typeof payload === "object" && Array.isArray((payload as { models?: unknown[] }).models)
      ? (payload as { models: unknown[] }).models
      : [];

  return rows
    .map((item) => normalizeExplainModelRecord(item))
    .filter((item): item is ExplainModelRecord => item != null)
    .sort((a, b) => {
      const aT = Date.parse(a.updated_at ?? a.created_at ?? "") || 0;
      const bT = Date.parse(b.updated_at ?? b.created_at ?? "") || 0;
      if (aT !== bT) return bT - aT;
      return a.name.localeCompare(b.name);
    });
};

export const resetGraphData = (): void => {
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
  rt.fetchGen = 0;
  if (rt.fetchTimer) {
    clearTimeout(rt.fetchTimer);
    rt.fetchTimer = null;
  }

  rt.fullGraphSrcDeg = new Uint16Array(0);
  rt.fullGraphTgtDeg = new Uint16Array(0);
  rt.fullGraphLengths = new Float32Array(0);
  rt.fullGraphBounds = { srcDegMin: 0, srcDegMax: 0, tgtDegMin: 0, tgtDegMax: 0, lengthMin: 0, lengthMax: 0 };
  rt.derivedMetrics = null;
  rt.graphMeta = { n_grid: 0, grid_spacing_deg: 0, n_mesh: 0, n_edges_g2m: 0, n_edges_m2m: 0, n_edges_m2g: 0, is_hierarchical: false, n_levels: 1, node_types: [], node_counts: {}, subgraphs: [] };
  rt.violTotals = { srcLo: 0, srcHi: 0, tgtLo: 0, tgtHi: 0, edgeLo: 0, edgeHi: 0 };
  rt.violMetricsReady = false;
  // Thresholds belong to the graph they were set on — drop the in-memory copies so the
  // next graph hydrates from its own persisted entry (or from its metric bounds).
  for (const k of Object.keys(thresholdCache)) delete thresholdCache[k as SubgraphKey];
  rt.ST.selected = null;
};

export const reloadActiveGraphData = async (): Promise<void> => {
  resetGraphData();
  renderLayers();
  updateGraphStats();
  updateHeaderCounts();
  updateInfoPanel();

  setLoadingText("Loading...");
  await fetchGraphMeta();
  // After loading new graph meta, ensure activeInspectSubgraph is valid for this graph.
  // A stale key from the previous graph would cause the violations endpoint to 404.
  const validKeys = new Set(rt.graphMeta.subgraphs.map((s) => s.key));
  if (!validKeys.has(rt.ST.activeInspectSubgraph)) {
    rt.ST.activeInspectSubgraph = rt.graphMeta.subgraphs.find((s) => s.edge === "g2m")?.key ?? rt.graphMeta.subgraphs[0]?.key ?? "g2m";
    // Keep the sidebar's controlled value in sync — it drives the radio selection on inspect entry.
    ui.setActiveInspectSubgraph?.(rt.ST.activeInspectSubgraph);
  }
  if (rt.ST.violation) {
    await fetchGraphMetrics(rt.ST.activeInspectSubgraph);
  }
  await fetchAndRender();
};

export const uploadGraphFolder = async (files: File[]): Promise<GraphRecord> => {
  // Separate folder uploads (webkitRelativePath) from direct file uploads
  const folderFiles = files.filter((file) => {
    const isPt = file.name.toLowerCase().endsWith(".pt");
    const isRootFile = !file.webkitRelativePath || file.webkitRelativePath.split("/").length <= 2;
    return isPt && isRootFile && file.webkitRelativePath;  // Must have path for folder upload
  });

  const directFiles = files.filter((file) => {
    const isPt = file.name.toLowerCase().endsWith(".pt");
    return isPt && !file.webkitRelativePath;  // Direct file selection, no path
  });

  // Determine which upload type this is
  const uploadedFiles = folderFiles.length > 0 ? folderFiles : directFiles;
  
  if (!uploadedFiles.length) {
    throw new Error("Select either a folder containing .pt files or a single graph.pt file.");
  }

  const fileNames = new Set(uploadedFiles.map((file) => file.name));
  const matchesSchema = UPLOAD_FILE_SCHEMAS.some((schema) => 
    schema.every((name) => fileNames.has(name))
  );
  
  if (!matchesSchema) {
    throw new Error(
      "Unsupported format. Upload either:\n" +
      "1. An Anemoi graph (single graph.pt file), or\n" +
      "2. A neural-lam graph folder with required .pt files (grid_lat_lon.pt, mesh_lat_lon.pt, g2m/m2m/m2g edge files, etc.), or\n" +
      "3. An ocean graph folder (mesh_features.pt plus the g2m/m2g/m2m edge index and feature files) — positions are reconstructed server-side"
    );
  }

  const graphName = inferGraphNameFromFiles(uploadedFiles);
  const formData = new FormData();
  formData.append("name", graphName);
  formData.append("description", 
    uploadedFiles[0].name === "graph.pt" 
      ? "Anemoi graph uploaded"
      : `Uploaded from local folder ${graphName}`
  );
  
  uploadedFiles.forEach((file) => {
    formData.append("files", file, file.name);
  });

  setLoadingText("Uploading...");
  setLoading(true);

  const response = await fetch(graphsUrl(rt.API), {
    method: "POST",
    body: formData,
  });

  if (!response.ok) {
    throw new Error(await readUploadError(response));
  }

  const createdRaw = (await response.json()) as unknown;
  const created = normalizeGraphRecord(createdRaw);
  if (!created) {
    throw new Error("Upload succeeded but returned malformed graph metadata.");
  }
  rt.activeGraphId = created.graph_id;
  await reloadActiveGraphData();
  return created;
};

export const fetchAndRender = async (): Promise<void> => {
  rt.fetchGen++;
  const myGen = rt.fetchGen;
  setLoading(true);
  try {
    const bbox = getBbox();

    if (isBboxCoveredByCache(bbox)) {
      refreshVisibleDataFromCache(bbox);
      rt.prevBbox = bbox;
      if (rt.fetchGen !== myGen) { setLoading(false); return; }
      updateHeaderCounts();
      updateGraphStats();
      setLoading(false);
      renderLayers();
      if (rt.ST.violation) { computeViolationTotals(); updateViolationStats(); }
      return;
    }

    const prev = rt.prevBbox;
    const params = bboxParams(bbox, prev).toString();

    // Set by the catch handlers below. A bbox whose fetch was only partly served must not
    // be recorded in fetchedBboxes: that list is what isBboxCoveredByCache consults, so
    // marking it would pin the gap in place until the user pans somewhere new. Leaving it
    // out costs one repeated fetch and lets a transient failure heal on the next view change.
    let fetchIncomplete = false;

    // A failing subgraph yields no edges for that subgraph, not a failed render.
    //
    // Both promise groups below are awaited through Promise.all, which rejects as soon as
    // any one member does, so without this an error on a single /edges call aborts the whole
    // fetch: nodes included, every other subgraph included, and the map draws nothing. That
    // is the wrong failure shape for a tool whose subject is graphs with structural defects
    // -- the one subgraph the backend cannot serve is exactly the one worth looking at the
    // rest of the graph around. An error body is also not an array, so buildEdges would
    // throw on it a step later regardless of the HTTP status.
    const fetchEdge = (key: ViolGraphType): Promise<EdgeDatum[]> => {
      return fetch(graphEdgesUrl(rt.API, rt.activeGraphId, key, String(params)))
        .then((r) => {
          if (!r.ok) throw new Error(`HTTP ${r.status}`);
          return r.json() as Promise<ApiEdge[]>;
        })
        .then(buildEdges)
        .catch((err) => {
          console.warn(`edges/${key} failed — subgraph omitted from this fetch:`, err);
          fetchIncomplete = true;
          return [] as EdgeDatum[];
        });
    };

    const nodeTypes = rt.graphMeta.node_types.length > 0 ? rt.graphMeta.node_types : ["grid", "mesh"];
    const subgraphKeys = rt.graphMeta.subgraphs.length > 0
      ? rt.graphMeta.subgraphs.map((sg) => sg.key)
      : ["g2m", "m2m", "m2g"];

    const nodePromises = nodeTypes.map((nt) =>
      fetch(graphNodesUrl(rt.API, rt.activeGraphId, nt, String(params)))
        .then((r) => {
          if (!r.ok) throw new Error(`HTTP ${r.status}`);
          return r.json() as Promise<NodeDatum[]>;
        })
        .then((nodes) => ({ nt, nodes }))
        // Same reasoning as fetchEdge: one unservable node type must not blank the map.
        .catch((err) => {
          console.warn(`nodes/${nt} failed — node type omitted from this fetch:`, err);
          fetchIncomplete = true;
          return { nt, nodes: [] as NodeDatum[] };
        }),
    );
    const edgePromises = subgraphKeys.map((key) =>
      fetchEdge(key).then((edges) => ({ key, edges })),
    );

    const [nodeResults, edgeResults] = await Promise.all([
      Promise.all(nodePromises),
      Promise.all(edgePromises),
    ]);

    nodeResults.forEach(({ nt, nodes }) => {
      nodes.forEach((n) => {
        const node = { ...n, type: nt };
        if (nt === "grid") {
          rt.cachedGridById[node.id] = node;
        } else {
          rt.cachedMeshByKey[`${nt}:${node.id}`] = node;
        }
      });
    });
    edgeResults.forEach(({ key, edges }) => {
      if (!rt.edgesCache[key]) rt.edgesCache[key] = {};
      edges.forEach((e) => { rt.edgesCache[key][edgeKey(e)] = e; });
    });
    if (!fetchIncomplete) rt.fetchedBboxes.push(bbox);
    bumpCacheEpoch();

    refreshVisibleDataFromCache(bbox);

    if (rt.fetchGen !== myGen) { setLoading(false); return; }
    rt.prevBbox = bbox;
    updateHeaderCounts();
    updateGraphStats();
  } catch (err) {
    console.error("fetchAndRender:", err);
    setLoading(false);
    return;
  }
  setLoading(false);
  renderLayers();
  if (rt.ST.violation) { computeViolationTotals(); updateViolationStats(); }
};

export const scheduleFetch = (): void => {
  if (rt.currentMode === "explain") return;
  if (rt.fetchTimer) clearTimeout(rt.fetchTimer);
  rt.fetchTimer = setTimeout(() => {
    void fetchAndRender();
  }, FETCH_DEBOUNCE_MS);
};

export const fetchGraphMeta = async (): Promise<void> => {
  // Unlike the per-subgraph fetches in fetchAndRender, a failure here is whole-graph and is
  // rethrown rather than swallowed.
  //
  // Those handlers are deliberately tolerant: one unservable subgraph must still let the rest
  // of the graph draw, because a structurally broken subgraph is exactly what this tool exists
  // to look at. Meta is different — it carries node_types and the subgraph keys, so losing it
  // leaves fetchAndRender with nothing to request and the map draws nothing at all. Swallowed,
  // that is indistinguishable from an empty viewport, which is how a preset whose folder never
  // made it onto the deployment PVC presents: the picker lists it (seed_db keeps preset rows
  // even when the folder is absent), selecting it returns 503 on every route, and the user sees
  // a blank map with no explanation. Throwing puts the backend's message in front of them.
  const r = await fetch(graphMetaUrl(rt.API, rt.activeGraphId));
  if (!r.ok) {
    throw new Error(await readUploadError(r));
  }
  try {
    const data = (await r.json()) as Partial<GraphStatsMeta>;
    rt.graphMeta.n_grid = data.n_grid ?? 0;
    rt.graphMeta.grid_spacing_deg = data.grid_spacing_deg ?? 0;
    rt.graphMeta.n_mesh = data.n_mesh ?? 0;
    rt.graphMeta.n_edges_g2m = data.n_edges_g2m ?? 0;
    rt.graphMeta.n_edges_m2m = data.n_edges_m2m ?? 0;
    rt.graphMeta.n_edges_m2g = data.n_edges_m2g ?? 0;
    rt.graphMeta.is_hierarchical = data.is_hierarchical ?? false;
    rt.graphMeta.n_levels = data.n_levels ?? 1;
    rt.graphMeta.node_types = data.node_types ?? [];
    rt.graphMeta.node_counts = data.node_counts ?? {};
    rt.graphMeta.subgraphs = data.subgraphs ?? [];
    updateHeaderCounts();
    // Initialize activeSubgraphs from server metadata (show all by default)
    if (rt.graphMeta.subgraphs.length > 0) {
      rt.ST.activeSubgraphs = new Set(rt.graphMeta.subgraphs.map((sg) => sg.key));
    } else {
      rt.ST.activeSubgraphs = new Set(["g2m", "m2m", "m2g"]);
    }
    if (rt.graphMeta.node_types.length > 0) {
      rt.ST.activeNodeTypes = new Set(rt.graphMeta.node_types);
    } else {
      rt.ST.activeNodeTypes = new Set(["grid", "mesh"]);
    }
    rt.ST.showG2M = rt.ST.activeSubgraphs.has("g2m");
    rt.ST.showM2M = rt.ST.activeSubgraphs.has("m2m") || [...rt.ST.activeSubgraphs].some((k) => k.startsWith("m2m_"));
    rt.ST.showM2G = rt.ST.activeSubgraphs.has("m2g");
    rt.ST.showGrid = rt.ST.activeNodeTypes.has("grid");
    rt.ST.showMesh = [...rt.ST.activeNodeTypes].some((k) => k === "mesh" || k.startsWith("mesh_"));
    rt._savedExploreSubgraphs = new Set(rt.ST.activeSubgraphs);
    rt._savedExploreNodeTypes = new Set(rt.ST.activeNodeTypes);
    ui.setMetaLevels?.(rt.graphMeta.n_levels);
    ui.setMetaNodeCounts?.(rt.graphMeta.node_counts);
  } catch (err) {
    console.warn("fetchGraphMeta failed:", err);
  }
};
