/** Shared types of the graph explorer: graph data, UI state, API payloads. */

import type { MonthBand } from "../components/gnn/ExplainTimeline";

export type SubgraphKey = string;

export type ViolGraphType = SubgraphKey;

export type NodeType = string;

export type SubgraphDef = { key: string; src: string; edge: string; tgt: string; label: string; plot: "lollipop" | "histogram"; n_edges?: number };

export type NodeDatum = {
  id: number;
  lat: number;
  lon: number;
  type: NodeType;
};

export type ApiEdge = {
  source: number;
  target: number;
  src_lat: number;
  src_lon: number;
  tgt_lat: number;
  tgt_lon: number;
  features?: { f0?: number };
};

export type EdgeDatum = {
  src: { id: number; lat: number; lon: number };
  tgt: { id: number; lat: number; lon: number };
  source: number;
  target: number;
  len: number;
};

export type STType = {
  showGrid: boolean;
  showMesh: boolean;
  showG2M: boolean;
  showM2M: boolean;
  showM2G: boolean;
  selected: NodeDatum | null;
  violation: boolean;
  activeInspectSubgraph: SubgraphKey;
  srcDegMin: number;
  srcDegMax: number;
  tgtDegMin: number;
  tgtDegMax: number;
  lenSliderMax: number;
  srcDegLogScaleX: boolean;
  srcDegLogScaleY: boolean;
  tgtDegLogScaleX: boolean;
  tgtDegLogScaleY: boolean;
  lenLogScaleX: boolean;
  lenLogScaleY: boolean;
  zoomFade: boolean;
  activeSubgraphs: Set<SubgraphKey>;
  activeNodeTypes: Set<NodeType>;
};

export type MapTypeConfig = {
  url: string;
  opts: L.TileLayerOptions;
  attr: string;
  filter: string;
};

export type ThemeMode = "dark" | "light" | "auto";

export type PerSubgraphThresholds = {
  srcDegLo: number; srcDegHi: number;
  tgtDegLo: number; tgtDegHi: number;
  lengthLo: number; lengthHi: number;
};

export type GraphStatsMeta = {
  n_grid: number;
  grid_spacing_deg: number;   // 0 until the backend reports it
  n_mesh: number;
  n_edges_g2m: number;
  n_edges_m2m: number;
  n_edges_m2g: number;
  is_hierarchical: boolean;
  n_levels: number;
  node_types: string[];
  node_counts: Record<string, number>;
  subgraphs: SubgraphDef[];
};

export type GraphRecord = {
  graph_id: string;
  name: string;
  description?: string | null;
  folder_path: string;
  created_at?: string | null;
  updated_at?: string | null;
};

export type GNNExplorerProps = {
  apiBaseUrl: string;
  cartoApiKey?: string;
};

// ── Explain mode types ──────────────────────────────────────────────────────

export type ScaleRanges = {
  single_component: number;
  variable_total: number;
  total_by_level: number;
  global_total: number;
};

export type VariablesMeta = {
  atm_vars: string[];
  surf_vars: string[];
  levels: number[];
  is_ocean?: boolean;
  state_vars?: string[];
  /** Whether the backend can afford an attribution pass for this model. Absent on older
   *  backends, which is treated as available — only an explicit `false` blocks. */
  attribution_available?: boolean;
};

export type ModelInfo = {
  model_id?: string;
  name: string;
  path: string;
  key?: string;
  loaded_at?: string;
};

export type ExplainModelRecord = {
  model_id: string;
  name: string;
  description?: string | null;
  model_path: string;
  /** Dataset the model runs against ("era5" | "ocean"). Backend defaults it to "era5". */
  domain: string;
  created_at?: string | null;
  updated_at?: string | null;
};

export type GridData = {
  lat: number[];
  lon: number[];
  /** Grid step in degrees; heatmap cells are sized from it. */
  grid_spacing_deg?: number;
};

export type TimelineData = {
  range_start: string;
  range_end: string;
  timestamps: string[];
  mean_error: number[];
  /** null on artifacts written before these series existed — their chips are disabled. */
  peak_error?: number[] | null;
  error_concentration?: number[] | null;
  month_bands?: MonthBand[];
  /** Subset of `timestamps` the active window can actually run inference for. The RMSE curve
   *  is precomputed over a wider range than the shipped data chunks cover — the ocean image
   *  carries 31 scored dates but only 8 loadable ones — so selection must come from here,
   *  never from `timestamps`, or the user can click a date that 404s on every field fetch. */
  covered_timestamps?: string[];
};

/** Per-timestep top-3 peak components, from /prediction_errors/timeline/components.
 *  Absent (404) for models whose timeline artifact predates peak_top3. */
export type ComponentPeaks = {
  timestamps: string[];
  /** Indices into column_names; -1 pads a domain with fewer than three components. */
  peak_top3: number[][];
  column_names: string[];
};

/** Which variables / levels to mark at one timestep, by rank 1..3. */
export type PeakMarks = {
  /** variable name -> best (lowest) rank among its components */
  varRank: Record<string, number>;
  /** "variable@level" -> rank */
  levelRank: Record<string, number>;
};

export type LoadedWindow = {
  range_start: string;
  range_end: string;
  timestamps: string[];
};

export type SourceRankingEntry = {
  variable: string;
  level: number | null;
  score: number;
  score_prev_prev: number;
  score_prev: number;
  percentage?: number;
};

export type AttributionResponse = {
  attributions_prev_prev: Record<string, number[]>;
  attributions_prev: Record<string, number[]>;
  target: { variable: string; level: number | null; node: number };
  sources: string[];
  n_nodes: number;
  method: string;
  steps: number | null;
  pred_time: string;
  source_ranking: SourceRankingEntry[];
  visible_indices: number[];
  cache_status?: "mem-hit" | "disk-hit" | "compute" | "mem-miss";
};

export type ExSTType = {
  t: string;
  v1: string;
  z1: string | null;
  node: number | null;
  drawerOpen: boolean;
  drawerHeaderOnly: boolean;
  compareMode: "timestamps" | "variables";
  pA_v2: string | null;
  pA_z2: string | null;
  pB_v2: string | null;
  pB_z2: string | null;
  z2Locked: boolean;
  method: "ixg" | "ig";
  heatmapErrors: number[] | null;
  scaleRanges: ScaleRanges | null;
  attributionData: AttributionResponse | null;
  attributionDataB: AttributionResponse | null;
  variablesMeta: VariablesMeta | null;
  modelInfo: ModelInfo | null;
  grid: GridData | null;
  timelineData: TimelineData | null;
  heatmapEverLoaded: boolean;
  sidebarOpen: boolean;
  z1MemoryByVar: Record<string, string>;
  availableTimestamps: Set<string> | null;
};

// Full-graph metric arrays for the active inspect subgraph, as typed arrays decoded from the
// binary /graph_metrics container. Typed rather than number[] because the ocean subgraphs make
// these large — m2g carries 675,219 degrees and 2,011,528 lengths — and every consumer either
// indexes them by node id or runs a threshold query over them.
//
// fullGraphLengths is ASCENDING (the backend sorts it). Do not reorder it: countLE/countGE and
// binCountsSorted rely on that, and it is what keeps slider drags off the O(E) path.
export type DegreeArray = Uint16Array | Uint32Array;

export type SavedExplainConfig = {
  id: string;
  v1: string;
  z1: string | null;
  node: number;
  t: string;
  label: string;
};

export type ExplainDecodeResult = {
  t: string;
  v1: string;
  z1: string | null;
  node: number | null;
  compareMode: "timestamps" | "variables";
  pA_v2: string | null;
  pA_z2: string | null;
  pB_v2: string | null;
  pB_z2: string | null;
  z2Locked: boolean;
  method: "ixg" | "ig";
  drawerHeaderOnly: boolean;
  hadInvalidParams: boolean;
};

// ── Per-subgraph derived metrics, computed once per fetch ────────────────────
//
// These depend only on the metric arrays, never on the slider positions, but every consumer
// of them sits behind a slider handler. Memoizing on the subgraph key keeps them off the
// drag path; fetchGraphMetrics is the only thing that invalidates them.
export type DerivedMetrics = {
  key: SubgraphKey;
  srcEntries: { v: number; n: number }[];
  tgtEntries: { v: number; n: number }[];
  lengthShape: { discrete: boolean; clusters: { v: number; n: number }[] };
};

/** Header of the binary /graph_metrics container. See get_graph_metrics_route in
 *  backend/src/routes/graph.py for the byte layout. */
export type MetricsArraySpec = { offset: number; count: number; dtype: "uint16" | "uint32" | "float32" };

export type MetricsHeader = {
  arrays: { src_degrees: MetricsArraySpec; tgt_degrees: MetricsArraySpec; lengths: MetricsArraySpec };
  degree_lo: number; degree_hi: number;
  tgt_degree_lo: number; tgt_degree_hi: number;
  length_lo: number; length_hi: number;
  src_degree_min: number; src_degree_max: number;
  tgt_degree_min: number; tgt_degree_max: number;
  length_min: number; length_max: number;
};

export type Bbox = { min_lat: number; max_lat: number; min_lon: number; max_lon: number };
