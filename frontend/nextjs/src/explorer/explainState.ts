import { N_GRID } from "./icons";
import { rt } from "./runtime";
import { ATTR_CACHE_CAPACITY, PRESSURE_LEVELS, SURF_VARS, VALID_COMPARE_MODES, VALID_EXPLAIN_VARS, VALID_METHODS } from "../lib/explorerConstants";
import { LRUCache } from "../lib/lru";
import type { AttributionResponse, ComponentPeaks, ExSTType, ExplainDecodeResult, PeakMarks } from "../types/explorer";
/** Explain-mode state, its URL encoding and the attribution response cache. */

/** Decode one timestep's top-3 into variable and level marks.
 *
 *  Column names carry their own layout: ERA5 atmospheric columns are "var@level",
 *  ERA5 surface variables and every ocean channel ("thetao_47m") are bare names that
 *  have no level. Splitting on "@" is therefore the whole decoding step, and it marks
 *  no level for exactly the columns that have none. */
export function decodePeakMarks(peaks: ComponentPeaks | null, t: string | null): PeakMarks {
  const empty: PeakMarks = { varRank: {}, levelRank: {} };
  if (!peaks || !t) return empty;
  const i = peaks.timestamps.indexOf(t);
  if (i < 0) return empty;
  const row = peaks.peak_top3[i];
  if (!row) return empty;

  const marks: PeakMarks = { varRank: {}, levelRank: {} };
  row.forEach((colIdx, k) => {
    if (colIdx < 0 || colIdx >= peaks.column_names.length) return;   // -1 padding
    const rank = k + 1;
    const name = peaks.column_names[colIdx];
    const at = name.indexOf("@");
    const variable = at >= 0 ? name.slice(0, at) : name;
    // A variable keeps its best rank: two of its levels can both be in the top 3.
    if (!(variable in marks.varRank) || rank < marks.varRank[variable]) {
      marks.varRank[variable] = rank;
    }
    if (at >= 0 && !(name in marks.levelRank)) marks.levelRank[name] = rank;
  });
  return marks;
}

// ── Explain mode state ──────────────────────────────────────────────────────

export const ExST: ExSTType = {
  t: "",
  v1: "total",
  z1: "sum",
  node: null,
  drawerOpen: false,
  drawerHeaderOnly: false,
  compareMode: "timestamps",
  pA_v2: null,
  pA_z2: null,
  pB_v2: null,
  pB_z2: null,
  z2Locked: false,
  method: "ixg",
  heatmapErrors: null,
  scaleRanges: null,
  attributionData: null,
  attributionDataB: null,
  variablesMeta: null,
  modelInfo: null,
  grid: null,
  timelineData: null,
  heatmapEverLoaded: false,
  sidebarOpen: false,
  z1MemoryByVar: {},
  availableTimestamps: new Set<string>(),
};

export const attrCache = new LRUCache<AttributionResponse>(ATTR_CACHE_CAPACITY);

// ── Explain mode helpers ────────────────────────────────────────────────────

export const isSurfaceVar = (varName: string): boolean =>
  (SURF_VARS as readonly string[]).includes(varName);

// Returns true if ExST.attributionData matches the current ExST target selection.
// Used by handleOpenAttribution to avoid redundant re-fetches.
export const isAttrCurrent = (): boolean => {
  const d = ExST.attributionData;
  if (!d) return false;
  const z1Level = ExST.z1 !== null && ExST.z1 !== "sum" ? Number(ExST.z1) : null;
  const methodMatches = ExST.method === "ixg" ? d.method === "ixg" : d.method.startsWith("ig_k");
  return (
    d.pred_time === ExST.t &&
    d.target.node === ExST.node &&
    d.target.variable === ExST.v1 &&
    d.target.level === z1Level &&
    methodMatches
  );
};

// Returns true if ExST.attributionDataB matches the current ExST target selection (Variables mode Panel B).
export const isAttrBCurrent = (): boolean => {
  const d = ExST.attributionDataB;
  if (!d) return false;
  const z1Level = ExST.z1 !== null && ExST.z1 !== "sum" ? Number(ExST.z1) : null;
  const methodMatches = ExST.method === "ixg" ? d.method === "ixg" : d.method.startsWith("ig_k");
  return (
    d.pred_time === ExST.t &&
    d.target.node === ExST.node &&
    d.target.variable === ExST.v1 &&
    d.target.level === z1Level &&
    methodMatches
  );
};

// ── Explain URL serialization ───────────────────────────────────────────────

export const encodeExplainState = (): URLSearchParams => {
  const p = new URLSearchParams();
  p.set("mode", "explain");
  if (ExST.t) p.set("t", ExST.t);
  p.set("v1", ExST.v1);
  // z1: omit entirely when v1 is a surface variable
  if (!isSurfaceVar(ExST.v1) && ExST.z1 !== null) p.set("z1", ExST.z1);
  if (ExST.node !== null) p.set("node", String(ExST.node));
  p.set("compare", ExST.compareMode);
  if (ExST.pA_v2) {
    p.set("pA_v2", ExST.pA_v2);
    // pA_z2: omit when pA_v2 is surface
    if (!isSurfaceVar(ExST.pA_v2) && ExST.pA_z2 !== null) p.set("pA_z2", ExST.pA_z2);
  }
  if (ExST.pB_v2) {
    p.set("pB_v2", ExST.pB_v2);
    // pB_z2: omit when pB_v2 is surface
    if (!isSurfaceVar(ExST.pB_v2) && ExST.pB_z2 !== null) p.set("pB_z2", ExST.pB_z2);
  }
  p.set("z2_locked", ExST.z2Locked ? "1" : "0");
  p.set("method", ExST.method);
  if (ExST.drawerHeaderOnly) p.set("drawer", "header");
  return p;
};

export const decodeExplainState = (params: URLSearchParams): ExplainDecodeResult => {
  let hadInvalidParams = false;

  const rawV1 = params.get("v1") ?? "total";
  const v1 = VALID_EXPLAIN_VARS.has(rawV1) ? rawV1 : (() => { hadInvalidParams = true; return "total"; })();

  // z1: ignored for surface variables; must be a valid hPa string, "sum", or absent
  let z1: string | null = null;
  if (!isSurfaceVar(v1)) {
    const rawZ1 = params.get("z1");
    if (rawZ1 === null) {
      z1 = "500";
    } else if (rawZ1 === "sum") {
      z1 = "sum";
    } else {
      const lvl = Number(rawZ1);
      z1 = (PRESSURE_LEVELS as readonly number[]).includes(lvl)
        ? rawZ1
        : (() => { hadInvalidParams = true; return "500"; })();
    }
  }

  const rawNode = params.get("node");
  let node: number | null = null;
  if (rawNode !== null) {
    const n = Number.parseInt(rawNode, 10);
    node = Number.isFinite(n) && n >= 0 && n < N_GRID ? n : (() => { hadInvalidParams = true; return null; })();
  }

  const rawCompare = params.get("compare") ?? "timestamps";
  const compareMode = VALID_COMPARE_MODES.has(rawCompare)
    ? (rawCompare as "timestamps" | "variables")
    : (() => { hadInvalidParams = true; return "timestamps" as const; })();

  const rawMethod = params.get("method") ?? "ixg";
  const method = VALID_METHODS.has(rawMethod)
    ? (rawMethod as "ixg" | "ig")
    : (() => { hadInvalidParams = true; return "ixg" as const; })();

  const decodeSourceVar = (key: string): string | null => {
    const raw = params.get(key);
    if (!raw) return null;
    // source vars can't be "total" — only specific variables
    const valid = VALID_EXPLAIN_VARS.has(raw) && raw !== "total";
    if (!valid) { hadInvalidParams = true; return null; }
    return raw;
  };

  const decodeSourceLevel = (varName: string | null, key: string): string | null => {
    if (!varName || isSurfaceVar(varName)) return null;
    const raw = params.get(key);
    if (raw === null) return null;
    if (raw === "sum") return "sum";
    const lvl = Number(raw);
    if ((PRESSURE_LEVELS as readonly number[]).includes(lvl)) return raw;
    hadInvalidParams = true;
    return null;
  };

  const pA_v2 = decodeSourceVar("pA_v2");
  const pA_z2 = decodeSourceLevel(pA_v2, "pA_z2");
  const pB_v2 = decodeSourceVar("pB_v2");
  const pB_z2 = decodeSourceLevel(pB_v2, "pB_z2");

  const rawZ2Locked = params.get("z2_locked");
  const z2Locked = rawZ2Locked === "1";

  const drawerHeaderOnly = params.get("drawer") === "header";

  const t = params.get("t") ?? "";

  return { t, v1, z1, node, compareMode, pA_v2, pA_z2, pB_v2, pB_z2, z2Locked, method, drawerHeaderOnly, hadInvalidParams };
};

// Called on settle events (mouseup, change) only — never on continuous input drag.
export const writeExplainUrl = (): void => {
  if (rt.currentMode !== "explain") return;
  const params = encodeExplainState();
  history.replaceState(null, "", "?" + params.toString());
};
