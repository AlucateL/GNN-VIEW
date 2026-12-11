import type { MapTypeConfig } from "../types/explorer";
/** Tunable constants of the explorer: map styles, node and edge rendering, fetch timing. */

export const DARK_MAP_URL = "https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png";

export const DARK_MAP_FILTER = "saturate(60%) brightness(0.88)";

export const GRAPH_ID = "1";

export const DEFAULT_EXPLAIN_MODEL_ID = "1";

export const FETCH_DEBOUNCE_MS = 400;

export const MAP_TYPES: Record<string, MapTypeConfig> = {
  map: {
    url: "https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png",
    opts: { subdomains: "abcd", maxZoom: 19 },
    attr: "&copy; <a href=\"https://osm.org\">OSM</a> &copy; <a href=\"https://carto.com\">CARTO</a>",
    filter: "saturate(35%) brightness(1.04)",
  },
  satellite: {
    url: "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
    opts: { maxZoom: 19 },
    attr: "&copy; Esri, Maxar, Earthstar Geographics",
    filter: "saturate(60%) brightness(0.93) opacity(72%)",
  },
  terrain: {
    url: "https://{s}.tile.opentopomap.org/{z}/{x}/{y}.png",
    opts: { subdomains: "abc", maxZoom: 17 },
    attr: "&copy; <a href=\"https://opentopomap.org\">OpenTopoMap</a> &copy; OSM",
    filter: "saturate(45%) brightness(1.0) opacity(72%)",
  },
};

// Recently fetched attribution responses, keyed on the full request URL (which
// encodes pred_time, target node/variable/level, method, and source params — a
// complete cache key). An LRU so flipping between already-visited timestamps (or
// re-selecting a node/source) is instant instead of re-running the integrated-
// gradients round-trip. The URL does NOT encode the active model, so this cache
// is cleared on model switch (see handleExplainModelSelect). Capacity is smaller
// than the field cache because each entry can be larger (many source arrays over
// visible nodes).
export const ATTR_CACHE_CAPACITY = 8;

export const SPRITE_SIZE = 256;

export const NODE_BORDER_DIVISOR = 24; // lower = thicker border, higher = thinner

export const NODE_ICON_ALPHA = 220;     // shared opacity for both grid and mesh icon layers (0-255)

// Node size is expressed in world units, so a fixed value that reads well on one grid
// blankets a denser one: 60 km is about a third of the gap on the 1.5° ERA5 grid, but twice
// the gap on a 0.25° ocean grid, so neighbours merge into a solid sheet. Size therefore
// scales with the graph's own grid spacing, reported by the backend as grid_spacing_deg.
//
// Calibration: at REFERENCE_SPACING_DEG the result is exactly NODE_SIZE_M, so the ERA5
// graphs render identically to before this became dynamic.
export const NODE_SIZE_M = 60000;

export const REFERENCE_SPACING_DEG = 1.5;   // ERA5 240×121 grid — the size above was tuned for it

export const EQUAL_AREA_NODES = true; // scale mesh circle up by 2/√π so it matches square visual weight

export const MESH_SIZE_SCALE = EQUAL_AREA_NODES ? 2 / Math.sqrt(Math.PI) : 1.0;

// ── Explain mode constants ──────────────────────────────────────────────────
export const ATM_VARS = ["geopotential", "specific_humidity", "temperature", "u_component_of_wind", "v_component_of_wind", "vertical_velocity"] as const;

export const SURF_VARS = ["2m_temperature", "10m_u_component_of_wind", "10m_v_component_of_wind", "mean_sea_level_pressure", "total_precipitation_6hr"] as const;

export const PRESSURE_LEVELS = [50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000] as const;

// ── Saved xai configuration chips — a "flagged" (target v1@z1, node, t) snapshot
// the user can jump back to. In-memory only; FIFO-evicted beyond this cap.
export const MAX_SAVED_EXPLAIN_CONFIGS = 6;

export const VALID_EXPLAIN_VARS = new Set<string>([...ATM_VARS, ...SURF_VARS, "total"]);

export const VALID_COMPARE_MODES = new Set(["timestamps", "variables"]);

export const VALID_METHODS = new Set(["ixg", "ig"]);

// Edge alpha: 0–255. Adjust these to taste.
export const EDGE_ALPHA_NORMAL = 80;      // normal view — all edges

export const EDGE_ALPHA_VIOL_NEUTRAL = 45;   // violation mode — non-flagged (grey) edges

// Scale fade: edges shorter than (viewport width × THRESHOLD_FRAC) fade toward FLOOR × their normal alpha.
// Raise THRESHOLD_FRAC to start fading later (less aggressive). Lower FLOOR toward 0 for stronger fade.
// POWER > 1 makes short edges fade much harder while barely affecting edges near the threshold.
export const ZOOM_FADE_THRESHOLD_FRAC = 0.10;  // edge must span this fraction of viewport to be fully opaque

export const ZOOM_FADE_MAX_ALPHA = 140;        // alpha for edges at/above threshold (decoupled from EDGE_ALPHA_NORMAL)

export const ZOOM_FADE_FLOOR = 0.10;          // minimum alpha multiplier (× ZOOM_FADE_MAX_ALPHA) for shortest edges

export const ZOOM_FADE_POWER = 1;             // 1 = linear, 2 = quadratic, 3 = cubic
