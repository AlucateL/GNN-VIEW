import { strokeForLevel } from "../components/gnn/LeftPanel";
import { getEl } from "./dom";
import { computeDegrees } from "./graphData";
import { rt } from "./runtime";
import { VIOL_ABOVE, VIOL_BELOW } from "../lib/colors";
/** Left-panel statistics, header counts, selection details and violation legends. */

export const statRow = (icon: string, name: string, inView: number, total: number): string =>
  `<div class="stat-row">${icon}<span class="stat-name">${name}</span>` +
  `<span class="stat-val">${inView.toLocaleString()} in view / ${total > 0 ? total.toLocaleString() : "–"} total</span></div>`;

export const updateGraphStats = (): void => {
  let html = "";
  if (rt.graphMeta.subgraphs.length > 0) {
    // Hierarchical graph: per-level mesh nodes (coarsest first), then edges, then grid
    const L = rt.graphMeta.n_levels;
    const levelFromKey = (key: string): number => {
      const m = key.match(/_(\d+)$/);
      return m ? parseInt(m[1], 10) : 0;
    };
    const nodeIconSize = (lvl: number): number => Math.round(7 + 6 * lvl / Math.max(1, L - 1));
    if (L <= 1) {
      html += statRow(svgCircle("var(--mesh-color)", 10), "Mesh nodes", rt.meshNodes.length, rt.graphMeta.n_mesh);
    } else {
      for (let lvl = L - 1; lvl >= 0; lvl--) {
        const type = `mesh_${lvl}`;
        const inView = rt.meshNodes.filter((n) => n.type === type).length;
        const total = rt.graphMeta.node_counts[type] ?? 0;
        html += statRow(svgCircle("var(--mesh-color)", nodeIconSize(lvl)), `Mesh node L${lvl}`, inView, total);
      }
    }
    // Ordered m2m → mesh_up → mesh_down → g2m → m2g; within each group coarsest first
    const order = (key: string): number => {
      if (key.startsWith("m2m_") || key === "m2m") return 0;
      if (key.startsWith("mesh_up_"))   return 1;
      if (key.startsWith("mesh_down_")) return 2;
      if (key === "g2m") return 3;
      if (key === "m2g") return 4;
      return 5;
    };
    const sorted = [...rt.graphMeta.subgraphs].sort((a, b) => {
      const od = order(a.key) - order(b.key);
      if (od !== 0) return od;
      return levelFromKey(b.key) - levelFromKey(a.key);  // coarsest first within group
    });
    for (const sg of sorted) {
      const inView = rt.edgesStore[sg.key]?.length ?? 0;
      const lvl = levelFromKey(sg.key);
      const w = strokeForLevel(lvl, L);
      const icon = sg.key === "g2m"               ? svgArrow("var(--g2m-color)") :
                   sg.key === "m2g"               ? svgArrow("var(--m2g-color)") :
                   sg.key.startsWith("mesh_up_")  ? svgArrow("var(--mesh-color)", w) :
                   sg.key.startsWith("mesh_down_")? svgArrow("var(--mesh-color)", w) :
                                                    svgLine("var(--mesh-color)", w);
      html += statRow(icon, sg.label, inView, sg.n_edges ?? 0);
    }
    html += statRow(svgSquare("var(--grid-color)"), "Grid nodes", rt.gridNodes.length, rt.graphMeta.n_grid);
  } else {
    // Non-hierarchical (L=1): single M2M level uses mid-range weight
    const w1 = strokeForLevel(0, 1);
    html =
      statRow(svgLine("var(--mesh-color)", w1), "M2M edges", rt.edgesStore["m2m"]?.length ?? 0, rt.graphMeta.n_edges_m2m) +
      statRow(svgArrow("var(--g2m-color)"),     "G2M edges", rt.edgesStore["g2m"]?.length ?? 0, rt.graphMeta.n_edges_g2m) +
      statRow(svgArrow("var(--m2g-color)"),     "M2G edges", rt.edgesStore["m2g"]?.length ?? 0, rt.graphMeta.n_edges_m2g) +
      statRow(svgSquare("var(--grid-color)"),   "Grid nodes", rt.gridNodes.length, rt.graphMeta.n_grid);
  }
  getEl<HTMLDivElement>("stats-grid").innerHTML = html;
};

export const updateHeaderCounts = (): void => {
  const n = rt.graphMeta.n_grid + rt.graphMeta.n_mesh;
  const e = rt.graphMeta.is_hierarchical
    ? rt.graphMeta.subgraphs.reduce((sum, sg) => sum + (sg.n_edges ?? 0), 0)
    : rt.graphMeta.n_edges_g2m + rt.graphMeta.n_edges_m2m + rt.graphMeta.n_edges_m2g;
  getEl<HTMLSpanElement>("hdr-node-count").textContent = n > 0 ? n.toLocaleString() : "–";
  getEl<HTMLSpanElement>("hdr-edge-count").textContent = e > 0 ? e.toLocaleString() : "–";
};

export const updateGraphNameDisplay = (): void => {
  const el = document.getElementById("graph-name-display");
  if (!el) return;
  const graph = rt.graphCatalog.find((g) => g.graph_id === rt.activeGraphId);
  if (!graph) { el.textContent = ""; return; }
  const parts = graph.folder_path.replace(/\\/g, "/").split("/").filter(Boolean);
  const folderName = parts[parts.length - 1] || graph.name || "";
  el.textContent = folderName ? `Graph name: ${folderName}` : "";
};

export const updateInfoPanel = (): void => {
  const titleEl = getEl<HTMLDivElement>("info-title");
  const subEl = getEl<HTMLDivElement>("info-sub");
  const detSec = getEl<HTMLDivElement>("info-details");
  if (!rt.ST.selected) {
    titleEl.textContent = "Element Info";
    subEl.textContent = "Click a node to inspect";
    detSec.style.display = "none";
    return;
  }
  const n = rt.ST.selected;
  const deg = computeDegrees()[n.id] ?? 0;
  titleEl.textContent = n.type === "grid" ? "Grid Node" : "Mesh Node";
  subEl.textContent = `ID: ${n.id}`;
  detSec.style.display = "block";
  detSec.innerHTML =
    `<div class=\"det-row\"><span class=\"dk\">ID</span><span class=\"dv\">${n.id}</span></div>` +
    `<div class=\"det-row\"><span class=\"dk\">Type</span><span class=\"dv\">${n.type}</span></div>` +
    `<div class=\"det-row\"><span class=\"dk\">Lat / Lon</span><span class=\"dv\">${n.lat.toFixed(3)}°, ${n.lon.toFixed(3)}°</span></div>` +
    `<div class=\"det-row\"><span class=\"dk\">Degree</span><span class=\"dv\">${deg}</span></div>`;
};

// Unified icon SVG strings — single source of truth used in both sidebar and violation stats.
export const svgSquare = (color: string): string =>
  `<svg width="10" height="10" viewBox="0 0 10 10" style="flex-shrink:0"><rect x="0.5" y="0.5" width="9" height="9" rx="1" fill="${color}" stroke="rgba(0,0,0,0.3)" stroke-width="1"/></svg>`;

export const svgCircle = (color: string, size = 10): string => {
  const r = (size - 1) / 2;
  return `<svg width="${size}" height="${size}" viewBox="0 0 ${size} ${size}" style="flex-shrink:0;align-self:center"><circle cx="${size/2}" cy="${size/2}" r="${r}" fill="${color}" stroke="rgba(0,0,0,0.3)" stroke-width="1"/></svg>`;
};

export const svgArrow = (color: string, weight = 1.5): string =>
  `<svg width="16" height="10" viewBox="0 0 16 10" style="flex-shrink:0"><line x1="1" y1="5" x2="11" y2="5" stroke="${color}" stroke-width="${weight}" stroke-linecap="round"/><polyline points="11,2 15,5 11,8" fill="none" stroke="${color}" stroke-width="${weight}" stroke-linejoin="round" stroke-linecap="round"/></svg>`;

export const svgLine = (color: string, weight = 1.5): string =>
  `<svg width="16" height="10" viewBox="0 0 16 10" style="flex-shrink:0"><line x1="1" y1="5" x2="15" y2="5" stroke="${color}" stroke-width="${weight}" stroke-linecap="round"/></svg>`;

export const violLegendIcon = (shape: "square" | "circle" | "arrow" | "line", color: string): string => {
  const svg =
    shape === "square" ? svgSquare(color) :
    shape === "circle" ? svgCircle(color) :
    shape === "arrow"  ? svgArrow(color) :
                         svgLine(color);
  return `<span style="flex-shrink:0;margin-right:3px;display:inline-flex;align-items:center">${svg}</span>`;
};

export const violLine = (color: string, label: string, n: number, N: number, shape: "square" | "circle" | "arrow" | "line" | ""): string => {
  const ratio = N > 0 ? ` <span style=\"color:var(--text-dim);font-weight:400\">/ ${N}</span>` : "";
  const icon = shape
    ? violLegendIcon(shape as "square" | "circle" | "arrow" | "line", color)
    : `<span class=\"vl-dot\" style=\"background:${color}\"></span>`;
  return (
    `<div class=\"viol-line\">` +
    icon +
    `<span class=\"vl-n\" style=\"color:${color}\">${n}</span>${ratio}` +
    `<span class=\"vl-label\">${label}</span>` +
    `</div>`
  );
};

export const updateViolationStats = (): void => {
  const sg = rt.graphMeta.subgraphs.find((s) => s.key === rt.ST.activeInspectSubgraph);
  if (!sg) return;

  const srcN = rt.graphMeta.node_counts[sg.src] ?? 0;
  const srcShape = sg.src === "grid" ? "square" : "circle";
  getEl<HTMLDivElement>("src-deg-violation-count").innerHTML =
    violLine(VIOL_BELOW, "under threshold", rt.violTotals.srcLo, srcN, srcShape) +
    violLine(VIOL_ABOVE, "over threshold", rt.violTotals.srcHi, srcN, srcShape);

  const tgtEl = document.getElementById("tgt-deg-violation-count");
  if (tgtEl) {
    if (sg.src !== sg.tgt) {
      const tgtN = rt.graphMeta.node_counts[sg.tgt] ?? 0;
      const tgtShape = sg.tgt === "grid" ? "square" : "circle";
      tgtEl.innerHTML =
        violLine(VIOL_BELOW, "under threshold", rt.violTotals.tgtLo, tgtN, tgtShape) +
        violLine(VIOL_ABOVE, "over threshold", rt.violTotals.tgtHi, tgtN, tgtShape);
    } else {
      tgtEl.innerHTML = "";
    }
  }

  const edgeSh = sg.edge === "m2m" ? "line" : "arrow";
  getEl<HTMLDivElement>("len-violation-count").innerHTML =
    violLine(VIOL_BELOW, "under threshold", rt.violTotals.edgeLo, 0, edgeSh) +
    violLine(VIOL_ABOVE, "over threshold", rt.violTotals.edgeHi, 0, edgeSh);
};
