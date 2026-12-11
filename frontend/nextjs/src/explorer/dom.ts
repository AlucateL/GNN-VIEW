import { computeDegrees } from "./graphData";
import { getSrcDegThresholds, getTgtDegThresholds } from "./inspect";
import { rt } from "./runtime";
import { NODE_GRID, NODE_MESH } from "../lib/colors";
import type { NodeDatum } from "../types/explorer";
/** Small DOM helpers: element lookup, toast, loading badge, tooltip, plot-option cookie. */

export const LEN_PLOT_COOKIE = "gnn_len_plot";

export const saveLenPlotCookie = (): void => {
  const bins = (document.getElementById("len-bins") as HTMLInputElement | null)?.value ?? "15";
  const val = `logx=${rt.ST.lenLogScaleX ? 1 : 0};logy=${rt.ST.lenLogScaleY ? 1 : 0};bins=${bins}`;
  document.cookie = `${LEN_PLOT_COOKIE}=${val}; max-age=31536000; path=/`;
};

export const loadLenPlotCookie = (): { logx: boolean; logy: boolean; bins: number } => {
  const entry = document.cookie.split("; ").find((c) => c.startsWith(`${LEN_PLOT_COOKIE}=`));
  if (!entry) return { logx: false, logy: false, bins: 15 };
  const pairs = Object.fromEntries(entry.split("=").slice(1).join("=").split(";").map((p) => p.split("=")));
  return {
    logx: pairs.logx === "1",
    logy: pairs.logy === "1",
    bins: Math.max(2, Math.min(60, parseInt(pairs.bins ?? "15", 10) || 15)),
  };
};

export const getEl = <T extends HTMLElement>(id: string): T => {
  const el = document.getElementById(id);
  if (!el) throw new Error(`Missing element with id '${id}'`);
  return el as T;
};

export const showToast = (message: string, oneTime = false): void => {
  if (oneTime && rt._toastShown) return;
  if (oneTime) rt._toastShown = true;
  const existing = document.getElementById("explain-toast");
  if (existing) existing.remove();
  const el = document.createElement("div");
  el.id = "explain-toast";
  el.textContent = message;
  el.className = "explain-toast";
  document.getElementById("app")?.appendChild(el);
  // trigger reflow so the fade-out transition fires
  el.getBoundingClientRect();
  el.classList.add("explain-toast--visible");
  setTimeout(() => {
    el.classList.remove("explain-toast--visible");
    el.addEventListener("transitionend", () => el.remove(), { once: true });
  }, 3000);
};

export const setLoading = (on: boolean): void => {
  getEl<HTMLDivElement>("loading-badge").classList.toggle("active", on);
};

// eslint-disable-next-line @typescript-eslint/no-unused-vars
export const setLoadingText = (_text: string): void => { /* spinner-only — no text */ };

export const updatePill = (id: string, on: boolean): void => {
  const el = getEl<HTMLDivElement>(id);
  el.classList.toggle("on", on);
  el.classList.toggle("off", !on);
};

export const placeTip = (cx: number, cy: number): void => {
  const mw = getEl<HTMLDivElement>("map-wrap");
  const tip = getEl<HTMLDivElement>("tip");
  const r = mw.getBoundingClientRect();
  let tx = cx - r.left + 14;
  let ty = cy - r.top + 14;
  if (tx + 210 > mw.clientWidth) tx = cx - r.left - 220;
  if (ty + 140 > mw.clientHeight) ty = cy - r.top - 150;
  tip.style.left = `${tx}px`;
  tip.style.top = `${ty}px`;
  tip.style.display = "block";
};

export const showNodeTooltip = (cx: number, cy: number, n: NodeDatum): void => {
  const deg = computeDegrees()[n.id] ?? 0;
  const tooltipSg = rt.graphMeta.subgraphs.find((s) => s.key === rt.ST.activeInspectSubgraph);
  const isSrcNode = tooltipSg ? n.type === tooltipSg.src : true;
  const fullDeg = (isSrcNode ? rt.fullGraphSrcDeg : rt.fullGraphTgtDeg)[n.id] ?? 0;
  const thresholds = isSrcNode ? getSrcDegThresholds() : getTgtDegThresholds();
  const isHi = rt.ST.violation && fullDeg >= thresholds.hi;
  const isLo = rt.ST.violation && fullDeg <= thresholds.lo;
  const title = getEl<HTMLDivElement>("tip-title");
  const body = getEl<HTMLDivElement>("tip-body");

  title.textContent = `${n.type === "grid" ? "Grid" : "Mesh"} Node ${n.id}`;
  title.style.color = n.type === "grid" ? NODE_GRID : NODE_MESH;

  body.innerHTML =
    `<div class=\"tip-row\"><span>Position</span><span class=\"tip-val\">${n.lat.toFixed(2)}°N, ${n.lon.toFixed(2)}°E</span></div>` +
    `<div class=\"tip-row\"><span>Degree</span><span class=\"tip-val\">${deg}</span></div>` +
    (isHi ? '<div class="tip-row"><span style="color:var(--viol-hi)">⚠ Over threshold</span></div>' : "") +
    (isLo ? '<div class="tip-row"><span style="color:var(--viol-lo)">⚠ Under threshold</span></div>' : "");

  placeTip(cx, cy);
};
