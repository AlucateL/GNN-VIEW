import { getEl, saveLenPlotCookie } from "./dom";
import { getBbox, refreshVisibleDataFromCache, scheduleFetch } from "./graphData";
import { renderLayers } from "./layers";
import { rt } from "./runtime";
import { updateViolationStats } from "./statsPanel";
import { TEXT_DIM, VIOL_ABOVE, VIOL_BELOW, VIOL_NEUTRAL } from "../lib/colors";
import { decodeMetricsBinary } from "../lib/metricsBinary";
import { DEGREE_HIST_BINS, MAX_DISCRETE_DEGREES, analyzeLengths, binCountsFromEntries, binCountsSorted, countGE, countLE, countMatching, degBoundsFromExtremes, degreeEntries, distinctAtMost, entriesCountLE } from "../lib/stats";
import type { DegreeArray, DerivedMetrics, PerSubgraphThresholds, SubgraphKey } from "../types/explorer";
/** Inspect mode: thresholds, sliders, degree and edge-length charts, violation totals. */

import * as d3 from "d3";
import { graphMetricsUrl } from "../api/endpoints";
import { ui } from "./bridges";

export const thresholdCache: Partial<Record<SubgraphKey, PerSubgraphThresholds>> = {};

// Corrected thumb center as % of slider element width.
// Reads slider.min from the element to account for non-zero min (e.g. log mode).
export const thumbCenterPct = (value: number, maxV: number, sliderEl: HTMLInputElement | null): number => {
  const minV = sliderEl ? (parseFloat(sliderEl.min) || 0) : 0;
  const range = maxV - minV;
  if (!range) return 0;
  const W = sliderEl?.offsetWidth ?? 0;
  if (!W) return ((value - minV) / range) * 100;
  const r = 7;
  return (r + ((value - minV) / range) * (W - 2 * r)) / W * 100;
};

export const updateThumbLabel = (id: string, pct: number, val: number | string): void => {
  const el = getEl<HTMLSpanElement>(id);
  el.textContent = String(val);
  el.style.left = `${pct}%`;
};

export const updateTrackGradient = (trackId: string, p1: number, p2: number): void => {
  const el = getEl<HTMLDivElement>(trackId);
  el.style.background =
    `linear-gradient(to right,${VIOL_BELOW} 0%,${VIOL_BELOW} ${p1}%,#d1d5db ${p1}%,#d1d5db ${p2}%,${VIOL_ABOVE} ${p2}%,${VIOL_ABOVE} 100%)`;
};

export const entriesCountGE = (entries: { v: number; n: number }[], x: number): number => {
  let total = 0;
  for (let i = entries.length - 1; i >= 0; i--) {
    if (entries[i].v >= x) total += entries[i].n; else break;
  }
  return total;
};

export const getDerivedMetrics = (): DerivedMetrics | null => {
  if (rt.derivedMetrics && rt.derivedMetrics.key === rt.ST.activeInspectSubgraph) return rt.derivedMetrics;
  return null;
};

/** Degree-side flavour of degBoundsFromExtremes, reading the extremes the backend supplied
 *  rather than scanning the (up to 675k-entry) degree array. */
export const degBoundsGlobal = (side: "src" | "tgt", logMode: boolean): { min: number; max: number } => {
  const arr = side === "src" ? rt.fullGraphSrcDeg : rt.fullGraphTgtDeg;
  const lo = side === "src" ? rt.fullGraphBounds.srcDegMin : rt.fullGraphBounds.tgtDegMin;
  const hi = side === "src" ? rt.fullGraphBounds.srcDegMax : rt.fullGraphBounds.tgtDegMax;
  return degBoundsFromExtremes(arr.length, lo, hi, logMode);
};

export const setDegSliderMode = (
  minSl: HTMLInputElement,
  maxSl: HTMLInputElement,
  sliderMin: number,
  sliderMax: number,
  lo: number,
  hi: number,
  logOn: boolean,
): void => {
  if (logOn) {
    const logMin = Math.log(Math.max(1, sliderMin));
    const logMax = Math.log(Math.max(1, sliderMax));
    minSl.min = logMin.toFixed(4); minSl.max = logMax.toFixed(4); minSl.step = "0.01";
    maxSl.min = logMin.toFixed(4); maxSl.max = logMax.toFixed(4); maxSl.step = "0.01";
    minSl.value = Math.log(Math.max(1, lo)).toFixed(4);
    maxSl.value = Math.log(Math.max(1, hi)).toFixed(4);
  } else {
    minSl.min = String(sliderMin); minSl.max = String(sliderMax); minSl.step = "1";
    maxSl.min = String(sliderMin); maxSl.max = String(sliderMax); maxSl.step = "1";
    minSl.value = String(lo); maxSl.value = String(hi);
  }
};

export const getSrcDegThresholds = (): { lo: number; hi: number } => {
  const minSl = getEl<HTMLInputElement>("src-deg-min-sl");
  const maxSl = getEl<HTMLInputElement>("src-deg-max-sl");
  if (rt.ST.srcDegLogScaleX) {
    return { lo: Math.round(Math.exp(parseFloat(minSl.value))), hi: Math.round(Math.exp(parseFloat(maxSl.value))) };
  }
  return { lo: parseInt(minSl.value, 10), hi: parseInt(maxSl.value, 10) };
};

export const getTgtDegThresholds = (): { lo: number; hi: number } => {
  const minSl = getEl<HTMLInputElement>("tgt-deg-min-sl");
  const maxSl = getEl<HTMLInputElement>("tgt-deg-max-sl");
  if (rt.ST.tgtDegLogScaleX) {
    return { lo: Math.round(Math.exp(parseFloat(minSl.value))), hi: Math.round(Math.exp(parseFloat(maxSl.value))) };
  }
  return { lo: parseInt(minSl.value, 10), hi: parseInt(maxSl.value, 10) };
};

export const getLenThresholds = (): { lo: number; hi: number } => {
  const minSl = getEl<HTMLInputElement>("len-min-sl");
  const maxSl = getEl<HTMLInputElement>("len-max-sl");
  if (rt.ST.lenLogScaleX) {
    return { lo: Math.round(Math.exp(parseFloat(minSl.value))), hi: Math.round(Math.exp(parseFloat(maxSl.value))) };
  }
  return { lo: parseFloat(minSl.value), hi: parseFloat(maxSl.value) };
};

// Lollipop frequency plot for integer-valued data (node degrees) or pre-clustered entries.
export const buildDegreeFreqPlot = (
  containerId: string,
  data: ArrayLike<number>,
  domainMax: number,
  threshLo: number | null,
  threshHi: number | null,
  logScaleX: boolean,
  logScaleY: boolean,
  xMinDomain?: number,
  prebuiltEntries?: { v: number; n: number }[],
): void => {
  const container = getEl<HTMLDivElement>(containerId);
  container.innerHTML = "";
  if (!prebuiltEntries && (!data || !data.length)) return;
  if (prebuiltEntries && !prebuiltEntries.length) return;

  const W = 240; const H = 70;
  const mg = { top: 4, right: 8, bottom: 18, left: 28 };
  const w = W - mg.left - mg.right;
  const h = H - mg.top - mg.bottom;

  const svg = d3.select(container).append("svg").attr("viewBox", `0 0 ${W} ${H}`);
  const g = svg.append("g").attr("transform", `translate(${mg.left},${mg.top})`);

  let entries: { v: number; n: number }[];
  if (prebuiltEntries) {
    entries = [...prebuiltEntries].sort((a, b) => a.v - b.v);
  } else {
    entries = degreeEntries(data);
  }

  const xMax = domainMax || ((d3.max(entries, (d) => d.v) ?? 0) + 1);
  const yMax = d3.max(entries, (d) => d.n) ?? 1;
  const xMin0 = xMinDomain !== undefined ? xMinDomain : (logScaleX ? 1 : 0);

  const x = logScaleX
    ? d3.scaleLog().domain([xMin0, xMax]).range([0, w]).clamp(true)
    : d3.scaleLinear().domain([xMin0, xMax]).range([0, w]);
  const y = logScaleY
    ? d3.scaleLog().domain([1, Math.max(1, yMax)]).range([h, 0]).clamp(true)
    : d3.scaleLinear().domain([0, yMax]).range([h, 0]);

  const nodeColor = (v: number): string => {
    if (threshLo == null) return "#9ca3af";
    if (v <= threshLo) return VIOL_BELOW;
    if (v >= (threshHi ?? Infinity)) return VIOL_ABOVE;
    return VIOL_NEUTRAL;
  };

  g.selectAll("line.lp").data(entries).join("line")
    .attr("class", "lp")
    .attr("x1", (d) => x(d.v))
    .attr("x2", (d) => x(d.v))
    .attr("y1", h)
    .attr("y2", (d) => y(Math.max(1, d.n)))
    .attr("stroke", (d) => nodeColor(d.v))
    .attr("stroke-width", 1.5)
    .attr("opacity", 0.8);

  g.selectAll("circle.lp").data(entries).join("circle")
    .attr("class", "lp")
    .attr("cx", (d) => x(d.v))
    .attr("cy", (d) => y(Math.max(1, d.n)))
    .attr("r", 2.5)
    .attr("fill", "white")
    .attr("stroke", (d) => nodeColor(d.v))
    .attr("stroke-width", 1.2)
    .attr("opacity", 0.9);

  if (threshLo != null && threshHi != null) {
    const xLo = (x as d3.ScaleLinear<number,number> | d3.ScaleLogarithmic<number,number>)(Math.max(xMin0, threshLo));
    const xHi = (x as d3.ScaleLinear<number,number> | d3.ScaleLogarithmic<number,number>)(Math.max(xMin0, threshHi));
    g.append("line").attr("x1", xLo).attr("x2", xLo).attr("y1", 0).attr("y2", h)
      .attr("stroke", VIOL_BELOW).attr("stroke-width", 1.5).attr("stroke-dasharray", "3,2").attr("opacity", 0.9);
    g.append("line").attr("x1", xHi).attr("x2", xHi).attr("y1", 0).attr("y2", h)
      .attr("stroke", VIOL_ABOVE).attr("stroke-width", 1.5).attr("stroke-dasharray", "3,2").attr("opacity", 0.9);
  }

  const axisX = logScaleX ? d3.axisBottom(x as d3.ScaleLogarithmic<number,number>).ticks(5, "d") : d3.axisBottom(x as d3.ScaleLinear<number,number>).ticks(5);
  const axisY = logScaleY ? d3.axisLeft(y as d3.ScaleLogarithmic<number,number>).ticks(3, "s") : d3.axisLeft(y as d3.ScaleLinear<number,number>).ticks(3, "s");
  g.append("g").attr("transform", `translate(0,${h})`).call(axisX.tickSize(3))
    .selectAll("text").attr("font-size", "8px").attr("fill", TEXT_DIM);
  g.append("g").call(axisY.tickSize(3))
    .selectAll("text").attr("font-size", "8px").attr("fill", TEXT_DIM);
  g.selectAll(".domain").attr("stroke", "#e2e8f0");
  g.selectAll(".tick line").attr("stroke", "#e2e8f0");
};

// Histogram for continuous data (edge lengths).
export const buildHistogram = (
  containerId: string,
  data: ArrayLike<number>,
  domainMax: number,
  color: string,
  threshLo: number | null,
  threshHi: number | null,
  numBins: number,
  logScaleX: boolean,
  logScaleY: boolean,
  xMinDomain?: number,
  /** How to turn ascending bin edges into per-bin counts. Supplied by the caller because it
   *  knows which cheap representation it holds: `binCountsSorted` over the ascending length
   *  array, or `binCountsFromEntries` over a degree frequency table. Defaults to d3.bin,
   *  which walks every value and is only acceptable on small arrays. */
  binner?: (edges: number[]) => number[],
  /** Largest value in `data`, when the caller already knows it — avoids a scan for the
   *  fallback domain. Only consulted when `domainMax` is falsy. */
  dataMax?: number,
): void => {
  const container = getEl<HTMLDivElement>(containerId);
  container.innerHTML = "";
  if (!data.length) return;

  const W = 240; const H = 70;
  const mg = { top: 4, right: 8, bottom: 18, left: 28 };
  const w = W - mg.left - mg.right;
  const h = H - mg.top - mg.bottom;

  const svg = d3.select(container).append("svg").attr("viewBox", `0 0 ${W} ${H}`);
  const g = svg.append("g").attr("transform", `translate(${mg.left},${mg.top})`);

  const xMax = domainMax || ((dataMax ?? 0) + 1);
  const nBins = Math.max(2, numBins || 15);

  let x: d3.ScaleLinear<number, number> | d3.ScaleLogarithmic<number, number>;
  let threshArray: number[];
  let binDomain: [number, number];

  if (logScaleX) {
    const xMin = Math.max(1, xMinDomain ?? 1);
    x = d3.scaleLog().domain([xMin, xMax]).range([0, w]).clamp(true);
    threshArray = Array.from({ length: nBins - 1 }, (_, i) =>
      Math.exp(Math.log(xMin) + (Math.log(xMax) - Math.log(xMin)) * (i + 1) / nBins));
    binDomain = [xMin, xMax];
  } else {
    const xMin = xMinDomain ?? 0;
    x = d3.scaleLinear().domain([xMin, xMax]).range([0, w]);
    threshArray = Array.from({ length: nBins - 1 }, (_, i) => xMin + (i + 1) * (xMax - xMin) / nBins);
    binDomain = [xMin, xMax];
  }

  // Counted via the caller's `binner` rather than d3.bin, which walks every value. On ocean
  // m2g that is 2,011,528 visits per redraw — and this redraws on every slider `input` event.
  const edgesArr = [binDomain[0], ...threshArray, binDomain[1]];
  const counts = binner
    ? binner(edgesArr)
    : d3.bin<number, number>().domain(binDomain).thresholds(threshArray)(Array.from(data)).map((b) => b.length);
  const bins = counts.map((length, i) => ({ x0: edgesArr[i], x1: edgesArr[i + 1], length }));
  const yMax = d3.max(bins, (d) => d.length) ?? 1;
  const y = logScaleY
    ? d3.scaleLog().domain([1, Math.max(1, yMax)]).range([h, 0]).clamp(true)
    : d3.scaleLinear().domain([0, yMax]).range([h, 0]);

  g.selectAll("rect").data(bins).join("rect")
    .attr("x", (d) => x(Math.max(binDomain[0], d.x0 ?? 0)) + 0.5)
    .attr("y", (d) => y(Math.max(logScaleY ? 1 : 0, d.length)))
    .attr("width", (d) => Math.max(0, x(Math.max(binDomain[0], d.x1 ?? 0)) - x(Math.max(binDomain[0], d.x0 ?? 0)) - 1))
    .attr("height", (d) => h - y(Math.max(logScaleY ? 1 : 0, d.length)))
    .attr("fill", (d) => {
      if (threshLo == null || threshHi == null) return color;
      const mid = ((d.x0 ?? 0) + (d.x1 ?? 0)) / 2;
      if (mid <= threshLo) return VIOL_BELOW;
      if (mid >= threshHi) return VIOL_ABOVE;
      return VIOL_NEUTRAL;
    })
    .attr("opacity", 0.75)
    .attr("rx", 1);

  if (threshLo != null && threshHi != null) {
    const xLo = x(Math.max(binDomain[0], threshLo));
    const xHi = x(Math.max(binDomain[0], threshHi));
    g.append("line").attr("x1", xLo).attr("x2", xLo).attr("y1", 0).attr("y2", h)
      .attr("stroke", VIOL_BELOW).attr("stroke-width", 1.5).attr("stroke-dasharray", "3,2").attr("opacity", 0.9);
    g.append("line").attr("x1", xHi).attr("x2", xHi).attr("y1", 0).attr("y2", h)
      .attr("stroke", VIOL_ABOVE).attr("stroke-width", 1.5).attr("stroke-dasharray", "3,2").attr("opacity", 0.9);
  }

  const axisX = logScaleX
    ? d3.axisBottom(x as d3.ScaleLogarithmic<number,number>).ticks(5, "d")
    : d3.axisBottom(x as d3.ScaleLinear<number,number>).ticks(5);
  g.append("g").attr("transform", `translate(0,${h})`).call(axisX.tickSize(3))
    .selectAll("text").attr("font-size", "8px").attr("fill", TEXT_DIM);
  g.append("g").call(d3.axisLeft(y).ticks(3).tickSize(3))
    .selectAll("text").attr("font-size", "8px").attr("fill", TEXT_DIM);
  g.selectAll(".domain").attr("stroke", "#e2e8f0");
  g.selectAll(".tick line").attr("stroke", "#e2e8f0");
};

export const buildViolationHistograms = (): void => {
  const lenBinsEl = document.getElementById("len-bins") as HTMLInputElement | null;
  const lenBins = parseInt(lenBinsEl?.value ?? "", 10) || 15;
  const sg = rt.graphMeta.subgraphs.find((s) => s.key === rt.ST.activeInspectSubgraph);
  if (!sg) return;

  const isSymmetric = sg.src === sg.tgt;
  const edgeWrap = document.getElementById("edge-len-section");
  if (edgeWrap) edgeWrap.style.display = "";

  const label = sg.label.toUpperCase();
  const srcTitle = document.getElementById("src-deg-section-title");
  if (srcTitle) srcTitle.textContent = `SOURCE NODE DEGREE (${label})`;
  const tgtTitle = document.getElementById("tgt-deg-section-title");
  if (tgtTitle) tgtTitle.textContent = `TARGET NODE DEGREE (${label})`;
  const tgtSec = document.getElementById("tgt-deg-section");
  if (tgtSec) tgtSec.style.display = isSymmetric ? "none" : "";
  const tgtDivider = document.getElementById("divider-tgt-deg");
  if (tgtDivider) tgtDivider.style.display = isSymmetric ? "none" : "";
  const symNote = document.getElementById("deg-sym-note");
  if (symNote) symNote.style.display = isSymmetric ? "" : "none";

  // Degrees are integers, but a stem per value only reads as a frequency plot while there are
  // few enough values to draw. Ocean m2g source degree spans [6, 4694] across 381 distinct
  // values; that is a binned distribution, not a set of levels.
  //
  // Both branches read the memoized frequency table rather than the 675k-element degree array:
  // the discrete branch uses it as the stems directly, the binned branch bins it. Neither
  // walks the raw array, which matters because this whole function reruns on every slider tick.
  const derived = getDerivedMetrics();
  const degPlot = (
    id: string, data: DegreeArray, entries: { v: number; n: number }[] | null,
    max: number, min: number,
    lo: number, hi: number, logX: boolean, logY: boolean,
  ): void => {
    const distinct = entries ? entries.length : distinctAtMost(data, MAX_DISCRETE_DEGREES);
    if (distinct !== null && distinct <= MAX_DISCRETE_DEGREES) {
      buildDegreeFreqPlot(id, data, max || 30, lo, hi, logX, logY, min || 0, entries ?? undefined);
    } else {
      // Same neutral bar colour the edge-length histogram uses, so the two read as one family.
      buildHistogram(
        id, data, max || 30, "#9ca3af", lo, hi, DEGREE_HIST_BINS, logX, logY, min || 0,
        entries ? (edges) => binCountsFromEntries(entries, edges) : undefined,
      );
    }
  };

  const srcDeg = getSrcDegThresholds();
  degPlot(
    "viol-degree-hist-src", rt.fullGraphSrcDeg, derived?.srcEntries ?? null,
    rt.ST.srcDegMax, rt.ST.srcDegMin,
    srcDeg.lo, srcDeg.hi, rt.ST.srcDegLogScaleX, rt.ST.srcDegLogScaleY,
  );

  if (!isSymmetric) {
    const tgtDeg = getTgtDegThresholds();
    degPlot(
      "viol-degree-hist-tgt", rt.fullGraphTgtDeg, derived?.tgtEntries ?? null,
      rt.ST.tgtDegMax, rt.ST.tgtDegMin,
      tgtDeg.lo, tgtDeg.hi, rt.ST.tgtDegLogScaleX, rt.ST.tgtDegLogScaleY,
    );
  }

  const lenBinsWrap = document.querySelector<HTMLElement>(".hist-bins-wrap");
  // Decided from the lengths, not from sg.plot. The backend marks every M2M-family subgraph
  // as a lollipop, which is right for a regular mesh but wrong for a clustered one — there the
  // lengths are effectively continuous and the stems become unreadable.
  // Memoized in fetchGraphMetrics — it depends only on the length array, never on the slider
  // positions, and used to re-sample and re-scan 200k values on every tick.
  const { discrete: useLollipop, clusters } = derived?.lengthShape ?? analyzeLengths(rt.fullGraphLengths);
  if (lenBinsWrap) lenBinsWrap.style.display = useLollipop ? "none" : "";

  const lenT = getLenThresholds();
  if (useLollipop) {
    const b = lenChartBounds(rt.ST.lenLogScaleX);
    buildDegreeFreqPlot(
      "viol-edge-hist", [], b.max,
      lenT.lo, lenT.hi, rt.ST.lenLogScaleX, rt.ST.lenLogScaleY, b.min,
      clusters,
    );
  } else {
    const b = lenChartBounds(rt.ST.lenLogScaleX);
    buildHistogram(
      "viol-edge-hist", rt.fullGraphLengths, b.max, "#9ca3af",
      lenT.lo, lenT.hi, lenBins, rt.ST.lenLogScaleX, rt.ST.lenLogScaleY, b.min,
      (edges) => binCountsSorted(rt.fullGraphLengths, edges),
      rt.fullGraphBounds.lengthMax,
    );
  }
};

// Internal: update track gradient + thumb labels for one degree slider pair.
export const updateDegSliderPair = (
  prefix: string,
  minSl: HTMLInputElement,
  maxSl: HTMLInputElement,
  sliderMax: number,
  logMode: boolean,
  triggerFetch = true,
): void => {
  let slVal: number, shVal: number, p1: number, p2: number;
  let loActual: number, hiActual: number;
  let loLbl: string, hiLbl: string;

  if (logMode) {
    slVal = parseFloat(minSl.value); shVal = parseFloat(maxSl.value);
    loActual = Math.max(1, Math.round(Math.exp(slVal)));
    hiActual = Math.max(1, Math.round(Math.exp(shVal)));
    slVal = Math.log(loActual); shVal = Math.log(hiActual);
    if (slVal > shVal) { slVal = shVal; loActual = hiActual; }
    minSl.value = slVal.toFixed(4); maxSl.value = shVal.toFixed(4);
    p1 = thumbCenterPct(slVal, sliderMax, minSl);
    p2 = thumbCenterPct(shVal, sliderMax, maxSl);
    loLbl = String(loActual); hiLbl = String(hiActual);
  } else {
    loActual = parseInt(minSl.value, 10); hiActual = parseInt(maxSl.value, 10);
    if (loActual > hiActual) { loActual = hiActual; minSl.value = String(loActual); }
    p1 = thumbCenterPct(loActual, sliderMax, minSl);
    p2 = thumbCenterPct(hiActual, sliderMax, maxSl);
    loLbl = String(loActual); hiLbl = String(hiActual);
  }

  getEl<HTMLSpanElement>(`${prefix}-deg-min-lbl-bot`).textContent = `Min: ${loActual}`;
  getEl<HTMLSpanElement>(`${prefix}-deg-max-lbl-bot`).textContent = `Max: ${hiActual}`;
  updateTrackGradient(`${prefix}-deg-track`, p1, p2);
  updateThumbLabel(`${prefix}-deg-lbl-min`, p1, loLbl);
  updateThumbLabel(`${prefix}-deg-lbl-max`, p2, hiLbl);

  buildViolationHistograms();
  if (triggerFetch && rt.ST.violation) {
    computeViolationTotals();
    updateViolationStats();
    renderLayers();
    commitThresholdState();
  }
};

export const updateSrcDegSliders = (triggerFetch = true): void => {
  const minSl = getEl<HTMLInputElement>("src-deg-min-sl");
  const maxSl = getEl<HTMLInputElement>("src-deg-max-sl");
  const slMax = rt.ST.srcDegLogScaleX ? Math.log(Math.max(1, rt.ST.srcDegMax || 30)) : (rt.ST.srcDegMax || 30);
  updateDegSliderPair("src", minSl, maxSl, slMax, rt.ST.srcDegLogScaleX, triggerFetch);
};

export const updateTgtDegSliders = (triggerFetch = true): void => {
  const minSl = getEl<HTMLInputElement>("tgt-deg-min-sl");
  const maxSl = getEl<HTMLInputElement>("tgt-deg-max-sl");
  const slMax = rt.ST.tgtDegLogScaleX ? Math.log(Math.max(1, rt.ST.tgtDegMax || 30)) : (rt.ST.tgtDegMax || 30);
  updateDegSliderPair("tgt", minSl, maxSl, slMax, rt.ST.tgtDegLogScaleX, triggerFetch);
};

export const updateLenSliders = (triggerFetch = true): void => {
  const lenMinSl = getEl<HTMLInputElement>("len-min-sl");
  const lenMaxSl = getEl<HTMLInputElement>("len-max-sl");
  const slMax = parseFloat(lenMaxSl.max) || (rt.ST.lenSliderMax || 600);
  let lo: number, hi: number, slLo: number, slHi: number;

  if (rt.ST.lenLogScaleX) {
    slLo = parseFloat(lenMinSl.value); slHi = parseFloat(lenMaxSl.value);
    lo = Math.max(1, Math.round(Math.exp(slLo)));
    hi = Math.max(1, Math.round(Math.exp(slHi)));
    slLo = Math.log(lo); slHi = Math.log(hi);
    if (slLo > slHi) { slLo = slHi; lo = hi; }
    lenMinSl.value = slLo.toFixed(4); lenMaxSl.value = slHi.toFixed(4);
  } else {
    lo = parseFloat(lenMinSl.value); hi = parseFloat(lenMaxSl.value);
    if (lo > hi) { lo = hi; lenMinSl.value = String(lo); }
    slLo = lo; slHi = hi;
  }

  getEl<HTMLSpanElement>("len-min-lbl-bot").textContent = `Min: ${lo} km`;
  getEl<HTMLSpanElement>("len-max-lbl-bot").textContent = `Max: ${hi} km`;
  const p1 = thumbCenterPct(slLo, slMax, lenMinSl);
  const p2 = thumbCenterPct(slHi, slMax, lenMaxSl);
  updateTrackGradient("len-track", p1, p2);
  updateThumbLabel("len-lbl-min", p1, lo);
  updateThumbLabel("len-lbl-max", p2, hi);

  buildViolationHistograms();
  if (triggerFetch && rt.ST.violation) {
    computeViolationTotals();
    updateViolationStats();
    renderLayers();
    commitThresholdState();
  }
};

export const lenChartBounds = (logMode: boolean): { min: number; max: number } => {
  const b = degBoundsFromExtremes(
    rt.fullGraphLengths.length, rt.fullGraphBounds.lengthMin, rt.fullGraphBounds.lengthMax, logMode,
  );
  if (logMode) return b;
  return { min: Math.floor(b.min), max: Math.ceil(b.max) };
};

// Thresholds are stored per graph *and* per subgraph — the same subgraph key means
// different degree/length ranges in a different graph.
export const thresholdStorageKey = (key: SubgraphKey): string => `gnn_viol_thresholds:${rt.activeGraphId}:${key}`;

// Read the live slider values.
export const captureThresholdState = (): PerSubgraphThresholds => {
  const src = getSrcDegThresholds();
  const tgt = getTgtDegThresholds();
  const len = getLenThresholds();
  return {
    srcDegLo: src.lo, srcDegHi: src.hi,
    tgtDegLo: tgt.lo, tgtDegHi: tgt.hi,
    lengthLo: len.lo, lengthHi: len.hi,
  };
};

export const persistThresholdState = (key: SubgraphKey): void => {
  const t = thresholdCache[key];
  if (!t) return;
  try {
    localStorage.setItem(thresholdStorageKey(key), JSON.stringify(t));
  } catch { /* ignore */ }
};

export const saveThresholdState = (key: SubgraphKey): void => {
  thresholdCache[key] = captureThresholdState();
  persistThresholdState(key);
};

export const commitThresholdState = (): void => {
  if (!rt.violMetricsReady) return; // sliders don't hold this subgraph's values yet
  const key = rt.ST.activeInspectSubgraph;
  const t = captureThresholdState();
  thresholdCache[key] = t;
  // Resolve the storage key now: a pending write must land on the graph/subgraph that
  // was active when the edit happened, even if either changes before it fires.
  const storageKey = thresholdStorageKey(key);
  if (rt.thresholdPersistTimer) clearTimeout(rt.thresholdPersistTimer);
  rt.thresholdPersistTimer = setTimeout(() => {
    rt.thresholdPersistTimer = null;
    try { localStorage.setItem(storageKey, JSON.stringify(t)); } catch { /* ignore */ }
  }, 300);
};

// Restore thresholds persisted by a previous session. Returns null when nothing valid
// is stored, so the caller falls back to the metric bounds.
export const loadThresholdState = (key: SubgraphKey): PerSubgraphThresholds | null => {
  let raw: string | null = null;
  try {
    raw = localStorage.getItem(thresholdStorageKey(key));
  } catch { return null; }
  if (!raw) return null;
  try {
    const p = JSON.parse(raw) as Partial<Record<keyof PerSubgraphThresholds, unknown>>;
    const fields: (keyof PerSubgraphThresholds)[] = [
      "srcDegLo", "srcDegHi", "tgtDegLo", "tgtDegHi", "lengthLo", "lengthHi",
    ];
    const t = {} as PerSubgraphThresholds;
    for (const f of fields) {
      const v = p[f];
      if (typeof v !== "number" || !Number.isFinite(v)) return null;
      t[f] = v;
    }
    return t;
  } catch {
    return null;
  }
};

// Clamp restored thresholds into the current metric bounds — a stored value can fall
// outside them if the graph data changed since it was saved.
export const clampThresholdState = (
  t: PerSubgraphThresholds,
  srcB: { min: number; max: number },
  tgtB: { min: number; max: number },
  lenB: { min: number; max: number },
): PerSubgraphThresholds => {
  const fit = (v: number, b: { min: number; max: number }) => Math.min(b.max, Math.max(b.min, v));
  const srcLo = fit(t.srcDegLo, srcB), srcHi = fit(t.srcDegHi, srcB);
  const tgtLo = fit(t.tgtDegLo, tgtB), tgtHi = fit(t.tgtDegHi, tgtB);
  const lenLo = fit(t.lengthLo, lenB), lenHi = fit(t.lengthHi, lenB);
  return {
    srcDegLo: Math.min(srcLo, srcHi), srcDegHi: srcHi,
    tgtDegLo: Math.min(tgtLo, tgtHi), tgtDegHi: tgtHi,
    lengthLo: Math.min(lenLo, lenHi), lengthHi: lenHi,
  };
};

export const applyThresholdState = (t: PerSubgraphThresholds): void => {
  const srcB = degBoundsGlobal("src", rt.ST.srcDegLogScaleX);
  rt.ST.srcDegMin = srcB.min; rt.ST.srcDegMax = srcB.max;
  const tgtB = degBoundsGlobal("tgt", rt.ST.tgtDegLogScaleX);
  rt.ST.tgtDegMin = tgtB.min; rt.ST.tgtDegMax = tgtB.max;

  setDegSliderMode(
    getEl("src-deg-min-sl"), getEl("src-deg-max-sl"),
    rt.ST.srcDegMin, rt.ST.srcDegMax, t.srcDegLo, t.srcDegHi, rt.ST.srcDegLogScaleX,
  );
  setDegSliderMode(
    getEl("tgt-deg-min-sl"), getEl("tgt-deg-max-sl"),
    rt.ST.tgtDegMin, rt.ST.tgtDegMax, t.tgtDegLo, t.tgtDegHi, rt.ST.tgtDegLogScaleX,
  );
  const lenB = lenChartBounds(rt.ST.lenLogScaleX);
  setDegSliderMode(
    getEl("len-min-sl"), getEl("len-max-sl"),
    lenB.min, lenB.max, t.lengthLo, t.lengthHi, rt.ST.lenLogScaleX,
  );

  updateSrcDegSliders(false);
  updateTgtDegSliders(false);
  updateLenSliders(false);
};

export const toggleSrcDegLogScaleX = (): void => {
  const prev = getSrcDegThresholds();
  rt.ST.srcDegLogScaleX = !rt.ST.srcDegLogScaleX;
  const b = degBoundsGlobal("src", rt.ST.srcDegLogScaleX);
  rt.ST.srcDegMin = b.min; rt.ST.srcDegMax = b.max;
  const btn = document.getElementById("src-deg-logx-btn");
  if (btn) btn.classList.toggle("active", rt.ST.srcDegLogScaleX);
  const minSl = getEl<HTMLInputElement>("src-deg-min-sl");
  const maxSl = getEl<HTMLInputElement>("src-deg-max-sl");
  setDegSliderMode(minSl, maxSl, rt.ST.srcDegMin, rt.ST.srcDegMax, prev.lo, prev.hi, rt.ST.srcDegLogScaleX);
  updateSrcDegSliders(false);
};

export const toggleSrcDegLogScaleY = (): void => {
  rt.ST.srcDegLogScaleY = !rt.ST.srcDegLogScaleY;
  const btn = document.getElementById("src-deg-logy-btn");
  if (btn) btn.classList.toggle("active", rt.ST.srcDegLogScaleY);
  buildViolationHistograms();
};

export const toggleTgtDegLogScaleX = (): void => {
  const prev = getTgtDegThresholds();
  rt.ST.tgtDegLogScaleX = !rt.ST.tgtDegLogScaleX;
  const b = degBoundsGlobal("tgt", rt.ST.tgtDegLogScaleX);
  rt.ST.tgtDegMin = b.min; rt.ST.tgtDegMax = b.max;
  const btn = document.getElementById("tgt-deg-logx-btn");
  if (btn) btn.classList.toggle("active", rt.ST.tgtDegLogScaleX);
  const minSl = getEl<HTMLInputElement>("tgt-deg-min-sl");
  const maxSl = getEl<HTMLInputElement>("tgt-deg-max-sl");
  setDegSliderMode(minSl, maxSl, rt.ST.tgtDegMin, rt.ST.tgtDegMax, prev.lo, prev.hi, rt.ST.tgtDegLogScaleX);
  updateTgtDegSliders(false);
};

export const toggleTgtDegLogScaleY = (): void => {
  rt.ST.tgtDegLogScaleY = !rt.ST.tgtDegLogScaleY;
  const btn = document.getElementById("tgt-deg-logy-btn");
  if (btn) btn.classList.toggle("active", rt.ST.tgtDegLogScaleY);
  buildViolationHistograms();
};

export const toggleLenLogScaleX = (): void => {
  const prevLen = getLenThresholds();
  rt.ST.lenLogScaleX = !rt.ST.lenLogScaleX;
  const btn = document.getElementById("len-logx-btn");
  if (btn) btn.classList.toggle("active", rt.ST.lenLogScaleX);
  const lenMinSl = getEl<HTMLInputElement>("len-min-sl");
  const lenMaxSl = getEl<HTMLInputElement>("len-max-sl");
  const b = lenChartBounds(rt.ST.lenLogScaleX);
  setDegSliderMode(lenMinSl, lenMaxSl, b.min, b.max, prevLen.lo, prevLen.hi, rt.ST.lenLogScaleX);
  updateLenSliders(false);
  saveLenPlotCookie();
};

export const toggleLenLogScaleY = (): void => {
  rt.ST.lenLogScaleY = !rt.ST.lenLogScaleY;
  const btn = document.getElementById("len-logy-btn");
  if (btn) btn.classList.toggle("active", rt.ST.lenLogScaleY);
  buildViolationHistograms();
  saveLenPlotCookie();
};

export const setViolGraphType = (type: SubgraphKey): void => {
  // Only save when actually switching — not when re-entering the same subgraph
  // (entering inspect mode calls this with the same key; DOM sliders hold HTML defaults at that point).
  // Also skip when the outgoing subgraph's metrics never landed: the sliders then still hold
  // another subgraph's (or the HTML default) values, and caching those would poison its thresholds.
  if (type !== rt.ST.activeInspectSubgraph) {
    if (rt.violMetricsReady) saveThresholdState(rt.ST.activeInspectSubgraph);
    rt.violMetricsReady = false; // suppress violation colors until fetchGraphMetrics completes for new subgraph
  }
  rt.ST.activeInspectSubgraph = type;
  ui.setActiveInspectSubgraph?.(type);

  const sg = rt.graphMeta.subgraphs.find((s) => s.key === type);
  if (sg) {
    rt.ST.activeSubgraphs = new Set([type]);
    const activeNodeSet = new Set<string>([sg.src, sg.tgt]);
    rt.ST.activeNodeTypes = activeNodeSet;
    rt.ST.showGrid = activeNodeSet.has("grid");
    rt.ST.showMesh = [...activeNodeSet].some((k) => k === "mesh" || k.startsWith("mesh_"));
    rt.ST.showG2M = type === "g2m";
    rt.ST.showM2M = type === "m2m" || type.startsWith("m2m_");
    rt.ST.showM2G = type === "m2g";
  }

  // Refresh meshNodes from cache before rendering so the first renderLayers() call
  // sees current data rather than whatever was left from the previous mode/subgraph.
  if (Object.keys(rt.cachedMeshByKey).length > 0) {
    refreshVisibleDataFromCache(rt.prevBbox ?? getBbox());
  }
  // No-op in violation mode until fetchGraphMetrics settles — see the guard in renderLayers.
  renderLayers();
  rt.prevBbox = null;
  scheduleFetch();
  void fetchGraphMetrics(type);
};

export const fetchGraphMetrics = async (graphType: SubgraphKey): Promise<void> => {
  try {
    const r = await fetch(graphMetricsUrl(rt.API, rt.activeGraphId, graphType));
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    const { header, arrays } = decodeMetricsBinary(await r.arrayBuffer());

    // header.degree_lo/_hi and length_lo/_hi (the 2-sigma suggestions) are deliberately not
    // read here: the slider defaults come from the padded chart bounds below, which is what
    // this function has always used. They stay on the wire for callers that want them.

    // Entering inspect mode fires two subgraph selections in quick succession (the mode-tab
    // handler, then the sidebar switching to radio mode), so two fetches can be in flight.
    // Discard any response that is no longer for the active subgraph — otherwise it overwrites
    // the metric arrays and sliders with another subgraph's data.
    if (graphType !== rt.ST.activeInspectSubgraph) return;

    rt.fullGraphSrcDeg = arrays.srcDeg;
    rt.fullGraphTgtDeg = arrays.tgtDeg;
    rt.fullGraphLengths = arrays.lengths;   // ascending — see the DegreeArray declaration
    rt.fullGraphBounds = {
      srcDegMin: header.src_degree_min, srcDegMax: header.src_degree_max,
      tgtDegMin: header.tgt_degree_min, tgtDegMax: header.tgt_degree_max,
      lengthMin: header.length_min,     lengthMax: header.length_max,
    };

    // Everything that depends only on the arrays is computed here, once, so that no slider
    // handler ever walks them again.
    rt.derivedMetrics = {
      key: graphType,
      srcEntries:  degreeEntries(rt.fullGraphSrcDeg),
      tgtEntries:  degreeEntries(rt.fullGraphTgtDeg),
      lengthShape: analyzeLengths(rt.fullGraphLengths),
    };

    const srcB = degBoundsGlobal("src", rt.ST.srcDegLogScaleX);
    rt.ST.srcDegMin = srcB.min; rt.ST.srcDegMax = srcB.max;
    const tgtB = degBoundsGlobal("tgt", rt.ST.tgtDegLogScaleX);
    rt.ST.tgtDegMin = tgtB.min; rt.ST.tgtDegMax = tgtB.max;
    rt.ST.lenSliderMax = (() => {
      if (!rt.fullGraphLengths.length) return 600;
      const hi = rt.fullGraphBounds.lengthMax;
      const lo = rt.fullGraphBounds.lengthMin;
      return hi + Math.max(1, Math.round(0.05 * (hi - lo)));
    })();

    const lenB = lenChartBounds(rt.ST.lenLogScaleX);
    const serverDefaults: PerSubgraphThresholds = {
      srcDegLo: srcB.min,
      srcDegHi: srcB.max,
      tgtDegLo: tgtB.min,
      tgtDegHi: tgtB.max,
      lengthLo: lenB.min,
      lengthHi: lenB.max,
    };
    const stored = thresholdCache[graphType] ?? loadThresholdState(graphType);
    const threshold: PerSubgraphThresholds = stored
      ? clampThresholdState(stored, srcB, tgtB, lenB)
      : { ...serverDefaults };
    thresholdCache[graphType] = threshold;
    applyThresholdState(threshold);
    rt.violMetricsReady = true;
    buildViolationHistograms();
    if (rt.ST.violation) {
      computeViolationTotals();
      updateViolationStats();
      renderLayers();
    }
  } catch (err) {
    console.warn("fetchGraphMetrics failed (backend offline?):", err);
    // renderLayers suppresses itself while violMetricsReady is false, so without force the
    // previous subgraph would stay on screen indefinitely. Colours fall back to explore mode,
    // which is honest here: with no thresholds there is genuinely nothing to classify against.
    if (graphType === rt.ST.activeInspectSubgraph) renderLayers(true);
  }
};

// Exact counts, but from the sorted lengths and the degree frequency tables rather than six
// full scans. On ocean m2g that is ~5.4M element visits per slider tick replaced by a handful
// of binary searches; the numbers themselves are unchanged.
export const computeViolationTotals = (): void => {
  if (!rt.fullGraphSrcDeg.length) return;
  const s = getSrcDegThresholds();
  const t = getTgtDegThresholds();
  const l = getLenThresholds();
  const d = getDerivedMetrics();

  if (d) {
    rt.violTotals.srcLo = entriesCountLE(d.srcEntries, s.lo);
    rt.violTotals.srcHi = entriesCountGE(d.srcEntries, s.hi);
    rt.violTotals.tgtLo = entriesCountLE(d.tgtEntries, t.lo);
    rt.violTotals.tgtHi = entriesCountGE(d.tgtEntries, t.hi);
  } else {
    // Metrics for another subgraph are still in flight — fall back to a direct pass so the
    // panel stays correct rather than stale.
    rt.violTotals.srcLo = countMatching(rt.fullGraphSrcDeg, (v) => v <= s.lo);
    rt.violTotals.srcHi = countMatching(rt.fullGraphSrcDeg, (v) => v >= s.hi);
    rt.violTotals.tgtLo = countMatching(rt.fullGraphTgtDeg, (v) => v <= t.lo);
    rt.violTotals.tgtHi = countMatching(rt.fullGraphTgtDeg, (v) => v >= t.hi);
  }

  rt.violTotals.edgeLo = countLE(rt.fullGraphLengths, l.lo);
  rt.violTotals.edgeHi = countGE(rt.fullGraphLengths, l.hi);
};
