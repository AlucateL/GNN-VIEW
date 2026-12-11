/** Counting, binning and distribution-shape helpers behind the Inspect-mode charts. */

// Plain loop instead of Math.max(...arr): spreading tens of thousands of args hits
// JS engine argument-count limits (JavaScriptCore ~65k), and this array grows with
// grid resolution (29,040 today, 1,038,240 at 0.25° ERA5).
// Skips null/NaN: a null entry means the node has no data for the selected channel, not a
// value of zero, and must not participate in the colorbar's upper bound. `> m` already
// excludes NaN, but null would coerce to 0 and quietly win an all-negative array.
export function maxOfArray(arr: (number | null)[]): number {
  let m = -Infinity;
  for (let i = 0; i < arr.length; i++) {
    const v = arr[i];
    if (v !== null && v > m) m = v;
  }
  return m;
}

// ── Threshold queries over the sorted length array ───────────────────────────
//
// Every length-derived number the Inspect panel shows is a threshold query, and all of them
// rerun on each slider `input` event. Against an unsorted array each is a full scan: on ocean
// m2g (2,011,528 edges) one slider tick cost two filters, a d3.bin, and a min/max pass — about
// 8M element visits, synchronously, per tick. The backend now returns the lengths ascending,
// which turns every one of them into a binary search.

/** First index whose value is >= x (== count of values strictly below x). */
export const lowerBound = (a: ArrayLike<number>, x: number): number => {
  let lo = 0, hi = a.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (a[mid] < x) lo = mid + 1; else hi = mid;
  }
  return lo;
};

/** First index whose value is > x (== count of values <= x). */
export const upperBound = (a: ArrayLike<number>, x: number): number => {
  let lo = 0, hi = a.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (a[mid] <= x) lo = mid + 1; else hi = mid;
  }
  return lo;
};

/** Count of values <= x in an ascending array. Exact, not estimated. */
export const countLE = (sorted: ArrayLike<number>, x: number): number => upperBound(sorted, x);

/** Count of values >= x in an ascending array. Exact, not estimated. */
export const countGE = (sorted: ArrayLike<number>, x: number): number => sorted.length - lowerBound(sorted, x);

/** Per-bin counts for an ascending array, given ascending bin edges of length nBins + 1.
 *  Values outside [edges[0], edges[nBins]] are excluded, matching d3.bin's domain clamping. */
export const binCountsSorted = (sorted: ArrayLike<number>, edges: number[]): number[] => {
  const out: number[] = [];
  for (let i = 0; i < edges.length - 1; i++) {
    // Half-open [lo, hi) everywhere except the last bin, which closes — d3.bin does the same,
    // so the maximum value lands in the top bar rather than being dropped.
    const lo = lowerBound(sorted, edges[i]);
    const hi = i === edges.length - 2 ? upperBound(sorted, edges[i + 1]) : lowerBound(sorted, edges[i + 1]);
    out.push(Math.max(0, hi - lo));
  }
  return out;
};

/** Predicate count over a typed array — the fallback when the memo is not yet populated. */
export const countMatching = (data: ArrayLike<number>, pred: (v: number) => boolean): number => {
  let n = 0;
  for (let i = 0; i < data.length; i++) if (pred(data[i])) n++;
  return n;
};

/** Per-bin counts from a value -> count table, given ascending bin edges. Same half-open
 *  convention as binCountsSorted, so a degree histogram and a length histogram bin alike. */
export const binCountsFromEntries = (entries: { v: number; n: number }[], edges: number[]): number[] => {
  const nBins = edges.length - 1;
  const out = new Array<number>(nBins).fill(0);
  for (const e of entries) {
    if (e.v < edges[0] || e.v > edges[nBins]) continue;
    // Last index whose edge is <= v; clamped so the maximum lands in the top bar rather than
    // spilling past the end (the last bin closes on the right, as in binCountsSorted).
    const bin = Math.min(nBins - 1, upperBound(edges, e.v) - 1);
    out[bin] += e.n;
  }
  return out;
};

/** Exact value -> count entries for an integer array, ascending by value.
 *  Degrees are small integers, so this is a single pass and a sort of the distinct values. */
export const degreeEntries = (data: ArrayLike<number>): { v: number; n: number }[] => {
  const counts = new Map<number, number>();
  for (let i = 0; i < data.length; i++) {
    const v = data[i];
    counts.set(v, (counts.get(v) ?? 0) + 1);
  }
  return [...counts.entries()].map(([v, n]) => ({ v, n })).sort((a, b) => a.v - b.v);
};

/** Cumulative counts for a degree entry table, so threshold queries are O(distinct) rather
 *  than O(N) — degrees have at most a few hundred distinct values even on the ocean graph. */
export const entriesCountLE = (entries: { v: number; n: number }[], x: number): number => {
  let total = 0;
  for (const e of entries) { if (e.v <= x) total += e.n; else break; }
  return total;
};

/** Padded chart bounds for a metric. Takes the extremes rather than the array: the backend
 *  reports min/max in the metrics header, so nothing here needs to scan 2M values. */
export const degBoundsFromExtremes = (
  count: number, lo: number, hi: number, logMode: boolean,
): { min: number; max: number } => {
  if (!count) return { min: 0, max: 30 };
  if (logMode) {
    const lPad = Math.max(0.15, 0.05 * (Math.log(Math.max(1, hi)) - Math.log(Math.max(1, lo))));
    return {
      min: Math.max(1, Math.exp(Math.log(Math.max(1, lo)) - lPad)),
      max: Math.exp(Math.log(Math.max(1, hi)) + lPad),
    };
  }
  const pad = Math.max(1, Math.round(0.05 * (hi - lo)));
  return { min: Math.max(0, lo - pad), max: hi + pad };
};

// Above this many levels a stem plot is unreadable and the data is not meaningfully discrete.
export const MAX_DISCRETE_LEVELS = 24;

// Degrees are integers, so a stem per value is natural — but only while there are few enough
// values to draw. Ocean m2g source degree spans [6, 4694] with 381 distinct values; 381 stems
// on a 240px axis is a smear, not a frequency plot.
export const MAX_DISCRETE_DEGREES = 40;

// Degree plots have no bins control of their own (unlike edge length), so the binned fallback
// uses a fixed count.
export const DEGREE_HIST_BINS = 30;

/** Number of distinct values, or null once it exceeds `cap`. Early-exits, so the wide cases
 *  this exists to detect cost almost nothing even on 675k-node degree arrays. */
export const distinctAtMost = (data: ArrayLike<number>, cap: number): number | null => {
  const seen = new Set<number>();
  for (let i = 0; i < data.length; i++) {
    seen.add(data[i]);
    if (seen.size > cap) return null;
  }
  return seen.size;
};

// Enough to characterise a distribution's shape; keeps the decision off the critical path for
// the million-edge g2m/m2g subgraphs.
export const SHAPE_SAMPLE_MAX = 200_000;

// Resolution of the occupancy test below. Fine enough that two levels have to sit within
// span/512 of each other before they merge, coarse enough that the counting pass is trivial.
export const SHAPE_BINS = 512;

// Fraction of the sample trimmed off each end before the occupancy test. Guards the bin grid
// against a stray extreme value: the grid spans the observed range, so one far-out length
// would spread it thin enough to leave most bins empty and make continuous data look
// clustered. Used for occupancy only — see the note in analyzeLengths for why the level scan
// must not share it.
export const SHAPE_TRIM = 0.005;

// Occupied-bin ratio above which the lengths are treated as continuous. Measured separation on
// the shipped graphs is wide in both directions: 0.05-0.18 for meshes with real levels
// (ocean m2m_0 the highest at 0.178), 0.85-1.00 for everything continuous (the K-means
// clustered m2m levels included, at 0.85+). Anything in between is genuinely ambiguous.
export const OCCUPANCY_MAX = 0.35;

/** Stride-sample of at most `cap` entries from an already-ascending array.
 *  No sort: `data` arrives sorted from the backend, and a stride sample of a sorted array is
 *  itself sorted. This used to sort a 200k Float64Array on every slider tick. */
export const sortedSample = (data: ArrayLike<number>, cap: number): Float64Array => {
  const n = data.length;
  if (n <= cap) return Float64Array.from(data as ArrayLike<number>);
  const stride = Math.ceil(n / cap);
  const out = new Float64Array(Math.ceil(n / stride));
  for (let i = 0, j = 0; i < n; i += stride, j++) out[j] = data[i];
  return out;
};

/** How much of a fine uniform grid the values actually touch, relative to what a continuous
 *  distribution of the same size would touch. Input must be ascending.
 *
 *  Lengths that sit at discrete levels leave almost every bin empty; continuous lengths fill
 *  essentially all of them. Normalising by the continuous expectation `1 - e^(-n/B)` is what
 *  makes the number comparable across subgraph sizes — the coarsest mesh level has a few
 *  hundred edges, where even a continuous spread could only reach a fraction of 512 bins, so
 *  a raw occupied-bin count would call it discrete for the wrong reason.
 *
 *  Scale-free by construction: the grid spans the observed range, so nothing here depends on
 *  absolute km. A global mesh and a limited-area mesh differ by an order of magnitude in edge
 *  length, and any fixed threshold would be wrong for one of them. */
export const occupancyRatio = (s: Float64Array): number => {
  const n = s.length;
  const span = s[n - 1] - s[0];
  if (span <= 1e-9) return 0;
  const step = span / SHAPE_BINS;
  const seen = new Uint8Array(SHAPE_BINS);
  let filled = 0;
  for (let i = 0; i < n; i++) {
    let k = Math.floor((s[i] - s[0]) / step);
    if (k >= SHAPE_BINS) k = SHAPE_BINS - 1;
    if (!seen[k]) { seen[k] = 1; filled++; }
  }
  const expected = 1 - Math.exp(-n / SHAPE_BINS);
  return filled / SHAPE_BINS / Math.max(expected, 1e-9);
};

/** The ascending slice with `SHAPE_TRIM` of the values removed from each end. */
export const trimmed = (s: Float64Array): Float64Array => {
  const n = s.length;
  const lo = Math.floor(n * SHAPE_TRIM);
  const hi = Math.ceil(n * (1 - SHAPE_TRIM));
  return hi - lo >= 2 ? s.subarray(lo, hi) : s;
};

/** Decide whether edge lengths fall into discrete levels (stems) or form a continuous
 *  distribution (binned histogram), and return the levels if they do.
 *
 *  The backend's per-subgraph `plot` field assumes every M2M-style mesh has a handful of exact
 *  levels. That holds for a regular icosahedral mesh but not for a K-means clustered one,
 *  where the lengths are effectively continuous and the stems degenerate into a forest of
 *  near-touching spikes that reads as noise. Deciding from the lengths themselves keeps both
 *  mesh families correct.
 *
 *  Two separate questions, deliberately answered by two different measures: whether the data
 *  is clustered at all (occupancy, below) and where the levels sit (the gap scan). Running
 *  only the gap scan and judging by how many groups it produced conflates them — on the
 *  clustered global mesh it yields 14-17 groups, under the drawable cap, which is why the
 *  cluster case has to be rejected before the levels are extracted rather than after. */
export const analyzeLengths = (
  data: ArrayLike<number>,
): { discrete: boolean; clusters: { v: number; n: number }[] } => {
  if (!data.length) return { discrete: false, clusters: [] };

  // Decide the shape from a sample. m2g on the ocean graph has 2M edges, and sorting all of
  // them cost ~1s per subgraph switch — synchronous, so the degree plots drawn immediately
  // above never got painted either and the whole panel looked empty. A stride sample settles
  // "discrete or not" just as well, because a real level has many members either way.
  const sample = sortedSample(data, SHAPE_SAMPLE_MAX);
  if (sample[sample.length - 1] - sample[0] <= 1e-9) {
    return { discrete: true, clusters: [{ v: sample[0], n: data.length }] };
  }

  // Measured on the trimmed core so a lone extreme length cannot stretch the bin grid thin
  // enough to make a continuous spread read as clustered.
  const core = trimmed(sample);
  if (core[core.length - 1] - core[0] <= 1e-9) {
    return { discrete: true, clusters: [{ v: core[0], n: data.length }] };
  }
  if (occupancyRatio(core) > OCCUPANCY_MAX) return { discrete: false, clusters: [] };

  // Exact pass, only on the discrete branch: the counts are the stem heights, so they have to
  // come from every edge, not a sample. Already ascending, so this is a scan, not a sort.
  //
  // Full span here, not the trimmed core the occupancy test uses. The two measures defend
  // against opposite things and must not share an input: trimming stops one stray value from
  // faking discreteness, but a quarter of every mesh_up/mesh_down subgraph is zero-length
  // self-edges, far too many for a percentile trim to remove. All it removes there is the top
  // of a legitimate tail — on ocean up_0 it cuts the range from 535 km to 132 km, shrinking
  // the gap fourfold and splintering 13 real levels into 26.
  const full = data;
  const gap = (full[full.length - 1] - full[0]) * 0.01;
  const clusters: { v: number; n: number }[] = [];
  let start = 0;
  for (let i = 1; i <= full.length; i++) {
    if (i === full.length || full[i] - full[i - 1] > gap) {
      const len = i - start;
      const half = start + (len >> 1);
      // Exact, not rounded to whole km. `v` is the stem's x position, and rounding moved every
      // stem off its true length — harmless on a global mesh whose levels sit km apart, but on
      // a fine mesh two levels under 1 km apart collapse onto one x and draw on top of
      // each other. The axis formatter handles display, so nothing needs a rounded value.
      clusters.push({ v: len % 2 === 1 ? full[half] : (full[half - 1] + full[half]) / 2, n: len });
      start = i;
    }
  }
  // The occupancy test says the data clusters; this says the clusters are drawable. A mesh with
  // more levels than stems that fit on a 240px axis is better served by the binned histogram.
  if (clusters.length > MAX_DISCRETE_LEVELS) return { discrete: false, clusters: [] };
  return { discrete: true, clusters };
};
