/**
 * Every backend endpoint the frontend calls, in one place.
 *
 * Each function returns the full URL for one route of the FastAPI backend
 * (backend/src/routes). Callers keep their own fetch, abort and error handling, because
 * those differ per use (cached attribution responses, abortable heatmap requests,
 * best-effort catalogue loads); this module only fixes the paths and their parameters.
 */

/** Routes under /inference/{model_id}/ that take no path parameters beyond the model. */
export type InferenceEndpoint =
  | "model_info"
  | "variables"
  | "grid"
  | "normalization"
  | "loaded_window"
  | "load_window"
  | "cached_timestamps"
  | "prediction_errors"
  | "prediction_errors/range"
  | "prediction_errors/timeline"
  | "prediction_errors/timeline/components";

const seg = (v: string | number): string => encodeURIComponent(String(v));

export const graphsUrl = (base: string): string => `${base}/graphs`;

export const graphMetaUrl = (base: string, graphId: string): string => `${base}/graphs/${seg(graphId)}/meta`;

/** Nodes of one type, optionally bounded by a viewport (`query` without the leading "?"). */
export const graphNodesUrl = (base: string, graphId: string, nodeType: string, query: string): string =>
  `${base}/graphs/${seg(graphId)}/nodes/${seg(nodeType)}?${query}`;

/** Edges of one subgraph, optionally bounded by a viewport (`query` without the leading "?"). */
export const graphEdgesUrl = (base: string, graphId: string, subgraphKey: string, query: string): string =>
  `${base}/graphs/${seg(graphId)}/edges/${seg(subgraphKey)}?${query}`;

/** Binary degree and edge-length arrays of one subgraph (decoded by lib/metricsBinary). */
export const graphMetricsUrl = (base: string, graphId: string, subgraphKey: string): string =>
  `${base}/graphs/${seg(graphId)}/graph_metrics/${seg(subgraphKey)}`;

export const modelsUrl = (base: string): string => `${base}/models`;

export const inferenceUrl = (base: string, modelId: string, endpoint: InferenceEndpoint): string =>
  `${base}/inference/${seg(modelId)}/${endpoint}`;

export const attributionsUrl = (base: string, modelId: string): string =>
  `${base}/integrated_gradients/${seg(modelId)}/attributions`;

/** GET a JSON body, or null on any non-2xx status. Network errors still reject. */
export const fetchJsonOrNull = <T = unknown>(url: string): Promise<T | null> =>
  fetch(url).then((r) => (r.ok ? (r.json() as Promise<T>) : null));
