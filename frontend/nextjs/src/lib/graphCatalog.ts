import type { ExplainModelRecord, GraphRecord } from "../types/explorer";
/** Graph and model catalogue records, and the file sets an upload must contain. */

export const SINGLE_SCALE_UPLOAD_FILES = [
  "grid_lat_lon.pt",
  "mesh_lat_lon.pt",
  "g2m_edge_index.pt",
  "g2m_features.pt",
  "m2m_edge_index.pt",
  "m2m_features.pt",
  "m2g_edge_index.pt",
  "m2g_features.pt",
] as const;

export const HIERARCHICAL_UPLOAD_FILES = [
  "grid_lat_lon.pt",
  "mesh_lat_lon.pt",
  "g2m_edge_index.pt",
  "m2m_edge_index.pt",
  "m2g_edge_index.pt",
  "mesh_up_edge_index.pt",
  "mesh_down_edge_index.pt",
] as const;

export const ANEMOI_UPLOAD_FILES = [
  "graph.pt",
] as const;

// Ocean graphs (Njord / baltic-sea-forecasting) ship no position files at all — the backend
// reconstructs grid_lat_lon/mesh_lat_lon from mesh_features and the g2m/m2g edge vdiff.
// So this schema is defined by what such a folder *does* contain; the absence of
// grid_lat_lon.pt is what identifies it server-side.
export const OCEAN_UPLOAD_FILES = [
  "mesh_features.pt",
  "g2m_edge_index.pt",
  "g2m_features.pt",
  "m2g_edge_index.pt",
  "m2g_features.pt",
  "m2m_edge_index.pt",
] as const;

export const UPLOAD_FILE_SCHEMAS = [SINGLE_SCALE_UPLOAD_FILES, HIERARCHICAL_UPLOAD_FILES, ANEMOI_UPLOAD_FILES, OCEAN_UPLOAD_FILES] as const;

export const inferGraphNameFromFiles = (files: File[]): string => {
  const first = files.find((file) => file.webkitRelativePath) ?? files[0];
  const rel = first?.webkitRelativePath ?? "";
  if (rel.includes("/")) {
    return rel.split("/")[0] || "uploaded_graph";
  }
  return first?.name ? first.name.replace(/\.pt$/i, "") : "uploaded_graph";
};

export const readUploadError = async (response: Response): Promise<string> => {
  const body = await response.text().catch(() => "");
  if (!body) return `Request failed with status ${response.status}`;
  try {
    const payload = JSON.parse(body) as { detail?: unknown };
    if (typeof payload.detail === "string") return payload.detail;
    if (Array.isArray(payload.detail)) return payload.detail.join(", ");
    if (payload.detail != null) return JSON.stringify(payload.detail);
  } catch {
    // Use the raw body text when the response is not JSON.
  }
  return body;
};

export const normalizeGraphRecord = (raw: unknown): GraphRecord | null => {
  if (!raw || typeof raw !== "object") return null;
  const item = raw as Record<string, unknown>;
  const graphIdValue = item.graph_id;
  const graphId =
    typeof graphIdValue === "string"
      ? graphIdValue
      : typeof graphIdValue === "number" || typeof graphIdValue === "bigint"
        ? String(graphIdValue)
        : "";
  if (!graphId) return null;

  return {
    graph_id: graphId,
    name: typeof item.name === "string" && item.name.trim() ? item.name : graphId,
    description: typeof item.description === "string" ? item.description : null,
    folder_path: typeof item.folder_path === "string" ? item.folder_path : "",
    created_at: typeof item.created_at === "string" ? item.created_at : null,
    updated_at: typeof item.updated_at === "string" ? item.updated_at : null,
  };
};

export const normalizeExplainModelRecord = (raw: unknown): ExplainModelRecord | null => {
  if (!raw || typeof raw !== "object") return null;
  const item = raw as Record<string, unknown>;
  const modelIdValue = item.model_id;
  const modelId =
    typeof modelIdValue === "string"
      ? modelIdValue
      : typeof modelIdValue === "number" || typeof modelIdValue === "bigint"
        ? String(modelIdValue)
        : "";
  if (!modelId) return null;

  return {
    model_id: modelId,
    name: typeof item.name === "string" && item.name.trim() ? item.name : modelId,
    description: typeof item.description === "string" ? item.description : null,
    model_path: typeof item.model_path === "string" ? item.model_path : "",
    // Older backends do not send a domain; treat those as era5, which is what they served.
    domain: typeof item.domain === "string" && item.domain ? item.domain : "era5",
    created_at: typeof item.created_at === "string" ? item.created_at : null,
    updated_at: typeof item.updated_at === "string" ? item.updated_at : null,
  };
};
