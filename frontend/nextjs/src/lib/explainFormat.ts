import { SURF_VARS } from "./explorerConstants";
/** Labels for Explain-mode variables, coordinates and saved configurations. */

export const EXPLAIN_VAR_SHORT: Record<string, string> = {
  geopotential: "Geopot.", specific_humidity: "Sp.Hum.", temperature: "Temp.",
  u_component_of_wind: "U-Wind", v_component_of_wind: "V-Wind", vertical_velocity: "Vert.Vel.",
  "2m_temperature": "2m Temp", "10m_u_component_of_wind": "10m U", "10m_v_component_of_wind": "10m V",
  mean_sea_level_pressure: "MSLP", total_precipitation_6hr: "Precip.",
};

export const explainVarShort = (v: string): string => EXPLAIN_VAR_SHORT[v] ?? v.replace(/_/g, " ");

export const formatExplainCoord = (val: number, isLat: boolean): string => {
  const abs = Math.abs(val).toFixed(1);
  const dir = isLat ? (val >= 0 ? "N" : "S") : (val >= 0 ? "E" : "W");
  return `${abs}${dir}`;
};

export const formatExplainConfigTime = (iso: string): string => {
  const d = new Date(iso);
  if (isNaN(d.getTime())) return iso;
  return d.toLocaleDateString(undefined, { month: "short", day: "numeric" }) +
    " " + d.toLocaleTimeString(undefined, { hour: "2-digit", minute: "2-digit", hour12: false, timeZone: "UTC" }) + "z";
};

export const buildSavedExplainLabel = (
  v1: string, z1: string | null, node: number, t: string, grid: { lat: number[]; lon: number[] } | null,
): string => {
  const varPart = (SURF_VARS as readonly string[]).includes(v1) || z1 === null
    ? explainVarShort(v1)
    : `${explainVarShort(v1)}@${z1}`;
  const lat = grid?.lat[node];
  const lon = grid?.lon[node];
  const nodePart = lat !== undefined && lon !== undefined
    ? `${formatExplainCoord(lat, true)},${formatExplainCoord(lon, false)}`
    : `n${node}`;
  return `${varPart} · ${nodePart} · ${formatExplainConfigTime(t)}`;
};
