import { resolveMapUrl } from "./layers";
import { rt } from "./runtime";
import { DARK_MAP_FILTER, DARK_MAP_URL, MAP_TYPES } from "../lib/explorerConstants";
import type { ThemeMode } from "../types/explorer";
/** Light/dark theme and basemap switching. */

import L from "leaflet";

export const applyTheme = (dark: boolean): void => {
  const app = document.getElementById("app");
  if (!app) return;
  app.classList.toggle("dark", dark);
  // Swap base map tiles between light/dark CARTO when on the map style
  if (rt.currentMapType === "map") {
    const url = dark ? DARK_MAP_URL : MAP_TYPES.map.url;
    const filter = dark ? DARK_MAP_FILTER : MAP_TYPES.map.filter;
    if (rt.leafMap && rt.activeTileLayer) {
      rt.leafMap.removeLayer(rt.activeTileLayer);
      rt.activeTileLayer = L.tileLayer(resolveMapUrl(url), { attribution: MAP_TYPES.map.attr, ...MAP_TYPES.map.opts }).addTo(rt.leafMap);
      rt.activeTileLayer.bringToBack();
    }
    if (rt.miniMap && rt.activeMiniTileLayer) {
      rt.miniMap.removeLayer(rt.activeMiniTileLayer);
      rt.activeMiniTileLayer = L.tileLayer(resolveMapUrl(url), { ...MAP_TYPES.map.opts, }).addTo(rt.miniMap);
      rt.activeMiniTileLayer.bringToBack();
    }
    document.querySelectorAll<HTMLElement>("#map .leaflet-tile-pane, #minimap-map .leaflet-tile-pane")
      .forEach((p) => { p.style.filter = filter; });
  }
};

export const setThemeMode = (mode: ThemeMode): void => {
  rt.currentThemeMode = mode;
  document.querySelectorAll<HTMLButtonElement>(".theme-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.theme === mode);
  });
  applyTheme(mode === "dark" || (mode === "auto" && (rt.systemDarkMq !== null ? rt.systemDarkMq.matches : false)));
};

export const setMapType = (type: string): void => {
  if (type === rt.currentMapType) return;
  const cfg = MAP_TYPES[type];
  rt.leafMap.removeLayer(rt.activeTileLayer);
  rt.activeTileLayer = L.tileLayer(resolveMapUrl(cfg.url), { attribution: cfg.attr, ...cfg.opts }).addTo(rt.leafMap);
  rt.activeTileLayer.bringToBack();

  rt.miniMap.removeLayer(rt.activeMiniTileLayer);
  rt.activeMiniTileLayer = L.tileLayer(resolveMapUrl(cfg.url), { ...cfg.opts, }).addTo(rt.miniMap);
  rt.activeMiniTileLayer.bringToBack();

  document.querySelectorAll<HTMLElement>("#map .leaflet-tile-pane, #minimap-map .leaflet-tile-pane").forEach((pane) => {
    pane.style.filter = cfg.filter;
  });

  rt.activeTileLayer.once("load", () => {
    const pane = document.querySelector<HTMLElement>("#map .leaflet-tile-pane");
    if (pane) pane.style.filter = cfg.filter;
  });

  document.querySelectorAll<HTMLButtonElement>(".mt-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.type === type);
  });

  rt.currentMapType = type;
};
