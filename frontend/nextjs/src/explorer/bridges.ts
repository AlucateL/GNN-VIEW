/**
 * The engine's way into React.
 *
 * The map engine (src/explorer) runs outside React's render cycle, so it cannot hold React
 * state. Instead the explorer shell fills `ui` with its state setters and callbacks when it
 * mounts, and engine code calls them to push a value into React. Every member is optional:
 * a call before mount, or after unmount, is a no-op.
 */

import type { SubgraphKey } from "../types/explorer";

export type UiBridge = {
  setMetaLevels?: (levels: number) => void;
  setMetaNodeCounts?: (counts: Record<string, number>) => void;
  setActiveInspectSubgraph?: (key: SubgraphKey) => void;
  setCurrentAppMode?: (mode: string) => void;
  setCoastline?: (geojson: unknown) => void;
  setDrawerOpen?: (open: boolean) => void;
  setDrawerHeaderOnly?: (headerOnly: boolean) => void;
  /** Load a model's variables, grid, timeline and window for Explain mode. */
  loadExplainModel?: (modelId: string) => Promise<void>;
  /** Re-assigned on every render so it always closes over the latest Explain state. */
  onExplainNodeClick?: (nodeIndex: number) => void;
  openExplainTour?: () => void;
  openInspectTour?: () => void;
};

export const ui: UiBridge = {};
