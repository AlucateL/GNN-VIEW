import { rt } from "./runtime";
import { EDGE_DECODER, EDGE_ENCODER, EDGE_MESH, NODE_GRID, TEXT, VIOL_ABOVE, VIOL_BELOW, VIOL_NEUTRAL } from "../lib/colors";
import { NODE_BORDER_DIVISOR, NODE_SIZE_M, REFERENCE_SPACING_DEG, SPRITE_SIZE } from "../lib/explorerConstants";
import { mercYdeg, mercYdegInv, squareBorderDist } from "../lib/geo";
/** Node and arrow icon atlases, and the node-size geometry the layers share. */

export const GRID_ICON_MAPPING: Record<string, { x: number; y: number; width: number; height: number; anchorX: number; anchorY: number }> = {};

export const ARROW_ICON_MAPPING: Record<string, { x: number; y: number; width: number; height: number; anchorX: number; anchorY: number }> = {};

export const nodeSizeM = (): number =>
  NODE_SIZE_M * ((rt.graphMeta.grid_spacing_deg || REFERENCE_SPACING_DEG) / REFERENCE_SPACING_DEG);

export const NODE_MAX_PX = 18 * (typeof window !== "undefined" ? window.devicePixelRatio : 1);

export const N_GRID = 29040; // TODO: fetch this from backend route later on

export const buildIcons = (): void => {

  // Build grid icon atlas on a canvas — synchronous, no async SVG loading.
  // deck.gl accepts HTMLCanvasElement directly as iconAtlas.
  const s = SPRITE_SIZE;
  const sw = Math.round(s / NODE_BORDER_DIVISOR);
  const gridIcons = [
    { name: "grid_normal", fill: NODE_GRID,     stroke: TEXT },
    { name: "grid_grey",   fill: VIOL_NEUTRAL,  stroke: TEXT },
    { name: "grid_hi",     fill: VIOL_ABOVE,    stroke: TEXT },
    { name: "grid_lo",     fill: VIOL_BELOW,    stroke: TEXT },
  ];
  const canvas = document.createElement("canvas");
  canvas.width = s * gridIcons.length;
  canvas.height = s;
  const ctx = canvas.getContext("2d")!;
  gridIcons.forEach(({ name, fill, stroke }, i) => {
    const x = i * s;
    ctx.fillStyle = fill;
    ctx.fillRect(x + sw, sw, s - sw * 2, s - sw * 2);
    ctx.strokeStyle = stroke;
    ctx.lineWidth = sw;
    ctx.strokeRect(x + sw / 2, sw / 2, s - sw, s - sw);
    GRID_ICON_MAPPING[name] = { x, y: 0, width: s, height: s, anchorX: s / 2, anchorY: s / 2 };
  });
  rt.GRID_ICON_ATLAS = canvas;

  // Arrow icon atlas — same synchronous canvas approach.
  // anchorX is SPRITE_SIZE (tip at right edge) to place the arrowhead at the edge endpoint.
  const arrowIcons = [
    { name: "arrow_g2m",  fill: EDGE_ENCODER },
    { name: "arrow_m2g",  fill: EDGE_DECODER },
    { name: "arrow_m2m",  fill: EDGE_MESH },
    { name: "arrow_grey", fill: VIOL_NEUTRAL },
    { name: "arrow_hi",   fill: VIOL_ABOVE },
    { name: "arrow_lo",   fill: VIOL_BELOW },
  ];
  const aCanvas = document.createElement("canvas");
  aCanvas.width = s * arrowIcons.length;
  aCanvas.height = s;
  const aCtx = aCanvas.getContext("2d")!;
  arrowIcons.forEach(({ name, fill }, i) => {
    const x = i * s;
    aCtx.beginPath();
    aCtx.moveTo(x + s, s / 2);
    aCtx.lineTo(x, 0);
    aCtx.lineTo(x + Math.round(s * 0.28), s / 2);
    aCtx.lineTo(x, s);
    aCtx.closePath();
    aCtx.fillStyle = fill;
    aCtx.fill();
    ARROW_ICON_MAPPING[name] = { x, y: 0, width: s, height: s, anchorX: s, anchorY: s / 2 };
  });
  rt.ARROW_ICON_ATLAS = aCanvas;
};

// All geometry done in Mercator [lon, mercYdeg] space, which is isotropic (equal scale in x/y).
// Node has getSize = NODE_SIZE_M * cos(lat) meters. In Mercator space that cancels to NODE_SIZE_M / 111320
// degrees — constant at all latitudes. So the border offset is also a constant.
export const nodeBorderMerc = (): number => nodeSizeM() / 2 / 111320;

export const adjustedEndpoint = (srcLonLat: [number, number], tgtLonLat: [number, number], tgtIsSquare: boolean, tgtRadiusScale = 1.0): [number, number] => {
  const sx = srcLonLat[0];
  const sy = mercYdeg(srcLonLat[1]);
  const tx = tgtLonLat[0];
  const ty = mercYdeg(tgtLonLat[1]);
  const dx = tx - sx;
  const dy = ty - sy;
  const angleDeg = (Math.atan2(dy, dx) * 180) / Math.PI;
  const borderMerc = tgtIsSquare
    ? (squareBorderDist(angleDeg + 180) / 3.5) * nodeBorderMerc()
    : nodeBorderMerc() * tgtRadiusScale;
  const len = Math.hypot(dx, dy);
  // 2×borderMerc: below this the arrowhead can't fit between src and tgt boundary
  if (len <= 2 * borderMerc) return tgtLonLat;
  const scale = (len - borderMerc) / len;
  return [sx + dx * scale, mercYdegInv(sy + dy * scale)];
};
