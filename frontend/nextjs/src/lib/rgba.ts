/** Hex colour to deck.gl RGBA tuples. */

export const hexToRgba = (hex: string, a?: number): [number, number, number, number] => {
  const r = Number.parseInt(hex.slice(1, 3), 16);
  const g = Number.parseInt(hex.slice(3, 5), 16);
  const b = Number.parseInt(hex.slice(5, 7), 16);
  return [r, g, b, a ?? 255];
};

export const hexToGrayRgba = (hex: string, a: number): [number, number, number, number] => {
  const [r, g, b] = hexToRgba(hex);
  const lum = Math.round(0.299 * r + 0.587 * g + 0.114 * b);
  return [lum, lum, lum, a];
};
