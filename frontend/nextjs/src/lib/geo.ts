/** Geographic helpers: Web-Mercator latitude maths, antimeridian-aware longitude ranges, distances. */

export const MERC_MAX = 85.05113;

export const clampLat = (lat: number): number => (lat > MERC_MAX ? MERC_MAX : lat < -MERC_MAX ? -MERC_MAX : lat);

// Mercator Y in "degrees" (same unit as longitude, so [lon, mercYdeg] is an isotropic space)
export const mercYdeg = (lat: number): number =>
  Math.log(Math.tan(Math.PI / 4 + clampLat(lat) * Math.PI / 360)) * (180 / Math.PI);

export const mercYdegInv = (my: number): number =>
  (Math.atan(Math.exp(my * Math.PI / 180)) - Math.PI / 4) * (360 / Math.PI);

export const squareBorderDist = (angleDeg: number): number => {
  const h = 3.5;
  const rad = (angleDeg * Math.PI) / 180;
  const cx = Math.abs(Math.cos(rad));
  const cy = Math.abs(Math.sin(rad));
  return Math.min(cx > 1e-10 ? h / cx : 1e9, cy > 1e-10 ? h / cy : 1e9);
};

// Wrap-aware lon predicate — mirrors backend services/bbox_torch.py:_lon_mask.
// Three branches: width ≥ 360 → all pass; shifted single segment; antimeridian-crossing.
export const lonInRange = (lon: number, minLon: number, maxLon: number): boolean => {
  if (maxLon - minLon >= 360) return true;
  const shift = Math.floor((minLon + 180) / 360) * 360;
  const lo = minLon - shift;
  const hi = maxLon - shift;
  if (hi <= 180) return lon >= lo && lon <= hi;
  return lon >= lo || lon <= hi - 360;
};

export const lonSegments = (minLon: number, maxLon: number): Array<[number, number]> => {
  if (minLon <= maxLon) return [[minLon, maxLon]];
  return [[minLon, 180], [-180, maxLon]];
};

export const lonSegmentContains = (outer: [number, number], inner: [number, number]): boolean =>
  outer[0] <= inner[0] && outer[1] >= inner[1];

export const lonRangeContains = (outerMin: number, outerMax: number, innerMin: number, innerMax: number): boolean => {
  const outerSegs = lonSegments(outerMin, outerMax);
  const innerSegs = lonSegments(innerMin, innerMax);
  return innerSegs.every((seg) => outerSegs.some((outer) => lonSegmentContains(outer, seg)));
};

export const bboxContains = (
  outer: { min_lat: number; max_lat: number; min_lon: number; max_lon: number },
  inner: { min_lat: number; max_lat: number; min_lon: number; max_lon: number },
): boolean =>
  outer.min_lat <= inner.min_lat &&
  outer.max_lat >= inner.max_lat &&
  lonRangeContains(outer.min_lon, outer.max_lon, inner.min_lon, inner.max_lon);

export const haversineM = (aLat: number, aLon: number, bLat: number, bLon: number): number => {
  const R = 6371000;
  const toRad = (d: number) => (d * Math.PI) / 180;
  const dφ = toRad(bLat - aLat);
  const dλ = toRad(bLon - aLon);
  const s = Math.sin(dφ / 2) ** 2 + Math.cos(toRad(aLat)) * Math.cos(toRad(bLat)) * Math.sin(dλ / 2) ** 2;
  return 2 * R * Math.asin(Math.min(1, Math.sqrt(s)));
};
