import type { DegreeArray, MetricsArraySpec, MetricsHeader } from "../types/explorer";
/** Decoder for the binary graph-metrics response (JSON header followed by typed arrays). */

/** A view over `buf`, copied only when it has to be.
 *
 *  A TypedArray constructor throws `RangeError: start offset ... should be a multiple of N`
 *  when the byte offset is not element-aligned, and the throw propagates out of
 *  fetchGraphMetrics — which is why an unaligned subgraph used to leave the Inspect panel
 *  showing the previous subgraph's distributions and the map in explore colours.
 *
 *  The backend now pads every array onto a 4-byte offset, so the aligned branch is the one
 *  that runs. The copy stays as a fallback: a frontend talking to an older backend should be
 *  a little slower, not blank. */
export const alignedView = <T extends Uint16Array | Uint32Array | Float32Array>(
  Ctor: {
    new (buf: ArrayBuffer, byteOffset?: number, length?: number): T;
    BYTES_PER_ELEMENT: number;
  },
  buf: ArrayBuffer,
  byteOffset: number,
  count: number,
): T => {
  const bpe = Ctor.BYTES_PER_ELEMENT;
  if (byteOffset % bpe === 0) return new Ctor(buf, byteOffset, count);
  console.warn(
    `graph_metrics: array at byte ${byteOffset} is not ${bpe}-byte aligned — copying. ` +
    "The backend should be padding this; see get_graph_metrics_route.",
  );
  return new Ctor(buf.slice(byteOffset, byteOffset + count * bpe));
};

/** Splits the container into its header and typed-array views.
 *  The views alias `buf` rather than copying it, so the whole response costs one allocation. */
export const decodeMetricsBinary = (buf: ArrayBuffer): { header: MetricsHeader; arrays: {
  srcDeg: DegreeArray; tgtDeg: DegreeArray; lengths: Float32Array;
} } => {
  const headerLen = new DataView(buf).getUint32(0, true);
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, headerLen))) as MetricsHeader;
  const base = 4 + headerLen;
  const degView = (spec: MetricsArraySpec): DegreeArray =>
    spec.dtype === "uint32"
      ? alignedView(Uint32Array, buf, base + spec.offset, spec.count)
      : alignedView(Uint16Array, buf, base + spec.offset, spec.count);
  return {
    header,
    arrays: {
      srcDeg:  degView(header.arrays.src_degrees),
      tgtDeg:  degView(header.arrays.tgt_degrees),
      lengths: alignedView(
        Float32Array, buf, base + header.arrays.lengths.offset, header.arrays.lengths.count,
      ),
    },
  };
};
