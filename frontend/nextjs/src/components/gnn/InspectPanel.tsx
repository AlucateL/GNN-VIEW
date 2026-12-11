"use client";
import HintButton from "./HintButton";
import { HINT_EDGE_LENGTH, HINT_SCALE_FADE, HINT_SRC_DEGREE, HINT_TGT_DEGREE } from "../../lib/hints";

/**
 * Right-hand panel of Explore and Inspect modes: viewport statistics, the scale-fade
 * toggle, and the three threshold sections (source degree, target degree, edge length).
 *
 * The markup is static. Charts, slider positions, labels and counts are written into the
 * elements below by id from src/explorer/inspect.ts and statsPanel.ts, so the ids are part
 * of that contract and must not change.
 */
export default function InspectPanel() {
  return (
    <div id="panel-right-inner">
      <div id="pnl-graph">
        <div className="rs-sec">
          <div className="rs-title" id="info-title">Element Info</div>
          <div className="rs-sub" id="info-sub">Click a node or edge to inspect</div>
        </div>
        <div id="info-details" className="rs-sec" style={{ display: "none" }} />
        <div className="rs-sec" id="graph-stats-sec">
          <div className="sb-hd">Viewport Statistics</div>
          <div className="stats-grid" id="stats-grid" />
        </div>
        <div className="rs-sec">
          <div className="toggle-row" id="toggle-scale-fade">
            <span style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
              Scale fade
              <HintButton placement="right" content={HINT_SCALE_FADE} />
            </span>
            <span style={{ fontSize: "11px", color: "var(--text-dim)", marginRight: "auto" }}>short edges fade at zoom</span>
            <div className="pill on" id="pe-scale-fade" />
          </div>
        </div>
      </div>

      <div id="pnl-viol" style={{ display: "none" }}>
        <div className="rs-sec">
          <div className="rs-title">Graph Inspection</div>
          <div className="rs-sub" style={{ marginTop: 4 }}>
            <span style={{ display: "block" }}>· Adjust thresholds below to highlight nodes and edges outside the valid range</span>
          </div>
        </div>

        <hr className="inspect-sec-divider" />

        {/* SOURCE + TARGET NODE DEGREE */}
        <div id="inspect-deg-wrap">
        <div className="inspect-plot-sec" id="inspect-deg-section">
          <div className="inspect-plot-header" onClick={(e) => {
            const body = (e.currentTarget as HTMLElement).nextElementSibling as HTMLElement | null;
            const chev = (e.currentTarget as HTMLElement).querySelector(".inspect-plot-chevron") as HTMLElement | null;
            if (!body) return;
            const open = body.style.display !== "none";
            body.style.display = open ? "none" : "";
            if (chev) chev.style.transform = open ? "rotate(0deg)" : "rotate(90deg)";
          }}>
            <span className="inspect-plot-title" id="src-deg-section-title">SOURCE NODE DEGREE</span>
            <span onClick={(e) => e.stopPropagation()}>
              <HintButton placement="left" content={HINT_SRC_DEGREE} />
            </span>
            <span className="inspect-plot-chevron" style={{ transform: "rotate(90deg)" }}>›</span>
          </div>
          <div className="inspect-plot-body">
            <em className="inspect-sym-note" id="deg-sym-note" style={{ display: "none" }}>Source and target nodes have the same degree distribution for intra-level edges.</em>
            <div style={{ display: "flex", justifyContent: "flex-end", gap: "5px", marginBottom: "3px" }}>
              <button className="log-toggle" id="src-deg-logx-btn" type="button" title="Toggle logarithmic x axis">log x</button>
              <button className="log-toggle" id="src-deg-logy-btn" type="button" title="Toggle logarithmic y axis">log y</button>
            </div>
            <div id="deg-hist-src-wrap">
              <div className="histogram-container" id="viol-degree-hist-src" />
              <div className="thresh-wrap">
                <div className="slider-axis-wrap">
                  <div className="dual-slider">
                    <div className="slider-track" id="src-deg-track" />
                    <span className="thumb-lbl" id="src-deg-lbl-min" style={{ left: "3%" }}>1</span>
                    <span className="thumb-lbl" id="src-deg-lbl-max" style={{ left: "67%" }}>20</span>
                    <input type="range" min={0} max={30} step={1} defaultValue={1} id="src-deg-min-sl" />
                    <input type="range" min={0} max={30} step={1} defaultValue={20} id="src-deg-max-sl" />
                  </div>
                </div>
                <div className="thresh-labels">
                  <span id="src-deg-min-lbl-bot">Min: 1</span>
                  <span id="src-deg-max-lbl-bot">Max: 20</span>
                </div>
              </div>
              <div className="viol-lines" id="src-deg-violation-count" />
            </div>
          </div>
        </div>

        <hr className="inspect-sec-divider" id="divider-tgt-deg" />

        {/* TARGET NODE DEGREE */}
        <div className="inspect-plot-sec" id="tgt-deg-section">
          <div className="inspect-plot-header" onClick={(e) => {
            const body = (e.currentTarget as HTMLElement).nextElementSibling as HTMLElement | null;
            const chev = (e.currentTarget as HTMLElement).querySelector(".inspect-plot-chevron") as HTMLElement | null;
            if (!body) return;
            const open = body.style.display !== "none";
            body.style.display = open ? "none" : "";
            if (chev) chev.style.transform = open ? "rotate(0deg)" : "rotate(90deg)";
          }}>
            <span className="inspect-plot-title" id="tgt-deg-section-title">TARGET NODE DEGREE</span>
            <span onClick={(e) => e.stopPropagation()}>
              <HintButton placement="left" content={HINT_TGT_DEGREE} />
            </span>
            <span className="inspect-plot-chevron" style={{ transform: "rotate(90deg)" }}>›</span>
          </div>
          <div className="inspect-plot-body">
            <div style={{ display: "flex", justifyContent: "flex-end", gap: "5px", marginBottom: "3px" }}>
              <button className="log-toggle" id="tgt-deg-logx-btn" type="button" title="Toggle logarithmic x axis">log x</button>
              <button className="log-toggle" id="tgt-deg-logy-btn" type="button" title="Toggle logarithmic y axis">log y</button>
            </div>
            <div id="deg-hist-tgt-wrap">
              <div className="histogram-container" id="viol-degree-hist-tgt" />
              <div className="thresh-wrap">
                <div className="slider-axis-wrap">
                  <div className="dual-slider">
                    <div className="slider-track" id="tgt-deg-track" />
                    <span className="thumb-lbl" id="tgt-deg-lbl-min" style={{ left: "3%" }}>1</span>
                    <span className="thumb-lbl" id="tgt-deg-lbl-max" style={{ left: "67%" }}>20</span>
                    <input type="range" min={0} max={30} step={1} defaultValue={1} id="tgt-deg-min-sl" />
                    <input type="range" min={0} max={30} step={1} defaultValue={20} id="tgt-deg-max-sl" />
                  </div>
                </div>
                <div className="thresh-labels">
                  <span id="tgt-deg-min-lbl-bot">Min: 1</span>
                  <span id="tgt-deg-max-lbl-bot">Max: 20</span>
                </div>
              </div>
              <div className="viol-lines" id="tgt-deg-violation-count" />
            </div>
          </div>
        </div>
        </div>{/* end inspect-deg-wrap */}

        <hr className="inspect-sec-divider" />

        {/* EDGE LENGTH */}
        <div className="inspect-plot-sec" id="edge-len-section">
          <div className="inspect-plot-header" onClick={(e) => {
            const body = (e.currentTarget as HTMLElement).nextElementSibling as HTMLElement | null;
            const chev = (e.currentTarget as HTMLElement).querySelector(".inspect-plot-chevron") as HTMLElement | null;
            if (!body) return;
            const open = body.style.display !== "none";
            body.style.display = open ? "none" : "";
            if (chev) chev.style.transform = open ? "rotate(0deg)" : "rotate(90deg)";
          }}>
            <span className="inspect-plot-title">EDGE LENGTH (KM)</span>
            <span onClick={(e) => e.stopPropagation()}>
              <HintButton placement="left" content={HINT_EDGE_LENGTH} />
            </span>
            <span className="inspect-plot-chevron" style={{ transform: "rotate(90deg)" }}>›</span>
          </div>
          <div className="inspect-plot-body">
            <div style={{ display: "flex", justifyContent: "flex-end", alignItems: "center", gap: "6px", marginBottom: "3px" }}>
              <button className="log-toggle" id="len-logx-btn" type="button" title="Toggle logarithmic x axis">log x</button>
              <button className="log-toggle" id="len-logy-btn" type="button" title="Toggle logarithmic y axis">log y</button>
              {/* Bins selector — only meaningful for the continuous histogram. Always
                  mounted and shown/hidden by buildViolationHistograms via style.display,
                  which already knows the measured shape. Gating it on React state instead
                  would mean calling setState from inside the d3 render path. */}
              <div className="hist-bins-wrap">
                bins <input className="hist-bins-input" id="len-bins" type="number" min={2} max={60} defaultValue={15} />
              </div>
            </div>
            <div className="histogram-container" id="viol-edge-hist" />
            <div className="thresh-wrap">
              <div className="slider-axis-wrap">
                <div className="dual-slider">
                  <div className="slider-track" id="len-track" />
                  <span className="thumb-lbl" id="len-lbl-min" style={{ left: "3%" }}>20</span>
                  <span className="thumb-lbl" id="len-lbl-max" style={{ left: "67%" }}>400</span>
                  <input type="range" min={0} max={600} step={5} defaultValue={20} id="len-min-sl" />
                  <input type="range" min={0} max={600} step={5} defaultValue={400} id="len-max-sl" />
                </div>
              </div>
              <div className="thresh-labels">
                <span id="len-min-lbl-bot">Min: 20 km</span>
                <span id="len-max-lbl-bot">Max: 400 km</span>
              </div>
            </div>
            <div className="viol-lines" id="len-violation-count" />
          </div>
        </div>
      </div>
    </div>
  );
}
