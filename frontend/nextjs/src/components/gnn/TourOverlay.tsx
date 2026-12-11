"use client";

import type { Dispatch, SetStateAction } from "react";
import type { TourStep } from "../../lib/tourSteps";

export type SpotlightRect = { top: number; left: number; width: number; height: number };

type TourOverlayProps = {
  steps: TourStep[];
  step: number;
  setStep: Dispatch<SetStateAction<number>>;
  /** Screen rectangle of the element the current step points at, or null for a centred modal. */
  spotlightRect: SpotlightRect | null;
  onDismiss: () => void;
  /** Label and action of the button shown on the last step. */
  doneLabel: string;
  onDone: () => void;
};

/** Step-by-step guided tour: dimmed backdrop, optional spotlight, and the step card. */
export default function TourOverlay({ steps, step, setStep, spotlightRect, onDismiss, doneLabel, onDone }: TourOverlayProps) {
  return (
    <>
      {spotlightRect
        ? <div className="tour-dismiss" onClick={onDismiss}
            style={steps[step].mapInteractive ? { pointerEvents: "none" } : undefined} />
        : <div className="intro-backdrop" onClick={onDismiss} />}
      {spotlightRect && (
        <div className="tour-spotlight" style={{ top: spotlightRect.top - 8, left: spotlightRect.left - 8, width: spotlightRect.width + 16, height: spotlightRect.height + 16 }} />
      )}
      <div className="intro-modal-wrap" onClick={onDismiss}>
        <div className="intro-modal" onClick={(e) => e.stopPropagation()}>
          <div className="intro-step-dots">
            {steps.map((_, i) => (
              <button key={i} type="button" className={`intro-dot${i === step ? " active" : ""}`} onClick={() => setStep(i)} aria-label={`Step ${i + 1}`} />
            ))}
          </div>
          <div className="intro-icon">{steps[step].icon}</div>
          <div className="intro-title">{steps[step].title}</div>
          <div className="intro-body" style={{ whiteSpace: "pre-line" }}>{steps[step].body}</div>
          <div className="intro-actions">
            <button className="intro-btn intro-btn-skip" type="button" onClick={onDismiss}>Close guide</button>
            <div style={{ display: "flex", gap: "8px" }}>
              {step > 0 && <button className="intro-btn intro-btn-prev" type="button" onClick={() => setStep((s) => s - 1)}>Back</button>}
              {step < steps.length - 1
                ? <button className="intro-btn intro-btn-next" type="button" onClick={() => setStep((s) => s + 1)}>Next</button>
                : <button className="intro-btn intro-btn-done" type="button" onClick={onDone}>{doneLabel}</button>}
            </div>
          </div>
        </div>
      </div>
    </>
  );
}
