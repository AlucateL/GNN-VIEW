"use client";

import { useCallback, useEffect, useState, type Dispatch, type SetStateAction } from "react";
import { ExST } from "../../explorer/explainState";
import { EXPLAIN_COOKIE, EXPLAIN_STEPS, EXPLORE_COOKIE, EXPLORE_STEPS, INSPECT_COOKIE, INSPECT_STEPS, ONBOARD_COOKIE, ONBOARD_STEPS } from "../../lib/tourSteps";
import type { SpotlightRect } from "./TourOverlay";

type UseToursArgs = {
  explainDrawerOpen: boolean;
  explainDrawerHeaderOnly: boolean;
  setExplainDrawerOpen: Dispatch<SetStateAction<boolean>>;
  setExplainDrawerHeaderOnly: Dispatch<SetStateAction<boolean>>;
};

/**
 * State and behaviour of the four guided tours (onboarding, Explore, Inspect, Explain):
 * which one is open, the current step, and the on-screen rectangle each step highlights.
 * The Explain tour also opens and closes the attribution drawer to match its steps.
 */
export function useTours({ explainDrawerOpen, explainDrawerHeaderOnly, setExplainDrawerOpen, setExplainDrawerHeaderOnly }: UseToursArgs) {
  const [showIntro, setShowIntro] = useState(false);
  const [introStep, setIntroStep] = useState(0);
  const [spotlightRect, setSpotlightRect] = useState<SpotlightRect | null>(null);
  const [showExplainTour, setShowExplainTour] = useState(false);
  const [explainTourStep, setExplainTourStep] = useState(0);
  const [explainSpotlightRect, setExplainSpotlightRect] = useState<SpotlightRect | null>(null);
  const [showExploreTour, setShowExploreTour] = useState(false);
  const [exploreTourStep, setExploreTourStep] = useState(0);
  const [exploreSpotlightRect, setExploreSpotlightRect] = useState<SpotlightRect | null>(null);
  const [showInspectTour, setShowInspectTour] = useState(false);
  const [inspectTourStep, setInspectTourStep] = useState(0);
  const [inspectSpotlightRect, setInspectSpotlightRect] = useState<SpotlightRect | null>(null);

  useEffect(() => {
    // eslint-disable-next-line react-hooks/set-state-in-effect -- the rectangle mirrors DOM layout, which only an effect can measure
    if (!showIntro) { setSpotlightRect(null); return; }
    const targetId = ONBOARD_STEPS[introStep].targetId;
    if (!targetId) { setSpotlightRect(null); return; }
    const update = () => {
      const el = document.getElementById(targetId);
      if (el) { const r = el.getBoundingClientRect(); setSpotlightRect({ top: r.top, left: r.left, width: r.width, height: r.height }); }
    };
    update();
    window.addEventListener("resize", update);
    return () => window.removeEventListener("resize", update);
  }, [showIntro, introStep]);

  const dismissIntro = (): void => {
    document.cookie = `${ONBOARD_COOKIE}; max-age=31536000; path=/`;
    setShowIntro(false);
    setIntroStep(0);
  };

  useEffect(() => {
    // eslint-disable-next-line react-hooks/set-state-in-effect -- the rectangle mirrors DOM layout, which only an effect can measure
    if (!showExploreTour) { setExploreSpotlightRect(null); return; }
    const targetId = EXPLORE_STEPS[exploreTourStep]?.targetId;
    if (!targetId) { setExploreSpotlightRect(null); return; }
    const update = () => {
      const el = document.getElementById(targetId);
      if (el) { const r = el.getBoundingClientRect(); setExploreSpotlightRect({ top: r.top, left: r.left, width: r.width, height: r.height }); }
    };
    update();
    window.addEventListener("resize", update);
    return () => window.removeEventListener("resize", update);
  }, [showExploreTour, exploreTourStep]);

  const dismissExploreTour = (): void => {
    document.cookie = `${EXPLORE_COOKIE}; max-age=31536000; path=/`;
    setShowExploreTour(false);
    setExploreTourStep(0);
  };
  const openExploreTour = useCallback((): void => { setExploreTourStep(0); setShowExploreTour(true); }, []);

  useEffect(() => {
    // eslint-disable-next-line react-hooks/set-state-in-effect -- the rectangle mirrors DOM layout, which only an effect can measure
    if (!showExplainTour) { setExplainSpotlightRect(null); return; }
    const stepTargetId = EXPLAIN_STEPS[explainTourStep]?.targetId;
    // Steps 8–(N-2) show the attribution drawer. Steps 0–7 and the last step close it.
    const needsDrawer = !["explain-help-btn", null, undefined].includes(stepTargetId) &&
      ["explain-drawer-root", "ex-ranking-wrap", "ex-drawer-compare"].includes(stepTargetId ?? "");
    if (needsDrawer) {
      if (!explainDrawerOpen) {
        ExST.drawerOpen = true;
        setExplainDrawerOpen(true);
      }
      if (explainDrawerHeaderOnly) {
        ExST.drawerHeaderOnly = false;
        setExplainDrawerHeaderOnly(false);
      }
    } else {
      if (explainDrawerOpen) {
        ExST.drawerOpen = false;
        setExplainDrawerOpen(false);
      }
      if (explainDrawerHeaderOnly) {
        ExST.drawerHeaderOnly = false;
        setExplainDrawerHeaderOnly(false);
      }
    }
    const targetId = EXPLAIN_STEPS[explainTourStep].targetId;
    if (!targetId) { setExplainSpotlightRect(null); return; }
    const update = () => {
      const el = document.getElementById(targetId);
      if (el) { const r = el.getBoundingClientRect(); setExplainSpotlightRect({ top: r.top, left: r.left, width: r.width, height: r.height }); }
    };
    // Small delay so drawer open animation completes before measuring
    const t = setTimeout(() => { update(); window.addEventListener("resize", update); }, 320);
    return () => { clearTimeout(t); window.removeEventListener("resize", update); };
  }, [showExplainTour, explainTourStep, explainDrawerOpen, explainDrawerHeaderOnly, setExplainDrawerOpen, setExplainDrawerHeaderOnly]);

  const dismissExplainTour = (): void => {
    document.cookie = `${EXPLAIN_COOKIE}; max-age=31536000; path=/`;
    setShowExplainTour(false);
    setExplainTourStep(0);
  };
  const openExplainTour = useCallback((): void => { setExplainTourStep(0); setShowExplainTour(true); }, []);

  useEffect(() => {
    // eslint-disable-next-line react-hooks/set-state-in-effect -- the rectangle mirrors DOM layout, which only an effect can measure
    if (!showInspectTour) { setInspectSpotlightRect(null); return; }
    const targetId = INSPECT_STEPS[inspectTourStep]?.targetId;
    if (!targetId) { setInspectSpotlightRect(null); return; }
    const measure = () => {
      const el = document.getElementById(targetId);
      if (el) {
        const r = el.getBoundingClientRect();
        if (r.width > 0 && r.height > 0)
          setInspectSpotlightRect({ top: r.top, left: r.left, width: r.width, height: r.height });
        else
          setInspectSpotlightRect(null);
      }
    };
    if (targetId === "edge-len-section") {
      const el = document.getElementById(targetId);
      el?.scrollIntoView({ behavior: "smooth", block: "end" });
      const t = setTimeout(measure, 350);
      window.addEventListener("resize", measure);
      return () => { clearTimeout(t); window.removeEventListener("resize", measure); };
    }
    measure();
    window.addEventListener("resize", measure);
    return () => window.removeEventListener("resize", measure);
  }, [showInspectTour, inspectTourStep]);

  const dismissInspectTour = (): void => {
    document.cookie = `${INSPECT_COOKIE}; max-age=31536000; path=/`;
    setInspectSpotlightRect(null);
    setShowInspectTour(false);
    setInspectTourStep(0);
  };
  const openInspectTour = useCallback((): void => { setInspectTourStep(0); setShowInspectTour(true); }, []);

  useEffect(() => {
    // eslint-disable-next-line react-hooks/set-state-in-effect -- the cookie is only readable in the browser, after mount
    if (!document.cookie.includes(ONBOARD_COOKIE)) setShowIntro(true);
  }, []);

  return {
    showIntro,
    introStep,
    setIntroStep,
    spotlightRect,
    dismissIntro,
    showExploreTour,
    exploreTourStep,
    setExploreTourStep,
    exploreSpotlightRect,
    dismissExploreTour,
    openExploreTour,
    showExplainTour,
    explainTourStep,
    setExplainTourStep,
    explainSpotlightRect,
    dismissExplainTour,
    openExplainTour,
    showInspectTour,
    inspectTourStep,
    setInspectTourStep,
    inspectSpotlightRect,
    dismissInspectTour,
    openInspectTour,
  };
}
