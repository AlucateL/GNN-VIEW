/**
 * Browser regression check for the frontend: drive the app through a fixed walkthrough,
 * record what each step shows, and compare two recordings.
 *
 *   node ui_snapshot.mjs capture <frontend-url> <out-dir> [--api-port 8080]
 *   node ui_snapshot.mjs compare <dir-a> <dir-b> [--pixel-tolerance 0.0005]
 *
 * Capture runs two flows against a running frontend + backend:
 *   walk   Explore, Inspect (sliders, log axes), themes, Explain (node
 *          clicks, variables, attribution, timeline step), graph switching, ocean graph.
 *   tours  The four guided tours, step by step, plus the help buttons.
 * For every step it stores the text and HTML hash of the key panels, the backend requests
 * fired since the previous step, the app's CSS classes, the URL and a screenshot.
 *
 * Compare reports any difference in panels, requests, classes or URL, and screenshots
 * whose share of changed pixels exceeds the tolerance. Run capture twice on the same build
 * first: steps that differ between those two runs are timing-sensitive, not regressions.
 *
 * Needs Google Chrome installed (Playwright's "chrome" channel). Basemap tiles are blocked
 * so screenshots do not depend on the network.
 */
import { chromium } from "playwright";
import { PNG } from "pngjs";
import crypto from "crypto";
import fs from "fs";

const [cmd, a, b, ...rest] = process.argv.slice(2);
const opt = (name, def) => { const i = rest.indexOf(name); return i >= 0 ? rest[i + 1] : def; };

const PANELS = ["stats-grid", "hdr-node-count", "hdr-edge-count", "graph-name-display", "panel-legend-sec", "info-title", "info-sub",
  "info-details", "src-deg-violation-count", "tgt-deg-violation-count", "len-violation-count", "src-deg-section-title",
  "tgt-deg-section-title", "len-lbl-min", "len-lbl-max", "src-deg-lbl-min", "src-deg-lbl-max", "explain-panel-content",
  "explain-panel-right", "explain-timeline", "viol-edge-hist", "viol-degree-hist-src", "viol-degree-hist-tgt", "panel-left",
  "panel-right", "mode-nav", "tip"];
const TOUR_COOKIES = ["gnn_onboarded", "gnn_explore_toured", "gnn_inspect_toured", "gnn_explain_toured"];

async function session(url, apiPort, out, skipTours) {
  const browser = await chromium.launch({ channel: "chrome", args: ["--use-gl=swiftshader", "--enable-unsafe-swiftshader"] });
  const ctx = await browser.newContext({ viewport: { width: 1600, height: 900 }, deviceScaleFactor: 1 });
  if (skipTours) await ctx.addCookies(TOUR_COOKIES.map((name) => ({ name, value: "1", domain: new URL(url).hostname, path: "/" })));
  const page = await ctx.newPage();
  const api = `:${apiPort}`;
  const reqs = []; const errors = []; let pending = 0; let mark = 0;
  page.on("request", (r) => { if (r.url().includes(api)) { pending++; reqs.push(r.method() + " " + r.url().replace(/^https?:\/\/[^/]+/, "")); } });
  const done = (r) => { if (r.url().includes(api)) pending--; };
  page.on("requestfinished", done); page.on("requestfailed", done);
  page.on("pageerror", (e) => errors.push(String(e)));
  page.on("console", (m) => { if (m.type() === "error") errors.push(m.text()); });
  await page.route(/cartocdn|arcgisonline|openstreetmap|tile/, (r) => r.abort());
  const steps = {};
  const settle = async (ms = 1200) => { let q = 0; for (let i = 0; i < 600 && q < ms; i++) { await page.waitForTimeout(100); q = pending === 0 ? q + 100 : 0; } };
  const snap = async (name) => {
    await settle();
    const dom = await page.evaluate((ids) => {
      const rec = {};
      for (const id of ids) { const e = document.getElementById(id); rec[id] = e ? { html: e.innerHTML, shown: getComputedStyle(e).display !== "none" } : null; }
      const m = document.querySelector(".intro-modal");
      const s = document.querySelector(".tour-spotlight");
      const d = document.querySelector(".tour-dismiss");
      rec.tour = m || s || d ? { html: (m?.innerHTML ?? "") + "|" + (s?.getAttribute("style") ?? "") + "|" + (d ? d.getAttribute("style") ?? "" : "none"), shown: true } : null;
      return rec;
    }, PANELS);
    const domRec = Object.fromEntries(Object.entries(dom).map(([k, v]) => [k, v && {
      text: v.html.replace(/<[^>]+>/g, " ").replace(/\s+/g, " ").trim().slice(0, 4000),
      hash: crypto.createHash("sha1").update(v.html).digest("hex"), shown: v.shown }]));
    fs.writeFileSync(`${out}/${name}.png`, await page.screenshot());
    steps[name] = { dom: domRec, requests: reqs.slice(mark).sort(), cls: await page.evaluate(() => document.getElementById("app")?.className ?? ""),
      url: page.url().replace(/^https?:\/\/[^/]+/, "") };
    mark = reqs.length;
  };
  const tryStep = async (name, fn) => { try { await fn(); } catch (e) { steps["FAIL_" + name] = String(e).split("\n")[0].slice(0, 120); } await snap(name); };
  return { browser, page, steps, errors, settle, snap, tryStep };
}

async function walk(url, apiPort, out) {
  const { browser, page, steps, errors, settle, snap, tryStep } = await session(url, apiPort, out, true);
  const click = (sel) => page.locator(sel).first().click({ timeout: 15000 });
  const setRange = (id, frac) => page.evaluate(([id, frac]) => { const e = document.getElementById(id); e.value = String(Number(e.min) + (Number(e.max) - Number(e.min)) * frac); e.dispatchEvent(new Event("input", { bubbles: true })); e.dispatchEvent(new Event("change", { bubbles: true })); }, [id, frac]);
  const select = (i) => page.locator("#panel-left select").first().selectOption({ index: i });
  await page.goto(url, { waitUntil: "load" }); await page.waitForSelector("#map", { timeout: 120000 });
  await snap("w01_explore_initial");
  await tryStep("w02_explore_zoom", async () => { await click("#zoom-in-btn"); await page.waitForTimeout(600); await click("#zoom-in-btn"); });
  await tryStep("w03_explore_pan", async () => { await page.mouse.move(800, 450); await page.mouse.down(); await page.mouse.move(600, 380, { steps: 8 }); await page.mouse.up(); });
  await tryStep("w04_explore_click", () => page.mouse.click(800, 450));
  await tryStep("w05_explore_hover", () => page.mouse.move(820, 470));
  await tryStep("w06_inspect", () => click("#mode-inspect"));
  await tryStep("w07_len_slider", () => setRange("len-max-sl", 0.6));
  await tryStep("w08_deg_slider", () => setRange("src-deg-min-sl", 0.3));
  await tryStep("w09_logx", () => click("#len-logx-btn"));
  await tryStep("w10_logy", () => click("#len-logy-btn"));
  await tryStep("w13_zoom_out", () => click("#zoom-out-btn"));
  await tryStep("w14_explore_again", () => click("#mode-explore"));
  for (let i = 0; i < 3; i++) await tryStep(`w15_theme_${i}`, () => page.locator("#theme-buttons button").nth(i).click({ timeout: 5000 }));
  await tryStep("w16_explain", async () => { await click("#mode-explain"); await settle(3000); });
  await tryStep("w17_node_click", async () => { await page.mouse.click(800, 400); await settle(3000); });
  await tryStep("w18_node_click2", async () => { await page.mouse.click(900, 300); await settle(3000); });
  await tryStep("w19_var_temperature", () => page.getByText("Temperature", { exact: true }).first().click({ timeout: 5000 }));
  await tryStep("w20_level_500", () => page.getByText("500 hPa", { exact: true }).first().click({ timeout: 5000 }));
  await tryStep("w21_open_attribution", async () => { await page.getByText("Open attribution", { exact: true }).first().click({ timeout: 5000 }); await settle(4000); });
  await tryStep("w22_step_6h", async () => { await page.getByText("6h →", { exact: false }).first().click({ timeout: 5000 }); await settle(4000); });
  await tryStep("w23_peak_error", () => page.getByText("PEAK ERROR", { exact: false }).first().click({ timeout: 5000 }));
  await tryStep("w24_explore_after_explain", () => click("#mode-explore"));
  await tryStep("w25_graph2", async () => { await select(1); await settle(3000); });
  await tryStep("w26_zoom_h", async () => { for (let i = 0; i < 3; i++) { await click("#zoom-in-btn"); await page.waitForTimeout(700); } });
  await tryStep("w27_inspect_h", () => click("#mode-inspect"));
  await tryStep("w28_slider_h", () => setRange("src-deg-max-sl", 0.5));
  await tryStep("w29_ocean", async () => { await click("#mode-explore"); await select(2); await settle(5000); });
  await tryStep("w30_ocean_zoom", async () => { for (let i = 0; i < 4; i++) { await click("#zoom-in-btn"); await page.waitForTimeout(700); } });
  await tryStep("w31_ocean_inspect", async () => { await click("#mode-inspect"); await settle(5000); });
  await tryStep("w32_reload", async () => { await page.reload({ waitUntil: "load" }); await page.waitForSelector("#map"); });
  steps._errors = errors.filter((e) => !/Failed to load resource|ERR_FAILED|net::/.test(e));
  steps._storage = await page.evaluate(() => ({ cookies: document.cookie.split("; ").map((c) => c.split("=")[0]).sort(), ls: Object.keys(localStorage).sort() }));
  await browser.close();
  return steps;
}

async function tours(url, apiPort, out) {
  const { browser, page, steps, settle, snap } = await session(url, apiPort, out, false);
  let n = 0;
  const walkTour = async (label) => {
    for (let i = 0; i < 20; i++) {
      await snap(`t${String(n++).padStart(2, "0")}_${label}_${i}`);
      const next = page.locator(".intro-btn-next");
      if (await next.count()) { await next.click(); continue; }
      const fin = page.locator(".intro-btn-done");
      if (await fin.count()) await fin.click();
      break;
    }
    await snap(`t${String(n++).padStart(2, "0")}_${label}_after`);
  };
  await page.goto(url, { waitUntil: "load" }); await page.waitForSelector("#map"); await settle(2000);
  await walkTour("onboard");
  await walkTour("explore");
  await page.locator("#mode-inspect").click(); await settle(1500); await walkTour("inspect");
  await page.locator("#mode-explain").click(); await settle(4000); await walkTour("explain");
  for (const id of ["help-btn", "inspect-help-btn", "explain-help-btn"]) {
    const btn = page.locator("#" + id);
    if (!(await btn.count()) || !(await btn.isVisible())) continue;
    await btn.click(); await snap(`t${String(n++).padStart(2, "0")}_help_${id}`);
    const dots = page.locator(".intro-dot"); if ((await dots.count()) > 2) { await dots.nth(2).click(); await snap(`t${String(n++).padStart(2, "0")}_dot_${id}`); }
    const prev = page.locator(".intro-btn-prev"); if (await prev.count()) { await prev.click(); await snap(`t${String(n++).padStart(2, "0")}_prev_${id}`); }
    const skip = page.locator(".intro-btn-skip"); if (await skip.count()) { await skip.click(); await snap(`t${String(n++).padStart(2, "0")}_skip_${id}`); }
  }
  await browser.close();
  return steps;
}

function changedFraction(fa, fb) {
  const A = PNG.sync.read(fs.readFileSync(fa)), B = PNG.sync.read(fs.readFileSync(fb));
  if (A.width !== B.width || A.height !== B.height) return 1;
  let diff = 0;
  for (let i = 0; i < A.data.length; i += 4) {
    if (Math.max(Math.abs(A.data[i] - B.data[i]), Math.abs(A.data[i + 1] - B.data[i + 1]), Math.abs(A.data[i + 2] - B.data[i + 2])) > 24) diff++;
  }
  return diff / (A.width * A.height);
}

function compare(da, db, tol) {
  const A = JSON.parse(fs.readFileSync(`${da}/steps.json`)), B = JSON.parse(fs.readFileSync(`${db}/steps.json`));
  let bad = 0; let worst = [0, ""];
  for (const k of [...new Set([...Object.keys(A), ...Object.keys(B)])].sort()) {
    if (!(k in A) || !(k in B)) { bad++; console.log("MISSING", k, k in A ? "in B" : "in A"); continue; }
    if (!A[k] || typeof A[k] !== "object" || !("dom" in A[k])) {
      if (JSON.stringify(A[k]) !== JSON.stringify(B[k])) { bad++; console.log("DIFF", k, JSON.stringify(A[k]).slice(0, 200), "|", JSON.stringify(B[k]).slice(0, 200)); }
      continue;
    }
    for (const f of ["requests", "cls", "url"]) {
      if (JSON.stringify(A[k][f]) === JSON.stringify(B[k][f])) continue;
      bad++;
      if (Array.isArray(A[k][f])) {
        const sa = new Set(A[k][f]), sb = new Set(B[k][f]);
        console.log("DIFF", k, f, "\n  only A:", [...sa].filter((x) => !sb.has(x)).slice(0, 4), "\n  only B:", [...sb].filter((x) => !sa.has(x)).slice(0, 4));
      } else console.log("DIFF", k, f, "\n  A:", A[k][f], "\n  B:", B[k][f]);
    }
    for (const id of Object.keys({ ...A[k].dom, ...B[k].dom })) {
      if (JSON.stringify(A[k].dom[id]) === JSON.stringify(B[k].dom[id])) continue;
      bad++; console.log("DIFF", k, "#" + id, "\n  A:", (A[k].dom[id]?.text ?? "null").slice(0, 160), "\n  B:", (B[k].dom[id]?.text ?? "null").slice(0, 160));
    }
    const frac = changedFraction(`${da}/${k}.png`, `${db}/${k}.png`);
    if (frac > worst[0]) worst = [frac, k];
    if (frac > tol) { bad++; console.log(`PIXELS ${k}: ${(frac * 100).toFixed(3)}% differ`); }
  }
  console.log(`${Object.keys(A).length} entries, ${bad} differences; largest pixel change ${(worst[0] * 100).toFixed(4)}% (${worst[1] || "-"})`);
  return bad;
}

if (cmd === "capture") {
  fs.mkdirSync(b, { recursive: true });
  const apiPort = opt("--api-port", "8080");
  const steps = { ...(await walk(a, apiPort, b)), ...(await tours(a, apiPort, b)) };
  fs.writeFileSync(`${b}/steps.json`, JSON.stringify(steps, null, 1));
  const fails = Object.keys(steps).filter((k) => k.startsWith("FAIL_"));
  console.log(`${Object.keys(steps).length} entries written to ${b}${fails.length ? `; steps that could not run: ${fails.join(", ")}` : ""}`);
} else if (cmd === "compare") {
  process.exit(compare(a, b, Number(opt("--pixel-tolerance", "0.0005"))) ? 1 : 0);
} else {
  console.log(fs.readFileSync(new URL(import.meta.url)).toString().split("*/")[0]);
  process.exit(2);
}
