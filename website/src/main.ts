import "@fontsource-variable/epilogue";
import "@fontsource/spectral/400.css";
import "./base.css";
import "./style.css";
import { loadData, type StudyData } from "./data";
import { downloadJson } from "./export";
import { readPrefs, writePrefs } from "./prefs";
import { Playback, reducedMotion } from "./playback";

type Row3 = [number, number, number];
type Row4 = [number, number, number, number];
interface Unit { unit: number; costs: number[]; base: Row3; thr: Row3; ratio: Row4[]; penalized: Row4[] }
interface Summary {
  n_units: number; n_blocks: number; tie_margin: number;
  mean_true_cost: { base: number; thr: number; ratio: number[]; penalized: number[] };
  share_thr: Row3; ratio_delta: Row3[]; ratio_wins: [number, number][]; blocks_changed_fraction: number[];
}
interface Level { rho: number; delta: Row3; band: [number, number]; pct: number; tie: boolean; wins: [number, number]; cov_diff: Row3 }
interface Arm {
  id: string; name: string; n_units: number; mean_base: number; mean_thr: number; mean_ratio_exact: number; tie_margin: number;
  share_thr: Row3; break_even: Row3; crossover_band: number | null; levels: Level[];
}
interface Dataset { id: string; name: string; summary: Summary; units: Unit[]; sweep: { arms: Arm[] } }
interface Data extends StudyData { rhos: number[]; digits: number; datasets: Dataset[]; source: { run: string; units_sha256: Record<string, string>; sweep_run: string; sweep_summary_sha256: string } }

const PREFS_KEY = "udcp-inspector";
const RHO_LABEL = ["exact costs", "a quarter of blocks re-drawn", "half of blocks re-drawn", "every block re-drawn"];
const RHO_SHORT = ["Exact", "0.25", "0.5", "1"];
const status = document.querySelector<HTMLElement>("#status")!;
const errorBox = document.querySelector<HTMLElement>("#error")!;
const app = document.querySelector<HTMLElement>("#app")!;
const appB = document.querySelector<HTMLElement>("#app-b")!;
const $ = (sel: string) => document.querySelector<HTMLElement>(sel)!;

const f3 = (x: number) => x.toFixed(3);
const s3 = (x: number) => (x > 0 ? "+" : x < 0 ? "-" : "") + Math.abs(x).toFixed(3);
const esc = (s: string) => s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]!);
const delta = (u: Unit, r: number) => u.ratio[r][0] - u.thr[0];
// A fixed jitter per unit index, so the strip looks the same on every visit.
const jitter = (i: number) => ((Math.sin(i * 12.9898) * 43758.5453) % 1 + 1) % 1;

function niceTicks(lo: number, hi: number, n = 5): number[] {
  const span = hi - lo, step0 = span / n, mag = 10 ** Math.floor(Math.log10(step0));
  const step = [1, 2, 2.5, 5, 10].map((k) => k * mag).find((s) => span / s <= n) ?? mag * 10;
  const out: number[] = [];
  for (let t = Math.ceil(lo / step) * step; t <= hi + 1e-9; t += step) out.push(+t.toFixed(10));
  return out;
}
const tickText = (t: number) => (t === 0 ? "0" : (t > 0 ? "+" : "-") + String(+Math.abs(t).toFixed(2)));

/* The signature: every unit of one dataset at one error level as a dot of Ratio minus threshold cost per set. */
function strip(ds: Dataset, r: number, selected: number | null, w = 640, h = 200): string {
  const ys = ds.units.map((u) => delta(u, r));
  const m = ds.summary.tie_margin;
  const lo = Math.min(...ys, -m) * 1.08, hi = Math.max(...ys, m) * 1.08;
  const L = 16, R = w - 16, top = 16, bot = h - 24;
  const x = (v: number) => L + ((v - lo) / (hi - lo)) * (R - L);
  const ticks = niceTicks(lo, hi, 6);
  const [est, cl, ch] = ds.summary.ratio_delta[r];
  let s = `<svg class="chart" viewBox="0 0 ${w} ${h}" aria-hidden="true">`;
  s += `<rect class="band" x="${x(-m)}" y="${top}" width="${x(m) - x(-m)}" height="${bot - top}" rx="2"/>`;
  for (const t of ticks) s += `<line class="grid-line" x1="${x(t)}" x2="${x(t)}" y1="${top}" y2="${bot}"/><text class="tick" x="${x(t)}" y="${bot + 18}" text-anchor="middle">${tickText(t)}</text>`;
  s += `<line class="zero" x1="${x(0)}" x2="${x(0)}" y1="${top - 6}" y2="${bot}"/>`;
  ds.units.forEach((u, i) => {
    if (u.unit === selected) return;
    s += `<circle class="dot" cx="${x(ys[i]).toFixed(1)}" cy="${(top + 12 + jitter(i) * (bot - top - 40)).toFixed(1)}" r="4"/>`;
  });
  const cy = bot - 12;
  s += `<line class="ci" x1="${x(cl)}" x2="${x(ch)}" y1="${cy}" y2="${cy}"/><circle class="est" cx="${x(est)}" cy="${cy}" r="5"/>`;
  if (selected !== null) {
    const i = ds.units.findIndex((u) => u.unit === selected);
    s += `<circle class="dot dot--sel" cx="${x(ys[i]).toFixed(1)}" cy="${(top + 12 + jitter(i) * (bot - top - 40)).toFixed(1)}" r="7"/>`;
  }
  return s + `</svg><div class="axis-ends"><span>Ratio cheaper</span><span>Threshold cheaper</span></div>`;
}

function ladderPanel(ds: Dataset, rhos: number[]): string {
  const w = 400, h = matchMedia("(max-width: 639px)").matches ? 160 : 220, L = 48, R = w - 16, top = 16, bot = h - 32;
  const rows = ds.summary.ratio_delta, m = ds.summary.tie_margin;
  const lo = Math.min(...rows.map((r) => r[1]), -m) * 1.15, hi = Math.max(...rows.map((r) => r[2]), m) * 1.15;
  const y = (v: number) => bot - ((v - lo) / (hi - lo)) * (bot - top);
  const x = (i: number) => L + 24 + (i * (R - L - 48)) / (rhos.length - 1);
  let s = `<svg class="chart" viewBox="0 0 ${w} ${h}" aria-hidden="true">`;
  s += `<rect class="band" x="${L}" y="${y(m)}" width="${R - L}" height="${y(-m) - y(m)}"/>`;
  for (const t of niceTicks(lo, hi, 5)) s += `<line class="grid-line" x1="${L}" x2="${R}" y1="${y(t)}" y2="${y(t)}"/><text class="tick" x="${L - 8}" y="${y(t) + 4}" text-anchor="end">${tickText(t)}</text>`;
  s += `<line class="zero" x1="${L}" x2="${R}" y1="${y(0)}" y2="${y(0)}"/>`;
  rows.forEach(([e, a, b], i) => {
    s += `<line class="ci" x1="${x(i)}" x2="${x(i)}" y1="${y(a)}" y2="${y(b)}"/><circle class="est" cx="${x(i)}" cy="${y(e)}" r="6"/>`;
    s += `<text class="tick" x="${x(i)}" y="${bot + 20}" text-anchor="middle">${i === 0 ? "0" : String(rhos[i])}</text>`;
  });
  return s + `</svg>`;
}

const armLabel = (a: Arm) => (a.id === "lognormal" ? "Log-normal costs" : `Costs ${a.name}`);
const f2 = (x: number) => x.toFixed(2);
const f1 = (x: number) => x.toFixed(1);

/* The cost-spread sweep for one spread: Ratio minus threshold cost per set at 11 table-error levels, with each level's
   95% interval, the simultaneous band and the tie margin. Each panel has its own scale, since the spreads differ 100-fold. */
function sweepPanel(a: Arm, w = 320, h = 168): string {
  const L = 52, R = w - 8, top = 12, bot = h - 28, lv = a.levels, m = a.tie_margin;
  const lo0 = Math.min(...lv.map((l) => Math.min(l.band[0], l.delta[1])), -m), hi0 = Math.max(...lv.map((l) => Math.max(l.band[1], l.delta[2])), m);
  const pad = (hi0 - lo0) * 0.06, lo = lo0 - pad, hi = hi0 + pad;
  const y = (v: number) => bot - ((v - lo) / (hi - lo)) * (bot - top);
  const x = (r: number) => L + 8 + r * (R - L - 16);
  let s = `<svg class="chart" viewBox="0 0 ${w} ${h}" aria-hidden="true">`;
  s += `<rect class="band" x="${L}" y="${y(m).toFixed(1)}" width="${R - L}" height="${Math.max(1, y(-m) - y(m)).toFixed(1)}"/>`;
  for (const t of niceTicks(lo, hi, 4)) s += `<line class="grid-line" x1="${L}" x2="${R}" y1="${y(t).toFixed(1)}" y2="${y(t).toFixed(1)}"/><text class="tick" x="${L - 8}" y="${(y(t) + 4).toFixed(1)}" text-anchor="end">${tickText(t)}</text>`;
  const upper = lv.map((l) => `${x(l.rho).toFixed(1)},${y(l.band[1]).toFixed(1)}`), lower = [...lv].reverse().map((l) => `${x(l.rho).toFixed(1)},${y(l.band[0]).toFixed(1)}`);
  s += `<polygon class="sband" points="${[...upper, ...lower].join(" ")}"/>`;
  s += `<line class="zero" x1="${L}" x2="${R}" y1="${y(0).toFixed(1)}" y2="${y(0).toFixed(1)}"/>`;
  if (a.crossover_band !== null) s += `<line class="cross" x1="${x(a.crossover_band).toFixed(1)}" x2="${x(a.crossover_band).toFixed(1)}" y1="${top}" y2="${bot}"/>`;
  s += `<polyline class="sline" points="${lv.map((l) => `${x(l.rho).toFixed(1)},${y(l.delta[0]).toFixed(1)}`).join(" ")}"/>`;
  for (const l of lv) s += `<line class="ci" x1="${x(l.rho).toFixed(1)}" x2="${x(l.rho).toFixed(1)}" y1="${y(l.delta[1]).toFixed(1)}" y2="${y(l.delta[2]).toFixed(1)}"/><circle class="est" cx="${x(l.rho).toFixed(1)}" cy="${y(l.delta[0]).toFixed(1)}" r="3.5"/>`;
  for (const r of [0, 0.5, 1]) s += `<text class="tick" x="${x(r).toFixed(1)}" y="${bot + 20}" text-anchor="middle">${r}</text>`;
  return s + `</svg>`;
}

/* The hero picture: Ratio minus threshold as a percent of the threshold set's cost, one line per spread, labelled at its end. */
function sweepLines(ds: Dataset, w: number, h: number): string {
  const arms = ds.sweep.arms, L = 48, R = w - 112, top = 16, bot = h - 28;
  const all = arms.flatMap((a) => a.levels.map((l) => l.pct));
  const lo = Math.min(...all, 0) * 1.1, hi = Math.max(...all, 0) * 1.1;
  const y = (v: number) => bot - ((v - lo) / (hi - lo)) * (bot - top);
  const x = (r: number) => L + r * (R - L);
  let s = `<svg class="chart" viewBox="0 0 ${w} ${h}" aria-hidden="true">`;
  for (const t of niceTicks(lo, hi, 5)) s += `<line class="grid-line" x1="${L}" x2="${R}" y1="${y(t).toFixed(1)}" y2="${y(t).toFixed(1)}"/><text class="tick" x="${L - 8}" y="${(y(t) + 4).toFixed(1)}" text-anchor="end">${tickText(t)}%</text>`;
  s += `<line class="zero" x1="${L}" x2="${R}" y1="${y(0).toFixed(1)}" y2="${y(0).toFixed(1)}"/>`;
  const ends = arms.map((a) => ({ a, yy: y(a.levels[a.levels.length - 1].pct) })).sort((p, q) => p.yy - q.yy);
  for (let i = 1; i < ends.length; i++) ends[i].yy = Math.max(ends[i].yy, ends[i - 1].yy + 16);
  for (const a of arms) {
    const wide = a.id === "s1_10_100";
    s += `<polyline class="${wide ? "hline hline--on" : "hline"}" points="${a.levels.map((l) => `${x(l.rho).toFixed(1)},${y(l.pct).toFixed(1)}`).join(" ")}"/>`;
  }
  for (const { a, yy } of ends) s += `<text class="lab lab--end" x="${R + 8}" y="${(yy + 4).toFixed(1)}">${a.id === "lognormal" ? "log-normal" : a.name}</text>`;
  for (const r of [0, 0.5, 1]) s += `<text class="tick" x="${x(r).toFixed(1)}" y="${bot + 20}" text-anchor="middle">${r === 0 ? "exact" : r === 1 ? "all re-drawn" : String(r)}</text>`;
  return s + `</svg>`;
}

function renderSweep(data: Data): void {
  const bar = document.querySelector<HTMLElement>("#sweep-bar")!, panels = document.querySelector<HTMLElement>("#sweep-panels")!;
  let cur = 0;
  bar.innerHTML = `<div class="field" role="group" aria-labelledby="lbl-sweep-ds"><span class="field__label" id="lbl-sweep-ds">Dataset</span>
    <div class="seg">${data.datasets.map((d, i) => `<button type="button" data-sweep-ds="${d.id}" data-i="${i}" aria-pressed="${i === 0}">${esc(d.name)}</button>`).join("")}</div></div>`;
  const draw = () => {
    const ds = data.datasets[cur];
    bar.querySelectorAll<HTMLButtonElement>("[data-sweep-ds]").forEach((b) => b.setAttribute("aria-pressed", String(Number(b.dataset.i) === cur)));
    $("#sweep-title").textContent = `${ds.name}: Ratio minus threshold cost per set by rho, each panel on its own scale; below zero, the Ratio set is cheaper.`;
    panels.innerHTML = ds.sweep.arms.map((a) => {
      const last = a.levels[a.levels.length - 1], cb = a.crossover_band;
      const label = `${ds.name}, ${armLabel(a)}: Ratio minus threshold cost per set from ${s3(a.levels[0].delta[0])} with an exact table to ${s3(last.delta[0])} with every block re-drawn; simultaneous band first above zero at rho ${cb === null ? "none" : f1(cb)}.`;
      return `<div class="sweep__panel" role="img" aria-label="${esc(label)}"><h3>${esc(armLabel(a))}</h3>${sweepPanel(a, 320, matchMedia("(max-width: 639px)").matches ? 116 : 168)}
        <dl class="sweep__facts"><div><dt>Threshold set keeps</dt><dd class="num">${f3(a.share_thr[0])} [${f3(a.share_thr[1])}, ${f3(a.share_thr[2])}]</dd></div><div><dt>Band above zero from</dt><dd class="num">${cb === null ? "none" : `rho ${f1(cb)}`}</dd></div><div><dt>At rho 1</dt><dd class="num">${last.pct > 0 ? "+" : ""}${f1(last.pct)}%, ${last.tie ? "a tie" : "past the tie margin"}</dd></div></dl></div>`;
    }).join("");
    panels.setAttribute("aria-busy", "false");
  };
  bar.querySelectorAll<HTMLButtonElement>("[data-sweep-ds]").forEach((b) => b.addEventListener("click", () => { cur = Number(b.dataset.i); draw(); }));
  draw();
}

function costStrip(costs: number[], w = 560): string {
  const n = costs.length, gap = 4, cw = (w - gap * (n - 1)) / n, h = 44;
  let s = `<svg class="chart" viewBox="0 0 ${w} ${h}" aria-hidden="true">`;
  costs.forEach((c, i) => {
    const xx = i * (cw + gap);
    s += `<rect class="cblock cblock--${c}" x="${xx.toFixed(1)}" y="0" width="${cw.toFixed(1)}" height="${h}" rx="4"/>`;
    s += `<text class="cnum cnum--${c}" x="${(xx + cw / 2).toFixed(1)}" y="${h / 2 + 5}" text-anchor="middle">${c}</text>`;
  });
  return s + `</svg>`;
}
const costLegend = `<div class="legend"><span><i class="sw sw--1"></i>Cost 1</span><span><i class="sw sw--2"></i>Cost 2</span><span><i class="sw sw--3"></i>Cost 3</span></div>`;

function bars(data: Data): string {
  let out = `<h3>Mean true cost per set, costs {1, 2, 3}, exact table, 200 units each</h3>`;
  for (const ds of data.datasets) {
    const mc = ds.summary.mean_true_cost;
    const items: [string, number, string][] = [["APS", mc.base, "bar"], ["Threshold", mc.thr, "bar bar--thr"], ["Ratio", mc.ratio[0], "bar bar--ratio"]];
    const w = 560, rowH = 28, L = 96, R = w - 72, h = items.length * (rowH + 8) + 8;
    const max = mc.base;
    let s = `<svg class="chart" viewBox="0 0 ${w} ${h}" aria-hidden="true">`;
    items.forEach(([name, v, cls], i) => {
      const yy = 4 + i * (rowH + 8), bw = Math.max(2, (v / max) * (R - L));
      s += `<text class="lab" x="0" y="${yy + 19}">${name}</text><rect class="${cls}" x="${L}" y="${yy}" width="${bw.toFixed(1)}" height="${rowH}" rx="4"/>`;
      s += `<text class="bar-value" x="${(L + bw + 8).toFixed(1)}" y="${yy + 19}">${f3(v)}</text>`;
    });
    out += `<div class="strip-block"><p class="field__label">${esc(ds.name)}</p>${s}</svg></div>`;
  }
  return out;
}

function evidence(data: Data): string {
  const counts = new Map<string, string[]>();
  for (const c of data.claims as { id: string; label?: string }[]) {
    const k = c.label ?? "unlabelled";
    counts.set(k, [...(counts.get(k) ?? []), c.id]);
  }
  const rows = [...counts.entries()].sort((a, b) => b[1].length - a[1].length);
  const max = rows[0][1].length, w = 560, lineH = 18, gap = 24, L = 0, barW = 320, per = 10;
  // the claim ids wrap ten to a line, so a long label never runs past the panel
  const lines = rows.map(([label, ids]) => { const out: string[] = []; for (let k = 0; k < ids.length; k += per) out.push(ids.slice(k, k + per).join(", ")); out[0] = `${label}: ${out[0]}`; return out; });
  const h = rows.reduce((t, _, i) => t + lines[i].length * lineH + 16 + gap, 0);
  let s = `<svg class="chart" viewBox="0 0 ${w} ${h}" aria-hidden="true">`;
  let yy = 0;
  rows.forEach(([, ids], i) => {
    const bw = Math.max(4, (ids.length / max) * barW);
    lines[i].forEach((t, k) => { s += `<text class="lab" x="${L}" y="${yy + 14 + k * lineH}">${esc(t)}</text>`; });
    const yb = yy + lines[i].length * lineH + 2;
    s += `<rect class="bar bar--ratio" x="${L}" y="${yb}" width="${bw.toFixed(1)}" height="10" rx="2"/>`;
    s += `<text class="bar-value" x="${(L + bw + 8).toFixed(1)}" y="${yb + 10}">${ids.length} of ${data.claims.length}</text>`;
    yy += lines[i].length * lineH + 16 + gap;
  });
  return `<h3>The ${data.claims.length} claims on this page by evidence label</h3>` + s + `</svg>`;
}

function renderStatic(data: Data): void {
  const fz = data.datasets[1];
  document.querySelector("#hero-strip")!.innerHTML = sweepLines(fz, 640, 290);
  document.querySelector("#hero-mini")!.innerHTML = sweepLines(fz, 360, 168);
  const arm = (id: string) => fz.sweep.arms.find((a) => a.id === id)!;
  const a1 = arm("s123"), a2 = arm("s1_10_100");
  document.querySelector("#hero-rows")!.innerHTML = `<dl class="pair-list"><dt>Threshold set keeps of the gain, {1, 2, 3} and {1, 10, 100}</dt><dd class="num">${f3(a1.share_thr[0])} and ${f3(a2.share_thr[0])}</dd><dt>Mean curve reaches zero at rho</dt><dd class="num">${f2(a1.break_even[0])} and ${f2(a2.break_even[0])}</dd></dl>`;
  const fc = data.datasets[0], u0 = fc.units[0];
  document.querySelector("#hero-card")!.innerHTML = `<strong>Saved unit ${u0.unit}, ${esc(fc.name)}, costs {1, 2, 3}, exact</strong><div class="row"><span>Ratio set</span><span class="num">${f3(u0.ratio[0][0])} per set</span></div><div class="row"><span>Threshold set</span><span class="num">${f3(u0.thr[0])} per set</span></div><div class="row"><span>Coverage</span><span class="num">${f3(u0.ratio[0][2])} and ${f3(u0.thr[2])}</span></div>`;
  document.querySelector("#cost-strips")!.innerHTML = `<h3>True block costs of saved unit 0</h3>` + data.datasets.map((d) => `<div class="strip-block"><p class="field__label">${esc(d.name)}, ${d.summary.n_blocks} blocks</p>${costStrip(d.units[0].costs)}</div>`).join("") + costLegend;
  const ladder = document.querySelector<HTMLElement>("#ladder")!;
  ladder.innerHTML = data.datasets.map((d) => `<div class="ladder__panel" role="img" aria-label="${esc(d.name)}: Ratio minus threshold cost per set at rho 0, 0.25, 0.5 and 1 with 95% intervals, ${d.summary.ratio_delta.map((r) => s3(r[0])).join(", ")}; the band is the tie margin of plus or minus ${f3(d.summary.tie_margin)}."><h3>${esc(d.name)}</h3><p class="axis-note">Ratio minus threshold, cost per set</p>${ladderPanel(d, data.rhos)}<p class="axis-note axis-note--x">Share of blocks re-drawn (rho)</p></div>`).join("");
  ladder.setAttribute("aria-busy", "false");
  document.querySelector("#bars")!.innerHTML = bars(data);
  renderSweep(data);
  document.querySelector("#evidence")!.innerHTML = evidence(data);
  document.querySelector("#claim-list")!.innerHTML = data.claims.map((c) => `<li><span class="lbl">${esc(c.id)}, ${esc(String((c as { label?: string }).label ?? ""))}</span>${esc(c.text)}</li>`).join("");
}

interface State { ds: number; rho: number; unit: number }

function renderApp(data: Data): void {
  const saved = readPrefs<State>(PREFS_KEY, { ds: 0, rho: 0, unit: 0 });
  const st: State = {
    ds: Number.isInteger(saved.ds) && saved.ds >= 0 && saved.ds < data.datasets.length ? saved.ds : 0,
    rho: Number.isInteger(saved.rho) && saved.rho >= 0 && saved.rho < data.rhos.length ? saved.rho : 0,
    unit: 0,
  };
  const n0 = data.datasets[st.ds].units.length;
  st.unit = Number.isInteger(saved.unit) && saved.unit >= 0 && saved.unit < n0 ? saved.unit : 0;

  const opts = (n: number) => Array.from({ length: n }, (_, i) => `<option value="${i}">Unit ${i}</option>`).join("");
  app.innerHTML = `
    <div class="app-bar">
      <div class="field" role="group" aria-labelledby="lbl-ds"><span class="field__label" id="lbl-ds">Dataset</span>
        <div class="seg">${data.datasets.map((d, i) => `<button type="button" data-ds="${d.id}" data-i="${i}" aria-pressed="false">${esc(d.name)}</button>`).join("")}</div></div>
      <div class="field" role="group" aria-labelledby="lbl-rho"><span class="field__label" id="lbl-rho">Error level (rho)</span>
        <div class="seg">${data.rhos.map((_, i) => `<button type="button" data-rho="${i}" aria-pressed="false" aria-label="${i === 0 ? "Exact costs" : `${RHO_SHORT[i]}, ${RHO_LABEL[i]}`}">${RHO_SHORT[i]}</button>`).join("")}</div></div>
      <div class="field"><label class="field__label" for="unit-select">Unit</label>
        <div class="unit-pick">
          <button type="button" class="icon-btn" id="prev" aria-label="Previous unit"><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="m15 18-6-6 6-6"/></svg></button>
          <select id="unit-select">${opts(n0)}</select>
          <button type="button" class="icon-btn" id="next" aria-label="Next unit"><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="m9 18 6-6-6-6"/></svg></button>
        </div></div>
    </div>
    <div class="app-grid">
      <div class="app-col-a">
        <h3 id="unit-label">Unit</h3>
        <div id="unit-costs"></div>
        <p id="unit-changed" class="muted-note"></p>
      </div>
      <div class="app-col-b">
        <p class="verdict" id="verdict" aria-live="polite"></p>
        <div class="scroll-region" role="region" aria-label="Method comparison for this unit" tabindex="0">
          <table class="mt"><thead><tr><th scope="col">Method</th><th scope="col">True cost per set</th><th scope="col">Mean set size</th><th scope="col">Coverage</th></tr></thead><tbody id="mt-body"></tbody></table>
        </div>
      </div>
    </div>
    <div class="app-actions">
      <button type="button" class="btn btn--secondary" id="play"><svg class="icon" id="play-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M5 5a2 2 0 0 1 3.008-1.728l11.997 6.998a2 2 0 0 1 .003 3.458l-12 7A2 2 0 0 1 5 19z"/></svg><span id="play-label">Play the four error levels</span></button>
      <button type="button" class="btn btn--primary" id="export"><svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 15V3"/><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><path d="m7 10 5 5 5-5"/></svg>Download the unit record</button>
    </div>
    <div class="app-status">
      <p class="status" id="playstate" role="status" aria-live="polite">Playback idle</p>
      <p class="status" id="export-status" role="status" aria-live="polite"></p>
    </div>
`;
  appB.innerHTML = `
    <div class="app-grid app-grid--first">
      <div class="app-col-a">
        <h3 id="strip-label">This unit against all units</h3>
        <div id="unit-strip"></div>
        <p id="unit-rank" class="muted-note"></p>
      </div>
      <div class="app-col-b">
        <h3>This unit at all ${data.rhos.length} error levels</h3>
        <div class="scroll-region" role="region" aria-label="This unit at every error level" tabindex="0">
          <table class="mt mt--rho"><thead><tr><th scope="col">Error level</th><th scope="col">Blocks re-drawn</th><th scope="col">Ratio cost</th><th scope="col">Ratio minus threshold</th></tr></thead><tbody id="rho-body"></tbody></table>
        </div>
        <h3 id="all-label" class="mt-gap">All units at this error level</h3>
        <div class="scroll-region" role="region" aria-label="Means over all units at this error level" tabindex="0">
          <table class="mt mt--two"><thead><tr><th scope="col">Method</th><th scope="col">Mean true cost per set</th></tr></thead><tbody id="all-body"></tbody></table>
        </div>
        <p class="muted-note" id="all-note"></p>
      </div>
    </div>
    <p class="prov" id="prov"></p>`;
  appB.setAttribute("aria-busy", "false");

  const sel = app.querySelector<HTMLSelectElement>("#unit-select")!;
  const prev = app.querySelector<HTMLButtonElement>("#prev")!, next = app.querySelector<HTMLButtonElement>("#next")!;

  function update(): void {
    const ds = data.datasets[st.ds], u = ds.units[st.unit], r = st.rho;
    app.querySelectorAll<HTMLButtonElement>("[data-ds]").forEach((b) => b.setAttribute("aria-pressed", String(Number(b.dataset.i) === st.ds)));
    app.querySelectorAll<HTMLButtonElement>("[data-rho]").forEach((b) => b.setAttribute("aria-pressed", String(Number(b.dataset.rho) === r)));
    if (sel.options.length !== ds.units.length) sel.innerHTML = opts(ds.units.length);
    sel.value = String(st.unit);
    prev.disabled = st.unit === 0;
    next.disabled = st.unit === ds.units.length - 1;
    const d = delta(u, r);
    $("#unit-label").textContent = `Unit ${u.unit}, ${ds.name}: true block costs`;
    $("#unit-costs").innerHTML = costStrip(u.costs) + costLegend;
    $("#unit-changed").textContent = r === 0
      ? `With exact costs, the assumed costs equal the true ones in all ${u.costs.length} blocks.`
      : `At this level, ${u.ratio[r][3]} of ${u.costs.length} blocks got a different assumed cost; the sets were built with the assumed costs and scored with these true ones.`;
    $("#strip-label").textContent = `This unit against all ${ds.units.length} units`;
    $("#unit-strip").innerHTML = strip(ds, r, u.unit, 560, 300);
    const below = ds.units.filter((v) => delta(v, r) < 0).length;
    $("#unit-rank").textContent = `${ds.name}, ${RHO_LABEL[r]}: the Ratio set is cheaper in ${below} of ${ds.units.length} units. The ringed dot is unit ${u.unit}; the band is the tie margin of ${f3(ds.summary.tie_margin)} either side of zero.`;
    $("#verdict").textContent = d < 0
      ? `In unit ${u.unit} of ${ds.name}, with ${RHO_LABEL[r]}, the Ratio set costs ${f3(-d)} less per set than the threshold set.`
      : d > 0 ? `In unit ${u.unit} of ${ds.name}, with ${RHO_LABEL[r]}, the threshold set costs ${f3(d)} less per set than the Ratio set.`
      : `In unit ${u.unit} of ${ds.name}, with ${RHO_LABEL[r]}, the two sets cost the same.`;
    const rows: [string, number[], string][] = [
      ["APS", u.base, ""], ["Threshold set", u.thr, ""], ["Separable Penalized Ratio", u.ratio[r], "is-ratio"],
      [`Penalized Conformal, lambda ${u.penalized[r][3]}`, u.penalized[r], ""],
    ];
    $("#mt-body").innerHTML = rows.map(([n, v, c]) => `<tr class="${c}"><td>${esc(n)}</td><td class="num">${f3(v[0])}</td><td class="num">${f3(v[1])}</td><td class="num">${f3(v[2])}</td></tr>`).join("");
    $("#rho-body").innerHTML = data.rhos.map((_, i) => `<tr class="${i === r ? "is-ratio" : ""}"><td>${RHO_SHORT[i]}</td><td class="num">${u.ratio[i][3]} of ${u.costs.length}</td><td class="num">${f3(u.ratio[i][0])}</td><td class="num">${s3(delta(u, i))}</td></tr>`).join("");
    const mc = ds.summary.mean_true_cost, [dm, dl, dh] = ds.summary.ratio_delta[r], [rw, tw] = ds.summary.ratio_wins[r];
    $("#all-label").textContent = `All ${ds.summary.n_units} units of ${ds.name}, ${RHO_LABEL[r]}`;
    $("#all-body").innerHTML = ([["APS", mc.base], ["Threshold set", mc.thr], ["Separable Penalized Ratio", mc.ratio[r]], ["Penalized Conformal", mc.penalized[r]]] as [string, number][]).map(([n, v]) => `<tr class="${n.startsWith("Separable") ? "is-ratio" : ""}"><td>${n}</td><td class="num">${f3(v)}</td></tr>`).join("");
    $("#all-note").textContent = `Ratio minus threshold: ${s3(dm)} per set, 95% interval ${s3(dl)} to ${s3(dh)}. The Ratio set is cheaper in ${rw} units and the threshold set in ${tw}.`;
    $("#prov").textContent = `Every value comes from the sealed run's unit files. Source: sealed run ${data.source.run}, unit file sha256 ${data.source.units_sha256[ds.id].slice(0, 16)}, data sha256 ${data.data_sha256.slice(0, 16)}. Claims behind this view: C2, C3, C4, C19.`;
    writePrefs(PREFS_KEY, st);
  }

  app.querySelectorAll<HTMLButtonElement>("[data-ds]").forEach((b) => b.addEventListener("click", () => {
    st.ds = Number(b.dataset.i);
    st.unit = Math.min(st.unit, data.datasets[st.ds].units.length - 1);
    update();
  }));
  app.querySelectorAll<HTMLButtonElement>("[data-rho]").forEach((b) => b.addEventListener("click", () => { playback.pause(); st.rho = Number(b.dataset.rho); update(); }));
  sel.addEventListener("change", () => { st.unit = Number(sel.value); update(); });
  prev.addEventListener("click", () => { if (st.unit > 0) { st.unit--; update(); } });
  next.addEventListener("click", () => { if (st.unit < data.datasets[st.ds].units.length - 1) { st.unit++; update(); } });

  const playBtn = app.querySelector<HTMLButtonElement>("#play")!;
  const playLabel = app.querySelector<HTMLElement>("#play-label")!;
  const playState = app.querySelector<HTMLElement>("#playstate")!;
  let playing = false;
  const playback = new Playback(data.rhos.length, 1200, (i) => { st.rho = i; update(); }, (s) => {
    playing = s === "playing";
    playState.textContent = s === "playing" ? "Playing the error levels" : s === "paused" ? "Playback paused" : "Playback done: every block re-drawn";
    playLabel.textContent = s === "playing" ? "Pause" : "Play the four error levels";
  });
  playBtn.addEventListener("click", () => {
    if (playing) { playback.pause(); return; }
    playback.jump(st.rho === data.rhos.length - 1 ? 0 : st.rho);
    playback.play();
  });
  const applyMotion = () => {
    playBtn.hidden = reducedMotion.matches;
    if (reducedMotion.matches) {
      playback.pause();
      playState.textContent = "Reduced motion is enabled. Choose an error level directly.";
    }
  };
  reducedMotion.addEventListener("change", applyMotion);
  applyMotion();

  const exportStatus = app.querySelector<HTMLElement>("#export-status")!;
  $("#export").addEventListener("click", () => {
    const ds = data.datasets[st.ds], u = ds.units[st.unit], r = st.rho;
    const name = `unit-record-${ds.id}-unit${u.unit}-rho${data.rhos[r]}.json`;
    try {
      downloadJson(name, {
        kind: "utility-directed-cp-unit-record",
        dataset: ds.id, unit: u.unit, rho: data.rhos[r],
        true_block_costs: u.costs, blocks_with_different_assumed_cost: u.ratio[r][3],
        methods: {
          base: { true_cost: u.base[0], size: u.base[1], coverage: u.base[2] },
          thr: { true_cost: u.thr[0], size: u.thr[1], coverage: u.thr[2] },
          ratio: { true_cost: u.ratio[r][0], size: u.ratio[r][1], coverage: u.ratio[r][2] },
          penalized: { true_cost: u.penalized[r][0], size: u.penalized[r][1], coverage: u.penalized[r][2], lambda: u.penalized[r][3] },
        },
        ratio_minus_thr: +delta(u, r).toFixed(data.digits),
        source: { run: data.source.run, units_sha256: data.source.units_sha256[ds.id] },
      }, data, ["C2", "C3", "C4", "C19"]);
      exportStatus.textContent = `Downloaded ${name}. Check it with tools/check_export.py.`;
    } catch {
      exportStatus.textContent = "The browser blocked the download. Allow downloads for this page and try again.";
    }
  });
  update();
}

let momentsLoaded = false;
function loadMoments(): void {
  if (momentsLoaded) return;
  momentsLoaded = true;
  import(/* @vite-ignore */ new URL("assets/moments/moments.js", document.baseURI).href).catch(() => undefined);
}

async function start(): Promise<void> {
  status.hidden = false;
  status.setAttribute("aria-busy", "true");
  status.textContent = "Loading saved results";
  errorBox.hidden = true;
  try {
    const data = (await loadData()) as Data;
    if (!Array.isArray(data.datasets) || !data.datasets.length || !Array.isArray(data.rhos)) throw new Error("unexpected data shape");
    renderStatic(data);
    renderApp(data);
    app.hidden = false;
    app.setAttribute("data-ready", "");
    status.setAttribute("aria-busy", "false");
    status.textContent = `Saved results loaded: ${data.datasets.length} datasets, ${data.datasets[0].units.length} units each.`;
    status.classList.add("status--done");
  } catch {
    status.setAttribute("aria-busy", "false");
    status.textContent = "";
    status.hidden = true;
    errorBox.hidden = false;
    document.querySelector("#ladder")?.setAttribute("aria-busy", "false");
    document.querySelector("#sweep-panels")?.setAttribute("aria-busy", "false");
    appB.setAttribute("aria-busy", "false");
    appB.innerHTML = `<p class="status">This comparison needs the saved results. Use Retry in the section above.</p>`;
  }
  loadMoments();
}


/* The limits section: four tabs over one panel area of fixed height, so the section never changes size. */
function setupTabs(): void {
  const tabs = [...document.querySelectorAll<HTMLButtonElement>('#limits [role="tab"]')];
  const select = (t: HTMLButtonElement, focus: boolean) => {
    for (const o of tabs) {
      const on = o === t;
      o.setAttribute("aria-selected", String(on));
      o.tabIndex = on ? 0 : -1;
      document.getElementById(o.getAttribute("aria-controls")!)!.hidden = !on;
    }
    if (focus) t.focus();
  };
  tabs.forEach((t, i) => {
    t.addEventListener("click", () => select(t, false));
    t.addEventListener("keydown", (e) => {
      const k = e.key;
      const j = k === "ArrowRight" ? (i + 1) % tabs.length : k === "ArrowLeft" ? (i - 1 + tabs.length) % tabs.length : k === "Home" ? 0 : k === "End" ? tabs.length - 1 : -1;
      if (j < 0) return;
      e.preventDefault();
      select(tabs[j], true);
    });
  });
}
setupTabs();

document.querySelector("#retry")!.addEventListener("click", () => void start());
void start();
