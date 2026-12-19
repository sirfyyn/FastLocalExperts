// The cockpit at the top of the Engine page (decision 2056): the same picture as the overview of `fle-status` in the
// terminal, drawn from the same numbers. The live samples give the speeds; `detail` in /api/live carries the FLE counters
// with their labels (draft positions, devices, expert cache, KV) and the slot that is shown, read from the /metrics and
// /slots answers the sampler gets anyway, so the engine is not asked more often. Pink marks only what is running now.
import { store } from "./app.js";
import { clear, fmt, h } from "./ui.js";

const SVG_NS = "http://www.w3.org/2000/svg";
const WINDOW = 90; // samples in the chart, about one per second

function svg(tag, attrs) {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs || {})) el.setAttribute(k, String(v));
  return el;
}

// columns of the decode speed, newest right; the last one lights up while a reply is written
function columns(values, max, writing) {
  const W = 600, H = 96, n = WINDOW, bw = W / n;
  const out = svg("svg", { class: "ck-cols", viewBox: `0 0 ${W} ${H}`, preserveAspectRatio: "none", role: "img",
    "aria-label": "Decode speed, last minute and a half" });
  out.append(svg("line", { class: "base", x1: 0, y1: H - 0.5, x2: W, y2: H - 0.5 }));
  const off = n - values.length;
  values.forEach((v, i) => {
    if (!(v > 0) || !(max > 0)) return;
    const hgt = Math.max(1.5, Math.min(1, v / max) * (H - 4));
    const last = i === values.length - 1;
    out.append(svg("rect", { class: last && writing ? "now" : "", x: ((off + i) * bw + 0.6).toFixed(1), y: (H - hgt).toFixed(1),
      width: Math.max(0.5, bw - 1.2).toFixed(1), height: hgt.toFixed(1) }));
  });
  return out;
}

const ratio = (a, b) => (b > 0 && a !== null && a !== undefined ? a / b : null);
const gib = (b) => (b === null || b === undefined ? "–" : `${fmt.one(b / 2 ** 30)}`);

function tile(title, value, sub, extra, cls = "") {
  return h("div", { class: `ck-tile ${cls}`.trim() },
    h("div", { class: "ck-k" }, title),
    h("div", { class: "ck-v num" }, value),
    sub ? h("div", { class: "ck-sub" }, sub) : null,
    extra || null);
}

function bar(share, cls = "") {
  const s = share === null || share === undefined ? 0 : Math.max(0, Math.min(1, share));
  return h("div", { class: `ck-bar ${cls}`.trim() }, h("i", { style: { width: `${(s * 100).toFixed(1)}%` } }));
}

export function renderCockpit(box) {
  const e = store.engine || {};
  const on = e.state === "ready" || e.state === "attached";
  box.hidden = !on;
  if (!on) return;
  const hist = store.live.slice(-WINDOW);
  const last = hist[hist.length - 1] || {};
  const meta = store.liveMeta || {};
  const d = meta.detail || {};
  const slot = d.slot || null;
  const lr = meta.last_response || null;

  // what the engine does now: a busy sample with a decode rate writes, without one it still reads the prompt
  const busy = !!last.busy || (last.slots_busy || 0) > 0;
  const writing = busy && last.decode > 0;
  const reading = busy && !writing;
  const word = writing ? "writing a reply" : reading ? "reading the prompt" : "idle";
  const queued = last.deferred || 0;

  // the large number: now while writing, else the last speed the chart saw
  let decLast = null;
  for (let k = hist.length - 1; k >= 0; k -= 1) if (hist[k].decode > 0) { decLast = hist[k].decode; break; }
  const big = writing ? last.decode : decLast ?? lr?.predicted_per_second ?? null;
  const avg = ratio(d.predicted_total, d.predicted_seconds);
  const peak = Math.max(0, ...hist.map((x) => x.decode || 0));

  // the strip: the context of the shown slot, prompt and reply
  const strip = h("div", { class: "ck-strip", role: "img",
    "aria-label": slot ? `Slot ${slot.id}: prompt ${fmt.int(slot.prompt)} and reply ${fmt.int(slot.decoded)} of ${fmt.int(slot.n_ctx)} tokens` : "No slot data" });
  if (slot && slot.n_ctx > 0) {
    const p = Math.min(1, (slot.prompt || 0) / slot.n_ctx), r = Math.min(1 - p, (slot.decoded || 0) / slot.n_ctx);
    strip.append(h("i", { class: `p ${reading ? "reading" : writing ? "held" : "rest"}`, style: { width: `${(p * 100).toFixed(2)}%` } }),
      h("i", { class: `r ${writing ? "writing" : "rest"}`, style: { width: `${(r * 100).toFixed(2)}%` } }));
  }
  const words = [["idle", !busy, ""], ["reading", reading, "reading"], ["writing", writing, "writing"]].map(([w, act, cls]) =>
    h("span", { class: `ck-word ${act ? `on ${cls}` : ""}`.trim() }, w));
  const nowRow = h("div", { class: "ck-now" },
    h("b", null, "Now"), ...words,
    h("span", { class: `ck-word ${queued ? "warn" : ""}` }, `queued ${queued}`),
    h("span", { class: "grow" }),
    slot ? h("span", { class: "ck-slot num expert-only" },
      `slot ${slot.id}`, h("span", { class: "faint" }, " · prompt "), fmt.int(slot.prompt),
      slot.decoded ? [h("span", { class: "faint" }, " · reply "), fmt.int(slot.decoded)] : null,
      h("span", { class: "faint" }, " · "), `${fmt.tokens((slot.prompt || 0) + (slot.decoded || 0))} / ${fmt.ctx(slot.n_ctx)}`) : null);

  // decode
  const decode = h("div", { class: "ck-decode" },
    h("div", { class: "ck-k" }, "Decode", h("span", { class: "faint" }, `last ${hist.length} s`)),
    h("div", { class: "ck-hero" },
      h("span", { class: `ck-big num ${writing ? "live" : ""}` }, big ? fmt.int(big) : "–"),
      h("span", { class: "ck-unit" }, h("b", null, "tok/s"), h("span", null, writing ? "now" : big ? "last reply" : "no reply yet"))),
    h("div", { class: "ck-stats num" },
      h("span", null, h("span", { class: "faint" }, "avg"), " ", fmt.one(avg)),
      h("span", null, h("span", { class: "faint" }, "peak"), " ", peak ? fmt.one(peak) : "–")),
    columns(hist.map((x) => x.decode || 0), Math.max(peak, avg || 0) * 1.08, writing),
    h("div", { class: "ck-axis" }, h("span", null, `−${hist.length} s`), h("span", null, "now")));

  // four tiles
  const prefillAvg = ratio(d.prompt_total, d.prompt_seconds);
  const pre = reading && last.prefill > 0
    ? tile("Prefill", [fmt.int(last.prefill), h("small", null, "tok/s")], "reading the prompt now", null, "reading")
    : tile("Prefill", [prefillAvg ? fmt.int(prefillAvg) : "–", h("small", null, "tok/s")], "average since start");
  pre.append(h("div", { class: "ck-spark" }, ...hist.slice(-40).map((x) => h("i", { style: { height: `${Math.min(100, ((x.prefill || 0) / Math.max(1, ...hist.map((y) => y.prefill || 0))) * 100).toFixed(0)}%` } }))));

  const pos = d.accept_pos || [];
  const draft = d.drafts > 0 && pos.length
    ? tile(`Draft · ${pos.length} positions`, [fmt.two(1 + d.accepted / d.drafts), h("small", null, "tok / step")], null,
      h("div", { class: "ck-pos" }, pos.slice(0, 4).map((a, i) => {
        const f = a / d.drafts;
        return h("div", { class: "ck-posrow" }, h("span", { class: "faint" }, String(i + 1)), bar(f, "draft"), h("span", { class: "num" }, fmt.pct(f)));
      })))
    : tile("Draft", "off", last.accept ? `${fmt.pct(last.accept)} accepted` : "no draft tokens yet", null, "rest");

  let cache;
  if (lr && lr.cache_n !== null && lr.cache_n !== undefined && lr.prompt_n !== null && lr.prompt_n !== undefined) {
    const tot = lr.cache_n + lr.prompt_n;
    cache = tile("Prompt cache", [fmt.pct(ratio(lr.cache_n, tot)), h("small", null, "reused")], `${fmt.int(lr.cache_n)} of ${fmt.int(tot)} tokens, last answer`);
  } else if (d.cached_total !== undefined && d.prompt_total !== undefined) {
    const tot = d.cached_total + d.prompt_total;
    cache = tile("Prompt cache", [fmt.pct(ratio(d.cached_total, tot)), h("small", null, "reused")], `${fmt.tokens(d.cached_total)} of ${fmt.tokens(tot)} tokens since start`);
  } else {
    cache = tile("Prompt cache", "–", "the engine does not report it", null, "rest");
  }

  const ptime = lr?.prompt_ms
    ? tile("Prompt time", fmt.dur(lr.prompt_ms / 1000), "before the first token, last answer")
    : tile("Prompt time", "–", "after the first answer through FLE Link", null, "rest");
  ptime.append(h("div", { class: "ck-sub faint" }, `${last.slots_busy || 0} of ${last.slots || d.slots_total || "–"} slots busy · ${queued} queued`));

  // memory: every GPU, RAM, KV cache, expert cache
  const mem = [];
  // nvidia-smi is read on the computer FLE Link runs on: its names and heat belong to the engine's GPUs only when the engine
  // runs there too (started here, or attached on a loopback address)
  const local = e.state === "ready" || /^https?:\/\/(127\.0\.0\.1|localhost|\[::1\])(:|\/|$)/.test(e.base_url || "");
  const smi = local ? last.gpus || [] : [];
  const short = (n) => String(n || "GPU").replace(/^NVIDIA (GeForce )?/, "");
  const heatOf = (s) => [s.temperature_c ? `${s.temperature_c} °C` : "", s.power_w ? `${Math.round(s.power_w)} W` : ""].filter(Boolean).join(" · ");
  const devs = (d.devices || []).filter((x) => x.type === "gpu");
  if (devs.length) {
    devs.forEach((g, i) => {
      const s = smi[i] || {};
      const f = ratio(g.used, g.total);
      mem.push(tile(s.name ? short(s.name) : g.name, [`${gib(g.used)} / ${gib(g.total)}`, h("small", null, "GiB")], heatOf(s) || `free ${gib(g.total - g.used)} GiB`, bar(f, f > 0.95 ? "warn" : "")));
    });
  } else {
    smi.forEach((s) => mem.push(tile(short(s.name), [`${gib(s.memory_used)} / ${gib(s.memory_total)}`, h("small", null, "GiB")], heatOf(s) || null,
      bar(ratio(s.memory_used, s.memory_total)))));
  }
  // the engine's host as /metrics reports it, else this computer
  const host = (d.devices || []).find((x) => x.type === "cpu");
  let ramUsed = host ? host.used : local ? last.ram_used : null;
  const ramTotal = host ? host.total : local ? last.ram_total : null;
  // llama-server's CPU device reports nothing used: then the engine's own share is the number to show
  const engineOnly = host && !(host.used > 0) && !(local && last.ram_used > 0) && d.rss > 0;
  if (host && !(host.used > 0) && local && last.ram_used > 0) ramUsed = last.ram_used;
  if (engineOnly) ramUsed = d.rss;
  if (ramTotal) {
    mem.push(tile("RAM", [`${gib(ramUsed)} / ${gib(ramTotal)}`, h("small", null, "GiB")],
      engineOnly ? "engine only" : d.rss || last.engine_mem ? `engine ${fmt.mem(d.rss || last.engine_mem)}` : null, bar(ratio(ramUsed, ramTotal))));
  }
  if (d.kv_total) {
    mem.push(tile("Context", `${fmt.tokens(d.kv_used)} / ${fmt.ctx(d.kv_total)}`,
      d.checkpoints_created !== undefined ? h("span", { class: "expert-only" }, `checkpoints ${fmt.int(d.checkpoints_created)} / ${fmt.int(d.checkpoints_restored)}`) : "tokens held by the slots",
      bar(ratio(d.kv_used, d.kv_total))));
  }
  if (d.moe && d.moe.hits !== undefined) {
    const hit = ratio(d.moe.hits, d.moe.hits + (d.moe.misses || 0));
    mem.push(tile("Expert cache", [fmt.pct(hit, 1), h("small", null, "hits")], d.moe.misses ? `${fmt.pct(ratio(d.moe.misses_cpu || 0, d.moe.misses))} of misses on the CPU` : null, bar(hit)));
  } else if (Object.keys(d).length) {
    mem.push(tile("Experts", "off", "no expert cache", null, "rest expert-only"));
  }

  box.setAttribute("aria-label", `Cockpit: ${word}`);
  clear(box,
    nowRow,
    strip,
    // the normal view: speed, context and memory; prefill, draft, prompt cache and prompt time are for experts
    h("div", { class: "ck-main" }, decode, h("div", { class: "ck-tiles expert-only" }, pre, draft, cache, ptime)),
    h("div", { class: "ck-mem" }, mem));
}
