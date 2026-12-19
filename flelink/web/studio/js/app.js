// FLE Link web app: shared state, the polling loop, the router and the sidebar.

import { del, get, post } from "./api.js";
import { initChatSearch, searchActive } from "./chat-search.js";
import { clear, confirmDialog, fmt, h, icon, stateBadge, toast } from "./ui.js";
import { startI18n } from "./i18n.js";

// ----------------------------------------------------------------------------------------------- store

export const store = {
  state: null, // /api/state: settings, system, models, catalog, extras, profiles, engines, downloads, reference
  engine: null, // /api/engine
  live: [], // samples from /api/live, about one per second
  liveMeta: {}, // metrics_available, last_response, totals, cache, accept_logged
  chats: [],
  downloads: [],
  online: true,
  plugins: [], // /api/plugins: the plugins of this machine, see plugin-page.js
  found: [], // /api/engine/found: inference servers that run on this machine while FLE Link has no engine
  elsewhere: [], // machines paired with this one that have a model running: {id, name, model} (the Remote access plugin)
  switchHost: null, // (id) => switch the page to that machine; set by the Remote access plugin
};

const subs = new Map();
export function on(topic, fn) {
  if (!subs.has(topic)) subs.set(topic, new Set());
  subs.get(topic).add(fn);
  return () => subs.get(topic).delete(fn);
}
export function emit(topic) {
  for (const fn of subs.get(topic) || []) {
    try { fn(); } catch (e) { console.error(e); }
  }
}

// ----------------------------------------------------------------------------------------------- the view
// One switch at the top of every page (Max, decision 2077, 12 Dec 2026): "normal" shows what everyone needs (chat, the
// recommended model, Start, the cockpit), "expert" everything (the command, profiles, engines, the catalog, Hugging Face,
// tools, sampling, requests, the frozen features). Kept in this browser. Elements only the expert view shows carry the
// class "expert-only" (app.css); pages that build differently listen to the "view" topic. It replaces the Engine page's
// own Simple/Advanced switch, whose "advanced" choice carries over.
const VIEW_KEY = "fle-view";
export function viewMode() {
  try {
    const v = localStorage.getItem(VIEW_KEY);
    if (v === "expert" || v === "normal") return v;
    return localStorage.getItem("fle-engine-mode") === "advanced" ? "expert" : "normal";
  } catch { return "normal"; }
}
export const isExpert = () => viewMode() === "expert";
export function setView(v) {
  try { localStorage.setItem(VIEW_KEY, v); } catch { /* storage blocked: this page only */ }
  viewNow = v;
  applyView();
  emit("view");
}
let viewNow = null;
function applyView() {
  const v = viewNow || viewMode();
  document.body.classList.toggle("view-expert", v === "expert");
  for (const sw of document.querySelectorAll(".view-switch button")) {
    const on = sw.dataset.view === v;
    sw.classList.toggle("on", on);
    sw.setAttribute("aria-pressed", String(on));
  }
}
function viewSwitch() {
  const v = viewNow || viewMode();
  return h("div", { class: "view-switch seg", role: "group", "aria-label": "View" },
    [["normal", "Normal"], ["expert", "Expert"]].map(([id, label]) => h("button", { type: "button", "data-view": id,
      class: v === id ? "on" : "", "aria-pressed": String(v === id),
      title: id === "normal" ? "What everyone needs" : "Every setting, the command, engines, the catalog and tools",
      onclick: () => { if ((viewNow || viewMode()) !== id) setView(id); } }, label)));
}

export async function refreshState() {
  const st = await get("/api/state");
  store.state = st;
  store.downloads = st.downloads;
  if (!store.engine) store.engine = st.engine;
  applyTheme();
  emit("state");
  emit("downloads");
  return st;
}

// A first start on a fresh machine: the server answers that no engine is installed. Then the engine that fits this
// machine best (the first variant) is installed, the logo works while it downloads, and the start runs again.
const NO_ENGINE = "Install an engine first";
let installingEngine = false; // the tick below keeps the working logo on meanwhile
export async function withEngine(startFn) {
  try { return await startFn(); } catch (e) {
    if (e.status !== 409 || !String(e.message).startsWith(NO_ENGINE)) throw e;
  }
  const st = await refreshState();
  const v = st.engines?.variants?.[0];
  if (!v) throw new Error("No prebuilt engine fits this machine; point to your own llama-server on the Engine page");
  toast(`Installing ${v.label} first, the engine for this machine`, "info", 6000);
  installingEngine = true;
  document.body.classList.add("engine-busy");
  try {
    await post("/api/engines/install", { variant: v.id });
    for (;;) {
      await new Promise((r) => setTimeout(r, 1500));
      const r = await get("/api/downloads");
      const job = r.downloads.find((d) => d.kind === "engine" && d.meta?.variant === v.id);
      if (!job || job.state === "done") break;
      if (["failed", "cancelled"].includes(job.state)) throw new Error(job.error || `Installing ${v.label} stopped`);
    }
    await refreshState();
  } finally { installingEngine = false; document.body.classList.remove("engine-busy"); }
  return startFn();
}

export async function refreshChats() {
  const r = await get("/api/chats");
  store.chats = r.chats;
  renderChatList();
}

export async function refreshPlugins() {
  const r = await get("/api/plugins");
  store.plugins = r.plugins;
  navKey = "";
  renderNav();
  return r;
}

// What plugins add to the Settings page: {order, build(ui)} where ui is what settings.js passes to its own sections
// (section, field, toggle, save, render). The core sections have the orders 10, 20, 30 … (see settings.js).
export const settingsSections = [];

// Entries that plugins add to the chat's model menu of an attached service: async (service) => items | null
// (items as openMenu in ui.js takes them). The model switcher plugin is one.
export const modelMenuProviders = [];

// Entries that plugins put at the top of the chat list: (pathname) => element | null. After a change the plugin
// calls renderChatList(). The recorder plugin has the Live entry here.
export const chatListHeads = [];

// A plugin's boot script (plugins.py ctx.boot) runs once per page load and may add Settings sections, sidebar
// notices and the like. A script that fails is reported and does not stop the page.
const booted = new Set();
async function bootPlugins(early) {
  const { makeKit } = await import("./plugin-kit.js");
  for (const p of store.plugins) {
    if (!p.loaded || !p.boot || booted.has(p.id) || !!p.boot_early !== early) continue;
    booted.add(p.id);
    try {
      const mod = await import(`/plugins/${p.id}/${p.boot}`);
      await mod.init?.(makeKit(p));
    } catch (e) {
      console.error(`plugin ${p.id}:`, e);
      toast(`The plugin “${p.id}” did not start: ${e.message}`, "bad", 8000);
    }
  }
}

export const engineUp = () => ["ready", "attached"].includes(store.engine?.state);
export const engineModelName = () => store.engine?.model?.name || store.engine?.plan?.model?.name || "";

// ----------------------------------------------------------------------------------------------- polling

let lastLive = 0;
let lastEngineKey = "";
let lastDlKey = "";
const ACTIVE_DL = new Set(["queued", "downloading", "verifying", "installing"]);

async function tick() {
  try {
    const eng = await get("/api/engine");
    // The log has its own topic: a new log line must not make every page ask for the model, its capabilities and the
    // launch preview again (a busy engine prints several lines a second).
    const key = JSON.stringify([eng.state, eng.phase, eng.error, eng.load, eng.model?.id, eng.n_ctx,
      eng.cache, eng.accept_logged, eng.reachable]);
    const stateChanged = eng.state !== store.engine?.state;
    const logMoved = eng.log_seq !== store.engine?.log_seq;
    store.engine = eng;
    document.body.classList.toggle("engine-busy", eng.state === "starting" || installingEngine);
    if (key !== lastEngineKey) { lastEngineKey = key; emit("engine"); }
    if (logMoved) emit("enginelog");
    if (stateChanged) renderEngineCard();
    // no engine here: what FLE Link found running on this machine (it connects by itself when there is exactly one)
    let found = [];
    if (eng.state === "stopped") {
      try { found = (await get("/api/engine/found")).servers || []; } catch { /* an older FLE Link on the other side */ }
    }
    store.found = found;

    const live = await get(`/api/live?since=${lastLive}`);
    if (live.history.length) {
      store.live.push(...live.history);
      if (store.live.length > 900) store.live.splice(0, store.live.length - 900);
      lastLive = live.history[live.history.length - 1].t;
    }
    store.liveMeta = { metrics_available: live.metrics_available, last_response: live.last_response,
      totals: live.totals, cache: live.cache, accept_logged: live.accept_logged, detail: live.detail || {} };
    emit("live");
    renderEngineCard();

    // while an engine installs, from any page: its progress is in the sidebar and the busy pill (busyNow)
    const wantDl = installingEngine || store.downloads.some((d) => ACTIVE_DL.has(d.state)) || /^\/(models|engine)/.test(location.pathname);
    if (wantDl) {
      const before = new Map(store.downloads.map((d) => [d.id, d.state]));
      const r = await get("/api/downloads");
      store.downloads = r.downloads;
      // the poll runs every second on /models and /engine; the pages draw again only when a download moved
      const dlKey = JSON.stringify(r.downloads);
      if (dlKey !== lastDlKey) { lastDlKey = dlKey; emit("downloads"); }
      renderNav();
      const finished = r.downloads.some((d) => (d.state === "done" || d.state === "failed") && before.get(d.id) && before.get(d.id) !== d.state);
      if (finished) refreshState().catch(() => {});
    }
    if (!store.online) { store.online = true; toast("Connected to FLE Link again", "good"); }
  } catch (e) {
    if (store.online && e.status === 0) { store.online = false; toast(e.message, "bad", 8000); }
  }
  setTimeout(tick, document.hidden ? 4000 : 1000);
}

// ----------------------------------------------------------------------------------------------- theme

export function applyTheme() {
  const t = store.state?.settings?.theme || "system";
  if (t === "system") document.documentElement.removeAttribute("data-theme");
  else document.documentElement.setAttribute("data-theme", t);
}

// ----------------------------------------------------------------------------------------------- router

const pages = {
  chat: () => import("./chat.js"),
  models: () => import("./models.js"),
  engine: () => import("./engine.js"),
  cache: () => import("./cache.js"),
  settings: () => import("./settings.js"),
  plugin: () => import("./plugin-page.js"),
};
const routes = [
  [/^\/$/, "chat"], [/^\/c\/([0-9a-f]{16})$/, "chat"], [/^\/models\/?$/, "models"], [/^\/engine\/?$/, "engine"],
  [/^\/cache\/?$/, "cache"], [/^\/settings\/?$/, "settings"],
  [/^\/p\/([a-z][a-z0-9-]{0,31})(?:\/.*)?$/, "plugin"],
];
let current = null;
let currentName = "";

export function navigate(path, { replace = false } = {}) {
  if (path === location.pathname + location.search && !replace) return;
  history[replace ? "replaceState" : "pushState"](null, "", path);
  route();
}

async function route() {
  const path = location.pathname;
  let name = "chat";
  let arg = null;
  for (const [re, n] of routes) {
    const m = path.match(re);
    if (m) { name = n; arg = m[1] || null; break; }
  }
  const own = store.plugins.find((p) => p.loaded && p.page?.path && (path === p.page.path || path.startsWith(`${p.page.path}/`)));
  if (own) { name = "plugin"; arg = own.id; } // a plugin of the package itself with a path of its own, like /agent
  document.getElementById("app").classList.remove("nav-open");
  if (current?.unmount) current.unmount();
  current = null;
  currentName = name;
  const main = document.getElementById("main");
  const mod = await pages[name]();
  if (currentName !== name) return; // the user navigated on while the module loaded
  current = mod.mount(main, arg) || null;
  renderNav();
  renderChatList();
}

export function topbar(title, ...right) {
  const menuBtn = h("button", { class: "btn ghost icon menu-btn", "aria-label": "Menu",
    onclick: () => document.getElementById("app").classList.toggle("nav-open") }, icon("menu"));
  return h("header", { class: "topbar" }, menuBtn,
    typeof title === "string" ? h("h1", null, title) : title, h("div", { class: "grow" }), viewSwitch(), ...right);
}

// ----------------------------------------------------------------------------------------------- sidebar

// The sidebar: chat, models, engine, settings. Everything frozen (the agent page, tools, remote access) is under Settings > Advanced.
// The expert cache page appears only while an engine runs with the FLE expert cache (or reports its hit rate): for a
// dense model or a plain llama.cpp it showed four dashes and a developer note in English (12 Dec 2026).
const NAV = [["/", "chat", "Chat"], ["/models", "models", "Models"], ["/engine", "engine", "Engine"]];
const CACHE = ["/cache", "grid", "Expert cache"];
const SETTINGS = ["/settings", "settings", "Settings"];

// What the engine reports, not what the start plan asked for: the auto plan passes --moe-expert-cache-inserts to every
// model, so a dense Llama 1B showed the page too (seen with a real engine, 12 Dec 2026). /metrics carries moe_cache_*
// only where there is an expert cache (the cockpit reads the same), the log carries the hit rate.
export function expertCacheOn() {
  const e = store.engine || {};
  const hit = store.liveMeta?.cache?.hit_rate;
  return store.liveMeta?.detail?.moe?.hits !== undefined || (hit !== undefined && hit !== null) || !!e.service?.expert_cache;
}

let navKey = "";
function renderNav() {
  const nav = document.getElementById("nav");
  const path = location.pathname;
  const activeDl = store.downloads.filter((d) => ACTIVE_DL.has(d.state)).length;
  // The live poll calls this every few seconds on /models and /engine; rebuilding the links there
  // replaced the link under a pressed mouse button and the click got lost.
  // a plugin page appears here only when it asks for it (nav: true); the built-in ones are reached from Settings
  const pages = store.plugins.filter((p) => p.loaded && p.page && p.page.nav === true).map((p) => [p.page.path || `/p/${p.id}`, p.page.icon, p.page.title]);
  const main = [...NAV, ...(expertCacheOn() || path.startsWith("/cache") ? [CACHE] : []), ...pages];
  const isActive = (href) => (href === "/" ? path === "/" || path.startsWith("/c/") : path.startsWith(href));
  const key = `${path} ${activeDl} ${main.map((p) => p[0]).join(",")}`;
  if (key === navKey && nav.childElementCount) return;
  navKey = key;
  const link = ([href, ic, label]) => h("a", { href, "data-link": true, class: isActive(href) ? "active" : "" }, icon(ic), label,
    ic === "models" && activeDl ? h("span", { class: "badge", title: "Downloads running" }, activeDl) : null);
  clear(nav, ...main.map(link), link(SETTINGS));
}

function chatGroup(ts) {
  const d = new Date(ts * 1000);
  const today = new Date();
  today.setHours(0, 0, 0, 0);
  const diff = (today - new Date(d.getFullYear(), d.getMonth(), d.getDate())) / 86400000;
  if (diff <= 0) return "Today";
  if (diff === 1) return "Yesterday";
  if (diff < 7) return "Previous 7 days";
  return "Older";
}

export function renderChatList() {
  if (searchActive()) return; // the search box shows its hits in this list
  const list = document.getElementById("chat-list");
  const active = (location.pathname.match(/^\/c\/([0-9a-f]{16})$/) || [])[1];
  const heads = chatListHeads.map((make) => make(location.pathname)).filter(Boolean); // entries of plugins, like Live
  if (!store.chats.length) {
    clear(list, ...heads, h("div", { class: "chat-empty" }, "Your conversations stay on this computer."));
    return;
  }
  const out = [...heads];
  let group = "";
  for (const c of store.chats) {
    const g = chatGroup(c.updated);
    if (g !== group) { group = g; out.push(h("div", { class: "chat-group" }, g)); }
    const x = h("button", { class: "btn ghost icon sm x", title: "Delete chat", "aria-label": "Delete chat",
      onclick: async (e) => {
        e.preventDefault();
        e.stopPropagation();
        const ok = await confirmDialog({ title: "Delete this chat?", body: `“${c.title}” will be removed from this computer.`, ok: "Delete", danger: true });
        if (!ok) return;
        await del(`/api/chats/${c.id}`);
        if (c.id === active) navigate("/");
        refreshChats();
      } }, icon("trash", "sm"));
    out.push(h("a", { class: `chat-item${c.id === active ? " active" : ""}`, href: `/c/${c.id}`, "data-link": true, title: c.title },
      c.favorite ? icon("star", "sm") : null, h("span", { class: "t" }, c.title), x));
  }
  clear(list, out);
}

// What a start waits for (Max 12.12.2026: "fortschritt ist wichtig"): the engine being installed (its download job:
// progress, bytes, speed) or the model being loaded (the engine's own load progress). Until then the page showed a
// toast for six seconds and the working logo, nothing else, while 590 MB came down. Null when nothing runs.
export function busyNow() {
  const job = store.downloads.find((d) => d.kind === "engine" && ACTIVE_DL.has(d.state));
  if (job) {
    return { what: job.state === "installing" || job.state === "verifying" ? "Unpacking the engine" : "Installing the engine",
      title: job.title, progress: job.progress || 0, done: job.bytes_done, total: job.bytes_total, speed: job.speed };
  }
  const e = store.engine || {};
  if (e.state === "starting") {
    return { what: e.phase || "Loading the model", title: engineModelName(), progress: e.load?.progress || 0,
      done: e.load?.read, total: e.load?.total, speed: null, indet: !e.load?.progress };
  }
  return null;
}

// the bar and one line of numbers for busyNow(): "60 % · 351 MB / 590 MB · 3.6 MB/s"
function busyBits(b) {
  const pct = Math.round((b.progress || 0) * 100);
  const nums = [b.indet ? "" : `${pct} %`, b.total ? `${fmt.bytes(b.done || 0)} / ${fmt.bytes(b.total)}` : "",
    b.speed ? `${fmt.bytes(b.speed)}/s` : ""].filter(Boolean).join(" · ");
  return [h("div", { class: `bar busy-bar${b.indet ? " indet" : ""}` }, h("i", { style: { width: `${b.indet ? 35 : pct}%` } })),
    nums ? h("div", { class: "small muted num" }, nums) : null];
}

// On a phone the sidebar is hidden, so the same progress floats at the top of the page (app.css hides it on wide screens).
let busyPill = null;
function renderBusyPill(b) {
  if (!busyPill) {
    busyPill = h("div", { class: "busy-pill", role: "status", "aria-live": "polite" });
    document.body.append(busyPill);
  }
  busyPill.hidden = !b;
  if (b) clear(busyPill, h("div", { class: "small" }, h("b", null, b.what), b.title ? h("span", { class: "muted" }, ` · ${b.title}`) : null), ...busyBits(b));
}

function renderEngineCard() {
  const card = document.getElementById("engine-card");
  const e = store.engine;
  if (!e) return;
  const busy = busyNow();
  renderBusyPill(busy);
  if (busy) {
    clear(card,
      h("div", { class: "row" }, stateBadge("starting"), h("span", { class: "grow" })),
      h("div", { class: "model", title: busy.title || "" }, busy.what),
      busy.title ? h("div", { class: "small muted", style: { overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" } }, busy.title) : null,
      ...busyBits(busy));
    return;
  }
  const name = engineModelName();
  // no speed here: the live panel and the cockpit show it, and a third number from another moment disagreed with them
  // (231 here, 226 in the panel at the same time, 12 Dec 2026)
  const rate = "";
  let sub = "Open the engine page";
  if (e.state === "starting") sub = `${e.phase || "Loading"}${e.load?.progress ? ` · ${Math.round(e.load.progress * 100)} %` : ""}`;
  else if (e.state === "crashed") sub = e.error || "The engine stopped";
  else if (e.state === "ready" || e.state === "attached") sub = e.n_ctx ? `Context ${fmt.ctx(e.n_ctx)} tokens` : "Ready";
  else if (e.state === "stopping") sub = e.service ? `Stopping ${e.service.unit}` : "Stopping";
  else if (e.service) sub = `${e.service.unit} is not running`;
  // A model that runs already, here or on a paired machine, is one click away instead of "No model loaded".
  const offers = [];
  if (e.state === "stopped" || e.state === "crashed") {
    for (const f of store.found || []) {
      if (f.locked) continue;
      offers.push(offer("Runs on this computer", f.model || `port ${f.port}`, "Connect", async () => {
        try { store.engine = await post("/api/engine/attach", { url: f.url }); emit("engine"); renderEngineCard(); } catch (err) { toast(err.message, "bad", 7000); }
      }));
    }
    for (const x of store.elsewhere || []) {
      offers.push(offer(x.name, x.model, "Switch", () => store.switchHost?.(x.id)));
    }
  }
  clear(card,
    h("div", { class: "row" }, stateBadge(e.state), h("span", { class: "grow" }), h("span", { class: "rate" }, rate)),
    h("div", { class: "model", title: name }, name || "No model loaded"),
    h("div", { class: "small muted", style: { overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" } }, sub),
    ...offers);
}

function offer(where, model, action, run) {
  return h("div", { class: "engine-offer" },
    h("div", { class: "grow", style: { minWidth: 0 } },
      h("div", { class: "small muted" }, where),
      h("div", { class: "model", title: model }, model)),
    h("button", { class: "btn sm", type: "button", onclick: (ev) => { ev.stopPropagation(); run(); } }, action));
}

// ----------------------------------------------------------------------------------------------- start

async function start() {
  startI18n(); // German texts when the browser or the setting says so (i18n.js)
  applyView(); // the body class for the normal or the expert view, before the first page draws
  document.getElementById("new-chat").append(icon("plus"), h("span", null, "New chat"));
  const card = document.getElementById("engine-card");
  card.addEventListener("click", () => navigate("/engine"));
  card.addEventListener("keydown", (e) => { if (e.key === "Enter") navigate("/engine"); });
  document.addEventListener("click", (e) => {
    const a = e.target.closest("a[data-link]");
    if (!a || e.defaultPrevented || e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || a.origin !== location.origin) return;
    e.preventDefault();
    navigate(a.pathname + a.search);
  });
  document.addEventListener("keydown", (e) => {
    if ((e.metaKey || e.ctrlKey) && e.shiftKey && e.key.toLowerCase() === "o") { e.preventDefault(); navigate("/"); }
  });
  window.addEventListener("popstate", route);
  initChatSearch({ onClear: () => refreshChats().catch(() => {}) });
  // The plugins of this machine come first, and those that change where the page's calls go (the hosts of Remote
  // access) start before the page asks for anything else.
  await refreshPlugins().catch(() => {});
  await bootPlugins(true);
  try {
    await refreshState();
  } catch (e) {
    toast(e.message, "bad", 10000);
    return;
  }
  // the product version (FLE Link); state.version stays the Studio API version the page was written against
  const product = document.querySelector('meta[name="flelink-version"]')?.content;
  document.getElementById("brand-ver").textContent = `v${product && !product.startsWith("__") ? product : store.state.version}`;
  store.engine = store.state.engine;
  renderEngineCard();
  refreshChats().catch(() => {});
  await bootPlugins(false);
  route();
  tick();
  import("./demo.js").then((m) => m.startDemo()).catch(() => {});
}

start();
