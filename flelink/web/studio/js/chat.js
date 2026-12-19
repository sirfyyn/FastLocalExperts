// The chat page: conversation (a tree of messages with versions), composer with attachments, the tool loop,
// and the live panel with the engine's numbers.

import { get, hostUrl, post, put, streamChat, upload } from "./api.js";
import { emit, engineModelName, engineUp, isExpert, modelMenuProviders, navigate, on, refreshChats, refreshState, store, topbar, withEngine } from "./app.js";
import { attachmentsEl, createAttach } from "./attach.js";
import { attachmentBlock, buildRequest, estimateRequest, estimateTokens, usedImages } from "./chat-request.js";
import { addChild, ensureTree, indexOf, newId, pathOf, removeBranch, siblingsOf, switchTo } from "./chat-tree.js";
import { createStreamRenderer, renderMarkdown } from "./md.js";
import { host as appHost, canPickFolder, pickFolder, replaceMessages, swapNode } from "./app-bridge.js";
import { showAppNow, toolCardEl, waitForApproval } from "./tools-ui.js";
import { clear, confirmDialog, copyText, fmt, h, icon, mark, meter, openMenu, speedLine, toast } from "./ui.js";
import { loopGuardOn, repeatsItself } from "./loop-guard.js";
import { createLivePanel } from "./live-panel.js";
import { tr } from "./i18n.js";
import { recommended, smallest } from "./pick.js";
import { bestText, downloadTime, g, greeting, intent, progressLine } from "./guide.js";

const SUGGESTIONS = [
  ["Explain mixture-of-experts", "and why only a few experts run for each token"],
  ["Write a Python script", "that hashes every file in a folder in parallel"],
  ["Summarize a text for me", "paste an article and get the key points"],
  ["Plan three days in Lisbon", "on a budget, with one day trip"],
];

const imageCache = new Map(); // picture file name → data URL, for requests
const PAINT_MS = 80; // an answer that streams is drawn at most about 12 times a second
const CURSOR = '<span class="cursor"></span>';
// The engine could not read the tool call the model wrote (llama.cpp: "does not match the expected … format").
const BROKEN_CALL = /does not match the expected .*format|failed to parse tool call/i;
// models whose tool call the engine could not read: they answer without tools from then on (until the page reloads),
// so each later message does not cost a failed round first
const brokenTools = new Set();

async function loadImages(nodes) {
  for (const blob of usedImages(nodes)) {
    if (imageCache.has(blob)) continue;
    const res = await fetch(`/api/attachments/${blob}`);
    if (!res.ok) continue;
    const file = await res.blob();
    const data = await new Promise((resolve) => {
      const reader = new FileReader();
      reader.onload = () => resolve(reader.result);
      reader.onerror = () => resolve(null);
      reader.readAsDataURL(file);
    });
    if (data) imageCache.set(blob, data);
  }
  return imageCache;
}

const MODE_KEY = "flelink.chat.mode"; // "agent" (the default while FLE Durable runs) or "direct"
const readMode = () => { try { return localStorage.getItem(MODE_KEY) || "agent"; } catch { return "agent"; } };
const saveMode = (m) => { try { localStorage.setItem(MODE_KEY, m); } catch { /* the choice just is not remembered */ } };

// While FLE Durable runs, the chat is the agent unless a saved chat was opened or "Direct" was chosen; the switch sits in the title bar.
export function mount(main, chatId) {
  let current = null;
  let shown = null;
  let running = false;
  let gone = false;
  const seg = h("span", { hidden: true });
  const paintSeg = () => {
    seg.hidden = !running;
    clear(seg, running ? h("div", { class: "seg", role: "group", "aria-label": "Who you talk to" },
      h("button", { class: shown === "agent" ? "on" : "", onclick: () => pick("agent") }, "Agent"),
      h("button", { class: shown === "direct" ? "on" : "", onclick: () => pick("direct") }, "Direct to model")) : null);
  };
  const show = (mode) => {
    current?.unmount?.();
    shown = mode;
    current = null;
    paintSeg();
    if (mode === "agent") {
      import("./agent-chat.js").then(({ mountAgent }) => {
        if (!gone && shown === "agent") current = mountAgent(main, { seg });
      });
    } else {
      current = mountDirect(main, chatId, { seg });
    }
  };
  const pick = (mode) => { saveMode(mode); if (mode !== shown) { if (mode === "direct") chatId = undefined; show(mode); } };
  const want = () => (running && !chatId && readMode() === "agent" ? "agent" : "direct");
  const check = async () => {
    let on = false;
    try { on = !!(await get("/api/p/agent/status")).running; } catch { /* no agent here: the direct chat */ }
    if (gone) return;
    const changed = on !== running;
    running = on;
    if (shown === null) show(want());
    else if (changed) { if (!on && shown === "agent") show("direct"); else paintSeg(); }
  };
  check();
  const timer = setInterval(check, 5000);
  return {
    unmount() {
      gone = true;
      clearInterval(timer);
      current?.unmount?.();
    },
  };
}

function mountDirect(main, chatId, { seg }) {
  let chat = newChat();
  let streaming = null; // the message that is being written right now
  let turn = null; // the whole answer: streaming, running tools, streaming again. {ctrl}
  let pinned = true;
  // the guide (guide.js) across redraws of the welcome: the recipes, the one that fits, whether the greeting was typed.
  // Up here because the welcome draws before the functions below run their first line.
  const guide = { recipes: null, best: null, small: null, typed: false, liveEls: new Set() };
  const AUTOSTART = "flelink.guide.autostart"; // the recipe a guide download starts when it is done
  let caps = { vision: false, tools: null, n_ctx: null, max_upload_mb: 25, pdf: true };
  let toolInfo = { enabled: false, tools: [], servers: [], max_rounds: 8, connecting: false };
  let toolPolls = 0;
  let ctxHistory = { key: "", used: 0, exact: false }; // the context count, see contextUse (declared here: the first render runs early)
  let ctxAtt = { key: "", tokens: 0 };
  let alive = true;
  const unsub = [];

  // ------------------------------------------------------------------------------------------- layout

  const title = h("h1", { title: "Rename", style: { cursor: "text" } }, "New chat");
  title.addEventListener("click", rename);
  const modelChip = h("button", { class: "chip" });
  modelChip.addEventListener("click", () => modelMenu(modelChip));
  const livePanel = createLivePanel();
  const liveBtn = livePanel.button;
  const live = livePanel.el;
  const moreBtn = h("button", { class: "btn ghost icon", title: "Export or import chats", "aria-label": "Chat menu",
    onclick: () => chatMenu(moreBtn) }, icon("more"));
  const importInput = h("input", { type: "file", hidden: true, accept: ".json,.md,.markdown,application/json,text/markdown,text/plain",
    "aria-label": "Import a chat file" });
  importInput.addEventListener("change", async () => { const f = importInput.files[0]; importInput.value = ""; if (f) await importChat(f); });

  const inner = h("div", { class: "messages-inner" });
  const messages = h("div", { class: "messages" }, inner);
  messages.addEventListener("scroll", () => {
    pinned = messages.scrollHeight - messages.scrollTop - messages.clientHeight < 90;
  });
  messages.addEventListener("click", onMessagesClick);

  const attach = createAttach({ getCaps: () => caps, onChange: () => renderComposer() });
  const ta = h("textarea", { rows: 1, placeholder: "Message the model", "aria-label": "Message" });
  const sendBtn = h("button", { class: "send", "aria-label": "Send", title: "Send (Enter)" }, icon("send"));
  const thinkChip = h("button", { class: "chip", title: "Let the model think before it answers" });
  // sampling and tools are for the expert view (app.js, decision 2077); attaching and thinking stay for everyone
  const sampChip = h("button", { class: "chip expert-only", title: "Sampling settings" });
  const toolsChip = h("button", { class: "chip expert-only", title: "Tools the model may call" });
  const ctxMeter = h("span", { class: "ctx-meter num" });
  const ctxWarn = h("div", { class: "ctx-warn", role: "status", hidden: true });
  const composer = h("div", { class: "composer" }, attach.chips, ta,
    h("div", { class: "bar-row" }, attach.button, thinkChip, toolsChip, sampChip, h("span", { class: "grow" }), ctxMeter, sendBtn), attach.input);
  const note = h("div", { class: "composer-note" });

  main.replaceChildren(
    topbar(title, seg, modelChip, liveBtn, moreBtn),
    h("div", { class: "chat" },
      h("div", { class: "chat-col" }, messages, h("div", { class: "composer-wrap" }, ctxWarn, composer, note)),
      live),
    importInput);

  ta.addEventListener("input", autosize);
  ta.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); submit(); }
    if (e.key === "Escape" && turn) stop();
  });
  ta.addEventListener("paste", (e) => attach.onPaste(e));
  const dropTarget = main.querySelector(".chat-col");
  for (const name of ["dragenter", "dragover"]) {
    dropTarget.addEventListener(name, (e) => { if (e.dataTransfer?.types?.includes("Files")) { e.preventDefault(); dropTarget.classList.add("dropping"); } });
  }
  dropTarget.addEventListener("dragleave", (e) => { if (!dropTarget.contains(e.relatedTarget)) dropTarget.classList.remove("dropping"); });
  dropTarget.addEventListener("drop", (e) => { dropTarget.classList.remove("dropping"); attach.onDrop(e); });
  sendBtn.addEventListener("click", () => (turn ? stop() : submit()));
  thinkChip.addEventListener("click", toggleThinking);
  sampChip.addEventListener("click", () => samplingMenu(sampChip));
  toolsChip.addEventListener("click", () => toolsMenu(toolsChip));

  unsub.push(on("engine", () => { renderHeader(); renderComposer(); if (!chat.messages.length) renderMessages(); fetchCaps(); answerPending(); updateGuideLive(); }));
  unsub.push(on("live", () => updateGuideLive()));
  unsub.push(on("downloads", () => updateGuideLive()));
  unsub.push(on("state", () => { renderComposer(); if (!chat.messages.length) renderMessages(); }));

  if (chatId) load(chatId); else { renderMessages(); ta.focus(); }
  renderHeader();
  renderComposer();
  fetchCaps();
  fetchTools();

  // ------------------------------------------------------------------------------------------- data

  function newChat() {
    return { id: null, title: "", created: 0, model: "", system: "", leaf: null, messages: [] };
  }

  const newAssistant = () => ({ role: "assistant", content: "", reasoning: "", model: engineModelName(), t: Date.now() / 1000 });
  const nowSec = () => Date.now() / 1000;

  async function load(id) {
    try {
      chat = ensureTree(await get(`/api/chats/${id}`));
    } catch {
      toast("That chat no longer exists", "bad");
      navigate("/", { replace: true });
      return;
    }
    for (const m of chat.messages) {  // a page reload ended these calls
      for (const c of m.tool_calls || []) {
        if (["streaming", "pending", "waiting", "running"].includes(c.status)) { c.status = "error"; c.result = c.result || "Interrupted before it finished."; }
      }
    }
    renderHeader();
    renderMessages();
    renderComposer();
    scrollBottom(true);
    ta.focus();
  }

  async function fetchCaps() {
    try {
      caps = await get("/api/chat/capabilities");
      try { const th = await get("/api/chat/thinking"); caps.thinking = th.known ? th.thinking : null; } catch { caps.thinking = null; }
      renderComposer();
    } catch { /* the next engine change asks again */ }
  }

  async function fetchTools() {
    try {
      toolInfo = await get("/api/tools");
    } catch { return; }
    renderComposer();
    if (toolInfo.connecting && alive && toolPolls < 60) { toolPolls += 1; setTimeout(fetchTools, 1500); } else toolPolls = 0;
  }

  // What an MCP App may ask of the chat (app-bridge.js asks the user first, then calls these).
  appHost.trusted = (server) => (store.state?.settings?.tools?.mcp_trusted || []).includes(server);
  appHost.say = async (text) => {
    if (turn) throw new Error("The assistant is still answering; try again in a moment");
    if (!engineUp()) throw new Error("No model is loaded");
    ta.value = text;
    autosize();
    await submit();
  };

  // Function declarations, not consts: the first render above runs before this point is reached.
  function toolsActive() {
    // tools only in the expert view, where their switch is: in the normal view they were hidden but still sent, and a
    // small model (Llama 3.2 1B) wrote a tool call the engine could not read (seen with a real engine, 12 Dec 2026)
    return isExpert() && toolInfo.enabled && toolInfo.tools.length > 0 && caps.tools !== false && !brokenTools.has(store.engine?.model?.id);
  }
  function infoFor(name) { return toolInfo.tools.find((t) => t.name === name); }

  // Saves run one after another: the first one creates the chat, so a second one must wait for its id.
  let saving = Promise.resolve();
  function save() {
    saving = saving.then(saveNow, saveNow);
    return saving;
  }

  async function saveNow() {
    const body = { ...chat, model: chat.model || engineModelName() };
    try {
      const saved = chat.id ? await put(`/api/chats/${chat.id}`, body) : await post("/api/chats", body);
      // Keep our own message objects: an answer may still be streaming into them.
      Object.assign(chat, { id: saved.id, title: saved.title, created: saved.created, updated: saved.updated });
      if (location.pathname !== `/c/${chat.id}`) history.replaceState(null, "", `/c/${chat.id}`);
      renderHeader();
      refreshChats();
    } catch (e) {
      toast(`Could not save the chat: ${e.message}`, "bad");
    }
  }

  // ------------------------------------------------------------------------------------------- header

  function renderHeader() {
    title.textContent = chat.title || "New chat";
    const e = store.engine;
    const name = engineModelName();
    clear(modelChip, e && (e.state === "ready" || e.state === "attached") ? h("span", { class: "pill good", style: { height: "18px", padding: "0 6px" } }, h("span", { class: "dot" })) :
      e?.state === "starting" ? h("span", { class: "pill info live", style: { height: "18px", padding: "0 6px" } }, h("span", { class: "dot" })) : null,
    h("span", { style: { maxWidth: "260px", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" } },
      name || "No model loaded"), icon("down", "sm"));
  }

  async function rename() {
    if (!chat.id) return;
    const input = h("input", { class: "input", value: chat.title, style: { height: "30px", maxWidth: "420px" } });
    title.replaceChildren(input);
    input.focus();
    input.select();
    const done = async (keep) => {
      input.removeEventListener("blur", onBlur);
      if (keep && input.value.trim() && input.value.trim() !== chat.title) {
        chat.title = input.value.trim();
        await save();
      }
      renderHeader();
    };
    const onBlur = () => done(true);
    input.addEventListener("blur", onBlur);
    input.addEventListener("keydown", (e) => {
      if (e.key === "Enter") input.blur();
      if (e.key === "Escape") done(false);
    });
  }

  function modelMenu(anchor) {
    const svc = store.engine?.service;
    if (svc) { // the service loads its own model with its own command
      const tail = [{ label: "Start, stop and log: Engine page", icon: "engine", onclick: () => navigate("/engine") }];
      // Plugins add entries, for example a model switcher next to the service (plugin switch).
      Promise.all(modelMenuProviders.map((p) => p(svc).catch(() => null))).then((lists) => {
        const extra = lists.filter(Boolean).flat();
        openMenu(anchor, extra.length ? [...extra, "sep", ...tail] : [{ head: svc.unit }, ...tail]);
      });
      return;
    }
    const models = (store.state?.models || []).filter((m) => m.kind === "model" && m.complete);
    const cur = store.engine?.model?.id;
    const items = [{ head: "Load a model" }];
    for (const m of models) {
      items.push({ label: m.name, hint: m.id === cur && engineUp() ? "loaded" : fmt.bytes(m.size), icon: m.id === cur ? "check" : "models",
        onclick: () => loadModel(m.id) });
    }
    if (!models.length) items.push({ label: "No models yet: get one", icon: "download", onclick: () => navigate("/models") });
    items.push("sep");
    if (engineUp() && store.engine.state === "ready") items.push({ label: "Eject the model", icon: "power", onclick: ejectModel });
    items.push({ label: "Engine and launch settings", icon: "engine", onclick: () => navigate("/engine") });
    openMenu(anchor, items);
  }

  // ------------------------------------------------------------------------------------------- export and import

  function chatMenu(anchor) {
    const has = !!chat.id;
    openMenu(anchor, [
      { head: "This chat" },
      { label: "Export as JSON (all versions)", icon: "download", onclick: () => exportChat("json") },
      { label: "Export as Markdown (the version on screen)", icon: "download", onclick: () => exportChat("md") },
      "sep",
      { head: "Chats" },
      { label: "Import a chat (JSON or Markdown)", icon: "upload", onclick: () => importInput.click() },
    ].filter((it) => has || !/Export/.test(it.label || "")));
  }

  async function exportChat(format) {
    if (!chat.id) { toast("Nothing to export yet"); return; }
    await save();
    const a = h("a", { href: hostUrl(`/api/chats/${chat.id}/export?format=${format}`), download: "" });
    document.body.append(a);
    a.click();
    a.remove();
  }

  async function importChat(file) {
    try {
      const made = await upload("/api/chats/import", file);
      await refreshChats();
      toast(`Imported “${made.title}” (${made.messages} messages)`, "good");
      navigate(`/c/${made.id}`);
    } catch (e) {
      toast(`Could not import ${file.name}: ${e.message}`, "bad", 9000);
    }
  }

  // ------------------------------------------------------------------------------------------- messages

  function view() {
    const idx = indexOf(chat);
    return { idx, path: pathOf(chat, idx) };
  }

  function renderMessages() {
    if (!chat.messages.length) {
      clear(inner, welcome());
      return;
    }
    const v = view();
    replaceMessages(inner, v.path.map((m, i) => msgEl(m, i, v)));
  }

  // "about 40 s left" once enough of the model is read to tell (the rate so far, at least 5 % and 3 s in)
  function loadLeft(l) {
    if (!l?.total || !l.read || !l.elapsed || l.read / l.total < 0.05 || l.elapsed < 3) return "";
    const left = (l.total - l.read) / (l.read / l.elapsed);
    return left > 1 ? ` · about ${fmt.dur(left)} left` : "";
  }

  function welcome() {
    const e = store.engine || {};
    const st = store.state || {};
    const models = (st.models || []).filter((m) => m.kind === "model" && m.complete);
    const box = h("div", { class: "welcome" });
    if (e.state === "ready" || e.state === "attached") {
      box.append(
        h("div", { class: "hero-mark", style: { width: "44px", height: "44px" } }, mark(44)),
        h("h2", null, "What should ", h("span", { class: "grad" }, engineModelName() || "the model"), " work on?"),
        h("p", { class: "lead" }, "Answers come from the engine on this computer, and your chats stay here. Attach files with the paperclip or drop them here."),
        // the prompt is the text the button shows, so a German page asks in German (until 12 Dec 2026 it sent the English)
        h("div", { class: "suggest" }, SUGGESTIONS.map(([a, b]) => h("button", { onclick: (ev) => {
          const btn = ev.currentTarget;
          ta.value = `${btn.querySelector("b")?.textContent || a} ${btn.querySelector("span")?.textContent || b}`;
          autosize(); submit();
        } }, h("b", null, a), h("span", null, b)))));
      return box;
    }
    if (e.state === "starting") {
      const p = e.load?.progress || 0;
      box.append(
        h("h2", null, "Loading ", h("span", { class: "grad" }, engineModelName())),
        h("p", { class: "lead" }, e.phase || "Starting the engine"),
        h("div", { class: "card" }, h("div", { class: "stack" },
          h("div", { class: `bar${p ? "" : " indet"}` }, h("i", { style: { width: `${(p * 100).toFixed(1)}%` } })),
          h("div", { class: "row between small muted num" },
            h("span", null, e.load?.total ? `${fmt.bytes(e.load.read)} of ${fmt.bytes(e.load.total)} read` : "Preparing"),
            h("span", null, e.load?.elapsed ? fmt.dur(e.load.elapsed) + loadLeft(e.load) : "")),
          e.hint ? h("div", { class: "callout info" }, icon("info"), h("div", null, e.hint)) : null)));
      return box;
    }
    if (e.service) {
      const svc = e.service;
      box.append(
        h("div", { class: "hero-mark", style: { width: "44px", height: "44px" } }, mark(44)),
        h("h2", null, h("span", { class: "grad" }, svc.unit), e.state === "stopping" ? " is stopping" : e.state === "crashed" ? " stopped with an error" : " is not running"),
        h("p", { class: "lead" }, "FLE Link is connected to this service. Starting it runs the service's own command, which loads its model."),
        e.error ? h("div", { class: "callout bad" }, icon("alert"), h("div", null, e.error)) : null,
        h("div", { class: "row wrap", style: { justifyContent: "center" } },
          e.state === "stopping" ? null : h("button", { class: "btn primary", onclick: startService }, icon("play"), "Start the service"),
          h("a", { class: "btn", href: "/engine", "data-link": true }, icon("engine"), "Engine page and log")));
      return box;
    }
    const hasModel = models.length > 0;
    // the last model (an id, or the path a recipe start remembers), else the biggest one a recipe made, else the first
    const lastId = st.settings?.last_model;
    const first = models.find((m) => lastId && (m.id === lastId || m.path === lastId))
      || models.filter((m) => m.recipe).sort((a, b) => (b.size || 0) - (a.size || 0))[0] || models[0];
    // FLE Link speaks for itself (guide.js, decision 2239): a message that builds up like an answer, the model that fits
    // as a button in it, the other ways (a model on disk, a running server) folded below. Typing works right away.
    const t = g();
    const text = h("div", { class: "md guide-text" });
    const actions = h("div", { class: "row wrap guide-actions" });
    const live = guideLiveEl();
    box.classList.add("guide-welcome");
    box.append(h("div", { class: "msg assistant guide last" },
      h("div", { class: "avatar" }, mark(20)),
      h("div", { class: "body", style: { display: "grid", gap: "10px", minWidth: 0 } },
        h("div", { class: "who" }, "FLE Link"), text, actions, live,
        hasModel ? null : h("details", { class: "guide-other small" }, h("summary", null, t.other), startChoices()))));
    const show = () => {
      const have = hasModel ? first : null;
      let md = greeting(st.system, guide.best, have);
      if (e.state === "crashed") md = `${t.stopped(e.error)}\n\n${md}`;
      typeOut(text, md, () => clear(actions, guideButtons(have)));
    };
    // the recipes once per page; a redraw meanwhile (engine, state) draws the newest welcome, not this one
    if (guide.recipes) show();
    else if (!guide.fetching) {
      guide.fetching = true;
      get("/api/recipes").then((r) => {
        const fresh = (r.recipes || r || []).filter((x) => !x.downloaded);
        guide.recipes = fresh;
        guide.best = recommended(fresh);
        guide.small = smallest(fresh, guide.best);
      }).catch(() => { guide.recipes = []; })
        .finally(() => { guide.fetching = false; if (!chat.messages.length) renderMessages(); });
    }
    return box;
  }

  // ------------------------------------------------------------------------------------------- the guide (guide.js)
  // the greeting builds up like an answer the first time on a page; later redraws (state, downloads) show it at once
  function typeOut(el, md, done) {
    const quiet = guide.typed || window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
    if (quiet) { el.innerHTML = renderMarkdown(md); done(); return; }
    guide.typed = true;
    const words = md.split(/(\s+)/);
    let n = 0;
    el.classList.add("streaming");
    const step = () => {
      if (!el.isConnected) return;
      n = Math.min(words.length, n + 4);
      el.innerHTML = renderMarkdown(words.slice(0, n).join(""));
      if (n < words.length) setTimeout(step, 28);
      else { el.classList.remove("streaming"); done(); }
    };
    setTimeout(step, 0); // the welcome is drawn first, then attached to the page
  }

  function guideButtons(have) {
    const t = g();
    if (have) return [h("button", { class: "btn primary", onclick: () => loadModel(have.id) }, icon("play", "sm"), t.loadHave(have.name))];
    const out = [];
    if (guide.best) out.push(h("button", { class: "btn primary", onclick: () => guideDownload(guide.best) }, icon("download", "sm"),
      t.load(guide.best.name || guide.best.title, fmt.bytes(guide.best.download || guide.best.size))));
    if (guide.small) out.push(h("button", { class: "btn", onclick: () => guideDownload(guide.small) }, icon("download", "sm"),
      t.small(guide.small.name || guide.small.title, fmt.bytes(guide.small.download || guide.small.size))));
    return out;
  }

  // a download from the guide stays on this page and starts the model when it is done
  async function guideDownload(r) {
    try {
      const res = await post(`/api/recipes/${encodeURIComponent(r.id)}/download`, {});
      try { localStorage.setItem(AUTOSTART, r.id); } catch { /* storage blocked: then it is started by hand */ }
      emit("downloads");
      if (res.state === "done") guideAutostart(true);
      updateGuideLive();
    } catch (e) { toast(e.message, "bad"); }
  }

  let autostarting = false;
  async function guideAutostart(force = false) {
    let id = null;
    try { id = localStorage.getItem(AUTOSTART); } catch { /* none */ }
    if (!id || autostarting || engineUp() || store.engine?.state === "starting") return;
    const job = store.downloads.find((d) => d.meta?.recipe === id);
    if (!force && (!job || job.state !== "done")) return;
    autostarting = true;
    try { localStorage.removeItem(AUTOSTART); } catch { /* none */ }
    try { await withEngine(() => post(`/api/recipes/${encodeURIComponent(id)}/start`, {})); await refreshState(); }
    catch (e) { toast(e.message, "bad"); }
    finally { autostarting = false; }
  }

  // the live line (download, then loading into memory) under the guide's last message; updated every second
  function guideLiveEl() {
    const el = h("div", { class: "guide-live" });
    guide.liveEls.add(el);
    fillGuideLive(el);
    return el;
  }

  function fillGuideLive(el) {
    const p = progressLine(store.downloads, store.engine, guide.best?.name);
    el.hidden = !p;
    if (!p) return;
    clear(el, h("div", { class: "md small", html: renderMarkdown(p.text) }),
      h("div", { class: `bar${p.progress ? "" : " indet"}` }, h("i", { style: { width: `${(p.progress * 100).toFixed(1)}%` } })));
  }

  function updateGuideLive() {
    for (const el of guide.liveEls) {
      if (!el.isConnected) { guide.liveEls.delete(el); continue; }
      fillGuideLive(el);
    }
    guideAutostart();
  }

  // a line typed while no model runs: FLE Link answers what it can, and keeps a real question for the model
  async function guideTurn(text) {
    const t = g();
    ta.value = "";
    autosize();
    if (!guide.recipes) {
      try { const r = await get("/api/recipes"); guide.recipes = (r.recipes || r || []).filter((x) => !x.downloaded); guide.best = recommended(guide.recipes); guide.small = smallest(guide.recipes, guide.best); }
      catch { guide.recipes = []; }
    }
    const best = guide.best;
    const name = store.engine?.model?.name || best?.name || best?.title || "";
    const busy = progressLine(store.downloads, store.engine, name);
    const kind = intent(text);
    // a real question waits for the model (pending); a question about the set-up belongs to the guide (the model never sees it)
    const user = addChild(chat, leafNode(), { role: "user", content: text, t: nowSec(), ...(kind === "keep" ? { pending: true } : { guide: true }) });
    let reply;
    let acts = null;
    if (kind === "load") {
      if (busy) reply = t.loading(name);
      else if (best) { await guideDownload(best); reply = t.loading(best.name || best.title); }
      else reply = t.nothing;
    } else if (kind === "which") reply = bestText(store.state?.system, best);
    else if (kind === "howLong") {
      reply = busy ? busy.text : best ? t.howLong(downloadTime(best.download || best.size || 0)) : t.nothing;
      if (!busy && best) acts = [{ kind: "load", id: best.id }];
    }
    else if (kind === "help") reply = t.help;
    else if (busy || store.engine?.state === "starting" || !best) reply = t.keep(name || "");
    else { reply = t.keepAsk(name); acts = [{ kind: "load", id: best.id }]; }
    addChild(chat, user, { role: "assistant", guide: true, model: "FLE Link", content: reply, t: nowSec(), ...(acts ? { actions: acts } : {}) });
    pinned = true;
    renderMessages();
    scrollBottom(true);
    save();
  }

  // the model runs now: a question the guide kept goes to it, after one line from the guide
  function answerPending() {
    if (!engineUp() || turn || !chat.messages.length) return;
    const v = view();
    let k = v.path.length - 1;
    while (k >= 0 && v.path[k].guide) k -= 1;
    const u = v.path[k];
    if (!u || u.role !== "user" || !u.pending) return;
    delete u.pending;
    const ready = addChild(chat, v.path[v.path.length - 1], { role: "assistant", guide: true, model: "FLE Link", content: g().ready(engineModelName() || ""), t: nowSec() });
    const asst = addChild(chat, ready, newAssistant());
    pinned = true;
    renderMessages();
    scrollBottom(true);
    save();
    runTurn(asst);
  }

  // The first run: three ways to a model (Max 04.11.2026). A model that fits, one already on this machine (found in the
  // places FLE Link searches, or in a folder the person names), or a server that already runs.
  function startChoices() {
    const st = store.state || {};
    // the recipe made for this computer first (pick.js), then the smallest one to try FLE Link quickly
    const recBox = h("div", { class: "stack", style: { gap: "6px" } });
    get("/api/recipes").then((r) => {
      const all = (r.recipes || r || []).filter((x) => !x.downloaded);
      const best = recommended(all);
      const list = [best, smallest(all, best)].filter(Boolean);
      const why = (x) => (x === best && x.fit?.kind === "recipe" ? "Recommended for this computer" : "Small, to try first");
      clear(recBox, list.map((x) => h("div", { class: "row between", style: { gap: "10px" } },
        h("div", { style: { minWidth: 0 } }, h("div", { class: "small", title: x.title }, h("b", null, x.name || x.title)),
          h("div", { class: "small faint" }, fmt.bytes(x.download || x.size), " · ", h("span", null, why(x))),
          speedLine(x, st.system)),
        h("button", { class: `btn sm${x === best ? " primary" : ""}`, onclick: async () => {
          try { await post(`/api/recipes/${encodeURIComponent(x.id)}/download`, {}); toast(`Downloading ${x.title}`); navigate("/models"); }
          catch (e) { toast(e.message, "bad"); }
        } }, icon("download", "sm"), "Download"))));
    }).catch(() => {});
    const foundBox = h("div", { class: "stack", style: { gap: "6px" } }, h("div", { class: "small muted" }, "Looking on this computer…"));
    const folder = h("input", { class: "input mono", placeholder: "A folder with GGUF files, e.g. ~/models" });
    const use = async (f) => {
      try {
        const m = await post("/api/models/add", { path: f.path });
        await refreshState();
        await loadModel(m.id || (store.state.models || []).find((x) => x.path === f.path)?.id);
      } catch (e) { toast(e.message, "bad", 7000); }
    };
    const showFound = async () => {
      try {
        const r = await get("/api/models/found");
        const list = (r.found || []).slice(0, 6);
        clear(foundBox, list.length ? list.map((f) => h("div", { class: "row between", style: { gap: "10px" } },
          h("div", { style: { minWidth: 0 } }, h("div", { class: "mono small", style: { overflowWrap: "anywhere" } }, f.name),
            h("div", { class: "small faint" }, `${fmt.bytes(f.size)} · ${f.where}`)),
          h("button", { class: "btn sm", onclick: () => use(f) }, icon("play", "sm"), "Use"))) :
          h("div", { class: "small muted" }, "Nothing found in the models folder, the Hugging Face cache, LM Studio or Ollama. Name a folder below."));
      } catch (e) { clear(foundBox, h("div", { class: "small muted" }, e.message)); }
    };
    const addFolder = async () => {
      if (!folder.value.trim()) return;
      try {
        await post("/api/models/folders", { path: folder.value.trim() });
        folder.value = "";
        toast("FLE Link searches this folder from now on", "good");
        showFound();
      } catch (e) { toast(e.message, "bad", 7000); }
    };
    folder.addEventListener("keydown", (e) => { if (e.key === "Enter") addFolder(); });
    showFound();
    const card = (ic, title, sub, ...body) => h("div", { class: "card stack start-choice" },
      h("div", { class: "card-head" }, icon(ic), h("div", { class: "grow" }, h("h3", null, title), h("p", null, sub))), ...body);
    return h("div", { class: "start-choices" },
      card("download", "Download a model that fits", "Picked for this computer's memory; every file is checked before use.",
        recBox,
        // where downloads go and how much room is left there, with the way to put them on another drive
        h("div", { class: "small faint" }, `${fmt.bytes(st.system?.disk_free)} free in ${st.settings?.models_dir || "the models folder"} · `,
          h("a", { href: "/settings#folder", "data-link": true }, "use another folder")),
        h("a", { class: "btn", href: "/models", "data-link": true }, "All models")),
      card("models", "Use models you already have", "FLE Link looks in the models folder, the Hugging Face cache, LM Studio and Ollama.",
        foundBox,
        h("div", { class: "row", style: { gap: "6px" } },
          // in the app: the system's folder picker fills the field and adds it right away
          canPickFolder() ? h("button", { class: "btn", onclick: async () => { const p = await pickFolder("A folder with GGUF files"); if (p) { folder.value = p; addFolder(); } } },
            icon("folder", "sm"), "Choose…") : null,
          folder, h("button", { class: "btn", onclick: addFolder }, icon("plus", "sm"), "Add folder"))),
      card("link", "Use a server that already runs", "Any llama.cpp or FLE server on this computer or the network.",
        h("a", { class: "btn", href: "/engine?connect", "data-link": true }, "Connect to it")));
  }

  function step(n, cls, titleText, sub, action) {
    return h("div", { class: `step ${cls}` }, h("div", { class: "n" }, cls === "done" ? icon("check", "sm") : n),
      h("div", null, h("b", null, titleText), h("span", null, sub)), action || h("span"));
  }

  // "2 / 3" with arrows, for a message that exists in more than one version.
  function switcherEl(m, idx) {
    const sibs = siblingsOf(m, idx);
    if (sibs.length < 2) return null;
    const at = sibs.indexOf(m);
    const go = (to) => () => { if (turn) return; switchTo(chat, to); renderMessages(); scrollBottom(); if (chat.id) save(); };
    return h("div", { class: "switcher", role: "group", "aria-label": "Versions of this message" },
      h("button", { class: "btn ghost icon sm", title: "Previous version", "aria-label": "Previous version", disabled: at === 0 || !!turn,
        onclick: go(sibs[at - 1]) }, icon("chevron", "sm flip")),
      h("span", { class: "num" }, `${at + 1} / ${sibs.length}`),
      h("button", { class: "btn ghost icon sm", title: "Next version", "aria-label": "Next version", disabled: at === sibs.length - 1 || !!turn,
        onclick: go(sibs[at + 1]) }, icon("chevron", "sm")));
  }

  function msgEl(m, i, v) {
    const last = i === v.path.length - 1;
    const switcher = switcherEl(m, v.idx);
    if (m.role === "user") {
      const bubble = m.content ? h("div", { class: "bubble" }, m.content) : null;
      return h("div", { class: `msg user${last ? " last" : ""}`, "data-id": m.id, "data-i": i },
        attachmentsEl(m.attachments), bubble,
        h("div", { class: "foot" }, switcher,
          h("div", { class: "actions" },
            h("button", { class: "btn ghost icon sm", title: "Edit and send again", "aria-label": "Edit", disabled: !!turn, onclick: () => editUser(m) }, icon("edit", "sm")),
            h("button", { class: "btn ghost icon sm", title: "Copy", "aria-label": "Copy", onclick: (e) => copyText(m.content, e.currentTarget) }, icon("copy", "sm")),
            h("button", { class: "btn ghost icon sm", title: "Delete this message and what follows", "aria-label": "Delete", disabled: !!turn, onclick: () => removeMsg(m) }, icon("trash", "sm")))));
    }
    const isLive = streaming && streaming.msg === m;
    if (isLive) { streaming.els = {}; streaming.shape = shapeOf(streaming); }
    // the answer goes on after a tool call; FLE Link's own lines and the model's answer are two speakers, each with a head
    const parent = v.idx.byId.get(m.parent);
    const cont = parent?.role === "assistant" && !!parent.guide === !!m.guide;
    const body = h("div", { class: "body", style: { display: "grid", gap: "8px", minWidth: 0 } });
    if (!cont) body.append(h("div", { class: "who" }, m.model || "Assistant", m.t ? h("span", { class: "faint", style: { fontWeight: 400 } }, tr(fmt.ago(m.t))) : null));
    if (m.reasoning || (isLive && streaming.thinking)) body.append(thinkEl(m, isLive));
    const hasCalls = (m.tool_calls || []).length > 0;
    if (m.content || isLive || !hasCalls) { // a step that only calls tools shows just its tool cards
      const md = h("div", { class: `md${isLive ? " streaming" : ""}` });
      if (isLive) {
        streamInto(md, streaming.rc, m.content, !streaming.thinking && !hasCalls);
        streaming.els.md = md;
      } else if (!m.content && !m.error) md.innerHTML = '<p class="faint">(no text)</p>';
      else md.innerHTML = renderMarkdown(m.content);
      body.append(md);
    }
    for (const call of m.tool_calls || []) body.append(toolCardEl(call, infoFor(call.name)));
    if (m.guide && last) {
      const t = g();
      const acts = (m.actions || []).filter((a) => a.kind === "load" && guide.best && a.id === guide.best.id && !progressLine(store.downloads, store.engine, ""));
      if (acts.length) body.append(h("div", { class: "row wrap guide-actions" }, h("button", { class: "btn primary", onclick: () => guideDownload(guide.best) },
        icon("download", "sm"), t.load(guide.best.name || guide.best.title, fmt.bytes(guide.best.download || guide.best.size)))));
      body.append(guideLiveEl());
    }
    if (m.error) body.append(errorCallout(m.error));
    // tr(): the page walk skips .msg, so the header time and this note stayed English (12 Dec 2026)
    if (m.note) body.append(h("div", { class: "small faint" }, tr(m.note)));
    if (m.stopped) body.append(h("div", { class: "small faint" }, "Stopped."));
    const stats = statsEl(m);
    if (stats) body.append(stats);
    if (!isLive) {
      body.append(h("div", { class: "foot" }, switcher, h("div", { class: "actions" },
        h("button", { class: "btn ghost icon sm", title: "Copy", "aria-label": "Copy", onclick: (e) => copyText(m.content, e.currentTarget) }, icon("copy", "sm")),
        last && !m.guide ? h("button", { class: "btn ghost icon sm", title: "Answer again (keeps this answer as another version)", "aria-label": "Regenerate",
          disabled: !!turn, onclick: () => regenerate() }, icon("refresh", "sm")) : null,
        h("button", { class: "btn ghost icon sm", title: "Delete this message and what follows", "aria-label": "Delete", disabled: !!turn, onclick: () => removeMsg(m) }, icon("trash", "sm")))));
    }
    return h("div", { class: `msg assistant${m.guide ? " guide" : ""}${last ? " last" : ""}${cont ? " cont" : ""}`, "data-id": m.id, "data-i": i },
      h("div", { class: `avatar${isLive ? " busy" : ""}` }, cont ? null : mark(20)), body);
  }

  function thinkEl(m, isLive) {
    const secs = m.think_s ?? (isLive && streaming.thinkStart ? (performance.now() - streaming.thinkStart) / 1000 : null);
    const label = isLive && streaming.thinking ? "Thinking" : secs ? `Thought for ${fmt.dur(secs)}` : "Thoughts";
    const bodyEl = h("div", { class: "think-body md" });
    if (isLive) { streamInto(bodyEl, streaming.rr, m.reasoning || "", false); streaming.els.think = bodyEl; }
    else bodyEl.innerHTML = renderMarkdown(m.reasoning || "");
    const d = h("details", { class: `think${isLive && streaming.thinking ? " live" : ""}` },
      h("summary", null, icon("chevron", "sm chev"), icon("brain", "sm"), h("span", { class: "lbl" }, label)),
      bodyEl);
    if (isLive && streaming.thinking) d.open = true;
    else if (streaming?.openThink?.has(m)) d.open = true;
    d.addEventListener("toggle", () => {
      if (!streaming) return;
      if (d.open) streaming.openThink.add(m); else streaming.openThink.delete(m);
    });
    return d;
  }

  // An error from the engine says what it means and what helps; the engine's own words stay below, small. The message
  // area is not translated by the page (it holds the model's text), so these sentences go through tr() themselves.
  function explainError(msg) {
    const s = String(msg || "");
    const code = (s.match(/^(\d{3})\b/) || s.match(/\b(\d{3}) [A-Z][a-z]+/) || [])[1];
    if (/Failed to fetch|NetworkError|ECONNREFUSED|connection refused|error sending request/i.test(s)) return "The engine does not answer. Is it still running? The Engine page shows its state and log.";
    if (code === "501" || code === "404") return "This server cannot chat: it has no chat endpoint (an embedding or rerank server?).";
    if (code === "503") return "The model is still loading. Try again in a moment.";
    if (code === "401" || code === "403") return "The server asks for an API key.";
    if (/context size|context length|exceeds the available context/i.test(s)) return "The conversation is longer than the model's context. Start a new chat, or load the model with a larger context.";
    if (code && code[0] === "5") return "The engine ran into an error. Its log on the Engine page says more.";
    return null;
  }

  function errorCallout(msg) {
    const why = explainError(msg);
    if (!why) return h("div", { class: "callout bad" }, icon("alert"), h("div", null, msg));
    return h("div", { class: "callout bad" }, icon("alert"), h("div", null,
      h("div", null, tr(why)),
      h("div", { class: "small faint", style: { marginTop: "4px" } }, msg),
      h("a", { href: "/engine", "data-link": "", class: "small" }, tr("Open the Engine page"))));
  }

  function statsEl(m) {
    const s = m.stats;
    if (!s || !s.predicted_n) return null;
    // the normal view: speed and time; the expert view adds tokens, prompt speed, draft acceptance, first token
    const parts = [
      h("span", { class: "hot" }, h("b", null, fmt.rate(s.decode)), " tok/s"),
      h("span", { class: "expert-only" }, h("b", null, fmt.int(s.predicted_n)), " tokens"),
    ];
    if (s.prefill && s.prompt_n) parts.push(h("span", { class: "expert-only" }, "prefill ", h("b", null, fmt.rate(s.prefill)), " tok/s"));
    if (s.accept !== null && s.accept !== undefined) parts.push(h("span", { class: "expert-only", title: "Share of drafted tokens the model kept" }, "drafts ", h("b", null, fmt.pct(s.accept))));
    if (s.ttft_ms) parts.push(h("span", { class: "expert-only" }, "first token ", h("b", null, fmt.dur(s.ttft_ms / 1000))));
    if (s.total_s) parts.push(h("span", null, h("b", null, fmt.dur(s.total_s))));
    return h("div", { class: "stats", title: "Measured by the engine for this answer" }, parts);
  }

  function onMessagesClick(e) {
    const p = e.target.closest("[data-preview]");
    if (p) { togglePreview(p); return; }
    const b = e.target.closest("[data-copy]");
    if (!b) return;
    const code = b.closest(".codeblock")?.querySelector("code");
    if (code) copyText(code.textContent, b);
  }

  // The page an HTML or SVG block describes, right under the block: a sandboxed frame from the server (/api/preview),
  // which cannot reach this page, its API or the network beyond the common CDNs. Pressing again closes it.
  async function togglePreview(btn) {
    const block = btn.closest(".codeblock");
    const open = block?.nextElementSibling?.classList.contains("preview-frame") ? block.nextElementSibling : null;
    if (open) { open.remove(); btn.classList.remove("on"); return; }
    const code = block?.querySelector("code")?.textContent || "";
    const svg = /^\s*<svg[\s>]/i.test(code);
    const html = svg ? `<!doctype html><meta charset="utf-8"><style>html,body{margin:0;height:100%;display:grid;place-items:center;background:#fff}svg{max-width:100%;max-height:100%}</style>${code}` : code;
    try {
      const r = await post("/api/preview", { html });
      const frame = h("iframe", { src: hostUrl(r.url), sandbox: "allow-scripts allow-forms allow-modals", title: "Preview", loading: "lazy" });
      const wrap = h("div", { class: "preview-frame" },
        h("div", { class: "head" }, h("span", null, "Preview"), h("span", { class: "grow" }),
          h("a", { class: "btn ghost sm", href: hostUrl(r.url), target: "_blank", rel: "noopener" }, "Open in a tab"),
          h("button", { class: "btn ghost sm", type: "button", onclick: () => { wrap.remove(); btn.classList.remove("on"); } }, "Close")),
        frame);
      block.after(wrap);
      btn.classList.add("on");
    } catch (err) { toast(err.message, "bad"); }
  }

  function scrollBottom(force = false) {
    if (force || pinned) messages.scrollTop = messages.scrollHeight;
  }

  function repaint(node) { // one message again, for example a tool card that changed
    const v = view();
    const i = v.path.indexOf(node);
    const old = inner.querySelector(`.msg[data-id="${node.id}"]`);
    if (i < 0 || !old) { renderMessages(); return; }
    swapNode(old, msgEl(node, i, v));
    scrollBottom();
  }

  // ------------------------------------------------------------------------------------------- composer

  function autosize() {
    ta.style.height = "auto";
    ta.style.height = `${Math.min(260, ta.scrollHeight)}px`;
    renderComposer();
  }

  // How full the context window is: the engine's own count up to the last answer, an estimate for the rest.
  // The count is made once per change of the history (a turn), not per keystroke: the history part is kept under a key
  // made of cheap numbers (lengths), and the draft in the box is added to it. The estimate is additive over messages.
  function historyKey(nodes, c) {
    let n = 0;
    for (const m of nodes) {
      n += (m.content || "").length + (m.reasoning || "").length + (m.stats?.predicted_n || 0) + (m.attachments || []).length;
      for (const call of m.tool_calls || []) n += (call.arguments || "").length + (typeof call.result === "string" ? call.result.length : 0);
    }
    const tools = toolsActive() ? toolInfo.tools.map((t) => t.name).join(",") : "";
    return [chat.id, chat.leaf, nodes.length, n, (chat.system || c.system_prompt || "").length, tools].join("|");
  }

  function draftTokens(draft) {
    const key = attach.items.map((a) => `${a.kind}:${a.blob || a.name}:${a.text?.length || 0}`).join(",");
    if (ctxAtt.key !== key) {
      ctxAtt = { key, tokens: attach.items.reduce((sum, a) => sum + (a.kind === "text" ? estimateTokens(attachmentBlock(a)) : 600), 0) };
    }
    return draft || attach.items.length ? estimateTokens(draft) + ctxAtt.tokens + 4 : 0;
  }

  function contextUse() {
    const c = store.state?.settings?.chat || {};
    const nctx = caps.n_ctx || store.engine?.n_ctx;
    const nodes = pathOf(chat);
    const key = historyKey(nodes, c);
    if (ctxHistory.key !== key) {
      const images = new Map(usedImages(nodes).map((b) => [b, "x"]));
      const opts = { system: chat.system || c.system_prompt, settings: c, tools: toolsActive() ? toolInfo.tools.map((t) => t.schema) : [], images };
      let used = estimateRequest(buildRequest({ nodes, ...opts }));
      let exact = false;
      for (let k = nodes.length - 1; k >= 0; k -= 1) {
        const s = nodes[k].stats;
        if (s?.predicted_n) {
          used = used - estimateRequest(buildRequest({ nodes: nodes.slice(0, k + 1), ...opts })) + (s.cache_n || 0) + (s.prompt_n || 0) + (s.predicted_n || 0);
          exact = k === nodes.length - 1;
          break;
        }
      }
      ctxHistory = { key, used, exact };
    }
    const draft = ta.value.trim();
    const extra = draftTokens(draft);
    return { used: Math.max(0, Math.round(ctxHistory.used + extra)), nctx, exact: ctxHistory.exact && !extra };
  }

  function renderComposer() {
    const up = engineUp();
    const c = store.state?.settings?.chat || {};
    const busy = !!turn;
    sendBtn.classList.toggle("stop", busy);
    // without a model the guide answers, so sending works then too (text only)
    sendBtn.disabled = !busy && ((!ta.value.trim() && !(up && attach.items.length)) || attach.busy());
    clear(sendBtn, icon(busy ? "stop" : "send"));
    sendBtn.title = busy ? "Stop (Esc)" : "Send (Enter)";
    ta.placeholder = up ? `Message ${engineModelName() || "the model"}` : tr("Ask anything: FLE Link answers or keeps it for the model");
    // a model without a thinking phase: the chip says so and is not a switch (Thinking on would mean nothing there)
    const noThink = caps.thinking === false;
    thinkChip.disabled = noThink;
    thinkChip.classList.toggle("on", !noThink && c.thinking !== false);
    clear(thinkChip, icon("brain", "sm"), noThink ? "No thinking in this model" : c.thinking !== false ? "Thinking on" : "Thinking off");
    clear(sampChip, icon("sliders", "sm"), c.sampling === "custom" ? `T ${c.temperature} · top-p ${c.top_p}` : "Model defaults");
    const count = toolInfo.tools.length;
    toolsChip.classList.toggle("on", toolsActive());
    clear(toolsChip, icon("wrench", "sm"), caps.tools === false ? "Tools: not in this model" : !toolInfo.enabled ? "Tools off" :
      toolInfo.connecting && !count ? "Tools: connecting…" : `Tools · ${count}`);
    attach.button.disabled = !up;
    // without a model the chips would describe a chat that cannot happen yet
    for (const chip of [thinkChip, toolsChip, sampChip]) chip.hidden = !up;

    const { used, nctx, exact } = contextUse();
    if (nctx && (used || exact)) {
      const share = used / nctx;
      ctxMeter.textContent = `${exact ? "" : "~"}${fmt.tokens(used)} / ${fmt.ctx(nctx)} tokens`;
      ctxMeter.title = exact ? "Context used by this conversation, of the engine's context window"
        : "An estimate (about 3.6 characters per token) of what the next request needs, of the engine's context window";
      ctxMeter.classList.toggle("warn", share >= 0.8 && share <= 1);
      ctxMeter.classList.toggle("bad", share > 1);
      ctxWarn.hidden = share < 0.8;
      if (share >= 0.8) {
        ctxWarn.className = `ctx-warn ${share > 1 ? "bad" : "warn"}`;
        ctxWarn.textContent = share > 1
          ? `This is about ${fmt.tokens(used)} tokens and the context window holds ${fmt.ctx(nctx)}. The engine will refuse it. Remove an attachment, start a new chat, or raise the context on the Engine page.`
          : `About ${fmt.tokens(used)} of ${fmt.ctx(nctx)} tokens are used. Long answers may not fit; consider a shorter attachment or a new chat.`;
      }
    } else {
      ctxMeter.textContent = nctx ? `${fmt.ctx(nctx)} context` : "";
      ctxMeter.classList.remove("warn", "bad");
      ctxWarn.hidden = true;
    }
    note.textContent = up ? "Runs on this computer. Answers can be wrong; check what matters." : "";
  }

  async function toggleThinking() {
    const cur = store.state?.settings?.chat?.thinking !== false;
    await saveChatSettings({ thinking: !cur });
  }

  async function saveChatSettings(patch) {
    try {
      const s = await post("/api/settings", { chat: patch });
      store.state.settings = s;
      emit("state");
    } catch (e) {
      toast(e.message, "bad");
    }
  }

  async function saveToolSettings(patch) {
    try {
      store.state.settings = await post("/api/settings", { tools: patch });
      emit("state");
      await fetchTools();
    } catch (e) {
      toast(e.message, "bad");
    }
  }

  function toolsMenu(anchor) {
    const s = store.state?.settings?.tools || {};
    const items = [{ head: toolInfo.enabled ? "Tools the model can call" : "Tools are off" }];
    if (caps.tools === false) items.push({ head: "The loaded model's chat template has no tool support" });
    for (const t of toolInfo.tools) {
      items.push({ label: t.name, hint: t.confirm ? "asks first" : "", icon: t.source === "mcp" ? "link" : "wrench", onclick: () => navigate("/settings") });
    }
    if (!toolInfo.tools.length && toolInfo.enabled) items.push({ head: "No tool is switched on" });
    for (const sv of toolInfo.servers || []) {
      if (sv.status === "error") items.push({ head: `${sv.name}: ${sv.error}`.slice(0, 120) });
    }
    items.push("sep");
    items.push({ label: s.enabled === false ? "Turn tools on" : "Turn tools off", icon: "power", onclick: () => saveToolSettings({ enabled: s.enabled === false }) });
    items.push({ label: "Choose tools and MCP servers", icon: "settings", onclick: () => navigate("/settings") });
    openMenu(anchor, items);
  }

  function samplingMenu(anchor) {
    const c = store.state?.settings?.chat || {};
    openMenu(anchor, [
      { head: "Sampling" },
      { label: "Model defaults", hint: c.sampling !== "custom" ? "in use" : "", icon: c.sampling !== "custom" ? "check" : "models",
        onclick: () => saveChatSettings({ sampling: "model" }) },
      { label: `My settings (T ${c.temperature}, top-p ${c.top_p}, top-k ${c.top_k})`, hint: c.sampling === "custom" ? "in use" : "",
        icon: c.sampling === "custom" ? "check" : "sliders", onclick: () => saveChatSettings({ sampling: "custom" }) },
      "sep",
      { label: "Change values and system prompt", icon: "settings", onclick: () => navigate("/settings") },
    ]);
  }

  // ------------------------------------------------------------------------------------------- sending

  function leafNode() {
    return indexOf(chat).byId.get(chat.leaf) || null;
  }

  async function submit() {
    const text = ta.value.trim();
    if ((!text && !attach.items.length) || turn) return;
    if (attach.busy()) { toast("Wait until the files are read"); return; }
    if (!engineUp()) { if (text) await guideTurn(text); return; }
    const atts = attach.take();
    ta.value = "";
    autosize();
    const msg = { role: "user", content: text, t: nowSec() };
    if (atts.length) msg.attachments = atts;
    const user = addChild(chat, leafNode(), msg);
    const asst = addChild(chat, user, newAssistant());
    pinned = true;
    renderMessages();
    scrollBottom(true);
    save();
    await runTurn(asst);
  }

  // Ask again: the new answer is another version next to the old one.
  async function regenerate() {
    if (turn) return;
    if (!engineUp()) { toast("Load a model first", "bad"); return; }
    const v = view();
    let k = v.path.length - 1;
    while (k > 0 && v.path[k].role !== "user") k -= 1;
    const user = v.path[k];
    if (!user || user.role !== "user") return;
    const asst = addChild(chat, user, newAssistant());
    renderMessages();
    scrollBottom(true);
    await runTurn(asst);
  }

  // Edit your own message: the edited text becomes another version of it, with a fresh answer; the old branch stays.
  function editUser(node) {
    if (turn) return;
    const el = inner.querySelector(`.msg[data-id="${node.id}"]`);
    const box = h("textarea", { class: "textarea", rows: 3, value: node.content, "aria-label": "Edit your message" });
    const form = h("div", { class: "edit-box" }, box, h("div", { class: "row end" },
      h("button", { class: "btn ghost", onclick: () => renderMessages() }, "Cancel"),
      h("button", { class: "btn primary", "data-act": "send-edit", onclick: async () => {
        const text = box.value.trim();
        if (!text && !(node.attachments || []).length) return;
        if (!engineUp()) { toast("Load a model first", "bad"); return; }
        const parent = node.parent ? indexOf(chat).byId.get(node.parent) : null;
        const msg = { role: "user", content: text, t: nowSec() };
        if (node.attachments?.length) msg.attachments = node.attachments;
        const user = addChild(chat, parent, msg);
        const asst = addChild(chat, user, newAssistant());
        renderMessages();
        scrollBottom(true);
        save();
        await runTurn(asst);
      } }, "Send as new version")));
    el.replaceChildren(form);
    box.focus();
  }

  async function removeMsg(node) {
    if (turn) return;
    const idx = indexOf(chat);
    let below = -1;
    const stack = [node];
    while (stack.length) { below += 1; stack.push(...(idx.kids.get(stack.pop().id) || [])); }
    if (below > 0) {
      const ok = await confirmDialog({ title: "Delete this message?", ok: "Delete", danger: true,
        body: `It and the ${below} message${below === 1 ? "" : "s"} after it (in every version) will be removed from this chat.` });
      if (!ok) return;
    }
    removeBranch(chat, node);
    renderMessages();
    renderComposer();
    if (chat.id) await save();
  }

  // lastRound: no more tool calls. The tools stay in the request (same prompt, cache kept); tool_choice "none" stops the call.
  function requestFor(node, useTools, images, lastRound = false) {
    const c = store.state?.settings?.chat || {};
    const idx = indexOf(chat);
    const nodes = [];
    for (let cur = node.parent ? idx.byId.get(node.parent) : null; cur; cur = cur.parent ? idx.byId.get(cur.parent) : null) nodes.unshift(cur);
    return buildRequest({ nodes, system: chat.system || c.system_prompt, settings: c, noMoreTools: lastRound,
      modelSampling: store.engine?.plan?.model?.sampling || null,
      tools: useTools ? toolInfo.tools.map((t) => t.schema) : [], images: caps.vision ? images : new Map() });
  }

  // One answer, which may take several steps: the model asks for tools, the tools run, the model goes on.
  async function runTurn(first) {
    const ctrl = new AbortController();
    turn = { ctrl };
    renderComposer();
    let node = first;
    try {
      for (let round = 0; ; round += 1) {
        const lastRound = round >= (toolInfo.max_rounds || 8);
        await generateInto(node, toolsActive(), ctrl, lastRound);
        if (lastRound) { delete node.tool_calls; break; } // the limit is reached; a call that came anyway does not run
        if (ctrl.signal.aborted || node.error || !(node.tool_calls || []).length) break;
        await save();
        await executeCalls(node, ctrl);
        if (ctrl.signal.aborted) break;
        node = addChild(chat, node, newAssistant());
        renderMessages();
        scrollBottom();
      }
    } finally {
      turn = null;
      streaming = null;
      renderMessages();
      renderComposer();
      scrollBottom();
      await save();
      ta.focus();
    }
  }

  async function generateInto(asst, useTools, ctrl, lastRound = false) {
    const images = await loadImages(pathOf(chat).filter((m) => m !== asst));
    streaming = { msg: asst, ctrl, t0: performance.now(), tFirst: 0, thinking: false, thinkStart: 0, raw: "", split: false,
      openThink: new Set(), frame: 0, lastPaint: 0, shape: "", els: {}, rc: createStreamRenderer(), rr: createStreamRenderer() };
    renderMessages();
    scrollBottom();
    renderComposer();
    try {
      await streamChat(requestFor(asst, useTools, images, lastRound), { signal: ctrl.signal, onChunk });
    } catch (e) {
      if (e.name === "AbortError") asst.stopped = true;
      else if (useTools && BROKEN_CALL.test(e.message)) {
        // Small models often write a tool call the engine cannot read. Ask once more without tools instead of failing.
        brokenTools.add(store.engine?.model?.id);
        Object.assign(asst, { content: "", reasoning: "",
          note: "Answered without tools: this model wrote a tool call the engine could not read. Tools stay off for it until the page reloads." });
        delete asst.tool_calls;
        delete asst.stats;
        clearTimeout(streaming.frame);
        return generateInto(asst, false, ctrl, lastRound);
      } else {
        asst.error = e.message;
        if (useTools && e.status === 400 && /tool|jinja/i.test(e.message)) {
          asst.error += " If this model cannot call tools, turn them off with the Tools button in the message box.";
        }
      }
    }
    const s = streaming;
    if (s.thinking) asst.think_s = (performance.now() - s.thinkStart) / 1000;
    const total = (performance.now() - s.t0) / 1000;
    if (asst.stats) {
      asst.stats.total_s = total;
      asst.stats.ttft_ms = s.tFirst ? s.tFirst - s.t0 : null;
    }
    const calls = (asst.tool_calls || []).filter((c) => c && c.name);
    for (const c of calls) { if (!c.id) c.id = `call_${newId()}`; c.status = "pending"; }
    if (calls.length) asst.tool_calls = calls; else delete asst.tool_calls;
    streaming = null;
    clearTimeout(s.frame);
    renderMessages();
    renderComposer();
    scrollBottom();
  }

  // Run the tools one after another. Calls that need approval wait for a click on their card.
  async function executeCalls(node, ctrl) {
    for (const call of node.tool_calls) {
      if (ctrl.signal.aborted) { call.status = "error"; call.result = call.result || "Stopped before it ran."; continue; }
      const info = infoFor(call.name);
      let args;
      try { args = call.arguments ? JSON.parse(call.arguments) : {}; } catch (e) {
        call.status = "error";
        call.result = `The arguments are not valid JSON (${e.message}). Call the tool again with a valid JSON object.`;
        continue;
      }
      if (!info) {
        call.status = "error";
        call.result = `There is no tool named "${call.name}". Available: ${toolInfo.tools.map((t) => t.name).join(", ") || "none"}.`;
        continue;
      }
      let approved = false;
      if (info.confirm) {
        call.status = "waiting";
        repaint(node);
        const answer = await waitForApproval(call.id, ctrl.signal);
        if (answer === "deny") {
          call.status = "denied";
          call.result = "The user declined to run this tool.";
          repaint(node);
          continue;
        }
        if (answer === "trust") await trustServer(info.server);
        approved = true;
      }
      call.status = "running";
      repaint(node);
      try {
        const r = await post("/api/tools/call", { name: call.name, arguments: args, approved });
        call.result = r.content;
        call.ms = r.ms;
        call.status = r.is_error ? "error" : "done";
        if (r.app) { // an MCP App shows this result (app-bridge.js); kept with the chat, small results only
          const big = JSON.stringify(r.app.result).length > 200000;
          call.app = { server: r.app.server, uri: r.app.uri, tool: r.app.tool, input: args,
            result: big ? { content: [{ type: "text", text: call.result }] } : r.app.result };
          showAppNow(call.id);
        }
      } catch (e) {
        call.status = "error";
        call.result = e.message;
      }
      repaint(node);
    }
  }

  async function trustServer(name) {
    const have = store.state?.settings?.tools?.mcp_trusted || [];
    await saveToolSettings({ mcp_trusted: [...new Set([...have, name])] });
    toast(`Tools of “${name}” run without asking from now on. Settings → Tools can take that back.`, "info", 7000);
  }

  // a model that repeats itself without end: stop it once the end of its text is one piece over and over (loop-guard.js)
  function guardLoop(s, m, text) {
    if (!loopGuardOn() || s.looped || text.length - (s.guardAt || 0) < 400) return;
    s.guardAt = text.length;
    if (!repeatsItself(text)) return;
    s.looped = true;
    m.note = "Stopped: the model was repeating itself. Ask again, or rephrase; Settings → Appearance can turn this check off.";
    s.ctrl.abort();
  }

  function onChunk(chunk) {
    const s = streaming;
    if (!s) return;
    const m = s.msg;
    const delta = chunk.choices?.[0]?.delta || {};
    const now = performance.now();
    if (delta.reasoning_content) {
      s.split = true;
      if (!s.tFirst) s.tFirst = now;
      if (!s.thinking && !m.content) { s.thinking = true; s.thinkStart = now; }
      m.reasoning += delta.reasoning_content;
      guardLoop(s, m, m.reasoning);
    }
    if (delta.content) {
      if (!s.tFirst) s.tFirst = now;
      s.raw += delta.content;
      if (s.split) {
        m.content = s.raw;
      } else {
        const t = s.raw.match(/^\s*<think>([\s\S]*?)(<\/think>\s*|$)([\s\S]*)$/);
        if (t) {
          m.reasoning = t[1];
          m.content = t[3];
          if (!t[2] && !s.thinking) { s.thinking = true; s.thinkStart = s.thinkStart || now; }
        } else {
          // without thinking mode some engines still open the answer with a bare closing tag (FLE 1.2.4, 3 Nov 2026)
          m.content = s.raw.replace(/^\s*<\/think>\s*/, "");
        }
      }
      guardLoop(s, m, m.content || m.reasoning);
      if (s.thinking && m.content.trim()) {
        s.thinking = false;
        m.think_s = (now - s.thinkStart) / 1000;
      }
    }
    for (const tc of delta.tool_calls || []) { // tool calls arrive in pieces: the name once, the arguments bit by bit
      if (!s.tFirst) s.tFirst = now;
      if (s.thinking) { s.thinking = false; m.think_s = (now - s.thinkStart) / 1000; }
      const list = m.tool_calls || (m.tool_calls = []);
      const call = list[tc.index ?? 0] || (list[tc.index ?? 0] = { id: "", name: "", arguments: "", status: "streaming" });
      if (tc.id) call.id = tc.id;
      if (tc.function?.name && !call.name) call.name = tc.function.name;
      if (tc.function?.arguments) call.arguments += tc.function.arguments;
    }
    if (chunk.timings) {
      const t = chunk.timings;
      m.stats = {
        decode: t.predicted_per_second, predicted_n: t.predicted_n, prefill: t.prompt_per_second, prompt_n: t.prompt_n,
        cache_n: t.cache_n, accept: t.draft_n ? (t.draft_n_accepted || 0) / t.draft_n : null, draft_n: t.draft_n || 0,
      };
    }
    if (!s.frame) { // at most one drawing per PAINT_MS, however fast the chunks come
      const wait = Math.max(0, PAINT_MS - (performance.now() - s.lastPaint));
      s.frame = setTimeout(() => {
        if (streaming !== s) return;
        s.frame = 0;
        s.lastPaint = performance.now();
        paintStreaming();
      }, wait);
    }
  }

  // What the structure of the streaming message depends on. While it stays the same, only the text is added to the
  // two markdown bodies; when it changes (a thinking block appears, a tool call comes) the message is built again.
  function shapeOf(s) {
    const m = s.msg;
    if ((m.tool_calls || []).length) return ""; // a card with growing arguments: always built again
    return [!!m.reasoning, s.thinking, !!m.content, m.think_s ?? "", m.stats?.predicted_n ?? ""].join();
  }

  // Write `text` into a markdown body made of two parts: `.md-stable` (finished blocks, only ever added to) and
  // `.md-tail` (the open rest, written again). See createStreamRenderer in md.js.
  function streamInto(box, renderer, text, cursor) {
    const { tail } = renderer.update(text);
    box.replaceChildren(h("div", { class: "md-stable", html: renderer.html }), h("div", { class: "md-tail", html: tail + (cursor ? CURSOR : "") }));
  }

  function patchStream(box, renderer, text, cursor) {
    const { reset, fresh, tail } = renderer.update(text);
    const [stable, rest] = box.children;
    if (reset) stable.innerHTML = fresh;
    else if (fresh) stable.insertAdjacentHTML("beforeend", fresh);
    rest.innerHTML = tail + (cursor ? CURSOR : "");
  }

  function paintStreaming() {
    const s = streaming;
    const m = s.msg;
    const shape = shapeOf(s);
    if (shape && shape === s.shape && s.els.md?.isConnected && (!m.reasoning || s.els.think?.isConnected)) {
      patchStream(s.els.md, s.rc, m.content, !s.thinking);
      if (s.els.think) {
        patchStream(s.els.think, s.rr, m.reasoning, false);
        if (s.thinking) s.els.think.scrollTop = s.els.think.scrollHeight;
      }
      scrollBottom();
      return;
    }
    const v = view();
    const i = v.path.indexOf(m);
    const old = inner.querySelector(`.msg[data-id="${m.id}"]`);
    const fresh = msgEl(m, i, v);
    if (old) {
      const thinkBody = old.querySelector(".think-body");
      const keepScroll = thinkBody ? thinkBody.scrollTop : 0;
      swapNode(old, fresh);
      const nb = fresh.querySelector(".think-body");
      if (nb) nb.scrollTop = s.thinking ? nb.scrollHeight : keepScroll;
    } else inner.append(fresh);
    scrollBottom();
  }

  function stop() {
    turn?.ctrl.abort();
  }

  // ------------------------------------------------------------------------------------------- engine actions

  async function loadModel(id) {
    try {
      const st = await withEngine(() => post("/api/engine/start", { model: id }));
      // a recipe's main file starts as its recipe, which may first install its engine or check the files (13 Dec 2026)
      if (st?.installing) { toast(st.message); navigate("/engine"); return; }
      if (st?.checking) { toast(st.message); return; }
      store.engine = st;
      emit("engine");
      toast("Loading the model. This can take a few minutes for large files.");
    } catch (e) {
      toast(e.message, "bad", 8000);
      if (e.status === 400 || e.status === 409) navigate("/engine");
    }
  }

  async function startService() {
    try {
      store.engine = await post("/api/engine/service/start");
      emit("engine");
      toast("Starting the service. Loading a large model takes a few minutes.");
    } catch (e) {
      toast(e.message, "bad", 15000);
    }
  }

  async function ejectModel() {
    try {
      store.engine = await post("/api/engine/stop");
      emit("engine");
    } catch (e) { toast(e.message, "bad"); }
  }


  return {
    unmount() {
      alive = false;
      unsub.forEach((u) => u());
      livePanel.unmount();
      if (turn) turn.ctrl.abort();
    },
  };
}
