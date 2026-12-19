// Which recipe FLE Link suggests first on this computer: the first run and the Models page both ask here.
//
// A recipe that needs more GPU memory and still fits was measured for a card like this one: Tess on 32 GB, the smaller
// Tess on 24 and 16 GB, Kate on 12 GB. So among the measured recipes that fit well, the one with the highest GPU
// requirement wins, then the higher RAM requirement, then the bigger file. Downloads of 60 GB and more (the big
// mixture-of-experts models with experts in RAM) are never the first suggestion: they are for people who look for them.
// Without a measured recipe that fits (no NVIDIA card, a small laptop) the smallest model that fits is suggested, so a
// first try works everywhere. Until 12 Dec 2026 the first run always offered the smallest model, Llama 3.2 1B even on a
// 32 GB card.
const FIRST_DOWNLOAD_MAX = 60e9;

const need = (r, k) => r.fit?.detail?.[k] || 0;

// A recipe offered on request only (`on_request`, Tess v2's 16 GB quality recipe) is never the
// suggestion: it stays in the list with the verdict its `[requires] ram_gib` gives (tui/pick.rs does the same).
export function recommended(recipes) {
  const fits = (recipes || []).filter((r) => r.fit?.verdict === "good" && !r.on_request);
  const measured = fits.filter((r) => r.fit?.kind === "recipe" && (r.size || 0) < FIRST_DOWNLOAD_MAX);
  if (measured.length) {
    return [...measured].sort((a, b) => need(b, "vram_gib") - need(a, "vram_gib") || need(b, "ram_gib") - need(a, "ram_gib")
      || (b.size || 0) - (a.size || 0))[0];
  }
  return [...fits].sort((a, b) => (a.size || 0) - (b.size || 0))[0] || null;
}

// The measured speed to show for a recipe on this machine (the recipe's `[[measured]]`, docs/RECIPES.md): the entry
// whose GPU range holds the largest NVIDIA card and whose RAM minimum the machine has, the fastest if several do.
// `here` says whether it holds on this machine; otherwise the fastest entry is returned with here = false, so the page
// can name the card size it was measured on instead of promising it here. Null: the recipe brings no measurement.
export function speedFor(recipe, system) {
  const list = recipe?.measured || [];
  if (!list.length) return null;
  const gib = (b) => (b || 0) / 2 ** 30;
  const gpu = Math.max(0, ...((system?.gpus || []).filter((g) => g.vendor === "nvidia").map((g) => gib(g.memory_total))));
  const ram = gib(system?.memory?.total);
  const holds = (m) => gpu > 0 && gpu >= (m.gpu_gib || 0) && (!m.gpu_gib_max || gpu < m.gpu_gib_max) && ram >= (m.ram_gib || 0);
  const fastest = (xs) => [...xs].sort((a, b) => b.tok_s - a.tok_s)[0];
  const here = list.filter(holds);
  return here.length ? { ...fastest(here), here: true } : { ...fastest(list), here: false };
}

// The card size an entry was measured on, as people name cards: a closed range is the usual size above its lower end
// (15–20 GiB: "16 GB"), an open one from 30 GiB is the 32 GB card it was measured on, any other open one "20+ GB".
export function cardSize(m) {
  const sizes = [8, 12, 16, 24, 32, 48, 80, 96];
  const lo = m.gpu_gib || 0;
  const up = sizes.find((s) => s >= lo + 0.5) || Math.round(lo);
  if (m.gpu_gib_max || lo >= 30) return `${up} GB`;
  return `${Math.round(lo)}+ GB`;
}

// the smallest model that fits, to try FLE Link first (a quick download); null when it is the recommended one anyway
export function smallest(recipes, besides) {
  const s = (recipes || []).filter((r) => r.fit?.verdict === "good").sort((a, b) => (a.size || 0) - (b.size || 0))[0] || null;
  return s && s.id !== besides?.id ? s : null;
}
