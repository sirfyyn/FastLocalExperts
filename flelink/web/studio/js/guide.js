// FLE Link speaks for itself while no model runs (decision 2239, Max 16 Dec 2026: "es soll sich ohne modell dennoch nach
// ki anfühlen"). The chat is never empty: FLE Link greets as a message that builds up like an answer, says what it sees on
// this computer, and offers the model that fits as a button in the message. One can type right away: questions about the
// set-up are answered here, without a model; any other question is kept and answered by the model as soon as it runs.
//
// Everything here is local and rule-based: no model, no network. The texts are in the eight languages of the Studio
// (the message area is not walked by i18n.js, so each sentence comes from the table below in the chosen language).
import { language } from "./i18n.js";
import { speedFor } from "./pick.js";
import { fmt } from "./ui.js";

const T = {
  en: {
    hello: (machine) => `Hello! I'm FLE Link. I've had a look at your computer: ${machine}.`,
    best: (name, speed, size, time) => `The best fit here is **${name}**${speed}. It brings ${size}, about ${time} at 100 Mbit/s.`,
    speed: (tok) => `, ${tok} tok/s measured on a card this size`,
    have: (name) => `You already have **${name}**. Shall I load it?`,
    nothing: "No model in the catalog fits this computer yet. A smaller GGUF may: the Models page lists every one with its verdict.",
    typeAway: "You can type right away: questions about the set-up I answer myself, and anything else I keep until the model is there.",
    load: (name, size) => `Load ${name} · ${size}`,
    loadHave: (name) => `Load ${name}`,
    small: (name, size) => `First try ${name} · ${size}`,
    other: "Other ways: models you already have, a server that runs",
    keep: (name) => `Good question. I'll keep it, and as soon as **${name}** is loaded it answers here.`,
    keepAsk: (name) => `I'll keep your question. Shall I load **${name}** for it?`,
    loading: (name) => `I'm loading **${name}**. Your question is next once it runs.`,
    dl: (name, pct, left) => `Downloading **${name}**: ${pct}${left ? ` · about ${left} left` : ""}`,
    mem: (name, pct) => `Loading **${name}** into memory${pct ? `: ${pct}` : " …"}`,
    ready: (name) => `**${name}** is ready. Here is the answer to your question:`,
    readyFree: (name) => `**${name}** is ready. Ask me anything.`,
    help: "I set up a model on this computer: I pick one that fits, download it, start the engine and show what it does. Ask me which model fits or how long it takes, or just ask your real question: I keep it until the model is there.",
    howLong: (time) => `At 100 Mbit/s about ${time}; the download continues where it stopped if you close FLE Link.`,
    stopped: (err) => `The engine stopped${err ? `: ${err}` : ""}. The Engine page has its log.`,
    noGpu: (ram) => `${ram} RAM, no separate GPU (the model runs on the processor)`,
    gpus: (list, ram) => `${list}, ${ram} RAM`,
  },
  de: {
    hello: (machine) => `Hallo! Ich bin FLE Link. Ich habe mir deinen Rechner angesehen: ${machine}.`,
    best: (name, speed, size, time) => `Am besten passt hier **${name}**${speed}. Es bringt ${size} mit, bei 100 Mbit/s rund ${time}.`,
    speed: (tok) => `, ${tok} tok/s auf einer Karte dieser Größe gemessen`,
    have: (name) => `Du hast schon **${name}**. Soll ich es laden?`,
    nothing: "Für diesen Rechner passt noch kein Modell aus dem Katalog. Eine kleinere GGUF-Datei vielleicht: Die Seite Modelle nennt für jedes das Urteil.",
    typeAway: "Du kannst gleich losschreiben: Fragen zur Einrichtung beantworte ich selbst, alles andere merke ich mir, bis das Modell da ist.",
    load: (name, size) => `${name} laden · ${size}`,
    loadHave: (name) => `${name} laden`,
    small: (name, size) => `Erst ${name} ausprobieren · ${size}`,
    other: "Andere Wege: Modelle, die schon da sind, ein laufender Server",
    keep: (name) => `Gute Frage. Ich merke sie mir, und sobald **${name}** geladen ist, antwortet es hier.`,
    keepAsk: (name) => `Ich merke mir deine Frage. Soll ich **${name}** dafür laden?`,
    loading: (name) => `Ich lade **${name}**. Deine Frage kommt dran, sobald es läuft.`,
    dl: (name, pct, left) => `Lade **${name}** herunter: ${pct}${left ? ` · noch etwa ${left}` : ""}`,
    mem: (name, pct) => `Lade **${name}** in den Speicher${pct ? `: ${pct}` : " …"}`,
    ready: (name) => `**${name}** ist bereit. Hier ist die Antwort auf deine Frage:`,
    readyFree: (name) => `**${name}** ist bereit. Frag mich, was du willst.`,
    help: "Ich richte ein Modell auf diesem Rechner ein: Ich suche eins, das passt, lade es herunter, starte die Engine und zeige, was sie tut. Frag mich, welches Modell passt oder wie lange es dauert, oder stell gleich deine eigentliche Frage: Ich merke sie mir, bis das Modell da ist.",
    howLong: (time) => `Bei 100 Mbit/s rund ${time}; schließt du FLE Link, geht der Download dort weiter, wo er stand.`,
    stopped: (err) => `Die Engine ist stehen geblieben${err ? `: ${err}` : ""}. Die Engine-Seite zeigt das Log.`,
    noGpu: (ram) => `${ram} RAM, keine eigene GPU (das Modell rechnet auf dem Prozessor)`,
    gpus: (list, ram) => `${list}, ${ram} RAM`,
  },
  es: {
    hello: (machine) => `¡Hola! Soy FLE Link. He mirado tu ordenador: ${machine}.`,
    best: (name, speed, size, time) => `Lo que mejor encaja aquí es **${name}**${speed}. Trae ${size}, unos ${time} a 100 Mbit/s.`,
    speed: (tok) => `, ${tok} tok/s medidos en una tarjeta de este tamaño`,
    have: (name) => `Ya tienes **${name}**. ¿Lo cargo?`,
    nothing: "Todavía ningún modelo del catálogo cabe en este ordenador. Quizá un GGUF más pequeño: la página Modelos da el veredicto de cada uno.",
    typeAway: "Puedes escribir ya: las preguntas sobre la instalación las respondo yo, y lo demás lo guardo hasta que el modelo esté listo.",
    load: (name, size) => `Cargar ${name} · ${size}`,
    loadHave: (name) => `Cargar ${name}`,
    small: (name, size) => `Probar antes ${name} · ${size}`,
    other: "Otros caminos: modelos que ya tienes, un servidor en marcha",
    keep: (name) => `Buena pregunta. La guardo, y en cuanto **${name}** esté cargado, responde aquí.`,
    keepAsk: (name) => `Guardo tu pregunta. ¿Cargo **${name}** para ella?`,
    loading: (name) => `Estoy cargando **${name}**. Tu pregunta va en cuanto funcione.`,
    dl: (name, pct, left) => `Descargando **${name}**: ${pct}${left ? ` · faltan unos ${left}` : ""}`,
    mem: (name, pct) => `Cargando **${name}** en memoria${pct ? `: ${pct}` : " …"}`,
    ready: (name) => `**${name}** está listo. Aquí está la respuesta a tu pregunta:`,
    readyFree: (name) => `**${name}** está listo. Pregúntame lo que quieras.`,
    help: "Instalo un modelo en este ordenador: elijo uno que quepa, lo descargo, arranco el motor y muestro lo que hace. Pregúntame qué modelo encaja o cuánto tarda, o haz ya tu pregunta de verdad: la guardo hasta que el modelo esté listo.",
    howLong: (time) => `A 100 Mbit/s unos ${time}; si cierras FLE Link, la descarga sigue donde se quedó.`,
    stopped: (err) => `El motor se detuvo${err ? `: ${err}` : ""}. La página Motor tiene su registro.`,
    noGpu: (ram) => `${ram} de RAM, sin GPU propia (el modelo calcula en el procesador)`,
    gpus: (list, ram) => `${list}, ${ram} de RAM`,
  },
  fr: {
    hello: (machine) => `Bonjour ! Je suis FLE Link. J’ai regardé ton ordinateur : ${machine}.`,
    best: (name, speed, size, time) => `Ce qui convient le mieux ici, c’est **${name}**${speed}. Il pèse ${size}, environ ${time} à 100 Mbit/s.`,
    speed: (tok) => `, ${tok} tok/s mesurés sur une carte de cette taille`,
    have: (name) => `Tu as déjà **${name}**. Je le charge ?`,
    nothing: "Aucun modèle du catalogue ne tient encore sur cet ordinateur. Un GGUF plus petit peut-être : la page Modèles donne le verdict de chacun.",
    typeAway: "Tu peux écrire tout de suite : je réponds moi-même aux questions sur l’installation, et je garde le reste jusqu’à ce que le modèle soit là.",
    load: (name, size) => `Charger ${name} · ${size}`,
    loadHave: (name) => `Charger ${name}`,
    small: (name, size) => `Essayer d’abord ${name} · ${size}`,
    other: "Autres façons : des modèles déjà présents, un serveur qui tourne",
    keep: (name) => `Bonne question. Je la garde, et dès que **${name}** est chargé, il répond ici.`,
    keepAsk: (name) => `Je garde ta question. Je charge **${name}** pour elle ?`,
    loading: (name) => `Je charge **${name}**. Ta question passe dès qu’il tourne.`,
    dl: (name, pct, left) => `Téléchargement de **${name}** : ${pct}${left ? ` · encore environ ${left}` : ""}`,
    mem: (name, pct) => `Chargement de **${name}** en mémoire${pct ? ` : ${pct}` : " …"}`,
    ready: (name) => `**${name}** est prêt. Voici la réponse à ta question :`,
    readyFree: (name) => `**${name}** est prêt. Demande-moi ce que tu veux.`,
    help: "J’installe un modèle sur cet ordinateur : j’en choisis un qui tient, je le télécharge, je démarre le moteur et je montre ce qu’il fait. Demande-moi quel modèle convient ou combien de temps ça prend, ou pose directement ta vraie question : je la garde jusqu’à ce que le modèle soit là.",
    howLong: (time) => `À 100 Mbit/s environ ${time} ; si tu fermes FLE Link, le téléchargement reprend là où il s’est arrêté.`,
    stopped: (err) => `Le moteur s’est arrêté${err ? ` : ${err}` : ""}. La page Moteur a son journal.`,
    noGpu: (ram) => `${ram} de RAM, pas de GPU dédié (le modèle tourne sur le processeur)`,
    gpus: (list, ram) => `${list}, ${ram} de RAM`,
  },
  ja: {
    hello: (machine) => `こんにちは、FLE Link です。このコンピューターを確認しました：${machine}。`,
    best: (name, speed, size, time) => `ここに一番合うのは **${name}** です${speed}。サイズは ${size}、100 Mbit/s で約 ${time} かかります。`,
    speed: (tok) => `（同じサイズのカードで ${tok} tok/s を計測）`,
    have: (name) => `**${name}** はもうあります。読み込みましょうか？`,
    nothing: "このコンピューターに合うカタログのモデルはまだありません。もっと小さい GGUF なら合うかもしれません。モデルページで判定を確認できます。",
    typeAway: "すぐに入力できます。セットアップの質問には私が答え、それ以外はモデルが準備できるまで預かります。",
    load: (name, size) => `${name} を読み込む · ${size}`,
    loadHave: (name) => `${name} を読み込む`,
    small: (name, size) => `まず ${name} を試す · ${size}`,
    other: "ほかの方法：手元のモデル、動いているサーバー",
    keep: (name) => `いい質問です。預かっておき、**${name}** が読み込まれたらここで答えます。`,
    keepAsk: (name) => `質問を預かりました。そのために **${name}** を読み込みましょうか？`,
    loading: (name) => `**${name}** を読み込んでいます。動き出したら、あなたの質問に答えます。`,
    dl: (name, pct, left) => `**${name}** をダウンロード中：${pct}${left ? ` · 残り約 ${left}` : ""}`,
    mem: (name, pct) => `**${name}** をメモリに読み込み中${pct ? `：${pct}` : " …"}`,
    ready: (name) => `**${name}** の準備ができました。質問への答えはこちらです：`,
    readyFree: (name) => `**${name}** の準備ができました。何でも聞いてください。`,
    help: "このコンピューターにモデルをセットアップします。合うモデルを選び、ダウンロードし、エンジンを起動して、その動きを見せます。どのモデルが合うか、どれくらいかかるかを聞くか、そのまま本当の質問をどうぞ。モデルが来るまで預かります。",
    howLong: (time) => `100 Mbit/s で約 ${time}。FLE Link を閉じても、ダウンロードは止まったところから続きます。`,
    stopped: (err) => `エンジンが停止しました${err ? `：${err}` : ""}。エンジンページにログがあります。`,
    noGpu: (ram) => `RAM ${ram}、専用 GPU なし（モデルはプロセッサーで動きます）`,
    gpus: (list, ram) => `${list}、RAM ${ram}`,
  },
  ko: {
    hello: (machine) => `안녕하세요! FLE Link입니다. 이 컴퓨터를 살펴봤어요: ${machine}.`,
    best: (name, speed, size, time) => `여기에 가장 잘 맞는 것은 **${name}**입니다${speed}. 크기는 ${size}, 100 Mbit/s로 약 ${time} 걸립니다.`,
    speed: (tok) => ` (같은 크기의 카드에서 ${tok} tok/s 측정)`,
    have: (name) => `**${name}**이(가) 이미 있어요. 불러올까요?`,
    nothing: "이 컴퓨터에 맞는 카탈로그 모델이 아직 없어요. 더 작은 GGUF라면 맞을 수도 있어요. 모델 페이지에서 각각의 판정을 볼 수 있어요.",
    typeAway: "바로 입력해도 돼요. 설정에 관한 질문은 제가 답하고, 나머지는 모델이 준비될 때까지 보관할게요.",
    load: (name, size) => `${name} 불러오기 · ${size}`,
    loadHave: (name) => `${name} 불러오기`,
    small: (name, size) => `먼저 ${name} 써 보기 · ${size}`,
    other: "다른 방법: 이미 있는 모델, 실행 중인 서버",
    keep: (name) => `좋은 질문이에요. 보관해 두었다가 **${name}**이(가) 로드되면 여기서 답할게요.`,
    keepAsk: (name) => `질문을 보관했어요. 이를 위해 **${name}**을(를) 불러올까요?`,
    loading: (name) => `**${name}**을(를) 불러오는 중이에요. 실행되면 바로 질문에 답할게요.`,
    dl: (name, pct, left) => `**${name}** 다운로드 중: ${pct}${left ? ` · 약 ${left} 남음` : ""}`,
    mem: (name, pct) => `**${name}**을(를) 메모리에 불러오는 중${pct ? `: ${pct}` : " …"}`,
    ready: (name) => `**${name}** 준비 완료. 질문에 대한 답은 다음과 같아요:`,
    readyFree: (name) => `**${name}** 준비 완료. 무엇이든 물어보세요.`,
    help: "이 컴퓨터에 모델을 설정해 드려요: 맞는 모델을 고르고, 다운로드하고, 엔진을 시작하고, 엔진이 하는 일을 보여 줘요. 어떤 모델이 맞는지, 얼마나 걸리는지 묻거나, 바로 진짜 질문을 하세요. 모델이 올 때까지 보관할게요.",
    howLong: (time) => `100 Mbit/s로 약 ${time}. FLE Link를 닫아도 다운로드는 멈춘 곳에서 이어집니다.`,
    stopped: (err) => `엔진이 멈췄어요${err ? `: ${err}` : ""}. 엔진 페이지에 로그가 있어요.`,
    noGpu: (ram) => `RAM ${ram}, 별도 GPU 없음 (모델은 프로세서에서 실행)`,
    gpus: (list, ram) => `${list}, RAM ${ram}`,
  },
  ru: {
    hello: (machine) => `Привет! Я FLE Link. Я посмотрел на твой компьютер: ${machine}.`,
    best: (name, speed, size, time) => `Лучше всего здесь подходит **${name}**${speed}. Это ${size}, около ${time} при 100 Мбит/с.`,
    speed: (tok) => `, ${tok} ток/с на карте такого размера`,
    have: (name) => `У тебя уже есть **${name}**. Загрузить?`,
    nothing: "Пока ни одна модель из каталога не подходит этому компьютеру. Может подойти GGUF поменьше: на странице «Модели» есть вердикт для каждой.",
    typeAway: "Можно писать сразу: на вопросы об установке я отвечу сам, а остальное сохраню, пока модель не будет готова.",
    load: (name, size) => `Загрузить ${name} · ${size}`,
    loadHave: (name) => `Загрузить ${name}`,
    small: (name, size) => `Сначала попробовать ${name} · ${size}`,
    other: "Другие пути: модели, которые уже есть, работающий сервер",
    keep: (name) => `Хороший вопрос. Я его сохраню, и как только **${name}** загрузится, он ответит здесь.`,
    keepAsk: (name) => `Я сохранил твой вопрос. Загрузить для него **${name}**?`,
    loading: (name) => `Я загружаю **${name}**. Твой вопрос будет первым, как только модель заработает.`,
    dl: (name, pct, left) => `Скачиваю **${name}**: ${pct}${left ? ` · осталось около ${left}` : ""}`,
    mem: (name, pct) => `Загружаю **${name}** в память${pct ? `: ${pct}` : " …"}`,
    ready: (name) => `**${name}** готов. Вот ответ на твой вопрос:`,
    readyFree: (name) => `**${name}** готов. Спрашивай что угодно.`,
    help: "Я устанавливаю модель на этот компьютер: выбираю подходящую, скачиваю её, запускаю движок и показываю, что он делает. Спроси, какая модель подходит или сколько это займёт, или сразу задай свой настоящий вопрос: я сохраню его, пока модель не будет готова.",
    howLong: (time) => `При 100 Мбит/с около ${time}; если закрыть FLE Link, загрузка продолжится с того же места.`,
    stopped: (err) => `Движок остановился${err ? `: ${err}` : ""}. На странице «Движок» есть его журнал.`,
    noGpu: (ram) => `${ram} RAM, без отдельной GPU (модель считает на процессоре)`,
    gpus: (list, ram) => `${list}, ${ram} RAM`,
  },
  zh: {
    hello: (machine) => `你好！我是 FLE Link。我看了一下你的电脑：${machine}。`,
    best: (name, speed, size, time) => `这里最合适的是 **${name}**${speed}。大小为 ${size}，按 100 Mbit/s 约需 ${time}。`,
    speed: (tok) => `（在同样大小的显卡上测得 ${tok} tok/s）`,
    have: (name) => `你已经有 **${name}** 了。要我加载它吗？`,
    nothing: "目前目录里还没有适合这台电脑的模型。也许更小的 GGUF 可以：模型页面会给出每个模型的判定。",
    typeAway: "现在就可以输入：关于设置的问题我来回答，其他问题我先记下，等模型就绪后再回答。",
    load: (name, size) => `加载 ${name} · ${size}`,
    loadHave: (name) => `加载 ${name}`,
    small: (name, size) => `先试试 ${name} · ${size}`,
    other: "其他方式：已有的模型、正在运行的服务器",
    keep: (name) => `好问题。我先记下，等 **${name}** 加载完成就在这里回答。`,
    keepAsk: (name) => `我记下了你的问题。要为它加载 **${name}** 吗？`,
    loading: (name) => `正在加载 **${name}**。它一运行就回答你的问题。`,
    dl: (name, pct, left) => `正在下载 **${name}**：${pct}${left ? ` · 还需约 ${left}` : ""}`,
    mem: (name, pct) => `正在把 **${name}** 载入内存${pct ? `：${pct}` : " …"}`,
    ready: (name) => `**${name}** 已就绪。这是你问题的答案：`,
    readyFree: (name) => `**${name}** 已就绪。想问什么都可以。`,
    help: "我会在这台电脑上设置一个模型：挑选合适的模型、下载、启动引擎，并展示它在做什么。你可以问我哪个模型合适、需要多久，或者直接提出你真正的问题：我会先记下，等模型就绪。",
    howLong: (time) => `按 100 Mbit/s 约 ${time}；关闭 FLE Link 后，下载会从中断处继续。`,
    stopped: (err) => `引擎已停止${err ? `：${err}` : ""}。引擎页面有它的日志。`,
    noGpu: (ram) => `${ram} 内存，没有独立 GPU（模型在处理器上运行）`,
    gpus: (list, ram) => `${list}，${ram} 内存`,
  },
};

export function g() {
  return T[language()] || T.en;
}

const GB = (b) => fmt.bytes(b);
const pct = (x) => `${Math.round((x || 0) * 100)} %`;
// minutes at 100 Mbit/s, as on flelink.run and in `flelink run`
export function downloadTime(bytes) {
  const min = Math.max(1, Math.ceil((bytes * 8) / 1e8 / 60));
  return min >= 90 ? `${(min / 60).toLocaleString(undefined, { maximumFractionDigits: 1 })} h` : `${min} min`;
}

// "RTX PRO 4500 Blackwell (32 GB) and RTX PRO 2000 Blackwell (16 GB), 121 GB RAM"
export function machineLine(system) {
  const t = g();
  const ram = system?.memory?.total ? `${Math.round(system.memory.total / 2 ** 30)} GB` : "?";
  const gpus = (system?.gpus || []).filter((x) => x.memory_total > 0 || x.unified);
  if (!gpus.length) return t.noGpu(ram);
  const short = (n) => String(n || "GPU").replace(/^NVIDIA (GeForce )?/, "");
  const list = gpus.map((x) => (x.unified ? short(x.name) : `${short(x.name)} (${Math.round(x.memory_total / 2 ** 30)} GB)`)).join(" + ");
  return t.gpus(list, ram);
}

// The greeting: what this computer is, the recipe that fits best and what it costs. `best` and `have` come from the chat
// page (pick.js recommended, the library); markdown, rendered like an answer.
export function greeting(system, best, have) {
  const t = g();
  const lines = [t.hello(machineLine(system))];
  lines.push(have ? t.have(have.name) : bestText(system, best));
  lines.push(t.typeAway);
  return lines.join("\n\n");
}

// "The best fit here is Tess …, 239.5 tok/s …. It brings 68.5 GB, about 1.5 h at 100 Mbit/s."
export function bestText(system, best) {
  const t = g();
  if (!best) return t.nothing;
  const s = speedFor(best, system);
  const speed = s && s.here ? t.speed(Number(s.tok_s).toLocaleString(undefined, { maximumFractionDigits: 1 })) : "";
  const bytes = best.download || best.size || 0;
  return t.best(best.name || best.title, speed, GB(bytes), downloadTime(bytes));
}

// What a typed line means while no model runs. "load" starts the recommended model, "which"/"howLong"/"help" are
// answered here; everything else is a question for the model ("keep"). German and English words, the rest by the button.
export function intent(text) {
  const s = text.trim().toLowerCase();
  if (/^(ja|yes|ok|okay|klar|gern|los|lade\b|laden|load|download|start|starte|sí|si|oui|да|好|はい|네)\b/.test(s) && s.length < 40) return "load";
  if (/(welch\w* modell|which model|was passt|what fits|empfiehl|recommend)/.test(s)) return "which";
  if (/(wie lang|how long|dauert|takes|wann fertig|when.*ready)/.test(s)) return "howLong";
  if (/^(hilfe|help|\?|was kannst du|what can you)/.test(s)) return "help";
  return "keep";
}

// The live line under the guide while a download or a load runs, or null.
export function progressLine(downloads, engine, name) {
  const t = g();
  const job = (downloads || []).find((d) => ["queued", "running", "downloading", "verifying"].includes(d.state) || (d.state && !["done", "failed", "cancelled"].includes(d.state)));
  if (job) {
    const left = job.speed > 0 && job.bytes_total > job.bytes_done ? fmt.dur((job.bytes_total - job.bytes_done) / job.speed) : "";
    return { text: t.dl(job.title || name || "", pct(job.progress), left), progress: job.progress || 0 };
  }
  if (engine?.state === "starting") {
    const p = engine.load?.progress || 0;
    return { text: t.mem(engine.model?.name || name || "", p ? pct(p) : ""), progress: p };
  }
  return null;
}
