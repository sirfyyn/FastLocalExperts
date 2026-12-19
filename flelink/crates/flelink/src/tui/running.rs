//! Screen 4, Running: the chat on the left, a narrow live column on the right (state, decode big with its history,
//! draft, prefill, context, GPU memory, API address). The numbers come from the engine's `/metrics` and `/slots`, read
//! about twice a second by a thread of their own (`poll`), with the same parsing as the web page's cockpit
//! (`flelink_api::live`).
//!
//! A real engine adds to `tokens_predicted_total` only when an answer ends (FLE v1.2 and v1.5 alike, seen 13 Dec 2026), and the
//! dense line reports neither KV cells nor device memory. So while an answer is written the speed is the busy slot's
//! `n_decoded` over the wall clock, the context is that slot's tokens against its `n_ctx`, and the GPU memory comes from one
//! long-lived `nvidia-smi -l 2` (as in the web page). The counters still give the exact number once the answer is done.
use super::draw::{
    self, bold, fg, pad, CYAN, DIM, DRAFT, FAINT, FG, G, LINE, METER, PINK, PINK_DIM, RED, WHITE,
};
use super::{App, Msg};
use serde_json::{Map, Value};
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::Sender;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum Phase {
    #[default]
    Unknown,
    Idle,
    Reading,
    Writing,
}

/// One reading of the engine.
pub struct Sample {
    counters: HashMap<String, f64>,
    detail: Map<String, Value>,
    phase: Option<Phase>,
    slot: Option<SlotNow>,
    at: Instant,
    /// `nvidia-smi` readings, only when the engine does not report its device memory
    gpus: Vec<Value>,
}

/// The slot `/slots` shows: the busy one, else the first.
#[derive(Debug, Clone, PartialEq)]
pub struct SlotNow {
    busy: bool,
    task: i64,
    decoded: f64,
    /// prompt plus reply in tokens, and the slot's context
    used: Option<f64>,
    n_ctx: Option<f64>,
}

#[derive(Default)]
pub struct Live {
    prev: Option<HashMap<String, f64>>,
    pub phase: Phase,
    dec_now: f64,
    hist: VecDeque<f64>,
    /// decode of the last answer: the mean while it was written, or what the chat measured
    pub last_reply: Option<f64>,
    writing: Vec<f64>,
    prefill: Option<f64>,
    /// tokens per step with the draft, and the acceptance per draft position
    tok_step: Option<f64>,
    /// the share of drafted tokens accepted since the start, when the engine counts them
    accept: Option<f64>,
    pos: Vec<f64>,
    kv: Option<(f64, f64)>,
    gpu: Option<(String, f64, f64)>,
    /// the busy slot at the last reading: task, decoded tokens, time
    prev_slot: Option<(i64, f64, Instant)>,
}

/// The model name a server reports (`/v1/models`), else its alias in `/props`, else "model".
pub fn model_name(base: &str) -> String {
    if let Some(m) = flelink_core::connect::model_at(base) {
        return m;
    }
    reqwest::blocking::Client::builder()
        .timeout(Duration::from_millis(1500))
        .default_headers(flelink_core::server::auth_headers_for(base))
        .build()
        .ok()
        .and_then(|c| c.get(format!("{base}/props")).send().ok())
        .and_then(|r| r.json::<Value>().ok())
        .and_then(|v| v["model_alias"].as_str().map(String::from))
        .unwrap_or_else(|| "model".into())
}

/// Read `/metrics` and `/slots` about twice a second until `gen` moves on from `my`. `n_nvidia` NVIDIA GPUs: when the engine
/// does not report device memory, one `nvidia-smi -l 2` runs while this reader does (it ends with it).
pub fn poll(base: &str, gen: &AtomicU64, my: u64, tx: &Sender<Msg>, n_nvidia: usize) {
    let Ok(c) = reqwest::blocking::Client::builder()
        .timeout(Duration::from_millis(1500))
        .default_headers(flelink_core::server::auth_headers_for(base))
        .build()
    else {
        return;
    };
    let (mut smi, mut tried) = (None::<flelink_api::system::GpuStream>, false);
    while gen.load(Ordering::SeqCst) == my {
        let text = c
            .get(format!("{base}/metrics"))
            .send()
            .ok()
            .filter(|r| r.status().is_success())
            .and_then(|r| r.text().ok());
        let slots = c
            .get(format!("{base}/slots"))
            .send()
            .ok()
            .filter(|r| r.status().is_success())
            .and_then(|r| r.json::<Value>().ok());
        let at = Instant::now();
        if let Some(t) = text {
            let detail = flelink_api::live::fle_detail(&t);
            if !tried && !detail.contains_key("devices") {
                tried = true;
                smi = flelink_api::system::GpuStream::start(n_nvidia, 2);
            }
            let s = Sample {
                counters: flelink_api::live::parse_prometheus(&t),
                detail,
                phase: slots.as_ref().and_then(slot_phase),
                slot: slots.as_ref().and_then(slot_now),
                at,
                gpus: smi.as_ref().map(|s| s.latest()).unwrap_or_default(),
            };
            if gen.load(Ordering::SeqCst) != my || tx.send(Msg::Live(s)).is_err() {
                return;
            }
        }
        std::thread::sleep(Duration::from_millis(500));
    }
}

/// Reading or writing, from the busy slot of `/slots`.
fn slot_phase(v: &Value) -> Option<Phase> {
    let slots = v.as_array()?;
    let busy = slots.iter().find(|s| s["is_processing"] == true);
    Some(match busy {
        None => Phase::Idle,
        Some(s) => {
            let decoded = s["next_token"]
                .get(0)
                .and_then(|t| t["n_decoded"].as_f64())
                .unwrap_or(0.0);
            if decoded > 0.0 {
                Phase::Writing
            } else {
                Phase::Reading
            }
        }
    })
}

/// The busy slot (else the first): its task, decoded tokens and how full its context is.
fn slot_now(v: &Value) -> Option<SlotNow> {
    let slots = v.as_array()?;
    let s = slots
        .iter()
        .find(|s| s["is_processing"] == true)
        .or_else(|| slots.first())?;
    let n = |k: &str| s.get(k).and_then(Value::as_f64);
    let decoded = s["next_token"]
        .get(0)
        .and_then(|t| t["n_decoded"].as_f64())
        .unwrap_or(0.0);
    let prompt = match (n("n_prompt_tokens_processed"), n("n_prompt_tokens_cache")) {
        (Some(p), c) => Some(p + c.unwrap_or(0.0)),
        _ => n("n_prompt_tokens"),
    };
    Some(SlotNow {
        busy: s["is_processing"] == true,
        task: s["id_task"].as_i64().unwrap_or(-1),
        decoded,
        used: prompt.map(|p| p + decoded),
        n_ctx: n("n_ctx").filter(|c| *c > 0.0),
    })
}

/// The GPU the engine most likely uses: the first one `CUDA_VISIBLE_DEVICES` names, else the one with the most memory in use.
fn pick_gpu(gpus: &[Value], wanted: Option<i64>) -> Option<(String, f64, f64)> {
    let g = wanted
        .and_then(|i| gpus.iter().find(|g| g["index"].as_i64() == Some(i)))
        .or_else(|| {
            gpus.iter().max_by(|a, b| {
                let u = |g: &Value| g["memory_used"].as_f64().unwrap_or(0.0);
                u(a).total_cmp(&u(b))
            })
        })?;
    let name = g["name"]
        .as_str()
        .unwrap_or("GPU")
        .replace("NVIDIA ", "")
        .replace("GeForce ", "");
    Some((
        name,
        g["memory_used"].as_f64().unwrap_or(0.0),
        g["memory_total"].as_f64().unwrap_or(0.0),
    ))
}

impl Live {
    pub fn update(&mut self, s: Sample) {
        let rates = flelink_api::live::rates(self.prev.as_ref(), &s.counters);
        let g = |m: &HashMap<String, f64>, k: &str| {
            m.get(&format!("llamacpp:{k}")).copied().unwrap_or(0.0)
        };
        let busy = rates.get("busy") == Some(&Value::Bool(true));
        let counted = rates.get("decode").and_then(Value::as_f64);
        let phase = s.phase.unwrap_or(match (busy, counted) {
            (false, _) => Phase::Idle,
            (true, Some(_)) => Phase::Writing,
            (true, None) => Phase::Reading,
        });
        // the busy slot's new tokens over the wall clock: the only live speed of an engine that counts at the end
        let by_slot = match (&s.slot, self.prev_slot) {
            (Some(n), Some((task, dec, at))) if n.busy && n.task == task && n.decoded > dec => {
                let dt = s.at.duration_since(at).as_secs_f64();
                (dt > 0.05).then(|| (n.decoded - dec) / dt)
            }
            _ => None,
        };
        self.prev_slot = s
            .slot
            .as_ref()
            .filter(|n| n.busy)
            .map(|n| (n.task, n.decoded, s.at));
        if phase == Phase::Writing {
            if let Some(d) = counted.or(by_slot) {
                self.dec_now = d;
            }
            if self.dec_now > 0.0 {
                self.writing.push(self.dec_now);
            }
        } else {
            if self.phase == Phase::Writing && !self.writing.is_empty() {
                self.last_reply =
                    Some(self.writing.iter().sum::<f64>() / self.writing.len() as f64);
            }
            self.writing.clear();
            self.dec_now = 0.0;
            // the engine's own number for the answer that just ended (its counters move once, at the end)
            if let Some(d) = counted {
                self.last_reply = Some(d);
            }
        }
        self.phase = phase;
        self.hist.push_back(if phase == Phase::Writing {
            self.dec_now
        } else {
            0.0
        });
        while self.hist.len() > 120 {
            self.hist.pop_front();
        }
        if let Some(p) = rates.get("prefill").and_then(Value::as_f64) {
            self.prefill = Some(p);
        }
        // tokens per step: one from the model plus the accepted draft tokens per draft
        if let Some(prev) = &self.prev {
            let drafts = g(&s.counters, "spec_decode_num_drafts_total")
                - g(prev, "spec_decode_num_drafts_total");
            let acc = g(&s.counters, "spec_decode_num_accepted_tokens_total")
                - g(prev, "spec_decode_num_accepted_tokens_total");
            if drafts > 0.0 && acc >= 0.0 {
                self.tok_step = Some(1.0 + acc / drafts);
            }
        }
        if let Some(a) = flelink_core::plan::acceptance(
            g(&s.counters, "spec_decode_num_draft_tokens_total"),
            g(&s.counters, "spec_decode_num_accepted_tokens_total"),
        ) {
            self.accept = Some(a);
        }
        let drafts_total = g(&s.counters, "spec_decode_num_drafts_total");
        if drafts_total > 0.0 {
            self.pos = s
                .detail
                .get("accept_pos")
                .and_then(Value::as_array)
                .map(|a| {
                    a.iter()
                        .filter_map(Value::as_f64)
                        .map(|v| v / drafts_total)
                        .collect()
                })
                .unwrap_or_default();
        }
        if let (Some(u), Some(t)) = (
            s.detail.get("kv_used").and_then(Value::as_f64),
            s.detail.get("kv_total").and_then(Value::as_f64),
        ) {
            self.kv = Some((u, t));
        } else if let Some((Some(u), Some(t))) = s.slot.as_ref().map(|n| (n.used, n.n_ctx)) {
            self.kv = Some((u, t));
        }
        self.gpu = s
            .detail
            .get("devices")
            .and_then(Value::as_array)
            .and_then(|d| {
                d.iter().find(|x| x["type"] == "gpu").map(|x| {
                    (
                        x["name"]
                            .as_str()
                            .unwrap_or("GPU")
                            .replace("CUDA", "GPU")
                            .replace("Vulkan", "GPU"),
                        x["used"].as_f64().unwrap_or(0.0),
                        x["total"].as_f64().unwrap_or(0.0),
                    )
                })
            })
            .or_else(|| {
                let wanted = std::env::var("CUDA_VISIBLE_DEVICES").ok().and_then(|v| {
                    v.split(',')
                        .next()
                        .and_then(|i| i.trim().parse::<i64>().ok())
                });
                pick_gpu(&s.gpus, wanted)
            })
            .or(self.gpu.take());
        self.prev = Some(s.counters);
    }

    fn state(&self) -> (&'static str, ratatui::style::Style) {
        match self.phase {
            Phase::Writing => ("writing a reply", bold(PINK)),
            Phase::Reading => ("reading the prompt", bold(CYAN)),
            Phase::Idle => ("idle", fg(DIM)),
            Phase::Unknown => ("no live numbers yet", fg(FAINT)),
        }
    }
}

impl App {
    pub(super) fn draw_chat(&mut self, g: &mut G) {
        let Some(r) = &self.ready else { return };
        let short = r.base.trim_start_matches("http://").to_string();
        // a model started from a recipe is called by the recipe's short name, not its id (13 Dec 2026)
        let model = self.shown_model();
        let owned = r.owned;
        let machine = self.machine_line.clone();
        draw::header(g, &format!("{model} · {short}"), &machine);
        let (w, h) = (g.w(), g.h());
        let side = w >= 90;
        let cw = if side { w - 40 } else { w };
        self.draw_turns(g, cw, h, &model);
        if side {
            for y in 2..h.saturating_sub(1) {
                g.put(cw, y, "│", fg(LINE));
            }
            self.draw_live(g, cw + 1, &short);
        }
        let right = if owned {
            format!("Ctrl+C quits and stops {model}")
        } else {
            format!("Ctrl+C closes · {model} keeps running")
        };
        draw::footer(
            g,
            &[
                ("Enter", "send"),
                ("Esc", "back"),
                ("Ctrl+O", "API"),
                ("Ctrl+E", "other model"),
                ("?", "help"),
            ],
            &right,
        );
    }

    fn draw_turns(&mut self, g: &mut G, cw: u16, h: u16, model: &str) {
        let tw = cw.saturating_sub(3) as usize;
        let mut lines: Vec<(String, ratatui::style::Style)> = vec![];
        // the quiet part after a name line ("· thought for 2.1 s"), by line number
        let mut tails: Vec<(usize, String)> = vec![];
        let n = self.turns.len();
        for (k, t) in self.turns.iter().enumerate() {
            if t.user {
                lines.push(("you".into(), bold(CYAN)));
            } else {
                if let Some(s) = t.thought {
                    tails.push((lines.len(), format!(" · thought for {s:.1} s")));
                }
                lines.push((model.to_string(), bold(WHITE)));
            }
            let last = k + 1 == n;
            if !t.user && t.text.is_empty() && last && self.busy {
                if self.reasoning.is_empty() {
                    lines.push(("…".into(), fg(DIM)));
                } else {
                    lines.push(("thinking …".into(), fg(DIM)));
                    let wr = draw::wrap(self.reasoning.trim(), tw);
                    for l in wr[wr.len().saturating_sub(3)..].iter() {
                        lines.push((l.clone(), fg(FAINT)));
                    }
                }
            }
            let mut wr = draw::wrap(t.text.trim_end(), tw);
            if t.text.is_empty() {
                wr.clear();
            }
            if !t.user && last && self.busy && !t.text.is_empty() {
                if let Some(l) = wr.last_mut() {
                    l.push('▌'); // the cursor of the answer that is being written
                }
            }
            for l in wr {
                lines.push((l, fg(FG)));
            }
            lines.push((String::new(), fg(FG)));
        }
        if let Some(e) = &self.err {
            for l in draw::wrap(e, tw) {
                lines.push((l, fg(RED)));
            }
        }
        if self.turns.is_empty() {
            lines.push(("Type a message and press Enter.".into(), fg(DIM)));
            lines.push((
                "The same model answers other apps through its API (Ctrl+O shows the address)."
                    .into(),
                fg(FAINT),
            ));
        }
        // the start command and the API, over the end of the chat (Ctrl+O)
        if self.show_cmd {
            if let Some(r) = &self.ready {
                lines.push((
                    format!("API  {}/v1  (OpenAI and Anthropic)", r.base),
                    fg(WHITE),
                ));
                // an engine on the network asks for a key: the one this start set, or for an engine found running,
                // the one FLE Link keeps in the data folder
                if let Some(k) = flelink_core::server::started_key().filter(|_| r.owned) {
                    lines.push((format!("Key  {k}  (Authorization: Bearer …)"), fg(WHITE)));
                } else if let Some(k) = flelink_core::server::api_key().filter(|_| !r.owned) {
                    lines.push((format!("Key  {k}  (if this server asks for one)"), fg(DIM)));
                }
                lines.push((
                    "`flelink connect` sets up Claude Code, Codex, OpenCode and pi for it.".into(),
                    fg(DIM),
                ));
                if !r.command.is_empty() {
                    lines.push(("Start command:".into(), fg(DIM)));
                    for l in draw::wrap(&r.command, tw) {
                        lines.push((l, fg(FAINT)));
                    }
                } else if !r.engine.is_empty() {
                    lines.push((format!("Engine: {}", r.engine), fg(FAINT)));
                }
            }
        }
        let room = h.saturating_sub(3 + 4) as usize;
        let max_scroll = lines.len().saturating_sub(room);
        self.chat_scroll = self.chat_scroll.min(max_scroll);
        let end = lines.len() - self.chat_scroll;
        let start = end.saturating_sub(room);
        for (k, (l, st)) in lines[start..end].iter().enumerate() {
            let y = 3 + k as u16;
            let xe = match l.strip_suffix('▌') {
                Some(stripped) => {
                    let xe = g.put(1, y, stripped, *st);
                    g.put(xe, y, "▌", fg(PINK))
                }
                None => g.put(1, y, l, *st),
            };
            if let Some((_, t)) = tails.iter().find(|(i, _)| *i == start + k) {
                g.put(xe, y, t, fg(FAINT));
            }
        }
        if self.chat_scroll > 0 {
            g.right(
                cw.saturating_sub(1),
                3,
                &format!("↑ {} more below", self.chat_scroll),
                fg(FAINT),
            );
        }
        // the line to type in
        let yi = h.saturating_sub(4);
        g.hline(0, yi, cw);
        g.put(1, yi + 1, "›", bold(PINK));
        if self.busy {
            g.put(3, yi + 1, "answering …", fg(DIM));
        } else {
            let shown: String = {
                let n = self.input.chars().count();
                let room = cw.saturating_sub(6) as usize;
                self.input.chars().skip(n.saturating_sub(room)).collect()
            };
            let x = g.put(3, yi + 1, &shown, fg(FG));
            g.put(x, yi + 1, "_", fg(DIM));
        }
    }

    fn draw_live(&mut self, g: &mut G, sx: u16, short: &str) {
        let l = &self.live;
        let (word, st) = l.state();
        g.put(sx + 1, 3, &format!("● {word}"), st);
        let writing = l.phase == Phase::Writing;
        let (num, label) = if writing {
            (Some(l.dec_now), "now")
        } else {
            (l.last_reply, "last reply")
        };
        let digits = num
            .filter(|v| *v >= 0.5)
            .map(|v| format!("{}", v.round() as i64));
        let bx = g.big(
            sx + 1,
            5,
            digits.as_deref().unwrap_or("-"),
            fg(if writing { PINK } else { FAINT }),
        );
        g.put(bx + 1, 5, "tok/s", bold(WHITE));
        g.put(bx + 1, 6, label, fg(DIM));
        let hist: Vec<f64> = l.hist.iter().copied().collect();
        let max = hist.iter().copied().fold(0.0, f64::max).max(1.0) * 1.1;
        g.cols(sx + 1, 9, (36, 3), &hist, max, fg(PINK_DIM));
        let row = |g: &mut G, y: u16, k: &str, v: &str| {
            g.put(sx + 1, y, &pad(k, 10), fg(DIM));
            g.put(sx + 11, y, v, fg(FG));
        };
        // which draft head runs (from the start command), and the share of its tokens the model accepted
        let head = self
            .ready
            .as_ref()
            .and_then(|r| {
                flelink_core::plan::drafter(&flelink_core::plan::split_command(&r.command))
            })
            .map_or("Draft", |d| d.short());
        let accept = l
            .accept
            .map(|a| format!(" · {:.0} % acc.", a * 100.0))
            .unwrap_or_default();
        match l.tok_step {
            Some(t) => {
                row(g, 13, head, &format!("{t:.1} tok / step{accept}"));
                let mut x = sx + 11;
                for (i, p) in l.pos.iter().take(4).enumerate() {
                    x = g.put(x, 14, &format!("{} ", i + 1), fg(FAINT));
                    g.meter(x, 14, 4, *p, DRAFT);
                    x += 5;
                }
            }
            None => row(g, 13, head, "–"),
        }
        row(
            g,
            15,
            "Prefill",
            &l.prefill
                .map(|p| format!("{} tok/s", draw::thousands(p)))
                .unwrap_or_else(|| "–".into()),
        );
        g.put(sx + 1, 17, &pad("Context", 10), fg(DIM));
        match l.kv {
            Some((u, t)) if t > 0.0 => {
                g.meter(sx + 11, 17, 14, u / t, METER);
                g.put(
                    sx + 26,
                    17,
                    &format!("{}/{}", draw::kfmt(u), draw::kfmt(t)),
                    fg(FG),
                );
            }
            _ => {
                g.put(sx + 11, 17, "–", fg(FG));
            }
        }
        match &l.gpu {
            Some((name, u, t)) if *t > 0.0 => {
                g.put(sx + 1, 18, &pad(name, 10), fg(DIM));
                g.meter(sx + 11, 18, 14, u / t, METER);
                g.put(
                    sx + 26,
                    18,
                    &format!("{:.1} GB", u / (1u64 << 30) as f64),
                    fg(FG),
                );
            }
            _ => {
                g.put(sx + 1, 18, &pad("GPU", 10), fg(DIM));
                g.put(sx + 11, 18, "–", fg(FG));
            }
        }
        row(g, 20, "API", &format!("{short}/v1"));
        row(g, 21, "Apps", "flelink connect");
        // the key of an engine on the network stays in view while it runs (the start log line scrolls away)
        let owned_key = self
            .ready
            .as_ref()
            .filter(|r| r.owned)
            .and(flelink_core::server::started_key());
        if let Some(k) = owned_key {
            row(g, 22, "Key", &k);
        }
        g.put(sx + 1, 23, "Ctrl+O: address and start command", fg(FAINT));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn sample(counters: &[(&str, f64)], slot: Option<SlotNow>, at: Instant) -> Sample {
        Sample {
            counters: counters
                .iter()
                .map(|(k, v)| (format!("llamacpp:{k}"), *v))
                .collect(),
            detail: Map::new(),
            phase: Some(if slot.as_ref().is_some_and(|s| s.busy) {
                Phase::Writing
            } else {
                Phase::Idle
            }),
            slot,
            at,
            gpus: vec![],
        }
    }

    fn busy(task: i64, decoded: f64) -> Option<SlotNow> {
        Some(SlotNow {
            busy: true,
            task,
            decoded,
            used: Some(48.0 + decoded),
            n_ctx: Some(8192.0),
        })
    }

    /// A real engine (FLE v1.5.1, 13 Dec 2026) counts the predicted tokens only when the answer ends: the live speed comes
    /// from the slot, the last reply from the counters, the context from the slot.
    #[test]
    fn an_engine_that_counts_at_the_end_still_shows_a_live_speed() {
        let t0 = Instant::now();
        let zero = [
            ("tokens_predicted_total", 0.0),
            ("tokens_predicted_seconds_total", 0.0),
            ("requests_processing", 1.0),
        ];
        let mut l = Live::default();
        l.update(sample(&zero, busy(7, 133.0), t0));
        l.update(sample(
            &zero,
            busy(7, 272.0),
            t0 + Duration::from_millis(500),
        ));
        assert_eq!(l.phase, Phase::Writing);
        assert!((l.dec_now - 278.0).abs() < 0.01, "{}", l.dec_now);
        assert_eq!(l.kv, Some((48.0 + 272.0, 8192.0)));
        let done = [
            ("tokens_predicted_total", 700.0),
            ("tokens_predicted_seconds_total", 2.5),
            ("requests_processing", 0.0),
        ];
        let idle = SlotNow {
            busy: false,
            ..busy(7, 700.0).unwrap()
        };
        l.update(sample(&done, Some(idle), t0 + Duration::from_millis(1000)));
        assert_eq!(l.phase, Phase::Idle);
        assert_eq!(l.last_reply, Some(280.0));
    }

    #[test]
    fn the_gpu_is_the_one_cuda_names_else_the_busiest() {
        let gpus = vec![
            json!({"index": 0, "name": "NVIDIA GeForce RTX 5090", "memory_used": 30e9, "memory_total": 32e9}),
            json!({"index": 1, "name": "NVIDIA GeForce RTX 5070 Ti", "memory_used": 2e9, "memory_total": 16e9}),
        ];
        assert_eq!(pick_gpu(&gpus, Some(1)).unwrap().0, "RTX 5070 Ti");
        assert_eq!(
            pick_gpu(&gpus, None).unwrap(),
            ("RTX 5090".into(), 30e9, 32e9)
        );
        assert_eq!(pick_gpu(&[], None), None);
    }

    #[test]
    fn the_busy_slot_says_reading_or_writing() {
        assert_eq!(
            slot_phase(&json!([{"is_processing": false}])),
            Some(Phase::Idle)
        );
        assert_eq!(
            slot_phase(&json!([{"is_processing": true, "next_token": [{"n_decoded": 0}]}])),
            Some(Phase::Reading)
        );
        assert_eq!(
            slot_phase(&json!([{"is_processing": true, "next_token": [{"n_decoded": 12}]}])),
            Some(Phase::Writing)
        );
        assert_eq!(slot_phase(&json!({"error": "no slots"})), None);
    }
}
