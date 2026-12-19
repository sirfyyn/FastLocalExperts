//! Screen 3, Loading: all five steps from the start (engine, model, draft head, start, warm-up), the running one marked
//! with a bar, the amount, the speed and the time left. The events come from `flow::ensure_and_start_recipe`.
use super::draw::{self, bold, fg, pad, DIM, FAINT, FG, G, GREEN, PINK, WHITE};
use super::App;
use flelink_core::{recipe::Recipe, Event};
use std::collections::VecDeque;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::time::Instant;

const LABELS: [&str; 5] = ["Engine", "Model", "Draft head", "Start", "Warm up"];

pub struct Load {
    pub name: String,
    title: String,
    t0: Instant,
    /// the step that runs (0 to 4); 5 when the model answers
    phase: usize,
    phase_t0: Instant,
    notes: [String; 5],
    has_draft: bool,
    progress: Option<(String, u64, u64)>,
    /// (time, bytes done) of the last seconds, for the speed
    samples: VecDeque<(Instant, u64)>,
    log: String,
    pub show_log: bool,
}

impl Load {
    /// Where the load stands in one phrase, for FLE Link's answer to "how long?" (tui/guide.rs).
    pub fn progress_line(&self) -> Option<String> {
        if let Some((label, done, total)) = &self.progress {
            if *total > 0 {
                return Some(format!(
                    "{label} {:.0} % ({} of {})",
                    *done as f64 * 100.0 / *total as f64,
                    super::draw::gb(*done),
                    super::draw::gb(*total)
                ));
            }
        }
        Some(format!("step {} of 5", (self.phase + 1).min(5)))
    }

    pub fn new(r: &Recipe, models: &Path) -> Load {
        let name = if r.name.is_empty() {
            r.title.clone()
        } else {
            r.name.clone()
        };
        let on_disk = r
            .model
            .files
            .iter()
            .all(|f| models.join(r.local_path(f)).exists());
        let model = if on_disk {
            format!("{name}, {} · already on disk", draw::gb(r.model.size))
        } else if r.model.size > 0 {
            format!("{name}, {}", draw::gb(r.model.size))
        } else {
            name.clone()
        };
        let draft = match (&r.draft, r.draft_path(models)) {
            (Some(_), Some(p)) if p.exists() => "already on disk".to_string(),
            (Some(d), _) => format!("{}, {}", d.file, draw::gb(d.size)),
            (None, _) => "none for this model".to_string(),
        };
        let start = match r.run.context {
            Some(c) => format!("load it onto the GPU, context {} tokens", c),
            None => "load it onto the GPU with settings for this computer".to_string(),
        };
        let warm = if r.run.ready_log.is_some() {
            "wait until the engine says it is warm"
        } else {
            "the engine answers; the first reply measures the speed"
        };
        Load {
            name,
            title: r.title.clone(),
            t0: Instant::now(),
            phase: 0,
            phase_t0: Instant::now(),
            notes: [
                "find or install the engine for this computer".into(),
                model,
                draft,
                start,
                warm.into(),
            ],
            has_draft: r.draft.is_some(),
            progress: None,
            samples: VecDeque::new(),
            log: String::new(),
            show_log: false,
        }
    }

    fn go(&mut self, p: usize) {
        if p > self.phase {
            self.phase = p;
            self.phase_t0 = Instant::now();
            self.progress = None;
            self.samples.clear();
        }
    }

    pub fn on_event(&mut self, e: &Event) {
        match e {
            Event::Step(s) => {
                // the short name instead of the recipe's long title, and no "Engine:" next to the label Engine
                let s = if self.title.is_empty() {
                    s.clone()
                } else {
                    s.replace(&self.title, &self.name)
                };
                let was_engine = s.starts_with("Engine: ");
                let mut s = s.strip_prefix("Engine: ").unwrap_or(&s).to_string();
                // the size in GiB at the end of a download line: the bar below names it in GB
                if s.starts_with("Downloading") && s.ends_with(" GiB)") {
                    if let Some(i) = s.rfind(" (") {
                        s.truncate(i);
                    }
                }
                let main = phase_of(&s);
                self.go(main.unwrap_or(self.phase).max(self.phase));
                let n = &mut self.notes[self.phase.min(4)];
                if s.starts_with("Checked:") {
                    if !n.ends_with("checked") {
                        n.push_str(" · checked");
                    }
                } else if main.is_some() || was_engine {
                    *n = s;
                } else {
                    // a remark on the step (the engine line, a newer release, another port): after its main line
                    n.push_str(" · ");
                    n.push_str(&s);
                }
            }
            Event::Progress { label, done, total } => {
                self.progress = Some((label.clone(), *done, *total));
                let now = Instant::now();
                self.samples.push_back((now, *done));
                while self
                    .samples
                    .front()
                    .is_some_and(|(t, _)| now.duration_since(*t).as_secs_f64() > 4.0)
                {
                    self.samples.pop_front();
                }
            }
            Event::Log(l) => self.log = l.clone(),
            Event::Ready { .. } => self.go(5),
        }
    }

    /// Bytes per second over the last seconds.
    fn rate(&self) -> Option<f64> {
        let (a, b) = (self.samples.front()?, self.samples.back()?);
        let dt = b.0.duration_since(a.0).as_secs_f64();
        (dt > 0.5 && b.1 > a.1).then(|| (b.1 - a.1) as f64 / dt)
    }
}

/// Which step a message of the flow belongs to.
fn phase_of(s: &str) -> Option<usize> {
    if s.starts_with("Downloading") || s.starts_with("Resuming the download") {
        return Some(if s.contains("(draft model)") { 2 } else { 1 });
    }
    if s.starts_with("Choosing settings")
        || s.starts_with("Port ")
        || s.starts_with("Starting the engine")
    {
        return Some(3);
    }
    if s.starts_with("Warming up") {
        return Some(4);
    }
    if s.starts_with("Installing the engine") || s.starts_with("Updating") {
        return Some(0);
    }
    None
}

/// The last `n` lines of the engine log (only its end is read).
fn log_tail(path: &Path, n: usize) -> Vec<String> {
    let Ok(mut f) = std::fs::File::open(path) else {
        return vec![];
    };
    let len = f.metadata().map(|m| m.len()).unwrap_or(0);
    let _ = f.seek(SeekFrom::Start(len.saturating_sub(16_384)));
    let mut s = String::new();
    let mut raw = vec![];
    if f.read_to_end(&mut raw).is_ok() {
        s = String::from_utf8_lossy(&raw).to_string();
    }
    let lines: Vec<String> = s.lines().map(String::from).collect();
    lines[lines.len().saturating_sub(n)..].to_vec()
}

impl App {
    pub(super) fn draw_loading(&mut self, g: &mut G) {
        let Some(l) = &self.load else {
            return;
        };
        let el = l.t0.elapsed().as_secs();
        draw::header(
            g,
            &format!("Getting {} ready", l.name),
            &format!("{}:{:02} so far", el / 60, el % 60),
        );
        let (w, h) = (g.w(), g.h());
        for (i, label) in LABELS.iter().enumerate() {
            let y = 3 + i as u16 * 2;
            let skipped = i == 2 && !l.has_draft;
            let (mark, mc) = if i < l.phase || (skipped && l.phase > 2) {
                ("✓", GREEN)
            } else if i == l.phase {
                ("›", PINK)
            } else {
                ("·", FAINT)
            };
            g.put(2, y, mark, bold(mc));
            let lab = if i == l.phase {
                bold(WHITE)
            } else if i < l.phase {
                fg(FG)
            } else {
                fg(FAINT)
            };
            g.put(4, y, &pad(label, 12), lab);
            let note_st = if i <= l.phase && !skipped { DIM } else { FAINT };
            g.put(
                17,
                y,
                &pad(&l.notes[i], (w.saturating_sub(18)) as usize),
                fg(note_st),
            );
            if i != l.phase {
                continue;
            }
            // the running step: a bar when there are numbers, the time in this step otherwise
            match &l.progress {
                Some((_, done, total)) if *total > 0 => {
                    let bw = 50.min(w.saturating_sub(17 + 44));
                    g.meter(17, y + 1, bw, *done as f64 / *total as f64, PINK);
                    let mut t = format!(
                        "{} / {}",
                        draw::gb(*done).trim_end_matches(" GB"),
                        draw::gb(*total)
                    );
                    if let Some(r) = l.rate() {
                        t.push_str(&format!(
                            "   {} MB/s   {} left",
                            draw::thousands(r / 1e6),
                            draw::dur(total.saturating_sub(*done) as f64 / r)
                        ));
                    }
                    g.put(17 + bw + 2, y + 1, &t, fg(DIM));
                }
                _ => {
                    let s = l.phase_t0.elapsed().as_secs();
                    let dots = ["   ", ".  ", ".. ", "..."]
                        [(l.t0.elapsed().as_millis() / 400 % 4) as usize];
                    g.put(17, y + 1, &format!("{s} s{dots}"), fg(FAINT));
                }
            }
        }
        g.put(2, 14, "Engine", fg(FAINT));
        let last = if l.log.is_empty() {
            "waiting for the engine".to_string()
        } else {
            l.log.clone()
        };
        g.put(
            10,
            14,
            &pad(&last, w.saturating_sub(11) as usize),
            fg(FAINT),
        );
        if l.show_log {
            let room = h.saturating_sub(15 + 5) as usize;
            for (k, line) in log_tail(&self.home.join("logs").join("engine.log"), room)
                .iter()
                .enumerate()
            {
                g.put(
                    2,
                    16 + k as u16,
                    &pad(line, w.saturating_sub(3) as usize),
                    fg(FAINT),
                );
            }
        }
        g.hline(0, h.saturating_sub(4), w);
        g.put(
            1,
            h.saturating_sub(3),
            "Stopping is safe: finished downloads are kept, and a download continues where it stopped.",
            fg(DIM),
        );
        draw::footer(
            g,
            &[
                (
                    "l",
                    if l.show_log {
                        "hide the log"
                    } else {
                        "engine log"
                    },
                ),
                ("?", "help"),
            ],
            "q quits and stops loading",
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_flow_messages_land_on_their_step() {
        assert_eq!(phase_of("Engine line: dense (v1.3.0 or newer)"), None);
        assert_eq!(
            phase_of("Installing the engine (checked against the SHA-256 GitHub publishes)"),
            Some(0)
        );
        assert_eq!(phase_of("Downloading Tess (22.9 GiB)"), Some(1));
        assert_eq!(
            phase_of("Downloading Tess (draft model) (1.9 GiB)"),
            Some(2)
        );
        assert_eq!(
            phase_of("Downloading Tess (mmproj-Qwen4.gguf) (0.8 GiB)"),
            Some(1)
        );
        assert_eq!(
            phase_of("Starting the engine (context 65536 tokens)"),
            Some(3)
        );
        assert_eq!(phase_of("Warming up (waiting for x in the log)"), Some(4));
        assert_eq!(phase_of("Checked: the file matches its SHA-256"), None);
    }
}
