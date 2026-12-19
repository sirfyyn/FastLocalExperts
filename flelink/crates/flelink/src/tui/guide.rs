//! FLE Link speaks for itself while no model runs (decision 2239), as in the Studio (web/studio/js/guide.js): the Start
//! screen opens with a greeting that says what this computer has and which model fits, a line one can type into right
//! away, and FLE Link's answers above the list. Questions about the set-up are answered here; any other question is kept
//! and sent to the model as the first message once its chat opens. Rule-based and local, no model.
use super::draw::{self, bold, fg, pad, DIM, FAINT, FG, G, PINK, WHITE};
use super::{App, Screen, StartItem};

#[derive(Debug, PartialEq, Clone, Copy)]
pub(super) enum Intent {
    Load,
    Which,
    HowLong,
    Help,
    Keep,
}

/// What a typed line means while no model runs (the same rules as guide.js).
pub(super) fn intent(text: &str) -> Intent {
    let s = text.trim().to_lowercase();
    let first = s.split(|c: char| !c.is_alphanumeric()).next().unwrap_or("");
    let short = s.chars().count() < 40;
    if short
        && [
            "ja", "yes", "ok", "okay", "klar", "gern", "los", "lade", "laden", "load", "download",
            "start", "starte",
        ]
        .contains(&first)
    {
        return Intent::Load;
    }
    let has = |w: &[&str]| w.iter().any(|x| s.contains(x));
    if has(&[
        "welches modell",
        "welche modell",
        "which model",
        "was passt",
        "what fits",
        "empfiehl",
        "recommend",
    ]) {
        return Intent::Which;
    }
    if has(&["wie lang", "how long", "dauert", "takes", "wann fertig"]) {
        return Intent::HowLong;
    }
    if s == "?"
        || s.starts_with("hilfe")
        || s.starts_with("help")
        || s.starts_with("was kannst du")
        || s.starts_with("what can you")
    {
        return Intent::Help;
    }
    Intent::Keep
}

/// Minutes at 100 Mbit/s, as on flelink.run and in `flelink run`.
fn download_time(bytes: u64) -> String {
    let min = ((bytes as f64 * 8.0 / 1e8 / 60.0).ceil() as u64).max(1);
    if min >= 90 {
        format!("{:.1} h", min as f64 / 60.0)
    } else {
        format!("{min} min")
    }
}

impl App {
    /// The guide speaks while nothing runs or is found (a found server is offered as "Open the chat" instead).
    pub(super) fn guide_on(&self) -> bool {
        self.ready.is_none() && self.found.is_none()
    }

    fn best_line(&self) -> String {
        let Some(i) = self.rec else {
            return "No model in the catalog fits this computer yet; `2` lists every one with its verdict.".into();
        };
        let row = &self.rows[i];
        let speed = match &row.speed {
            Some((m, true)) => format!(", {:.1} tok/s measured on a card this size", m.tok_s),
            _ => String::new(),
        };
        if row.missing == 0 {
            format!(
                "The best fit here is {}{speed}, and it is already on disk.",
                row.name()
            )
        } else {
            format!(
                "The best fit here is {}{speed}. It brings {}, about {} at 100 Mbit/s.",
                row.name(),
                draw::gb(row.missing),
                download_time(row.missing)
            )
        }
    }

    fn greeting(&self) -> String {
        format!(
            "Hello! I'm FLE Link. I've had a look at your computer: {}. {} You can type right away: questions about the set-up I answer myself, anything else I keep until the model is there.",
            self.machine_line,
            self.best_line()
        )
    }

    fn rec_name(&self) -> String {
        self.load
            .as_ref()
            .map(|l| l.name.clone())
            .or_else(|| self.rec.map(|i| self.rows[i].name().to_string()))
            .unwrap_or_else(|| "the model".into())
    }

    /// Put the selection on the suggested model, so Enter on an empty line loads it.
    fn select_rec(&mut self) {
        if let Some(i) = self.rec {
            if let Some(k) = self
                .start_items()
                .iter()
                .position(|x| *x == StartItem::Recipe(i) || *x == StartItem::Recent(i))
            {
                self.start_sel = k;
            }
        }
    }

    /// A line typed on the Start screen while no model runs.
    pub(super) fn guide_turn(&mut self, text: String) {
        let name = self.rec_name();
        let loading = self.load.is_some();
        let reply = match intent(&text) {
            Intent::Load => {
                if loading {
                    format!("I'm loading {name}. Your question is next once it runs.")
                } else if let Some(i) = self.rec {
                    self.load_row(i);
                    format!("I'm loading {name}. You can watch it on the next screen; `1` brings you back here.")
                } else {
                    self.best_line()
                }
            }
            Intent::Which => self.best_line(),
            Intent::HowLong => match self.load.as_ref().and_then(|l| l.progress_line()) {
                Some(p) => format!("{name}: {p}."),
                None => match self.rec.map(|i| self.rows[i].missing) {
                    Some(m) if m > 0 => format!(
                        "At 100 Mbit/s about {}; the download continues where it stopped if you close FLE Link.",
                        download_time(m)
                    ),
                    _ => "It is on disk already: loading takes a minute or less.".into(),
                },
            },
            Intent::Help => "I set up a model on this computer: I pick one that fits, download it, start the engine and show what it does. Ask me which model fits or how long it takes, or just ask your real question: I keep it until the model is there.".into(),
            Intent::Keep => {
                self.pending_q = Some(text.clone());
                if loading {
                    format!("Good question. I'll keep it, and as soon as {name} is loaded it answers in the chat.")
                } else if self.rec.is_some() {
                    self.select_rec();
                    format!("I'll keep your question. Press Enter to load {name} for it; it answers as soon as it runs.")
                } else {
                    "I'll keep your question until a model runs.".into()
                }
            }
        };
        self.guide_log.push((true, text));
        self.guide_log.push((false, reply));
        if self.guide_log.len() > 8 {
            self.guide_log.drain(..self.guide_log.len() - 8);
        }
    }

    /// The chat with a model is open: the question the guide kept is its first message.
    pub(super) fn answer_pending(&mut self) {
        if self.screen != Screen::Chat
            || self.ready.is_none()
            || self.busy
            || !self.input.is_empty()
        {
            return;
        }
        if let Some(q) = self.pending_q.take() {
            self.input = q;
            self.send();
        }
    }

    /// FLE Link's greeting and the last exchanges, from row `y`; returns the next free row.
    pub(super) fn draw_guide(&mut self, g: &mut G, mut y: u16, bottom: u16) -> u16 {
        let w = g.w().saturating_sub(8).max(20) as usize;
        let x = g.put(2, y, "◆ ", bold(PINK));
        g.put(x, y, "FLE Link", bold(WHITE));
        y += 1;
        let mut lines: Vec<(bool, String)> = vec![(false, self.greeting())];
        lines.extend(self.guide_log.iter().cloned());
        // the newest exchanges win when the screen is short: the greeting stays, older lines go
        let mut wrapped: Vec<(bool, Vec<String>)> =
            lines.iter().map(|(u, t)| (*u, draw::wrap(t, w))).collect();
        let room = bottom.saturating_sub(y) as usize;
        while wrapped.len() > 1 && wrapped.iter().map(|(_, l)| l.len() + 1).sum::<usize>() > room {
            wrapped.remove(1);
        }
        for (user, ls) in wrapped {
            for (k, l) in ls.iter().enumerate() {
                if y >= bottom {
                    return y;
                }
                if user {
                    if k == 0 {
                        g.put(2, y, "you", fg(DIM));
                    }
                    g.put(6, y, l, fg(WHITE));
                } else {
                    g.put(4, y, l, fg(FG));
                }
                y += 1;
            }
            y += 1;
        }
        y
    }

    /// The line one types into, with a hint while it is empty.
    pub(super) fn draw_ask(&self, g: &mut G, y: u16) {
        let w = g.w().saturating_sub(6) as usize;
        let x = g.put(1, y, "› ", bold(PINK));
        if self.ask.is_empty() {
            g.put(x, y, "_ ", bold(WHITE));
            g.put(
                x + 2,
                y,
                &pad(
                    "Ask anything: FLE Link answers or keeps it for the model",
                    w.saturating_sub(2),
                ),
                fg(FAINT),
            );
        } else {
            let shown: String = {
                let chars: Vec<char> = self.ask.chars().collect();
                let keep = w.saturating_sub(2);
                if chars.len() > keep {
                    chars[chars.len() - keep..].iter().collect()
                } else {
                    self.ask.clone()
                }
            };
            let x = g.put(x, y, &shown, fg(WHITE));
            g.put(x, y, "_", bold(WHITE));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn typed_lines_are_understood() {
        assert_eq!(intent("ja, lade es"), Intent::Load);
        assert_eq!(intent("yes"), Intent::Load);
        assert_eq!(intent("Welches Modell passt zu mir?"), Intent::Which);
        assert_eq!(intent("wie lange dauert das?"), Intent::HowLong);
        assert_eq!(intent("help"), Intent::Help);
        assert_eq!(
            intent("Mach mir eine Mail an meinen Vermieter"),
            Intent::Keep
        );
        assert_eq!(intent("ja, aber erklär mir erst, wie ein Router in einem MoE-Modell die Experten auswählt"), Intent::Keep);
    }

    #[test]
    fn download_times_read_well() {
        assert_eq!(download_time(68_500_000_000), "1.5 h");
        assert_eq!(download_time(800_000_000), "2 min");
    }
}
