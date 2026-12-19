//! Screen 1, Start: what runs now, the model suggested for this computer with its measured speed, and the actions. The
//! machine page (`m`) is drawn here too.
use super::draw::{self, bold, fg, pad, DIM, FAINT, FG, G, GREEN, PINK, RED, WHITE, YELLOW};
use super::{pick, recent, App, StartItem};
use flelink_core::{engines, system};

impl App {
    pub(super) fn draw_start(&mut self, g: &mut G) {
        let machine = self.machine_line.clone();
        draw::header(g, "Start", &machine);
        let w = g.w();
        let h = g.h();
        // nothing runs: FLE Link speaks (tui/guide.rs); otherwise the line with what runs
        let guide = self.guide_on() && self.looked;
        if !guide {
            g.put(2, 3, "Running now", fg(DIM));
            match (&self.ready, &self.found, &self.load) {
                (Some(r), _, _) => {
                    let x = g.put(16, 3, "● ", bold(PINK));
                    let x = g.put(x, 3, &r.model, bold(WHITE));
                    let how = if r.owned {
                        "started here"
                    } else {
                        "already running"
                    };
                    g.put(
                        x,
                        3,
                        &format!("  {} · {how}", r.base.trim_start_matches("http://")),
                        fg(DIM),
                    );
                }
                (None, Some((base, model)), _) => {
                    let x = g.put(16, 3, "● ", bold(PINK));
                    let x = g.put(x, 3, model, bold(WHITE));
                    g.put(
                        x,
                        3,
                        &format!(
                            "  {} · found on this computer",
                            base.trim_start_matches("http://")
                        ),
                        fg(DIM),
                    );
                }
                (None, None, Some(l)) => {
                    let x = g.put(16, 3, "● ", bold(PINK));
                    g.put(x, 3, &format!("loading {}", l.name), fg(FG));
                }
                (None, None, None) => {
                    g.put(
                        16,
                        3,
                        if self.looked {
                            "nothing"
                        } else {
                            "looking …"
                        },
                        fg(FG),
                    );
                }
            }
        }
        // the bridge to FLE 2.0: there only once a FLE 2.x release exists, and not after "not now"
        if let Some(n) = &self.fle2 {
            let x = g.put(2, 4, "FLE 2.0 is out", bold(PINK));
            g.put(
                x,
                4,
                &format!("  {} · u: how to install · l: not now", n.version),
                fg(DIM),
            );
        }
        let items = self.start_items();
        self.start_sel = self.start_sel.min(items.len().saturating_sub(1));
        // the guide gets the rows the list and the typing line leave
        let list_rows = items.len() as u16 + 3;
        let mut y = if guide {
            let top = if self.fle2.is_some() { 6 } else { 3 };
            self.draw_guide(g, top, h.saturating_sub(6 + list_rows))
                .max(top + 2)
        } else {
            5
        };
        // headings: "Recently used" over the models started here before, "For this computer" over the suggestions
        let (mut said_recent, mut said_for, mut gap) = (false, false, false);
        for (i, it) in items.iter().enumerate() {
            if matches!(it, StartItem::Recent(_)) && !said_recent {
                g.put(2, y, "Recently used", bold(WHITE));
                y += 1;
                said_recent = true;
            }
            if matches!(it, StartItem::Recipe(_) | StartItem::Models) && !said_for {
                if said_recent {
                    y += 1;
                }
                g.put(2, y, "For this computer", bold(WHITE));
                y += 1;
                said_for = true;
            }
            if matches!(it, StartItem::Models) && !gap {
                if items.iter().any(|x| matches!(x, StartItem::Recipe(_))) {
                    y += 1; // the actions after the models
                }
                gap = true;
            }
            if y + if guide { 6 } else { 5 } >= h {
                break;
            }
            let sel = i == self.start_sel;
            self.targets.push((g.area.y + y, i));
            g.put(2, y, if sel { "›" } else { " " }, bold(PINK));
            let name_st = if sel { bold(WHITE) } else { fg(FG) };
            match *it {
                StartItem::Open => {
                    let name = self
                        .ready
                        .as_ref()
                        .map(|r| r.model.clone())
                        .or_else(|| self.found.as_ref().map(|f| f.1.clone()))
                        .unwrap_or_default();
                    g.put(4, y, &format!("Open the chat with {name}"), name_st);
                }
                StartItem::Loading => {
                    let name = self
                        .load
                        .as_ref()
                        .map(|l| l.name.clone())
                        .unwrap_or_default();
                    g.put(4, y, &format!("Back to loading {name}"), name_st);
                }
                StartItem::Recipe(r) => self.start_recipe_row(g, y, r, sel),
                StartItem::Recent(r) => self.start_recent_row(g, y, r, sel),
                StartItem::Models => {
                    g.put(4, y, "Choose another model", name_st);
                }
                StartItem::OwnFiles => {
                    g.put(4, y, "Use model files I already have", name_st);
                }
                StartItem::Connect => {
                    g.put(
                        4,
                        y,
                        "Connect an app (Claude Code, Codex, OpenCode, pi)",
                        name_st,
                    );
                }
                StartItem::Machine => {
                    g.put(4, y, "This computer", name_st);
                }
            }
            y += 1;
        }
        if guide {
            self.draw_ask(g, h.saturating_sub(5));
        }
        // what the selected item does, in two lines
        g.hline(0, h.saturating_sub(4), w);
        let (a, b) = self.start_explain(items.get(self.start_sel).copied());
        if let Some(e) = &self.err {
            g.put(1, h.saturating_sub(3), &pad(e, (w - 2) as usize), fg(RED));
        } else if let Some(i) = &self.info {
            g.put(1, h.saturating_sub(3), &pad(i, (w - 2) as usize), fg(FG));
        } else {
            g.put(1, h.saturating_sub(3), &pad(&a, (w - 2) as usize), fg(DIM));
        }
        g.put(
            1,
            h.saturating_sub(2),
            &pad(&b, (w - 2) as usize),
            fg(FAINT),
        );
        let enter = match items.get(self.start_sel) {
            Some(StartItem::Recipe(_)) => "start",
            _ => "open",
        };
        let right = match &self.ready {
            Some(_) if self.can_keep() => "q quit: keep the model running or stop it".to_string(),
            Some(r) if r.owned => format!("q quits and stops {}", self.shown_model()),
            Some(_) => format!("q closes · {} keeps running", self.shown_model()),
            None => "q quit".into(),
        };
        if guide {
            let send = if self.ask.trim().is_empty() {
                enter
            } else {
                "send"
            };
            draw::footer(
                g,
                &[
                    ("type", "ask"),
                    ("Enter", send),
                    ("↑↓", "choose"),
                    ("Esc", "clear"),
                    ("/", "search"),
                    ("?", "help"),
                ],
                &right,
            );
        } else {
            draw::footer(
                g,
                &[
                    ("↑↓", "choose"),
                    ("Enter", enter),
                    ("2", "models"),
                    ("/", "search"),
                    ("m", "this computer"),
                    ("?", "help"),
                ],
                &right,
            );
        }
    }

    /// A model started here before: name, the speed of your last reply with it, when, fit and download.
    fn start_recent_row(&self, g: &mut G, y: u16, i: usize, sel: bool) {
        let row = &self.rows[i];
        let used = self.recent.iter().find(|u| u.id == row.recipe.id);
        g.put(
            4,
            y,
            &pad(row.name(), 36),
            if sel { bold(WHITE) } else { fg(FG) },
        );
        match used.and_then(|u| u.tok_s) {
            Some(t) => g.put(
                41,
                y,
                &pad(&format!("{t:.1} tok/s"), 13),
                fg(if sel { FG } else { DIM }),
            ),
            None => g.put(41, y, &pad("–", 13), fg(FAINT)),
        };
        let when = used.map(|u| recent::ago(u.at)).unwrap_or_default();
        let what = if used.is_some_and(|u| u.tok_s.is_some()) {
            format!("yours · {when}")
        } else {
            when
        };
        g.put(54, y, &pad(&what, 20), fg(FAINT));
        let (fit, col) = fit_word(row.fit.verdict);
        let x = g.put(75, y, fit, fg(col));
        let dl = if row.missing == 0 {
            "on disk".to_string()
        } else {
            format!("{} to download", draw::gb(row.missing))
        };
        g.put(x, y, &format!(" · {dl}"), fg(FAINT));
    }

    /// A model row of the Start screen: name, measured speed, where it was measured, fit and download.
    fn start_recipe_row(&self, g: &mut G, y: u16, i: usize, sel: bool) {
        let row = &self.rows[i];
        let name = if Some(i) == self.small && Some(i) != self.rec {
            format!("{} (small, quick to try)", row.name())
        } else {
            row.name().to_string()
        };
        g.put(
            4,
            y,
            &pad(&name, 36),
            if sel { bold(WHITE) } else { fg(FG) },
        );
        match &row.speed {
            Some((m, here)) => {
                g.put(
                    41,
                    y,
                    &pad(&format!("{:.1} tok/s", m.tok_s), 13),
                    fg(if sel { FG } else { DIM }),
                );
                let where_ = if *here {
                    format!("measured on {}", pick::card_size(m))
                } else {
                    format!("on a {} card", pick::card_size(m))
                };
                g.put(54, y, &pad(&where_, 20), fg(FAINT));
            }
            None => {
                g.put(41, y, &pad("–", 13), fg(FAINT));
            }
        }
        let (fit, col) = fit_word(row.fit.verdict);
        let x = g.put(75, y, fit, fg(col));
        let dl = if row.missing == 0 {
            "on disk".to_string()
        } else {
            format!("{} to download", draw::gb(row.missing))
        };
        g.put(x, y, &format!(" · {dl}"), fg(FAINT));
    }

    /// Two lines about the selected Start item.
    fn start_explain(&self, it: Option<StartItem>) -> (String, String) {
        match it {
            Some(StartItem::Recent(i)) => {
                let row = &self.rows[i];
                let used = self.recent.iter().find(|u| u.id == row.recipe.id);
                let first = format!(
                    "Enter starts {} as last time ({}).",
                    row.name(),
                    used.map(|u| recent::ago(u.at)).unwrap_or_default()
                );
                let second = match used.and_then(|u| u.tok_s) {
                    Some(t) => format!(
                        "{t:.1} tok/s is the speed of your last reply with it, measured here; the recipe's own number is in the model list."
                    ),
                    None => "No reply measured yet: the speed shows after the first answer.".into(),
                };
                (first, second)
            }
            Some(StartItem::Recipe(i)) => {
                let row = &self.rows[i];
                let r = &row.recipe;
                let mut parts = vec![];
                let engine = r.engine.prefer.first().map(|e| e.to_uppercase());
                parts.push(match (engine.as_deref(), &r.engine.min_version) {
                    (Some("FLE"), Some(v)) => format!("FLE {v} or newer"),
                    (Some(e), _) => format!("{e} engine"),
                    (None, _) => "the best engine for this computer".into(),
                });
                if r.draft.is_some() {
                    parts.push("draft head".into());
                }
                if let Some(c) = r.for_gpu(self.sys.gpu_usable_bytes).run.context {
                    parts.push(format!("{}K context", c / 1024));
                }
                parts.push("port 8080, only this computer".into());
                let first = format!("{} starts with {}.", row.name(), parts.join(", "));
                let second = match &row.speed {
                    Some((m, true)) => format!("Measured by the recipe's author: {}.", m.on),
                    Some((m, false)) => format!(
                        "Not measured on a card like yours; on a {} card: {}.",
                        pick::card_size(m),
                        m.on
                    ),
                    None => "This recipe brings no measured speed.".into(),
                };
                (first, second)
            }
            Some(StartItem::Open) => (
                "The chat and the live numbers of the model that runs now.".into(),
                match &self.ready {
                    Some(r) if r.owned => "It was started here: quitting this window stops it.".into(),
                    _ => "It was already running: closing this window leaves it running.".into(),
                },
            ),
            Some(StartItem::Loading) => (
                "The steps of the model that is being loaded.".into(),
                String::new(),
            ),
            Some(StartItem::Models) => (
                "Every model FLE Link knows, with download, needs, fit and measured speed.".into(),
                "Whether a model fits is checked before anything is downloaded.".into(),
            ),
            Some(StartItem::OwnFiles) => (
                "The models already in the models folder: nothing to download.".into(),
                format!("Models folder: {}", self.home.join("models").display()),
            ),
            Some(StartItem::Connect) => (
                "Claude Code, Codex, OpenCode and pi can use the model through its OpenAI and Anthropic API.".into(),
                "`flelink connect` sets them up for the model that runs.".into(),
            ),
            Some(StartItem::Machine) => (
                "Processor, memory, GPU, free disk and the engine that suits this computer.".into(),
                String::new(),
            ),
            None => (String::new(), String::new()),
        }
    }

    pub(super) fn draw_machine(&mut self, g: &mut G) {
        let machine = self.machine_line.clone();
        draw::header(g, "This computer", &machine);
        let s = &self.sys;
        let gpu = if s.gpus.is_empty() {
            "none".to_string()
        } else {
            s.gpus
                .iter()
                .map(|g| g.name.clone())
                .collect::<Vec<_>>()
                .join(", ")
        };
        let rows = [
            ("Processor", format!("{} ({} cores)", s.cpu, s.cores)),
            ("Memory", system::gib(s.ram_bytes)),
            ("GPU", gpu),
            ("GPU may use", system::gib(s.gpu_usable_bytes)),
            ("Disk free", system::gib(s.disk_free_bytes)),
        ];
        for (i, (k, v)) in rows.iter().enumerate() {
            let y = 3 + i as u16;
            g.put(2, y, &pad(k, 14), fg(DIM));
            g.put(16, y, v, fg(FG));
        }
        let vs = engines::variants(s);
        let have = engines::installed(&self.home);
        if let Some(b) = vs.first() {
            g.put(2, 10, &pad("Best engine", 14), fg(DIM));
            g.put(16, 10, b.label, bold(WHITE));
            g.put(16, 11, b.why, fg(DIM));
            g.put(2, 12, &pad("Installed", 14), fg(DIM));
            if have.is_empty() {
                g.put(16, 12, "nothing yet: the first start installs it", fg(FG));
            } else {
                let names = have
                    .iter()
                    .map(|(n, _)| n.clone())
                    .collect::<Vec<_>>()
                    .join(", ");
                g.put(16, 12, &names, fg(GREEN));
            }
        }
        draw::footer(g, &[("Esc", "back"), ("?", "help")], "q quit");
    }
}

/// The fit as a word and its colour: green only for "fits".
pub(super) fn fit_word(v: pick::Verdict) -> (&'static str, ratatui::style::Color) {
    match v {
        pick::Verdict::Good => ("fits", GREEN),
        pick::Verdict::Tight => ("tight", YELLOW),
        pick::Verdict::TooBig => ("too big", FAINT),
        pick::Verdict::Unknown => ("size unknown", DIM),
    }
}
