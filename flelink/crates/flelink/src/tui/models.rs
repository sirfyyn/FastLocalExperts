//! Screen 2, Models: every recipe as one table row (download, needs, fit on this computer, measured speed) instead of
//! long titles; the last row opens the search on Hugging Face, which is drawn here too.
use super::draw::{self, bold, fg, pad, DIM, FAINT, FG, G, PINK, RED, WHITE, YELLOW};
use super::start::fit_word;
use super::{pick, App, Row};

/// What the model needs, short: "30 GB GPU · 32 GB RAM", or the memory the size rule counts.
fn needs(row: &Row) -> String {
    let f = &row.fit;
    if f.by_recipe {
        return match (f.vram_gib > 0.0, f.ram_gib > 0.0) {
            (true, true) => format!("{} + {} GB", f.vram_gib, f.ram_gib),
            (true, false) => format!("{} GB GPU", f.vram_gib),
            (false, true) => format!("{} GB RAM", f.ram_gib),
            (false, false) => "–".into(),
        };
    }
    if row.recipe.model.size == 0 {
        return "–".into();
    }
    // the size rule: the file and about 4 GiB for the context and buffers, in RAM and GPU together
    let need = row.recipe.model.size as f64 / (1u64 << 30) as f64 + 4.0;
    format!("~{need:.0} GB memory")
}

impl App {
    pub(super) fn draw_models(&mut self, g: &mut G) {
        let machine = self.machine_line.clone();
        draw::header(
            g,
            if self.only_local {
                "Models on this computer"
            } else {
                "Choose a model"
            },
            &machine,
        );
        let (w, h) = (g.w(), g.h());
        g.put(
            4,
            3,
            &format!(
                "{}{}{}{}{}",
                pad("MODEL", 32),
                pad("DOWNLOAD", 10),
                pad("GPU + RAM", 18),
                pad("ON THIS COMPUTER", 22),
                "MEASURED"
            ),
            fg(FAINT),
        );
        let vis = self.visible_rows();
        let total = vis.len() + 1; // the search is the last row
        self.model_sel = self.model_sel.min(total - 1);
        let room = h.saturating_sub(4 + 7).max(1) as usize;
        let top = if self.model_sel >= room {
            self.model_sel + 1 - room
        } else {
            0
        };
        for (k, idx) in (top..total).take(room).enumerate() {
            let y = 4 + k as u16;
            let sel = idx == self.model_sel;
            self.targets.push((g.area.y + y, idx));
            g.put(2, y, if sel { "›" } else { " " }, bold(PINK));
            if idx == vis.len() {
                g.put(
                    4,
                    y,
                    "/ Search Hugging Face …",
                    if sel { bold(WHITE) } else { fg(FG) },
                );
                continue;
            }
            let i = vis[idx];
            let row = &self.rows[i];
            g.put(
                4,
                y,
                &pad(row.name(), 31),
                if sel { bold(WHITE) } else { fg(FG) },
            );
            let dl = if row.missing == 0 {
                "on disk".to_string()
            } else {
                draw::gb(row.missing)
            };
            g.put(36, y, &pad(&dl, 9), fg(DIM));
            g.put(46, y, &pad(&needs(row), 17), fg(DIM));
            let (word, col) = fit_word(row.fit.verdict);
            let fit = if Some(i) == self.rec {
                format!("{word} · recommended")
            } else {
                word.to_string()
            };
            g.put(64, y, &pad(&fit, 21), fg(col));
            if let Some((m, here)) = &row.speed {
                let t = if *here {
                    format!("{:.1} tok/s · {}", m.tok_s, pick::card_size(m))
                } else {
                    format!("{:.1} on {}", m.tok_s, pick::card_size(m))
                };
                g.put(86, y, &t, fg(if *here { DIM } else { FAINT }));
            }
        }
        if vis.is_empty() {
            g.put(
                4,
                5,
                "No model files in the models folder yet (o shows all models).",
                fg(DIM),
            );
        }
        // the selected row in two lines, then what can go wrong
        let y0 = h.saturating_sub(6);
        g.hline(0, y0, w);
        let line = (w - 2) as usize;
        match vis.get(self.model_sel).map(|&i| &self.rows[i]) {
            Some(row) => {
                let x = g.put(1, y0 + 1, row.name(), bold(WHITE));
                let first = first_sentence(&row.recipe.note);
                g.put(
                    x + 2,
                    y0 + 1,
                    &pad(&first, line.saturating_sub(x as usize + 2)),
                    fg(FG),
                );
                let (text, warn) = self.fit_text(row);
                g.put(
                    1,
                    y0 + 2,
                    &pad(&text, line),
                    fg(if warn { YELLOW } else { DIM }),
                );
            }
            None => {
                g.put(
                    1,
                    y0 + 1,
                    &pad("Type a name, for example qwen, llama or deepseek: FLE Link lists GGUF models from Hugging Face and takes the quantisation that fits.", line),
                    fg(FG),
                );
            }
        }
        if let Some(e) = &self.err {
            g.put(1, y0 + 3, &pad(e, line), fg(RED));
        } else {
            g.put(
                1,
                y0 + 3,
                "Whether it fits is checked before anything is downloaded.",
                fg(FAINT),
            );
        }
        draw::footer(
            g,
            &[
                ("↑↓", "choose"),
                ("Enter", "load"),
                ("/", "search"),
                (
                    "o",
                    if self.only_local {
                        "all models"
                    } else {
                        "my own files"
                    },
                ),
                ("Esc", "back"),
                ("?", "help"),
            ],
            "q quit",
        );
    }

    /// Fit and download of a row in one sentence, and whether it is a warning.
    fn fit_text(&self, row: &Row) -> (String, bool) {
        let models = self.home.join("models");
        let dl = if row.missing == 0 {
            "Already on disk: nothing to download.".to_string()
        } else {
            format!(
                "To download: {}, about {} at 100 MB/s.",
                draw::gb(row.missing),
                draw::dur(row.missing as f64 / 100e6)
            )
        };
        match row.fit.verdict {
            pick::Verdict::Good => {
                let fits = if row.fit.by_recipe {
                    format!(
                        "Measured with {} GB GPU and {} GB RAM; this computer has {} and {}.",
                        row.fit.vram_gib,
                        row.fit.ram_gib,
                        draw::mem(self.sys.gpu_usable_bytes),
                        draw::mem(self.sys.ram_bytes)
                    )
                } else {
                    "Fits this computer.".to_string()
                };
                (format!("{fits} {dl}"), false)
            }
            _ => {
                let why = if row.fit.by_recipe {
                    row.recipe
                        .fit_reason(&models, &self.sys)
                        .unwrap_or_default()
                } else {
                    row.fit.advice.clone()
                };
                (format!("{why} {dl}"), true)
            }
        }
    }

    pub(super) fn draw_search(&mut self, g: &mut G) {
        let machine = self.machine_line.clone();
        draw::header(g, "Search Hugging Face", &machine);
        let (w, h) = (g.w(), g.h());
        g.put(2, 3, "Search", fg(DIM));
        let x = g.put(10, 3, &self.query, bold(WHITE));
        if !self.in_list {
            g.put(x, 3, "_", bold(PINK));
        }
        if self.searching {
            g.put(x + 3, 3, "searching …", fg(DIM));
        }
        g.put(
            4,
            5,
            &format!("{}{}", pad("DOWNLOADS", 11), "MODEL"),
            fg(FAINT),
        );
        let room = h.saturating_sub(6 + 5) as usize;
        let top = if self.hit_sel >= room {
            self.hit_sel + 1 - room
        } else {
            0
        };
        for (k, idx) in (top..self.hits.len()).take(room).enumerate() {
            let y = 6 + k as u16;
            let sel = self.in_list && idx == self.hit_sel;
            self.targets.push((g.area.y + y, idx));
            g.put(2, y, if sel { "›" } else { " " }, bold(PINK));
            g.put(
                4,
                y,
                &self.hits[idx].1,
                if sel { bold(WHITE) } else { fg(FG) },
            );
        }
        let y0 = h.saturating_sub(5);
        g.hline(0, y0, w);
        g.put(
            1,
            y0 + 1,
            "The first load downloads the files; whether the model fits is checked before.",
            fg(DIM),
        );
        if let Some(e) = &self.err {
            g.put(1, y0 + 2, &pad(e, (w - 2) as usize), fg(RED));
        }
        draw::footer(
            g,
            &[
                ("type, Enter", "search"),
                ("↓", "results"),
                ("Enter", "load"),
                ("Esc", "back"),
            ],
            "Ctrl+C quit",
        );
    }
}

/// The first sentence of a note (up to ". "), for one line.
fn first_sentence(note: &str) -> String {
    match note.find(". ") {
        Some(i) => note[..=i].to_string(),
        None => note.to_string(),
    }
}
