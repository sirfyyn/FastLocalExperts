//! `flelink` without a command: the terminal screens (ratatui, 256 colours).
//!
//! Four screens in the order of a first run, the same keys everywhere (digits for screens, `?` help, `Esc` back, the
//! footer always says what works, the mouse selects and scrolls):
//!
//! 1. Start (`tui/start.rs`): what runs now, the model suggested for this computer with its measured speed, the actions.
//!    The machine page (`m`) is there too.
//! 2. Models (`tui/models.rs`): every recipe as a table (download, needs, fit here, measured speed); the Hugging Face
//!    search is its last row (`/`).
//! 3. Loading (`tui/loading.rs`): all steps from the start (engine, model, draft head, start, warm-up), the running one
//!    with a bar, MB/s and the time left.
//! 4. Running (`tui/running.rs`): the chat on the left, a narrow live column on the right from the engine's `/metrics`.
//!
//! This file holds the state, the event loop and the actions (load, search, send). `tui/draw.rs` has the palette and the
//! drawing helpers, `tui/pick.rs` the suggestion rule (the same as the web page's `pick.js`), `tui/found.rs` the models
//! on disk and the ones a search finds.
//!
//! A model this window started stops when the window quits (Ctrl+C, `q`), as before. A model that was already running
//! (found on the Start screen, or `flelink --attach URL`) is only watched: quitting leaves it running.
mod draw;
mod found;
mod guide;
mod loading;
mod models;
mod pick;
mod recent;
mod running;
pub(crate) use running::model_name;
mod start;

use anyhow::Result;
use crossterm::event::{
    self, Event as CEvent, KeyCode, KeyEventKind, KeyModifiers, MouseButton, MouseEvent,
    MouseEventKind,
};
use flelink_core::{catalog, chat, recipe::Recipe, server::Server, system, Event};
use ratatui::{DefaultTerminal, Frame};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Arc;
use std::time::{Duration, Instant};

enum Msg {
    Ev(Event),
    Srv(Server),
    Err(String),
    Tok(bool, String),
    Done(Result<chat::Stats, String>),
    Hits(Result<Vec<(String, String)>, String>),
    Picked(Result<Box<Recipe>, String>),
    /// what serves on this computer already (base, model), looked up once at the start
    Found(Option<(String, String)>),
    Live(running::Sample),
    /// FLE 2.0 is out (the bridge); nothing is sent while there is no FLE 2.x release
    Fle2(Option<flelink_api::updates::Fle2Notice>),
}

#[derive(PartialEq, Clone, Copy, Debug)]
enum Screen {
    Start,
    Machine,
    Models,
    Search,
    Loading,
    Chat,
}

struct Ready {
    base: String,
    engine: String,
    model: String,
    command: String,
    /// started by this window (quitting stops it); false for a model that was already running
    owned: bool,
}

/// One row of the model table: a recipe and what it means on this computer.
struct Row {
    recipe: Recipe,
    fit: pick::FitInfo,
    /// a model found in the models folder (no recipe of its own)
    local: bool,
    /// bytes still to download
    missing: u64,
    speed: Option<(flelink_core::recipe::Measured, bool)>,
}

impl Row {
    fn name(&self) -> &str {
        if self.recipe.name.is_empty() {
            &self.recipe.title
        } else {
            &self.recipe.name
        }
    }
}

/// One message of the chat.
struct Turn {
    user: bool,
    text: String,
    /// seconds the model thought before it answered
    thought: Option<f64>,
}

struct App {
    home: PathBuf,
    screen: Screen,
    /// where Esc on the machine page goes back to
    back: Screen,
    sys: system::SysInfo,
    machine_line: String,
    rows: Vec<Row>,
    /// the suggested row (always the first when there is one) and the smallest that fits
    rec: Option<usize>,
    small: Option<usize>,
    start_sel: usize,
    model_sel: usize,
    only_local: bool,
    /// the models this window started before, newest first (`<data>/recent.json`)
    recent: Vec<recent::Used>,
    tx: Sender<Msg>,
    rx: Receiver<Msg>,
    load: Option<loading::Load>,
    ready: Option<Ready>,
    server: Option<Server>,
    found: Option<(String, String)>,
    looked: bool,
    turns: Vec<Turn>,
    reasoning: String,
    sent_at: Option<Instant>,
    input: String,
    /// the Start screen's line while no model runs (tui/guide.rs), FLE Link's exchanges there, and a question it keeps
    ask: String,
    guide_log: Vec<(bool, String)>,
    pending_q: Option<String>,
    busy: bool,
    stats: chat::Stats,
    err: Option<String>,
    info: Option<String>,
    show_cmd: bool,
    help: bool,
    quit: bool,
    /// q with a model of ours running: keep it running, or stop it?
    ask_quit: bool,
    /// the pid of an engine an earlier `flelink` kept running, when that is the one open here (ours to stop)
    kept: Option<u32>,
    /// printed after the window closes (where the model kept running answers)
    farewell: Option<String>,
    chat_scroll: usize,
    live: running::Live,
    live_gen: Arc<AtomicU64>,
    // the search for a model on Hugging Face (the last row of the model table)
    query: String,
    hits: Vec<(String, String)>,
    hit_sel: usize,
    in_list: bool,
    dirty: bool,
    searching: bool,
    /// rows the mouse can click in the last frame: (screen line, item)
    targets: Vec<(u16, usize)>,
    /// "FLE 2.0 is out", on the Start screen until the person says "not now" (`u` shows the command, `l` is "not now")
    fle2: Option<flelink_api::updates::Fle2Notice>,
}

pub fn run(home: &Path, attach: Option<&str>) -> Result<()> {
    let mut app = new_app(home);
    match attach {
        Some(base) => {
            let base = base
                .trim_end_matches('/')
                .trim_end_matches("/v1")
                .to_string();
            let model = running::model_name(&base);
            app.open_running(base, model, false);
        }
        None => {
            let (tx, home) = (app.tx.clone(), home.to_path_buf());
            std::thread::spawn(move || {
                // a model an earlier flelink kept running comes first, before a Studio's or another server's
                let kept = flelink_core::orphans::kept(&home)
                    .into_iter()
                    .find_map(|(_, b)| flelink_core::connect::model_at(&b).map(|m| (b, m)));
                let _ = tx.send(Msg::Found(
                    kept.or_else(flelink_core::connect::find_running),
                ));
            });
        }
    }
    // The bridge to FLE 2.0: the check asks GitHub at most once a day and is quiet without a FLE 2.x release.
    {
        let (tx, home) = (app.tx.clone(), home.to_path_buf());
        std::thread::spawn(move || {
            let api = std::env::var("FLE_GITHUB_API")
                .ok()
                .filter(|v| !v.is_empty())
                .unwrap_or_else(|| flelink_api::engines::GITHUB_API.into());
            let _ = tx.send(Msg::Fle2(flelink_api::updates::bridge_notice(&home, &api)));
        });
    }
    // Unix: engines started here get a process group of their own, so one kept running (q, Enter) outlives the terminal.
    // A closed terminal (SIGHUP) or SIGTERM then has to stop the others itself, from the handler: the main thread is
    // stuck in crossterm reading the dead terminal (read() = 0 in a loop) and would never get back to the loop.
    #[cfg(unix)]
    {
        flelink_core::server::own_process_group(true);
        let _ = ctrlc::set_handler(|| {
            flelink_core::server::stop_all();
            ratatui::restore();
            std::process::exit(129);
        });
    }
    let mut term = ratatui::init();
    let _ = crossterm::execute!(std::io::stdout(), crossterm::event::EnableMouseCapture);
    let res = main_loop(&mut term, &mut app);
    let _ = crossterm::execute!(std::io::stdout(), crossterm::event::DisableMouseCapture);
    ratatui::restore();
    app.live_gen.fetch_add(1, Ordering::SeqCst);
    drop(app.server.take()); // stops an engine this window started, unless q kept it running
    if let Some(f) = &app.farewell {
        println!("{f}");
    }
    res
}

/// The state at the start: this computer, every recipe with its fit, the suggestion first.
fn new_app(home: &Path) -> App {
    let sys = system::detect(home);
    let models_dir = home.join("models");
    let sysj = flelink_api::system::info(&models_dir);
    let (tx, rx) = channel();
    let (all, _problems) = flelink_core::recipe::load_all(home);
    let catalog_models = catalog::builtin();
    let local = found::on_disk(home, &catalog_models, &all);
    let mut rows: Vec<Row> = all
        .into_iter()
        .map(|r| (r, false))
        .chain(local.into_iter().map(|r| (r, true)))
        .map(|(r, local)| {
            let fit = pick::fit_of(&r, &models_dir, &sys, &sysj);
            let missing = if local {
                0
            } else {
                r.missing_bytes(&models_dir)
            };
            let speed = pick::speed_for(&r, &sysj);
            Row {
                recipe: r,
                fit,
                local,
                missing,
                speed,
            }
        })
        .collect();
    // the suggestion in the list order (ties keep it, as on the web page), then the table order
    let items: Vec<(&Recipe, &pick::FitInfo)> = rows.iter().map(|r| (&r.recipe, &r.fit)).collect();
    let rec_id = pick::recommended(&items).map(|i| rows[i].recipe.id.clone());
    let small_id =
        pick::smallest(&items, pick::recommended(&items)).map(|i| rows[i].recipe.id.clone());
    rows.sort_by(|a, b| {
        let first = |r: &Row| Some(&r.recipe.id) != rec_id.as_ref();
        let rank = |r: &Row| match r.fit.verdict {
            pick::Verdict::Good => 0,
            pick::Verdict::Tight => 1,
            pick::Verdict::Unknown => 2,
            pick::Verdict::TooBig => 3,
        };
        // within a fit: the downloads under 60 GB first (as for the suggestion), then measured on a card like this one,
        // the faster first, then the bigger file
        let huge = |r: &Row| r.recipe.model.size as f64 >= 60e9;
        let here = |r: &Row| !r.speed.as_ref().is_some_and(|s| s.1);
        let tok = |r: &Row| r.speed.as_ref().map_or(0.0, |s| s.0.tok_s);
        first(a)
            .cmp(&first(b))
            .then(rank(a).cmp(&rank(b)))
            .then(huge(a).cmp(&huge(b)))
            .then(here(a).cmp(&here(b)))
            .then(tok(b).total_cmp(&tok(a)))
            .then(b.recipe.model.size.cmp(&a.recipe.model.size))
    });
    let rec = rec_id.and_then(|id| rows.iter().position(|r| r.recipe.id == id));
    let small = small_id.and_then(|id| rows.iter().position(|r| r.recipe.id == id));
    let machine_line = machine_line(&sys);
    App {
        home: home.to_path_buf(),
        screen: Screen::Start,
        back: Screen::Start,
        sys,
        machine_line,
        rows,
        rec,
        small,
        start_sel: 0,
        model_sel: 0,
        only_local: false,
        recent: recent::load(home),
        tx,
        rx,
        load: None,
        ready: None,
        server: None,
        found: None,
        looked: false,
        turns: vec![],
        reasoning: String::new(),
        sent_at: None,
        input: String::new(),
        ask: String::new(),
        guide_log: vec![],
        pending_q: None,
        busy: false,
        stats: Default::default(),
        err: None,
        info: None,
        show_cmd: false,
        help: false,
        quit: false,
        ask_quit: false,
        kept: None,
        farewell: None,
        chat_scroll: 0,
        live: running::Live::default(),
        live_gen: Arc::new(AtomicU64::new(0)),
        query: String::new(),
        hits: vec![],
        hit_sel: 0,
        in_list: false,
        dirty: false,
        searching: false,
        targets: vec![],
        fle2: None,
    }
}

/// "RTX PRO 4500 32 GB · RTX PRO 2000 16 GB · 120 GB RAM"
fn machine_line(s: &system::SysInfo) -> String {
    let mut parts: Vec<String> = s
        .gpus
        .iter()
        .map(|g| {
            let name = g
                .name
                .trim_start_matches("NVIDIA ")
                .trim_start_matches("GeForce ")
                .to_string();
            match g.vram_bytes {
                Some(b) if b > 0 && g.vendor != "apple" => {
                    format!("{name} {} GB", (b as f64 / (1u64 << 30) as f64).round())
                }
                _ => name,
            }
        })
        .collect();
    parts.push(format!(
        "{} GB RAM",
        (s.ram_bytes as f64 / (1u64 << 30) as f64).round()
    ));
    parts.join(" · ")
}

fn main_loop(term: &mut DefaultTerminal, app: &mut App) -> Result<()> {
    while !app.quit {
        while let Ok(m) = app.rx.try_recv() {
            app.on_msg(m);
        }
        app.answer_pending(); // a question FLE Link kept goes to the model once its chat is open
        term.draw(|f| app.draw(f))?;
        if event::poll(Duration::from_millis(60))? {
            match event::read()? {
                CEvent::Key(k) if k.kind == KeyEventKind::Press => app.on_key(k.code, k.modifiers),
                CEvent::Mouse(m) => app.on_mouse(m),
                _ => {}
            }
        }
    }
    Ok(())
}

/// The items of the Start screen, top to bottom.
#[derive(Clone, Copy, PartialEq, Debug)]
enum StartItem {
    /// back to the chat with the model that runs (ours or found)
    Open,
    Loading,
    /// a model started here before (row index), with your own speed
    Recent(usize),
    Recipe(usize),
    Models,
    OwnFiles,
    Connect,
    Machine,
}

impl App {
    fn start_items(&self) -> Vec<StartItem> {
        let mut v = vec![];
        if self.load.is_some() && self.screen != Screen::Chat && self.ready.is_none() {
            v.push(StartItem::Loading);
        }
        if self.ready.is_some() || self.found.is_some() {
            v.push(StartItem::Open);
        }
        // then the models started here before (up to three), then the suggestions not among them
        let recent = self.recent_rows();
        v.extend(recent.iter().map(|&i| StartItem::Recent(i)));
        for i in [self.rec, self.small].into_iter().flatten() {
            if !recent.contains(&i) && !v.contains(&StartItem::Recipe(i)) {
                v.push(StartItem::Recipe(i));
            }
        }
        v.extend([
            StartItem::Models,
            StartItem::OwnFiles,
            StartItem::Connect,
            StartItem::Machine,
        ]);
        v
    }

    /// The rows of the models started here before, newest first, at most three (models no longer known are skipped).
    fn recent_rows(&self) -> Vec<usize> {
        self.recent
            .iter()
            .filter_map(|u| self.rows.iter().position(|r| r.recipe.id == u.id))
            .take(3)
            .collect()
    }

    /// The rows the model table shows (all, or only the models already on this computer).
    fn visible_rows(&self) -> Vec<usize> {
        (0..self.rows.len())
            .filter(|&i| !self.only_local || self.rows[i].local || self.rows[i].missing == 0)
            .collect()
    }

    fn on_msg(&mut self, m: Msg) {
        match m {
            Msg::Ev(Event::Ready {
                base,
                engine,
                model,
                command,
            }) => {
                if let Some(l) = self.load.as_mut() {
                    l.on_event(&Event::Ready {
                        base: base.clone(),
                        engine: engine.clone(),
                        model: model.clone(),
                        command: command.clone(),
                    });
                }
                self.ready = Some(Ready {
                    base,
                    engine,
                    model,
                    command,
                    owned: true,
                });
                self.turns.clear();
                self.screen = Screen::Chat;
                self.start_live();
            }
            Msg::Ev(e) => {
                if let Some(l) = self.load.as_mut() {
                    l.on_event(&e);
                }
            }
            Msg::Srv(s) => self.server = Some(s),
            Msg::Err(e) => {
                self.err = Some(e);
                self.load = None;
                self.screen = Screen::Models;
            }
            Msg::Tok(r, t) => {
                if r {
                    self.reasoning.push_str(&t)
                } else if let Some(last) = self.turns.last_mut() {
                    if last.text.is_empty() && !self.reasoning.is_empty() && last.thought.is_none()
                    {
                        last.thought = self.sent_at.map(|t0| t0.elapsed().as_secs_f64());
                    }
                    last.text.push_str(&t)
                }
            }
            Msg::Hits(r) => {
                self.searching = false;
                self.dirty = false;
                match r {
                    Ok(h) => {
                        self.err = if h.is_empty() {
                            Some("Nothing found. Try another word.".into())
                        } else {
                            None
                        };
                        self.hit_sel = 0;
                        self.hits = h;
                    }
                    Err(e) => self.err = Some(e),
                }
            }
            Msg::Picked(r) => {
                self.searching = false;
                match r {
                    Ok(rec) => self.begin_load(*rec),
                    Err(e) => self.err = Some(e),
                }
            }
            Msg::Done(r) => {
                self.busy = false;
                match r {
                    Ok(s) => {
                        if let Some(d) = s.decode_tps {
                            self.live.last_reply = Some(d);
                            if let Some(r) = &self.ready {
                                self.recent = recent::measured(&self.home, &r.model, d);
                            }
                        }
                        self.stats = s;
                    }
                    Err(e) => self.err = Some(e),
                }
            }
            Msg::Found(f) => {
                self.looked = true;
                if self.ready.is_none() {
                    self.found = f;
                }
            }
            Msg::Live(s) => self.live.update(s),
            Msg::Fle2(n) => self.fle2 = n,
        }
    }

    fn on_key(&mut self, code: KeyCode, mods: KeyModifiers) {
        let ctrl = mods.contains(KeyModifiers::CONTROL);
        if ctrl && code == KeyCode::Char('c') {
            self.quit = true;
            return;
        }
        if self.help {
            self.help = false;
            return;
        }
        if self.ask_quit {
            self.ask_quit = false;
            match code {
                KeyCode::Enter | KeyCode::Char('k') => self.quit_keeping(),
                KeyCode::Char('s') => {
                    if let Some(pid) = self.kept.take() {
                        flelink_core::orphans::stop_kept(&self.home, pid);
                    }
                    self.quit = true; // run() stops an engine this window started
                }
                _ => {} // Esc or any other key: stay
            }
            return;
        }
        // the Start screen's line takes every key once something is typed (FLE Link speaks there while no model runs)
        let typing = matches!(self.screen, Screen::Search | Screen::Chat)
            || (self.screen == Screen::Start && self.guide_on() && !self.ask.is_empty());
        // the same keys on every screen that has no text field
        if !typing {
            match code {
                KeyCode::Char('?') => {
                    self.help = true;
                    return;
                }
                KeyCode::Char('q') => {
                    if self.can_keep() {
                        self.ask_quit = true;
                    } else {
                        self.quit = true;
                    }
                    return;
                }
                KeyCode::Char('1') if self.screen != Screen::Loading => {
                    self.screen = Screen::Start;
                    return;
                }
                KeyCode::Char('2') if self.screen != Screen::Loading => {
                    self.err = None;
                    self.screen = Screen::Models;
                    return;
                }
                KeyCode::Char('3') if self.load.is_some() && self.ready.is_none() => {
                    self.screen = Screen::Loading;
                    return;
                }
                KeyCode::Char('4') if self.ready.is_some() => {
                    self.screen = Screen::Chat;
                    return;
                }
                _ => {}
            }
        }
        match self.screen {
            Screen::Start => self.start_key(code),
            Screen::Machine => {
                if matches!(code, KeyCode::Esc | KeyCode::Enter | KeyCode::Char('m')) {
                    self.screen = self.back;
                }
            }
            Screen::Models => self.models_key(code),
            Screen::Search => self.search_key(code, mods),
            Screen::Loading => {
                if code == KeyCode::Char('l') {
                    if let Some(l) = self.load.as_mut() {
                        l.show_log = !l.show_log;
                    }
                }
            }
            Screen::Chat => self.chat_key(code, mods),
        }
    }

    fn start_key(&mut self, code: KeyCode) {
        // while no model runs, letters go to the line FLE Link answers (tui/guide.rs); on an empty line `/` still searches
        // and `u`/`l` still answer the FLE 2.0 notice, arrows and Enter still choose from the list
        if self.guide_on() {
            match code {
                KeyCode::Char(c)
                    if !self.ask.is_empty()
                        || !(c == '/' || (matches!(c, 'u' | 'l') && self.fle2.is_some())) =>
                {
                    self.ask.push(c);
                    return;
                }
                KeyCode::Backspace => {
                    self.ask.pop();
                    return;
                }
                KeyCode::Esc => {
                    self.ask.clear();
                    return;
                }
                KeyCode::Enter if !self.ask.trim().is_empty() => {
                    let text = std::mem::take(&mut self.ask).trim().to_string();
                    self.guide_turn(text);
                    return;
                }
                _ => {}
            }
        }
        let n = self.start_items().len();
        match code {
            KeyCode::Up | KeyCode::Char('k') => self.start_sel = self.start_sel.saturating_sub(1),
            KeyCode::Down | KeyCode::Char('j') => self.start_sel = (self.start_sel + 1).min(n - 1),
            KeyCode::Enter => self.start_activate(),
            KeyCode::Char('/') => self.screen = Screen::Search,
            KeyCode::Char('m') => {
                self.back = Screen::Start;
                self.screen = Screen::Machine
            }
            // FLE 2.0 (only while the notice shows): the command to install it, or "not now"
            KeyCode::Char('u') if self.fle2.is_some() => {
                self.err = None;
                self.info = self.fle2.as_ref().map(|n| {
                    format!(
                        "To install FLE 2.0, run this in a terminal: {}   (nothing changes unless you do)",
                        n.command
                    )
                });
            }
            KeyCode::Char('l') if self.fle2.is_some() => {
                self.err = None;
                // only what was saved is claimed: on an error the line stays and says why
                self.info = Some(match flelink_api::updates::bridge_later(&self.home) {
                    Ok(()) => {
                        self.fle2 = None;
                        "OK. FLE 2.0 is not mentioned again until a newer 2.x is out; this version keeps working.".into()
                    }
                    Err(e) => format!("Could not save that: {e}"),
                });
            }
            _ => {}
        }
    }

    fn start_activate(&mut self) {
        let items = self.start_items();
        let Some(it) = items.get(self.start_sel.min(items.len() - 1)).copied() else {
            return;
        };
        self.err = None;
        self.info = None;
        match it {
            StartItem::Open => {
                if self.ready.is_some() {
                    self.screen = Screen::Chat;
                } else if let Some((base, model)) = self.found.clone() {
                    self.open_running(base, model, false);
                }
            }
            StartItem::Loading => self.screen = Screen::Loading,
            StartItem::Recipe(i) | StartItem::Recent(i) => self.load_row(i),
            StartItem::Models => {
                self.only_local = false;
                self.screen = Screen::Models
            }
            StartItem::OwnFiles => {
                self.only_local = true;
                self.model_sel = 0;
                self.screen = Screen::Models
            }
            StartItem::Connect => {
                self.info = Some(match self.serving() {
                    Some(base) => format!("In another terminal: flelink connect. It sets up Claude Code, Codex, OpenCode and pi for {base}/v1."),
                    None => "Start a model first; then `flelink connect` in another terminal sets up Claude Code, Codex, OpenCode and pi for it.".into(),
                })
            }
            StartItem::Machine => {
                self.back = Screen::Start;
                self.screen = Screen::Machine
            }
        }
    }

    /// The address of the model that serves now (ours or found), for texts.
    fn serving(&self) -> Option<String> {
        self.ready
            .as_ref()
            .map(|r| r.base.clone())
            .or_else(|| self.found.as_ref().map(|f| f.0.clone()))
    }

    fn models_key(&mut self, code: KeyCode) {
        let vis = self.visible_rows();
        // one row more than the models: the search
        let last = vis.len();
        match code {
            KeyCode::Up | KeyCode::Char('k') => {
                self.model_sel = self.model_sel.saturating_sub(1);
                self.err = None; // it belonged to the row before
            }
            KeyCode::Down | KeyCode::Char('j') => {
                self.model_sel = (self.model_sel + 1).min(last);
                self.err = None;
            }
            KeyCode::PageUp => self.model_sel = self.model_sel.saturating_sub(10),
            KeyCode::PageDown => self.model_sel = (self.model_sel + 10).min(last),
            KeyCode::Enter => {
                if self.model_sel >= last {
                    self.err = None;
                    self.screen = Screen::Search;
                } else {
                    self.load_row(vis[self.model_sel]);
                }
            }
            KeyCode::Char('/') => {
                self.err = None;
                self.screen = Screen::Search
            }
            KeyCode::Char('o') => {
                self.only_local = !self.only_local;
                self.model_sel = 0;
            }
            KeyCode::Char('m') => {
                self.back = Screen::Models;
                self.screen = Screen::Machine
            }
            KeyCode::Esc => {
                self.err = None;
                self.screen = Screen::Start
            }
            _ => {}
        }
    }

    fn search_key(&mut self, code: KeyCode, mods: KeyModifiers) {
        match code {
            KeyCode::Esc => {
                self.err = None;
                self.screen = Screen::Models;
            }
            KeyCode::Down if !self.hits.is_empty() => {
                if self.in_list {
                    self.hit_sel = (self.hit_sel + 1).min(self.hits.len() - 1);
                } else {
                    self.in_list = true;
                }
            }
            KeyCode::Up if self.in_list => {
                if self.hit_sel == 0 {
                    self.in_list = false;
                } else {
                    self.hit_sel -= 1;
                }
            }
            KeyCode::Enter if !self.searching => {
                if self.in_list && !self.dirty {
                    if let Some(h) = self.hits.get(self.hit_sel) {
                        self.pick(h.0.clone());
                    }
                } else if !self.query.trim().is_empty() {
                    self.search();
                }
            }
            KeyCode::Backspace => {
                self.query.pop();
                self.in_list = false;
                self.dirty = true;
            }
            KeyCode::Char(c) if !mods.contains(KeyModifiers::CONTROL) => {
                self.query.push(c);
                self.in_list = false;
                self.dirty = true;
            }
            _ => {}
        }
    }

    fn chat_key(&mut self, code: KeyCode, mods: KeyModifiers) {
        let ctrl = mods.contains(KeyModifiers::CONTROL);
        match code {
            KeyCode::Enter if !self.busy && !self.input.trim().is_empty() => self.send(),
            KeyCode::Char('o') if ctrl => self.show_cmd = !self.show_cmd,
            // eject: stop the engine (or let go of one that was already running) and choose another model
            KeyCode::Char('e') if ctrl => {
                self.live_gen.fetch_add(1, Ordering::SeqCst);
                drop(self.server.take());
                if let Some(pid) = self.kept.take() {
                    flelink_core::orphans::stop_kept(&self.home, pid); // kept running by an earlier flelink: ours
                }
                if self.ready.as_ref().is_some_and(|r| !r.owned) {
                    self.found = None;
                }
                self.ready = None;
                self.load = None;
                self.turns.clear();
                self.reasoning.clear();
                self.input.clear();
                self.busy = false;
                self.show_cmd = false;
                self.err = None;
                self.live = running::Live::default();
                self.screen = Screen::Models;
            }
            KeyCode::PageUp => self.chat_scroll += 5,
            KeyCode::PageDown => self.chat_scroll = self.chat_scroll.saturating_sub(5),
            KeyCode::Backspace => {
                self.input.pop();
            }
            KeyCode::Esc => {
                if self.input.is_empty() {
                    self.screen = Screen::Start; // the model keeps running; Start offers the way back
                    self.start_sel = 0;
                } else {
                    self.input.clear()
                }
            }
            KeyCode::Char('?') if self.input.is_empty() => self.help = true,
            KeyCode::Char(c) if !ctrl => self.input.push(c),
            _ => {}
        }
    }

    fn on_mouse(&mut self, m: MouseEvent) {
        if self.ask_quit {
            if matches!(m.kind, MouseEventKind::Down(_)) {
                self.ask_quit = false;
            }
            return;
        }
        if self.help {
            if matches!(m.kind, MouseEventKind::Down(_)) {
                self.help = false;
            }
            return;
        }
        match m.kind {
            MouseEventKind::ScrollUp => match self.screen {
                Screen::Chat => self.chat_scroll += 3,
                Screen::Start => self.start_key(KeyCode::Up),
                Screen::Models => self.models_key(KeyCode::Up),
                Screen::Search => self.search_key(KeyCode::Up, KeyModifiers::NONE),
                _ => {}
            },
            MouseEventKind::ScrollDown => match self.screen {
                Screen::Chat => self.chat_scroll = self.chat_scroll.saturating_sub(3),
                Screen::Start => self.start_key(KeyCode::Down),
                Screen::Models => self.models_key(KeyCode::Down),
                Screen::Search => self.search_key(KeyCode::Down, KeyModifiers::NONE),
                _ => {}
            },
            MouseEventKind::Down(MouseButton::Left) => {
                let Some(&(_, i)) = self.targets.iter().find(|(y, _)| *y == m.row) else {
                    return;
                };
                // a click selects, a click on the selected row opens it
                match self.screen {
                    Screen::Start => {
                        if self.start_sel == i {
                            self.start_activate();
                        } else {
                            self.start_sel = i;
                        }
                    }
                    Screen::Models => {
                        if self.model_sel == i {
                            self.models_key(KeyCode::Enter);
                        } else {
                            self.model_sel = i;
                            self.err = None;
                        }
                    }
                    Screen::Search => {
                        if self.in_list && self.hit_sel == i {
                            self.search_key(KeyCode::Enter, KeyModifiers::NONE);
                        } else {
                            self.in_list = true;
                            self.dirty = false;
                            self.hit_sel = i;
                        }
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    }

    /// Show the chat for a model that serves at `base`; `owned` when this window started it.
    /// Whether q asks first: a model of ours is open (started here, or kept running by an earlier `flelink`). Not on
    /// Windows, where nothing would find the engine again.
    fn can_keep(&self) -> bool {
        cfg!(unix)
            && self.ready.is_some()
            && (self.ready.as_ref().is_some_and(|r| r.owned) && self.server.is_some()
                || self.kept.is_some())
    }

    /// The model's name as the header shows it: a recipe's short name, else what the engine says.
    fn shown_model(&self) -> String {
        let Some(r) = &self.ready else {
            return String::new();
        };
        self.rows
            .iter()
            .find(|row| row.recipe.id == r.model && !row.recipe.name.is_empty())
            .map(|row| row.recipe.name.clone())
            .unwrap_or_else(|| r.model.clone())
    }

    /// q, then Enter: close the window and leave the model running for the next `flelink` and any program on its API.
    fn quit_keeping(&mut self) {
        let base = self
            .ready
            .as_ref()
            .map(|r| r.base.clone())
            .unwrap_or_default();
        let name = self.shown_model();
        if let Some(s) = self.server.take() {
            s.keep_running();
        }
        self.farewell = Some(format!(
            "{name} keeps running: {base}/v1 (OpenAI API). Run `flelink` to open it again; quit there with q, then s, to stop it."
        ));
        self.quit = true;
    }

    fn open_running(&mut self, base: String, model: String, owned: bool) {
        self.kept = if owned {
            None
        } else {
            flelink_core::orphans::kept(&self.home)
                .into_iter()
                .find(|(_, b)| *b == base)
                .map(|(pid, _)| pid)
        };
        self.ready = Some(Ready {
            base,
            engine: if owned {
                String::new()
            } else {
                "already running".into()
            },
            model,
            command: String::new(),
            owned,
        });
        self.turns.clear();
        self.screen = Screen::Chat;
        self.start_live();
    }

    /// Read the engine's live numbers about twice a second while the chat is open (a new start ends the old reader).
    fn start_live(&mut self) {
        let Some(r) = &self.ready else { return };
        let my = self.live_gen.fetch_add(1, Ordering::SeqCst) + 1;
        self.live = running::Live::default();
        let (tx, gen, base) = (self.tx.clone(), self.live_gen.clone(), r.base.clone());
        let n_nvidia = self
            .sys
            .gpus
            .iter()
            .filter(|g| g.vendor == "nvidia")
            .count();
        std::thread::spawn(move || running::poll(&base, &gen, my, &tx, n_nvidia));
    }

    /// Load a row of the table (or of the Start screen): refused before anything is downloaded when it is too big.
    fn load_row(&mut self, i: usize) {
        let row = &self.rows[i];
        if row.fit.verdict == pick::Verdict::TooBig {
            let why = if row.fit.by_recipe {
                row.recipe.fit_reason(&self.home.join("models"), &self.sys)
            } else {
                Some(row.fit.advice.clone())
            };
            self.err = Some(format!(
                "{} does not fit this computer. {}",
                row.name(),
                why.unwrap_or_default()
            ));
            return;
        }
        let r = row.recipe.clone();
        self.begin_load(r);
    }

    /// Download what is missing, start the engine, open the chat: the same for a recipe and a found model.
    fn begin_load(&mut self, r: Recipe) {
        // one engine at a time: one started here stops first; one that was already running is only let go of
        self.live_gen.fetch_add(1, Ordering::SeqCst);
        drop(self.server.take());
        self.kept = None; // the start clears away an engine kept running before (orphans::reap)
        self.recent = recent::started(&self.home, &r.id);
        self.ready = None;
        self.turns.clear();
        self.err = None;
        self.info = None;
        self.load = Some(loading::Load::new(&r, &self.home.join("models")));
        self.screen = Screen::Loading;
        let (tx, home) = (self.tx.clone(), self.home.clone());
        std::thread::spawn(move || {
            let tx2 = tx.clone();
            match flelink_core::flow::ensure_and_start_recipe(&home, &r, &mut |e| {
                let _ = tx2.send(Msg::Ev(e));
            }) {
                Ok(srv) => {
                    let _ = tx.send(Msg::Srv(srv));
                }
                Err(e) => {
                    let _ = tx.send(Msg::Err(format!("{e:#}")));
                }
            }
        });
    }

    fn search(&mut self) {
        self.searching = true;
        self.err = None;
        let (tx, q) = (self.tx.clone(), self.query.trim().to_string());
        std::thread::spawn(move || {
            let r = flelink_api::hf::search(&q, 12, "").map(|v| {
                v.iter()
                    .map(|h| {
                        let id = h["id"].as_str().unwrap_or("").to_string();
                        let dl = h["downloads"].as_u64().unwrap_or(0);
                        (id.clone(), format!("{:>8}   {id}", found::compact(dl)))
                    })
                    .filter(|(id, _)| !id.is_empty())
                    .collect()
            });
            let _ = tx.send(Msg::Hits(r));
        });
    }

    /// A found repo: look at its files, take the quantisation that fits this machine and turn it into a recipe.
    fn pick(&mut self, repo: String) {
        self.searching = true;
        self.err = None;
        let (tx, ram) = (self.tx.clone(), self.sys.ram_bytes);
        std::thread::spawn(move || {
            let r = (|| {
                let files = flelink_api::hf::tree(&repo, "main", "")?;
                let groups = flelink_api::hf::gguf_groups(&files, "Q4_K_M");
                let g = found::pick_group(&groups, ram).ok_or_else(|| {
                    format!(
                        "No quantisation of {repo} fits this machine ({} memory).",
                        system::gib(ram)
                    )
                })?;
                let paths: Vec<String> = g["files"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(|f| f["path"].as_str().map(|p| p.to_string()))
                    .collect();
                let toml = found::recipe_toml(&repo, &paths, g["size"].as_u64().unwrap_or(0));
                Recipe::parse(&toml, "search")
                    .map(Box::new)
                    .map_err(|e| format!("{e:#}"))
            })();
            let _ = tx.send(Msg::Picked(r));
        });
    }

    fn send(&mut self) {
        let Some(r) = &self.ready else { return };
        let text = std::mem::take(&mut self.input);
        self.turns.push(Turn {
            user: true,
            text,
            thought: None,
        });
        let hist: Vec<(String, String)> = self
            .turns
            .iter()
            .map(|t| {
                (
                    if t.user { "user" } else { "assistant" }.to_string(),
                    t.text.clone(),
                )
            })
            .collect();
        self.turns.push(Turn {
            user: false,
            text: String::new(),
            thought: None,
        });
        self.reasoning.clear();
        self.sent_at = Some(Instant::now());
        self.busy = true;
        self.err = None;
        self.chat_scroll = 0;
        let (tx, base, model) = (self.tx.clone(), r.base.clone(), r.model.clone());
        std::thread::spawn(move || {
            let t2 = tx.clone();
            let res = chat::stream(&base, &model, &hist, &mut |r, t| {
                let _ = t2.send(Msg::Tok(r, t.to_string()));
            });
            if res.as_ref().is_ok_and(|s| s.tokens > 0) {
                flelink_core::count::first_answer();
            }
            let _ = tx.send(Msg::Done(res.map_err(|e| format!("{e:#}"))));
        });
    }

    fn draw(&mut self, f: &mut Frame) {
        let area = f.area();
        let mut g = draw::G {
            buf: f.buffer_mut(),
            area,
        };
        self.targets.clear();
        match self.screen {
            Screen::Start => self.draw_start(&mut g),
            Screen::Machine => self.draw_machine(&mut g),
            Screen::Models => self.draw_models(&mut g),
            Screen::Search => self.draw_search(&mut g),
            Screen::Loading => self.draw_loading(&mut g),
            Screen::Chat => self.draw_chat(&mut g),
        }
        if self.help {
            let rows = self.help_rows();
            draw::help_box(&mut g, "Keys", &rows);
        }
        if self.ask_quit {
            let keep = format!("keep {} running in the background", self.shown_model());
            let rows = [
                ("Enter", keep.as_str()),
                ("s", "stop it and quit"),
                ("Esc", "stay here"),
            ];
            draw::help_box(&mut g, "Quit", &rows);
        }
    }

    fn help_rows(&self) -> Vec<(&'static str, &'static str)> {
        let mut v: Vec<(&str, &str)> = match self.screen {
            Screen::Start => vec![
                ("↑ ↓, wheel", "choose"),
                ("Enter, click", "start, open or go there"),
                ("/", "search Hugging Face"),
                ("m", "what this computer has"),
                ("u, l", "when FLE 2.0 is out: how to install it, or not now"),
            ],
            Screen::Machine => vec![("Esc", "back")],
            Screen::Models => vec![
                ("↑ ↓, PgUp PgDn", "choose"),
                ("Enter, click", "download what is missing and start"),
                ("/", "search Hugging Face"),
                ("o", "only the models already on this computer"),
                ("Esc", "back to Start"),
            ],
            Screen::Search => vec![
                ("type, Enter", "search"),
                ("↓ ↑", "go through the results"),
                ("Enter", "load the result"),
                ("Esc", "back to the models"),
            ],
            Screen::Loading => vec![
                ("l", "show the engine log"),
                ("q, Ctrl+C", "stop and quit; finished downloads stay"),
            ],
            Screen::Chat => vec![
                ("Enter", "send"),
                ("PgUp PgDn, wheel", "scroll the chat"),
                ("Esc", "clear the line; on an empty line: Start"),
                ("Ctrl+O", "API address and the start command"),
                ("Ctrl+E", "stop this model and choose another"),
                ("?", "this help (on an empty line)"),
            ],
        };
        if !matches!(self.screen, Screen::Search | Screen::Chat) {
            v.push(("1 2 3 4", "Start, Models, Loading, Chat"));
            v.push(("?", "this help"));
            v.push(("q", "quit; a model of ours may keep running"));
        }
        v.push((
            "Ctrl+C",
            "quit (a model started here stops, one found running keeps running)",
        ));
        v.push(("Shift+drag", "select text despite the mouse"));
        v
    }
}

#[cfg(test)]
mod screen_tests {
    use super::*;
    use ratatui::{backend::TestBackend, buffer::Buffer, style::Color, Terminal};

    fn render(app: &mut App) -> Buffer {
        let mut t = Terminal::new(TestBackend::new(112, 32)).unwrap();
        t.draw(|f| app.draw(f)).unwrap();
        t.backend().buffer().clone()
    }

    fn text(b: &Buffer) -> String {
        (0..b.area.height)
            .map(|y| {
                (0..b.area.width)
                    .map(|x| b[(x, y)].symbol().to_string())
                    .collect::<String>()
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    fn css(c: Color) -> Option<String> {
        let Color::Indexed(n) = c else { return None };
        let lv = [0, 95, 135, 175, 215, 255];
        Some(match n {
            0..=15 => return None,
            16..=231 => {
                let n = n - 16;
                format!(
                    "#{:02x}{:02x}{:02x}",
                    lv[(n / 36) as usize],
                    lv[(n / 6 % 6) as usize],
                    lv[(n % 6) as usize]
                )
            }
            _ => {
                let v = 8 + (n as u32 - 232) * 10;
                format!("#{v:02x}{v:02x}{v:02x}")
            }
        })
    }

    /// With FLE_TUI_SHOTS=<folder>: the screen as an HTML page, for pictures of the screens.
    fn save(name: &str, b: &Buffer) {
        let Some(dir) = std::env::var_os("FLE_TUI_SHOTS") else {
            return;
        };
        let mut rows = vec![];
        for y in 0..b.area.height {
            let mut s = String::new();
            for x in 0..b.area.width {
                let c = &b[(x, y)];
                let mut st = String::new();
                if let Some(f) = css(c.fg) {
                    st.push_str(&format!("color:{f};"));
                }
                if let Some(bg) = css(c.bg) {
                    st.push_str(&format!("background:{bg};"));
                }
                if c.modifier.contains(ratatui::style::Modifier::BOLD) {
                    st.push_str("font-weight:700;");
                }
                let sym = match c.symbol() {
                    "<" => "&lt;",
                    ">" => "&gt;",
                    "&" => "&amp;",
                    s => s,
                };
                if st.is_empty() {
                    s.push_str(sym);
                } else {
                    s.push_str(&format!("<span style=\"{st}\">{sym}</span>"));
                }
            }
            rows.push(s);
        }
        let page = format!(
            "<!doctype html><meta charset=utf-8><title>{name}</title><style>body{{margin:0;background:#0b0e14}}pre{{margin:0;padding:14px 16px;font:15px/1.25 'DejaVu Sans Mono',monospace;color:#d0d4dc;background:#0b0e14;width:max-content}}</style><pre>{}</pre>",
            rows.join("\n")
        );
        let _ = std::fs::write(PathBuf::from(dir).join(format!("{name}.html")), page);
    }

    #[test]
    #[cfg(unix)] // on Windows q stops as before: nothing there would find the engine again
    fn q_asks_before_leaving_a_model_of_ours_running() {
        let home = std::env::temp_dir().join(format!("flelink-tui-quit-{}", std::process::id()));
        let mut app = new_app(&home);
        app.looked = true;
        let open = |app: &mut App, kept: Option<u32>| {
            app.ready = Some(Ready {
                base: "http://127.0.0.1:8080".into(),
                engine: "already running".into(),
                model: "tess".into(),
                command: String::new(),
                owned: false,
            });
            app.kept = kept;
            app.screen = Screen::Start;
            app.quit = false;
        };
        // a model someone else started: q simply quits, it keeps running as before
        open(&mut app, None);
        app.on_key(KeyCode::Char('q'), KeyModifiers::NONE);
        assert!(app.quit && !app.ask_quit && app.farewell.is_none());
        // one an earlier flelink kept running: q asks; Esc stays
        open(&mut app, Some(999_999_996));
        app.on_key(KeyCode::Char('q'), KeyModifiers::NONE);
        assert!(app.ask_quit && !app.quit);
        let t = text(&render(&mut app));
        assert!(t.contains("keep tess running") && t.contains("stop it and quit"));
        app.on_key(KeyCode::Esc, KeyModifiers::NONE);
        assert!(!app.ask_quit && !app.quit);
        // Enter keeps it and says where it answers
        app.on_key(KeyCode::Char('q'), KeyModifiers::NONE);
        app.on_key(KeyCode::Enter, KeyModifiers::NONE);
        assert!(app.quit);
        let said = app.farewell.clone().unwrap_or_default();
        assert!(said.contains("http://127.0.0.1:8080/v1"), "{said}");
        // s stops it (here: a pid that no longer runs, so only its note goes)
        open(&mut app, Some(999_999_996));
        app.on_key(KeyCode::Char('q'), KeyModifiers::NONE);
        app.on_key(KeyCode::Char('s'), KeyModifiers::NONE);
        assert!(app.quit && app.kept.is_none());
    }

    #[test]
    #[ignore = "FLE Link 2.x: the bridge to FLE 2.0 is for FLE Link 0.1.x; a 2.x program shows none"]
    fn the_bridge_to_fle2_shows_only_when_a_notice_exists_and_later_hides_it() {
        let home = std::env::temp_dir().join(format!("flelink-tui-fle2-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&home);
        std::fs::create_dir_all(&home).unwrap();
        std::fs::write(
            home.join("flelink-update-check.json"),
            r#"{"v": 1, "fle2": {"version": "2.0.0", "tag": "v2.0.0", "notes": ""}}"#,
        )
        .unwrap();
        let mut app = new_app(&home);
        app.looked = true;
        // no FLE 2.x release: nothing on the Start screen, and the keys do nothing
        assert!(!text(&render(&mut app)).contains("FLE 2.0"));
        app.on_key(KeyCode::Char('u'), KeyModifiers::NONE);
        assert!(app.info.is_none());
        // without the notice `u` is a letter for the line FLE Link answers (tui/guide.rs); Esc clears it
        assert_eq!(app.ask, "u");
        app.on_key(KeyCode::Esc, KeyModifiers::NONE);
        assert!(app.ask.is_empty());
        // a release exists: the line is there, `u` names the command and installs nothing
        app.on_msg(Msg::Fle2(Some(flelink_api::updates::Fle2Notice {
            version: "2.0.0".into(),
            url: "https://github.com/sirfyyn/FastLocalExperts/releases/tag/v2.0.0".into(),
            command: flelink_api::updates::installer_command().into(),
        })));
        let t = text(&render(&mut app));
        assert!(
            t.contains("FLE 2.0 is out") && t.contains("u: how to install"),
            "{t}"
        );
        app.on_key(KeyCode::Char('u'), KeyModifiers::NONE);
        assert!(app
            .info
            .as_deref()
            .unwrap()
            .contains(flelink_api::updates::installer_command()));
        assert!(app.fle2.is_some());
        save("1-start-fle2", &render(&mut app));
        // "not now": the line goes and the choice is kept for the next start
        app.on_key(KeyCode::Char('l'), KeyModifiers::NONE);
        assert!(app.fle2.is_none());
        assert!(!text(&render(&mut app)).contains("FLE 2.0 is out"));
        assert_eq!(
            std::fs::read_to_string(home.join("flelink-fle2-later"))
                .unwrap()
                .trim(),
            "2.0.0"
        );
        let _ = std::fs::remove_dir_all(&home);

        // nothing could be saved (no release in the file): the line stays and no "OK" is said
        let bare = std::env::temp_dir().join(format!("flelink-tui-fle2b-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&bare);
        std::fs::create_dir_all(&bare).unwrap();
        let mut app = new_app(&bare);
        app.looked = true;
        app.on_msg(Msg::Fle2(Some(flelink_api::updates::Fle2Notice {
            version: "2.0.0".into(),
            url: String::new(),
            command: flelink_api::updates::installer_command().into(),
        })));
        app.on_key(KeyCode::Char('l'), KeyModifiers::NONE);
        assert!(app.fle2.is_some());
        let said = app.info.clone().unwrap();
        assert!(
            said.starts_with("Could not save") && !said.contains("OK"),
            "{said}"
        );
        assert!(!bare.join("flelink-fle2-later").exists());
        // the startup line fits 80 columns
        let line = text(&render(&mut app))
            .lines()
            .find(|l| l.contains("FLE 2.0 is out"))
            .unwrap()
            .trim_end()
            .to_string();
        assert!(line.chars().count() <= 80, "{line}");
        let _ = std::fs::remove_dir_all(&bare);
    }

    #[test]
    fn models_started_before_come_first_with_your_own_speed() {
        let home = std::env::temp_dir().join(format!("flelink-tui-recent-{}", std::process::id()));
        let mut app = new_app(&home);
        app.looked = true;
        let rec = app.rec.unwrap_or(0);
        let id = app.rows[rec].recipe.id.clone();
        app.recent = vec![
            recent::Used {
                id: "gone-from-the-catalog".into(),
                at: 0,
                tok_s: None,
            },
            recent::Used {
                id: id.clone(),
                at: 1_700_000_000,
                tok_s: Some(238.4),
            },
        ];
        let items = app.start_items();
        // the model started before is first, and the suggestion is not listed a second time
        assert_eq!(items.first(), Some(&StartItem::Recent(rec)));
        assert!(!items.contains(&StartItem::Recipe(rec)));
        let t = text(&render(&mut app));
        assert!(t.contains("Recently used") && t.contains("238.4 tok/s") && t.contains("yours ·"));
        assert!(t.contains("For this computer") && t.contains("Enter starts"));
        save("1-start-recent", &render(&mut app));
    }

    #[test]
    fn every_screen_draws_in_112_by_32() {
        let home = std::env::temp_dir().join(format!("flelink-tui-screens-{}", std::process::id()));
        let mut app = new_app(&home);
        app.looked = true;
        let b = render(&mut app);
        assert!(text(&b).contains("For this computer"));
        assert!(text(&b).contains("Choose another model"));
        save("1-start", &b);

        app.screen = Screen::Models;
        let b = render(&mut app);
        assert!(text(&b).contains("ON THIS COMPUTER"));
        assert!(text(&b).contains("Search Hugging Face"));
        save("2-models", &b);

        // loading: the engine is there, the model is half way down
        let r = app.rows[app.rec.unwrap_or(0)].recipe.clone();
        let mut l = loading::Load::new(&r, &home.join("models"));
        for s in [
            "Engine: FLE (CUDA) - the fastest on an NVIDIA card".to_string(),
            "Engine line: dense (v1.3.0 or newer)".to_string(),
            format!("Downloading {} ({})", r.title, system::gib(r.model.size)),
        ] {
            l.on_event(&Event::Step(s));
        }
        let total = r.model.size.max(1);
        l.on_event(&Event::Progress {
            label: "model".into(),
            done: total / 5 * 2,
            total,
        });
        std::thread::sleep(Duration::from_millis(700));
        l.on_event(&Event::Progress {
            label: "model".into(),
            done: total / 5 * 2 + 290_000_000,
            total,
        });
        l.on_event(&Event::Log("waiting for the model".into()));
        app.load = Some(l);
        app.screen = Screen::Loading;
        let b = render(&mut app);
        let t = text(&b);
        assert!(t.contains("Draft head") && t.contains("Warm up"));
        assert!(t.contains("MB/s"), "{t}");
        save("3-loading", &b);

        // running, without a server: the chat and the live column draw
        app.ready = Some(Ready {
            base: "http://127.0.0.1:8080".into(),
            engine: "FLE".into(),
            model: "tess-35b-a3b".into(),
            command: "llama-server -m tess.gguf".into(),
            owned: true,
        });
        app.turns = vec![
            Turn {
                user: true,
                text: "Build me a pagoda in three.js, one HTML file.".into(),
                thought: None,
            },
            Turn {
                user: false,
                text: "Here is a pagoda in three.js.".into(),
                thought: Some(2.1),
            },
        ];
        app.screen = Screen::Chat;
        let b = render(&mut app);
        let t = text(&b);
        assert!(t.contains("you") && t.contains("thought for 2.1 s"));
        assert!(t.contains("127.0.0.1:8080/v1"));
        save("4-running", &b);

        app.help = true;
        let b = render(&mut app);
        assert!(text(&b).contains("Keys"));
        let _ = std::fs::remove_dir_all(&home);
    }
}
