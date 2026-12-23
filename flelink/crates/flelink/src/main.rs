mod benchcmd;
mod code;
mod demo;
mod mcp;
mod tui;

use anyhow::Result;
use clap::{Parser, Subcommand};
use flelink_core::{catalog, chat, data_dir, engines, flow, system, Event};
use std::io::Write;

mod plancmd;
mod statuscmd;
mod uninstallcmd;

#[derive(Parser)]
#[command(
    name = "flelink",
    version,
    about = "Run large language models locally. No flags, no variables: just `flelink`.",
    after_help = "Start with `flelink` (the terminal interface) or `flelink studio` (the browser). The commands from `recipe` down look closer: the plan behind a start, model files, measurements.\n\nWhere things are: `flelink system` prints the data folder (engines, models, chats, logs); the settings of the command line are in ~/.config/fle. Something wrong? `flelink doctor MODEL` checks model, engine, memory and disk."
)]
struct Cli {
    /// Keep engines, models and logs in this folder (default: per-user app data)
    #[arg(long, global = true)]
    home: Option<std::path::PathBuf>,
    /// Without a command: open the chat and live numbers of a server that already runs (it keeps running on quit)
    #[arg(long, value_name = "URL")]
    attach: Option<String>,
    #[command(subcommand)]
    cmd: Option<Cmd>,
}

#[derive(Subcommand)]
enum ConfigAction {
    /// print the config path
    Path,
    /// write a default config
    Init {
        #[arg(long)]
        force: bool,
    },
    /// show the effective settings
    Show,
    /// set KEY VALUE
    Set { key: String, value: String },
    /// remove KEY
    Unset { key: String },
    /// open the file in $EDITOR
    Edit,
}

#[derive(Subcommand)]
enum Cmd {
    /// Show or change the global settings (~/.config/fle/config.toml)
    #[command(display_order = 12)]
    Config {
        /// use another config file
        #[arg(long, global = true, value_name = "FILE")]
        config: Option<String>,
        #[arg(long, global = true)]
        json: bool,
        #[command(subcommand)]
        action: ConfigAction,
    },
    /// Install the newest FLE Link (checked against the signed release list); `--check` only says whether there is one
    #[command(display_order = 10)]
    Update {
        /// only say whether a newer version is out
        #[arg(long)]
        check: bool,
        /// also take pre-releases
        #[arg(long)]
        pre: bool,
    },
    /// What the engine that serves here is doing: state, speed, context, memory, expert cache (FLE's own screen when it has one)
    #[command(display_order = 4)]
    Status {
        /// the server to show (default: the one `flelink` would open, a Studio's engine, ports 8642-8645 and 8080-8089)
        url: Option<String>,
        /// print one text block and exit (also without a terminal, for scripts and ssh)
        #[arg(long)]
        once: bool,
        /// print one JSON object and exit
        #[arg(long)]
        json: bool,
        /// seconds between two readings
        #[arg(long, value_name = "SEC")]
        interval: Option<f64>,
    },
    /// Measure a model here: reading and writing speed, drafts, memory and 48 plain questions; `--share` offers the result
    /// to the open quant database on flelink.run (shows everything first, asks, CC0). Without a model: what serves here
    #[command(display_order = 5)]
    Bench {
        /// a recipe id, a .gguf file, a .toml recipe or an https:// URL of one (loaded for the measurement); none: the
        /// server already running
        model: Option<String>,
        /// the server to measure instead (default: the one `flelink status` finds)
        #[arg(long, value_name = "URL")]
        url: Option<String>,
        /// measured runs (after one warm-up)
        #[arg(long, default_value_t = 3)]
        runs: usize,
        /// speed only, without the 48 questions
        #[arg(long)]
        quick: bool,
        /// measure against a second model (recipe or .gguf) in the order A, B, B, A, speed only, and print the difference
        /// with a 95 % interval
        #[arg(long, value_name = "MODEL")]
        compare: Option<String>,
        /// print the record as JSON
        #[arg(long)]
        json: bool,
        /// also write the record to this file
        #[arg(long, value_name = "FILE")]
        output: Option<std::path::PathBuf>,
        /// offer the result to the open quant database (shows it, asks; nothing is sent without a yes)
        #[arg(long)]
        share: bool,
        /// with --share: send without asking; with a model from a URL or file: start it without asking
        #[arg(long)]
        yes: bool,
    },
    // FLE 2.x: no `completions` (one dependency less in the FLE 2.0 package; FLE Link 0.1.x keeps it)
    /// Remove FLE Link from this computer: shows what is where and how big, asks once, then removes it
    #[command(display_order = 24)]
    Uninstall {
        /// keep the downloaded models (for a later install)
        #[arg(long)]
        keep_models: bool,
        /// do not ask
        #[arg(long)]
        yes: bool,
    },
    /// The models FLE Link knows, and whether each fits this machine
    #[command(display_order = 5)]
    Models,
    /// Plugins in <data>/plugins: the engines and recipes each one brings
    #[command(display_order = 13)]
    Plugins,
    /// Recipes: a model with its engine and start settings (built in, in <data>/recipes, or from a plugin)
    #[command(display_order = 6)]
    Recipes,
    /// Print a recipe as TOML, to share it or to save a changed copy in <data>/recipes
    #[command(display_order = 16)]
    Recipe {
        /// recipe id, a .toml file or an https:// URL
        recipe: String,
    },
    /// Load a model (a recipe id or a part of one, a .toml recipe or an https:// URL to one) and serve it (OpenAI-compatible API) until Ctrl+C; without a model: list the recipes
    #[command(display_order = 1)]
    Run {
        model: Option<String>,
        /// start a recipe from a URL or a file without asking
        #[arg(long)]
        yes: bool,
    },
    /// An MCP server on stdin/stdout: lets a coding agent list, download, load and stop models, read the log and change settings (frozen, not in the overview)
    #[command(display_order = 15, hide = true)]
    Mcp {
        /// the data folder of the Studio to drive (default: per-user app data)
        #[arg(long, value_name = "DIR")]
        home: Option<std::path::PathBuf>,
    },
    /// Work on the project in this folder with FLE Durable (frozen, not in the overview; it stays its own program, each folder keeps its conversation)
    #[command(display_order = 4, hide = true)]
    Code {
        /// a recipe to load for the session; without one, the model already running
        model: Option<String>,
        /// the folder of FLE Durable, remembered from then on
        #[arg(long, value_name = "DIR")]
        durable: Option<std::path::PathBuf>,
        /// fetch and set up FLE Durable, then stop
        #[arg(long)]
        setup: bool,
        /// no questions: install FLE Durable and start a recipe from a URL or a file
        #[arg(long)]
        yes: bool,
    },
    /// Always on: start FLE Link at login, with the last model and the agent
    #[command(display_order = 11)]
    Service {
        #[command(subcommand)]
        what: ServiceCmd,
    },
    /// Set up Claude Code, Codex, OpenCode, pi or any other app for the model FLE Link serves (OpenAI and Anthropic API)
    #[command(display_order = 9)]
    Connect {
        /// one of claude, codex, opencode, pi, api, mcp; all when left out
        tool: Option<String>,
        /// the address to use instead of the one found running (e.g. http://192.168.1.20:8642)
        #[arg(long)]
        url: Option<String>,
        /// the model name to use instead of the one the server reports
        #[arg(long)]
        model: Option<String>,
    },
    /// Read a model's header: architecture, parts, expert bytes, KV cache, and whether it fits here (no weights are loaded)
    #[command(display_order = 20)]
    Inspect {
        /// model file, first shard, or the folder that contains the shards
        model: std::path::PathBuf,
        #[arg(long)]
        json: bool,
        /// context in tokens for the fit check (default: the model's own, at most 32768)
        #[arg(long)]
        ctx: Option<u32>,
    },
    /// Check parts, tensor count, offsets and tensor types of a model file
    #[command(display_order = 21)]
    Verify {
        model: std::path::PathBuf,
        #[arg(long)]
        json: bool,
    },
    /// Start the Studio: the web page and the local API (`http://127.0.0.1:8642`)
    #[command(display_order = 3)]
    Studio {
        /// data folder (settings, chats, engines, models); default: per-user app data
        #[arg(long, value_name = "DIR")]
        home: Option<std::path::PathBuf>,
        /// address to listen on; 0.0.0.0 opens it to the network (other machines need the access key)
        #[arg(long)]
        host: Option<String>,
        /// in host mode: plain http instead of https with a certificate of its own
        #[arg(long)]
        no_tls: bool,
        /// port (default 8642; the next free one when it is taken)
        #[arg(long)]
        port: Option<u16>,
        /// do not open the browser
        #[arg(long)]
        no_browser: bool,
        /// use an already running llama.cpp / FLE server
        #[arg(long, value_name = "URL")]
        attach: Option<String>,
        /// serve the page from this folder instead of the copy inside the binary
        #[arg(long, value_name = "DIR", hide = true)]
        web_dir: Option<std::path::PathBuf>,
        /// demo mode: the page takes steps from `flelink demo` (for recordings of the real Studio)
        #[arg(long)]
        demo: bool,
    },
    /// A pairing code for another FLE Link (valid 10 minutes, one use); the host side of Remote access
    #[command(display_order = 14)]
    PairCode,
    /// Show the llama-server command and the numbers behind it
    #[command(display_order = 17)]
    Plan(Box<plancmd::PlanArgs>),
    /// Check model, engine, memory, disk and the command that would start
    #[command(display_order = 8)]
    Doctor {
        #[command(flatten)]
        common: plancmd::Common,
        /// exit 1 on warnings too
        #[arg(long)]
        strict: bool,
    },
    /// What this computer has and which engines FLE Link could install
    #[command(display_order = 7)]
    System,
    /// Start llama-server with the plan
    #[command(display_order = 18)]
    Serve {
        #[command(flatten)]
        plan: Box<plancmd::PlanArgs>,
        /// print the plan, do not start
        #[arg(long)]
        dry_run: bool,
        /// skip doctor before starting
        #[arg(long)]
        no_preflight: bool,
        /// start even if doctor finds a failure
        #[arg(long)]
        force: bool,
        /// with --fallback: how long to watch the start for a crash before leaving the server alone
        #[arg(long, default_value_t = 3600.0, value_name = "SEC")]
        ready_timeout: f64,
    },
    /// List the llama-server builds this program can find
    #[command(display_order = 19)]
    Engines {
        #[command(flatten)]
        common: plancmd::Common,
        /// also show candidate paths that do not exist
        #[arg(long)]
        all: bool,
    },
    /// Try computer use without an agent: a screenshot into a file, the mouse to the middle, optional text typed
    #[command(hide = true)]
    DesktopProbe {
        /// where the screenshot goes
        #[arg(long, default_value = "flelink-desktop-probe.png")]
        out: std::path::PathBuf,
        /// typed where the focus is, after two seconds
        #[arg(long)]
        tippen: Option<String>,
    },
    /// Download the MTP head and vocabulary for a known model
    #[command(hide = true)]
    FetchSidecars {
        #[command(flatten)]
        common: plancmd::Common,
        /// show what would be downloaded, change nothing
        #[arg(long)]
        dry_run: bool,
        /// replace files that are already there
        #[arg(long)]
        force: bool,
    },
    /// Write a redacted diagnostic report
    #[command(display_order = 23)]
    Report {
        #[command(flatten)]
        common: plancmd::Common,
        /// file to write, - for stdout
        #[arg(long, default_value = "-")]
        out: String,
        /// write a zip with report.json and plan.sh
        #[arg(long)]
        zip: bool,
    },
    /// Ask one question and print the answer (loads the model for the duration)
    #[command(display_order = 2)]
    Ask {
        /// a recipe id (`flelink recipes`) or a model id (`flelink models`), a .toml recipe or an https:// URL of one
        model: String,
        /// the question; without one it is read from stdin
        question: Vec<String>,
        /// start a recipe from a URL or a file without asking
        #[arg(long)]
        yes: bool,
        /// do not show the model's thinking, only the answer
        #[arg(long)]
        hide_thinking: bool,
    },
    /// Drive a Studio started with --demo (chat, page, preview, wait) and record the screen, for videos
    #[command(hide = true)]
    Demo {
        #[command(subcommand)]
        what: DemoCmd,
    },
}

#[derive(Subcommand)]
enum ServiceCmd {
    /// start at every login from now on
    On,
    /// no longer start at login
    Off,
    /// is it on?
    Status,
}

#[derive(Subcommand)]
enum DemoCmd {
    /// type a message into the chat and send it, as a person would
    Chat {
        text: String,
        #[arg(long)]
        max_tokens: Option<u32>,
        #[arg(long)]
        temperature: Option<f64>,
        /// wait until the answer is finished
        #[arg(long)]
        wait: bool,
        /// milliseconds per typed character (default 12)
        #[arg(long)]
        typing_ms: Option<u64>,
    },
    /// open a page of the Studio (/, /engine, /models, /settings …)
    Page { path: String },
    /// press Preview on the last answer that has a web page
    Preview,
    /// start a new chat
    New,
    /// scroll the page (pixels, negative = up)
    Scroll { dy: i64 },
    /// wait until the page has done every step and no answer is being written (max seconds, default 1800)
    Wait { max: Option<u64> },
    /// demo mode on or off, queue, whether an answer is being written
    Status,
    /// record the screen with the system's recorder: `start FILE [--window]`, `stop`
    Record {
        #[command(subcommand)]
        what: RecordCmd,
    },
}

#[derive(Subcommand)]
enum RecordCmd {
    Start {
        file: std::path::PathBuf,
        /// only the focused window (Hyprland), else the whole screen
        #[arg(long)]
        window: bool,
    },
    Stop,
}

/// Colours on stderr only for a terminal and only without NO_COLOR.
fn color() -> bool {
    use std::io::IsTerminal;
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::io::stderr().is_terminal() && std::env::var_os("NO_COLOR").is_none_or(|v| v.is_empty())
    })
}

fn paint(code: &str, text: &str) -> String {
    if color() {
        format!("\x1b[{code}m{text}\x1b[0m")
    } else {
        text.to_string()
    }
}

/// What the progress line needs to tell a speed: where this download started, and when.
struct Rate {
    label: String,
    t0: std::time::Instant,
    from: u64,
}
static RATE: std::sync::Mutex<Option<Rate>> = std::sync::Mutex::new(None);

fn eta(secs: f64) -> String {
    let s = secs.round() as u64;
    match s {
        0..=59 => format!("{s} s"),
        60..=3599 => format!("{} min {:02} s", s / 60, s % 60),
        _ => format!("{} h {:02} min", s / 3600, s % 3600 / 60),
    }
}

/// Done and total for the progress line, both in the unit of the total: an engine archive of 40 MB reads as MB, not
/// as "0.0 GiB", and a model as GiB from its first byte on.
fn sizes(done: u64, total: u64) -> (String, String) {
    if total < 1 << 30 {
        let mb = |b: u64| format!("{:.0} MB", b as f64 / 1e6);
        (mb(done), mb(total))
    } else {
        (system::gib(done), system::gib(total))
    }
}

fn print_event(e: &Event) {
    match e {
        Event::Step(s) => eprintln!("\n{} {s}", paint("1;35", "==>")),
        Event::Progress { label, done, total } => {
            let pct = if *total > 0 {
                *done as f64 * 100.0 / *total as f64
            } else {
                0.0
            };
            let mut r = RATE.lock().unwrap();
            if r.as_ref()
                .is_none_or(|r| r.label != *label || *done < r.from)
            {
                *r = Some(Rate {
                    label: label.clone(),
                    t0: std::time::Instant::now(),
                    from: *done,
                });
            }
            let rt = r.as_ref().unwrap();
            let secs = rt.t0.elapsed().as_secs_f64();
            let speed = if secs > 1.0 {
                (done - rt.from) as f64 / secs
            } else {
                0.0
            };
            let tail = if speed > 0.0 && *total > *done {
                format!(
                    "  {:.0} MB/s, {} left",
                    speed / 1e6,
                    eta((total - done) as f64 / speed)
                )
            } else {
                String::new()
            };
            let width = 24usize;
            let fill = ((pct / 100.0) * width as f64).round().min(width as f64) as usize;
            let bar = format!(
                "{}{}",
                paint("36", &"━".repeat(fill)),
                paint("2", &"━".repeat(width - fill))
            );
            let (d, t) = sizes(*done, *total);
            eprint!("\r    {label}  {bar} {pct:5.1} %  ({d} / {t}){tail}   ");
            let _ = std::io::stderr().flush();
        }
        Event::Log(l) => {
            let short: String = l.chars().take(110).collect();
            eprint!("\r    {}", paint("2", &format!("{short:<110}")))
        }
        Event::Ready {
            base,
            engine,
            model,
            command,
        } => {
            // an engine on the network asks for a key: say it here, where the address is
            let key = match flelink_core::server::started_key() {
                Some(k) => format!("API key {k}"),
                None => "no key needed".into(),
            };
            eprintln!(
                "\n\n{} {model} on {engine}\n  API: {}   (OpenAI- and Anthropic-compatible, {key}; `flelink connect` sets up your tools)\n  Command (shown, never needed):\n    {}",
                paint("1;32", "Ready:"),
                paint("1", &format!("{base}/v1")),
                paint("2", command)
            );
        }
    }
}

pub fn main() {
    if let Err(e) = run() {
        // like the Python helper: "<program>: message", then "hint: ..."; exit code 2. The name is the one it was called
        // by, so `fle` still says "fle:" and `flelink` says "flelink:".
        let prog = std::env::args_os()
            .next()
            .and_then(|a| {
                std::path::Path::new(&a)
                    .file_stem()
                    .map(|s| s.to_string_lossy().to_string())
            })
            .filter(|s| s == "fle")
            .unwrap_or_else(|| "flelink".into());
        if let Some(fe) = e.downcast_ref::<flelink_core::FleError>() {
            eprintln!("{prog}: {fe}");
            if !fe.hint.is_empty() {
                eprintln!("hint: {}", fe.hint);
            }
        } else {
            // an error nobody wrote a hint for: say where help comes from, with the report that makes it quick
            eprintln!("{prog}: {e:#}");
            eprintln!("{}", help_line(&prog));
        }
        std::process::exit(2);
    }
}

/// The last line of an unexpected error: what to run, and where to take it.
fn help_line(prog: &str) -> String {
    format!(
        "help: `{prog} doctor` checks this computer; `{prog} report --zip` writes a report (keys removed) to attach at {}",
        "https://github.com/sirfyyn/flelink/issues/new"
    )
}

fn run_config(config: Option<String>, json: bool, action: ConfigAction) -> Result<()> {
    use flelink_core::{config, FleError};
    let path = config::config_path(config.as_deref());
    match action {
        ConfigAction::Path => println!("{}", path.display()),
        ConfigAction::Init { force } => {
            if path.exists() && !force {
                return Err(FleError::new(
                    format!("{} already exists", path.display()),
                    "Use --force to replace it.",
                )
                .into());
            }
            let (data, _) = config::load(config.as_deref())?;
            println!("{}", config::save(&data, config.as_deref())?.display());
        }
        ConfigAction::Edit => {
            if !path.exists() {
                let (data, _) = config::load(config.as_deref())?;
                config::save(&data, config.as_deref())?;
            }
            let editor = std::env::var("VISUAL")
                .or_else(|_| std::env::var("EDITOR"))
                .unwrap_or_else(|_| "vi".into());
            let st = std::process::Command::new(&editor).arg(&path).status()?;
            std::process::exit(st.code().unwrap_or(1));
        }
        ConfigAction::Show => {
            let (data, resolved) = config::load(config.as_deref())?;
            let settings = config::effective(&serde_json::Map::new(), &data)?;
            if json {
                let v =
                    serde_json::json!({"path": resolved.to_string_lossy(), "settings": settings});
                println!("{}", flelink_core::gguf::py_json(&v));
            } else {
                print!("{}", config::show_text(&resolved, &settings));
            }
        }
        ConfigAction::Set { key, value } => {
            let (mut data, _) = config::load(config.as_deref())?;
            if key == "profile" && !config::PROFILES.contains(&value.as_str()) {
                return Err(FleError::new(
                    format!("Unknown profile '{value}'"),
                    format!("Use one of: {}.", config::PROFILES.join(", ")),
                )
                .into());
            }
            // a typo would otherwise be saved and silently do nothing
            const KNOWN: [&str; 13] = [
                "profile",
                "spec",
                "engine",
                "model",
                "host",
                "port",
                "context",
                "threads",
                "gpu_cache_mib",
                "fit_target_mib",
                "mtp",
                "pinned_load",
                "env",
            ];
            const NUMBERS: [&str; 5] = [
                "port",
                "context",
                "threads",
                "gpu_cache_mib",
                "fit_target_mib",
            ];
            let top = key.split('.').next().unwrap_or("");
            if !KNOWN.contains(&top) || (top == "env" && !key.starts_with("env.")) {
                return Err(FleError::new(
                    format!("Unknown setting '{key}'"),
                    format!("Known: {}, env.NAME.", KNOWN[..12].join(", ")),
                )
                .into());
            }
            let v = if key.starts_with("env.") {
                serde_json::Value::String(value.clone())
            } else {
                config::parse_value(&value)
            };
            if NUMBERS.contains(&key.as_str()) && !v.is_number() {
                return Err(
                    FleError::new(format!("{key} needs a number, got '{value}'"), "").into(),
                );
            }
            if key == "port" && !v.as_f64().is_some_and(|p| (1.0..=65535.0).contains(&p)) {
                return Err(FleError::new(
                    format!("port must be between 1 and 65535, got {value}"),
                    "",
                )
                .into());
            }
            config::set_dotted(&mut data, &key, v);
            println!("{}", config::save(&data, config.as_deref())?.display());
        }
        ConfigAction::Unset { key } => {
            let (mut data, _) = config::load(config.as_deref())?;
            config::unset_dotted(&mut data, &key);
            println!("{}", config::save(&data, config.as_deref())?.display());
        }
    }
    Ok(())
}

/// Exit with `code` unless it is 0.
fn print_recipes(home: &std::path::Path) {
    let s = system::detect(home);
    let (all, problems) = flelink_core::recipe::load_all(home);
    let w = all.iter().map(|r| r.id.len()).max().unwrap_or(22).max(22);
    for r in &all {
        let fit = if r.model.size > 0 {
            r.fit(&home.join("models"), &s).label()
        } else {
            "?"
        };
        let have = r
            .fetches()
            .iter()
            .all(|x| home.join("models").join(&x.local).exists());
        let from = if r.source == "builtin" {
            String::new()
        } else {
            format!("  ({})", r.source)
        };
        // a mixture-of-experts model that fits only with its experts in RAM says so (without a measured [requires])
        let in_ram = r.requires.ram_gib.is_none()
            && r.requires.vram_gib.is_none()
            && r.fit_check(&s)
                .is_some_and(|c| c.verdict == flelink_core::fitcheck::Verdict::ExpertsInRam);
        let license = if r.license.is_empty() {
            String::new()
        } else {
            format!("  · {}", r.license)
        };
        println!(
            "{:<w$} {:>9}  {:<8} {}{}{}{}{}",
            r.id,
            if r.model.size > 0 {
                system::gib(r.model.size)
            } else {
                "-".into()
            },
            fit,
            r.title,
            if in_ram { "  [experts in RAM]" } else { "" },
            license,
            if have { "  [downloaded]" } else { "" },
            from,
            w = w
        );
    }
    for p in problems {
        eprintln!("skipped: {p}");
    }
    println!(
        "\nRun one: flelink run ID · your own: put a .toml into {}",
        home.join("recipes").display()
    );
}

/// The recipe to start. One from a URL or a file is someone else's until the person has seen what it sets; it is read
/// once, so what was shown is what starts.
fn recipe_to_start(
    home: &std::path::Path,
    what: &str,
    yes: bool,
) -> Result<flelink_core::recipe::Recipe> {
    use std::io::{IsTerminal, Write};
    let r = flelink_core::recipe::find_typed(home, what)?;
    if !flelink_core::recipe::is_foreign(what) {
        // 2.0.2: a model named without its size (`tess-35b-a3b`) that does not fit takes the largest size that does
        let sys = system::detect(home);
        let models = home.join("models");
        let fits = |x: &flelink_core::recipe::Recipe| {
            x.for_gpu(sys.gpu_usable_bytes).fit(&models, &sys) != catalog::Fit::TooBig
        };
        if !fits(&r) {
            let (all, _) = flelink_core::recipe::load_all(home);
            if let Some(o) = flelink_core::recipe::other_size(&all, &r, fits) {
                eprintln!(
                    "{}",
                    paint(
                        "33",
                        &format!(
                            "{} does not fit this machine; taking {}, the largest size that fits ({}).",
                            r.id, o.id, o.title
                        )
                    )
                );
                return Ok(o);
            }
        }
    }
    if yes || !flelink_core::recipe::is_foreign(what) {
        return Ok(r);
    }
    eprintln!("This recipe comes from {what}. It would download and start:");
    eprintln!("  model: {} ({})", r.model.repo, r.model.files.join(", "));
    eprintln!("  {}", r.license_line());
    if let Some(d) = &r.draft {
        eprintln!("  draft: {} ({})", d.repo, d.file);
    }
    if let Some(d) = &r.mmproj {
        eprintln!("  vision: {} ({})", d.repo, d.file);
    }
    eprintln!("  args:  {}", r.run.args.join(" "));
    for (k, v) in &r.run.env {
        eprintln!("  env:   {k}={v}");
    }
    if !std::io::stdin().is_terminal() {
        anyhow::bail!(
            "not started: a recipe from outside needs a yes (add --yes once you trust it)"
        );
    }
    eprint!("Start it? [y/N] ");
    std::io::stderr().flush()?;
    let mut answer = String::new();
    std::io::stdin().read_line(&mut answer)?;
    if !matches!(answer.trim(), "y" | "Y" | "yes" | "j" | "J" | "ja") {
        anyhow::bail!("not started");
    }
    Ok(r)
}

fn exit(code: i32) -> Result<()> {
    if code != 0 {
        std::process::exit(code);
    }
    Ok(())
}

fn run() -> Result<()> {
    let cli = Cli::parse();
    let home = cli.home.unwrap_or_else(data_dir);
    // the engine's API key is kept in this data folder (an engine on the network)
    flelink_core::server::use_key_dir(&home);
    // one anonymous count per data folder, never again after (flelink_core::count says what it sends and how to stop it)
    flelink_core::count::first_start(&home, "cli");
    match cli.cmd {
        None => tui::run(&home, cli.attach.as_deref()),
        Some(Cmd::Config {
            config,
            json,
            action,
        }) => run_config(config, json, action),
        Some(Cmd::Studio {
            home,
            host,
            no_tls,
            port,
            no_browser,
            attach,
            web_dir,
            demo,
        }) => exit({
            if demo {
                std::env::set_var("FLE_DEMO", "1");
            }
            flelink_api::run::run(flelink_api::run::RunOptions {
                home,
                host,
                no_tls,
                port,
                no_browser,
                attach: attach.unwrap_or_default(),
                web_dir,
            })
        }),
        Some(Cmd::Demo { what }) => {
            let r = match what {
                DemoCmd::Chat { text, max_tokens, temperature, wait, typing_ms } => demo::step(serde_json::json!({
                    "aktion": "chat", "text": text, "max_tokens": max_tokens, "temperature": temperature, "tippen_ms": typing_ms
                }))
                .and_then(|_| if wait { demo::wait(std::time::Duration::from_secs(1800)) } else { Ok(()) }),
                DemoCmd::Page { path } => demo::step(serde_json::json!({"aktion": "seite", "pfad": path})),
                DemoCmd::Preview => demo::step(serde_json::json!({"aktion": "vorschau"})),
                DemoCmd::New => demo::step(serde_json::json!({"aktion": "neu"})),
                DemoCmd::Scroll { dy } => demo::step(serde_json::json!({"aktion": "scroll", "dy": dy})),
                DemoCmd::Wait { max } => demo::wait(std::time::Duration::from_secs(max.unwrap_or(1800))),
                DemoCmd::Status => demo::status(),
                DemoCmd::Record { what: RecordCmd::Start { file, window } } => demo::record_start(&file, window),
                DemoCmd::Record { what: RecordCmd::Stop } => demo::record_stop(),
            };
            if let Err(e) = r {
                eprintln!("flelink demo: {e:#}");
                std::process::exit(1);
            }
            Ok(())
        }
        Some(Cmd::PairCode) => {
            let c = flelink_api::remote::Clients::new(&home).new_code();
            println!(
                "Pairing code: {}  (valid for 10 minutes, one use)",
                c["pretty"].as_str().unwrap_or("")
            );
            println!("On the other machine: Settings → Remote access → Add host, with this machine's address and the code.");
            Ok(())
        }
        Some(Cmd::Plan(a)) => plancmd::run(*a, &home),
        Some(Cmd::System) => {
            let s = system::detect(&home);
            println!("OS        {} {}\nCPU       {} ({} cores)\nMemory    {}\nGPU       {}\nDisk free {} (in {})", s.os, s.arch, s.cpu, s.cores, system::gib(s.ram_bytes),
                if s.gpus.is_empty() { "none".into() } else { s.gpus.iter().map(|g| g.name.clone()).collect::<Vec<_>>().join(", ") }, system::gib(s.disk_free_bytes), home.display());
            if s.gpu_usable_bytes > 0 {
                println!("GPU usable {}", system::gib(s.gpu_usable_bytes));
            }
            println!("\nEngines that fit (best first):");
            for v in engines::variants(&s) {
                println!("  {:<42} {}", v.label, v.why);
            }
            let inst = engines::installed(&home);
            println!(
                "\nInstalled: {}",
                if inst.is_empty() {
                    "nothing yet (the first run installs the best one)".into()
                } else {
                    inst.iter()
                        .map(|(n, _)| n.clone())
                        .collect::<Vec<_>>()
                        .join(", ")
                }
            );
            // a llama-server from somewhere else (PATH, FLE_ENGINE, Homebrew): `flelink doctor` and `plan` use it, so say so here
            let own: Vec<String> = inst.iter().map(|(_, p)| p.display().to_string()).collect();
            let other: Vec<String> = flelink_core::launch::engine_candidates(&[])
                .into_iter()
                .filter(|c| std::path::Path::new(c).is_file() && !own.contains(c))
                .collect();
            if !other.is_empty() {
                println!("Also on this machine: {}", other.join(", "));
            }
            Ok(())
        }
        Some(Cmd::Doctor { common, strict }) => exit(plancmd::run_doctor(common, strict, &home)?),
        Some(Cmd::Serve {
            plan,
            dry_run,
            no_preflight,
            force,
            ready_timeout,
        }) => exit(plancmd::run_serve(
            *plan,
            dry_run,
            no_preflight,
            force,
            ready_timeout,
            &home,
        )?),
        Some(Cmd::Engines { common, all }) => exit(plancmd::run_engines(common, all, &home)?),
        Some(Cmd::Status {
            url,
            once,
            json,
            interval,
        }) => exit(statuscmd::run(&home, url.as_deref(), once, json, interval)?),
        Some(Cmd::Bench {
            model,
            url,
            runs,
            quick,
            compare,
            json,
            output,
            share,
            yes,
        }) => {
            if let Some(b) = compare {
                let Some(a) = model else {
                    return Err(flelink_core::FleError::new(
                        "--compare needs a first model.",
                        "flelink bench MODEL_A --compare MODEL_B",
                    )
                    .into());
                };
                let ra = recipe_to_start(&home, &a, yes)?;
                let rb = recipe_to_start(&home, &b, yes)?;
                return exit(benchcmd::compare(&home, &ra, &rb, runs, json, &mut |r| {
                    flow::ensure_and_start_recipe(&home, r, &mut |e| print_event(&e))
                })?);
            }
            let started = match model {
                Some(m) => {
                    let r = recipe_to_start(&home, &m, yes)?;
                    let srv = flow::ensure_and_start_recipe(&home, &r, &mut |e| print_event(&e))?;
                    Some((r, srv))
                }
                None => None,
            };
            let o = benchcmd::Opts {
                url,
                runs,
                quick,
                json,
                output,
                share,
                yes,
            };
            exit(benchcmd::run(&home, started, &o)?)
        }
        Some(Cmd::Uninstall { keep_models, yes }) => {
            exit(uninstallcmd::run(&home, keep_models, yes)?)
        }
        Some(Cmd::DesktopProbe { out, tippen }) => {
            if tippen.is_some() {
                std::thread::sleep(std::time::Duration::from_secs(2));
            }
            match flelink_api::desktop::probe(&out, tippen.as_deref()) {
                Ok(text) => {
                    println!("{text}");
                    Ok(())
                }
                Err(e) => anyhow::bail!("{e}"),
            }
        }
        Some(Cmd::FetchSidecars {
            common,
            dry_run,
            force,
        }) => exit(plancmd::run_fetch_sidecars(common, dry_run, force)?),
        Some(Cmd::Report { common, out, zip }) => {
            exit(plancmd::run_report(common, out, zip, &home)?)
        }
        Some(Cmd::Update { check, pre }) => {
            let api = std::env::var("FLE_GITHUB_API")
                .ok()
                .filter(|v| !v.is_empty())
                .unwrap_or_else(|| flelink_api::engines::GITHUB_API.into());
            match flelink_api::updates::cli(&home, &api, check, pre) {
                Ok(text) => {
                    println!("{text}");
                    Ok(())
                }
                Err(e) => anyhow::bail!("{e}"),
            }
        }
        Some(Cmd::Recipes) => {
            print_recipes(&home);
            Ok(())
        }
        Some(Cmd::Plugins) => {
            let (plugins, problems) = flelink_core::plugin::load_all(&home);
            let (recipes, _) = flelink_core::recipe::load_all(&home);
            if plugins.is_empty() && problems.is_empty() {
                println!(
                    "No plugins. A plugin is a folder in {} (docs/PLUGINS.md).",
                    home.join("plugins").display()
                );
            }
            for m in &plugins {
                let mine = recipes
                    .iter()
                    .filter(|r| r.source.starts_with(&format!("plugin {}:", m.id)))
                    .count();
                println!("{} {}  {}", m.id, m.version, m.title);
                for e in &m.engine {
                    let from = match (&e.path, &e.release) {
                        (Some(p), _) => p.clone(),
                        (_, Some(r)) => format!(
                            "github.com/{} {}",
                            r.repo,
                            if r.tag.is_empty() { "latest" } else { &r.tag }
                        ),
                        _ => e
                            .program
                            .as_ref()
                            .map(|p| format!("{p} on the PATH"))
                            .unwrap_or_default(),
                    };
                    println!("  engine {:<16} {}  ({from})", e.id, e.label);
                }
                println!("  {mine} recipe(s)");
            }
            for p in problems {
                eprintln!("skipped: {p}");
            }
            Ok(())
        }
        Some(Cmd::Recipe { recipe }) => {
            let r = flelink_core::recipe::find_typed(&home, &recipe)?;
            print!("{}", r.to_toml());
            Ok(())
        }
        Some(Cmd::Models) => {
            let s = system::detect(&home);
            for m in catalog::builtin() {
                let f = catalog::fit(&m, &s);
                let have = flow::model_path(&home, &m).exists();
                println!(
                    "{:<18} {:>9}  {:<8} {}{}\n{:<18} {}",
                    m.id,
                    system::gib(m.size),
                    f.label(),
                    m.title,
                    if have { "  [downloaded]" } else { "" },
                    "",
                    m.note
                );
            }
            Ok(())
        }
        Some(Cmd::Inspect { model, json, ctx }) => {
            let m = flelink_core::gguf::read_model(&model)?;
            let sm = m.summary();
            if json {
                println!("{}", flelink_core::gguf::py_json(&sm));
                return Ok(());
            }
            let n = |k: &str| sm[k].as_u64().map(|v| v.to_string()).unwrap_or("-".into());
            println!("{}  ({})", m.name, m.arch);
            println!(
                "  size        {} in {} part(s){}",
                system::gib(m.size),
                m.parts.len(),
                if m.complete() { "" } else { "  INCOMPLETE" }
            );
            println!(
                "  layers      {}   context {}   experts {} (used {})",
                n("layers"),
                n("context_length"),
                n("experts"),
                n("experts_used")
            );
            println!(
                "  expert data {}   always-needed {}   input tables {}",
                system::gib(m.expert_bytes),
                system::gib(m.gpu_bytes),
                system::gib(m.input_bytes)
            );
            println!(
                "  KV cache    {} bytes/token (q8_0)   {} (f16)",
                n("kv_bytes_per_token_q8"),
                n("kv_bytes_per_token_f16")
            );
            // whole on the GPU, experts in RAM, or no: a 35B-A3B model is not "too big" for a card its dense part fits
            let ctx = ctx.unwrap_or_else(|| {
                m.context_length()
                    .map_or(flelink_core::fitcheck::DEFAULT_CTX, |c| {
                        c.min(u64::from(flelink_core::fitcheck::DEFAULT_CTX)) as u32
                    })
            });
            let shape = flelink_core::fitcheck::Shape::from_gguf(&m, "f16", "f16");
            let c = flelink_core::fitcheck::check(&shape, ctx, &system::detect(&home));
            println!("  here        {}", c.line());
            println!(
                "  licence     {}",
                m.license()
                    .unwrap_or_else(|| "not named in the file; see the model page".into())
            );
            println!("  quant types:");
            for (t, (c, b)) in &m.type_histogram {
                println!("    {t:<8} {c:>5} tensors  {}", system::gib(*b));
            }
            Ok(())
        }
        Some(Cmd::Verify { model, json }) => {
            let m = flelink_core::gguf::read_model(&model)?;
            let r = flelink_core::gguf::verify_model(&m);
            let ok = r["ok"].as_bool().unwrap_or(false);
            if json {
                println!("{}", flelink_core::gguf::py_json(&r));
            } else {
                println!("verify: {}", if ok { "ok" } else { "failed" });
                for c in r["checks"].as_array().unwrap() {
                    println!(
                        "[{}] {}: {}",
                        c["status"].as_str().unwrap(),
                        c["name"].as_str().unwrap(),
                        c["detail"].as_str().unwrap()
                    );
                    if let Some(h) = c["hint"].as_str().filter(|h| !h.is_empty()) {
                        println!("       -> {h}");
                    }
                }
                for w in r["warnings"].as_array().unwrap() {
                    println!("[warn] {}", w.as_str().unwrap());
                }
                for e in r["errors"].as_array().unwrap() {
                    println!("[fail] {}", e.as_str().unwrap());
                }
            }
            std::process::exit(if ok { 0 } else { 1 });
        }
        Some(Cmd::Mcp { home }) => {
            let explicit = home.is_some();
            mcp::serve(home.unwrap_or_else(flelink_api::run::data_dir), explicit)
        }
        Some(Cmd::Code {
            model,
            durable,
            setup,
            yes,
        }) => {
            if setup {
                return code::setup(&home, durable, yes);
            }
            // before a large model loads: the agent has to be there
            code::prepare(&home, durable, yes)?;
            // a recipe named: loaded for this session and stopped with it; otherwise the model that runs already
            let (server, base, name) = match model {
                Some(m) => {
                    let r = recipe_to_start(&home, &m, yes)?;
                    let srv = flow::ensure_and_start_recipe(&home, &r, &mut |e| print_event(&e))?;
                    let base = srv.base.clone();
                    (Some(srv), base, r.id)
                }
                None => {
                    let (base, name) = flelink_core::connect::find_running().ok_or_else(|| {
                        flelink_core::FleError::new(
                            "No model is serving.",
                            "Name a recipe (flelink code katy) or start one first (flelink run <recipe> or the app).",
                        )
                    })?;
                    (None, base, name)
                }
            };
            let done = code::run(&home, &base, &name);
            drop(server);
            done
        }
        Some(Cmd::Service { what }) => {
            let agent = flelink_api::agent::Agent::new(&home);
            let mut config = flelink_api::settings::Config::load(&home.join("settings.json"));
            match what {
                ServiceCmd::Status => {
                    let on = flelink_core::service::installed();
                    println!(
                        "{}",
                        if on {
                            "Always on: FLE Link starts at login."
                        } else {
                            "Off: FLE Link starts when you start it."
                        }
                    );
                }
                ServiceCmd::On => {
                    // a Studio that runs already keeps running; the service takes over at the next login
                    let now = !home.join("studio.json").exists();
                    flelink_api::agent::set_always_on(&home, &mut config, &agent, true, now)
                        .map_err(anyhow::Error::msg)?;
                    println!("Always on: FLE Link starts at login with the last model and the agent, and comes back if it stops.");
                }
                ServiceCmd::Off => {
                    flelink_api::agent::set_always_on(&home, &mut config, &agent, false, false)
                        .map_err(anyhow::Error::msg)?;
                    println!("Off: FLE Link no longer starts at login.");
                }
            }
            Ok(())
        }
        Some(Cmd::Connect { tool, url, model }) => {
            // an address given: ask that one for its model; otherwise look on this machine
            let found = match &url {
                Some(u) => flelink_core::connect::model_at(u).map(|m| (u.clone(), m)),
                None => flelink_core::connect::find_running(),
            };
            // nothing serves yet: a Studio or app that runs without a model still has its own address (not always 8642)
            let base = url
                .or_else(|| found.as_ref().map(|f| f.0.clone()))
                .or_else(flelink_core::connect::studio_running)
                .unwrap_or_else(|| "http://127.0.0.1:8642".into());
            let name = model
                .or_else(|| found.as_ref().map(|f| f.1.clone()))
                .unwrap_or_else(|| "local".into());
            if found.is_none() {
                eprintln!(
                    "{}",
                    paint(
                        "33",
                        &format!("No model is serving at {base} yet: start one (`flelink run <recipe>` or the app), then run this again for the exact model name.")
                    )
                );
            } else {
                eprintln!("{} {base}  (model {name})", paint("1;32", "Found:"));
                // an agent set up for a model with a short context runs out of it after a few steps
                let min = flelink_core::plan::AGENT_MIN_CONTEXT;
                if let Some(w) = flelink_core::connect::context_at(&base).and_then(|n| {
                    flelink_core::plan::context_warning(n.min(u64::from(u32::MAX)) as u32, min)
                }) {
                    eprintln!("{}", paint("33", &w));
                }
            }
            // an engine on the network asks for the key FLE Link keeps in the data folder: the settings carry it
            let key = if found.is_some() && flelink_core::connect::needs_key(&base) {
                let local = flelink_core::plan::is_loopback(&flelink_core::plan::base_host(&base));
                let k = if local {
                    flelink_core::server::api_key()
                } else {
                    None
                };
                if k.is_none() {
                    eprintln!(
                        "{}",
                        paint("33", "This server asks for an API key FLE Link does not know: put it into the settings below where they say flelink.")
                    );
                }
                k
            } else {
                None
            };
            let all = flelink_core::connect::snippets_with_key(&base, &name, key.as_deref());
            let pick: Vec<_> = all
                .iter()
                .filter(|s| tool.as_deref().is_none_or(|t| t == s.id))
                .collect();
            if pick.is_empty() {
                let ids: Vec<_> = all.iter().map(|s| s.id).collect();
                anyhow::bail!("no such tool; one of: {}", ids.join(", "));
            }
            for s in pick {
                let place = if s.place == "shell" {
                    "run in the terminal".to_string()
                } else {
                    format!("in {}", s.place)
                };
                println!("\n{}  {}", paint("1;36", s.title), paint("2", &place));
                for l in s.text.lines() {
                    println!("  {l}");
                }
            }
            Ok(())
        }
        Some(Cmd::Run { model: None, .. }) => {
            print_recipes(&home);
            Ok(())
        }
        Some(Cmd::Run {
            model: Some(model),
            yes,
        }) => {
            let r = recipe_to_start(&home, &model, yes)?;
            // Ctrl+C, SIGTERM, SIGHUP (or closing the console on Windows) stop the engine with the program, also while it
            // loads; before there is an engine (a download, say) the program just ends; an engine that ends on its own ends
            // the program
            let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
            let flag = stop.clone();
            let _ = ctrlc::set_handler(move || {
                if !flelink_core::server::request_stop() {
                    std::process::exit(130);
                }
                flag.store(true, std::sync::atomic::Ordering::SeqCst);
            });
            let mut srv = flow::ensure_and_start_recipe(&home, &r, &mut |e| print_event(&e))?;
            eprintln!("\nServing. Press Ctrl+C to stop.");
            while !stop.load(std::sync::atomic::Ordering::SeqCst) {
                if let Ok(Some(status)) = srv.child.try_wait() {
                    anyhow::bail!(
                        "the engine stopped by itself ({status}); its log: {}",
                        srv.log.display()
                    );
                }
                std::thread::sleep(std::time::Duration::from_millis(200));
            }
            eprintln!("Stopping the engine");
            drop(srv);
            Ok(())
        }
        Some(Cmd::Ask {
            model,
            question,
            yes,
            hide_thinking,
        }) => {
            // the question before the model loads: a missing one should not cost a minute of loading
            let q = if question.is_empty() {
                use std::io::{IsTerminal, Read};
                let mut t = String::new();
                if !std::io::stdin().is_terminal() {
                    std::io::stdin().read_to_string(&mut t)?;
                }
                if t.trim().is_empty() {
                    return Err(flelink_core::FleError::new(
                        "No question given.",
                        "flelink ask MODEL \"your question\" (or pipe it in: echo … | flelink ask MODEL)",
                    )
                    .into());
                }
                t.trim().to_string()
            } else {
                question.join(" ")
            };
            let r = recipe_to_start(&home, &model, yes)?;
            let srv = flow::ensure_and_start_recipe(&home, &r, &mut |e| print_event(&e))?;
            eprintln!("\n> {q}\n");
            // 2.0.2: the thinking set apart from the answer (dim on a terminal, `[thinking]` otherwise), or not shown
            // (--hide-thinking); it ran straight into the answer before ("…two sentences.A mixture-of-experts …")
            let mut in_thought = false;
            let st = chat::stream(
                &srv.base,
                &r.id,
                &[("user".into(), q)],
                &mut |reasoning, t| {
                    if reasoning {
                        if hide_thinking {
                            return;
                        }
                        if !in_thought {
                            in_thought = true;
                            if color() {
                                eprint!("\x1b[2m");
                            } else {
                                eprint!("[thinking] ");
                            }
                        }
                        eprint!("{t}");
                    } else {
                        if in_thought {
                            in_thought = false;
                            if color() {
                                eprint!("\x1b[0m");
                            }
                            eprintln!("\n");
                        }
                        print!("{t}");
                        let _ = std::io::stdout().flush();
                    }
                },
            )?;
            if in_thought && color() {
                eprint!("\x1b[0m");
            }
            if st.tokens > 0 {
                flelink_core::count::first_answer();
            }
            println!(
                "\n\n[{} tokens, {} tok/s decode, {} tok/s prompt]",
                st.tokens,
                st.decode_tps
                    .map(|v| format!("{v:.1}"))
                    .unwrap_or("-".into()),
                st.prefill_tps
                    .map(|v| format!("{v:.0}"))
                    .unwrap_or("-".into())
            );
            // `ask` stops the model again: the way to keep it for chats and coding tools, once it has shown it works
            eprintln!(
                "{}",
                paint(
                    "2",
                    &format!(
                        "To keep it running for your own tools: `flelink run {}`, then `flelink connect` (Claude Code, Codex, OpenCode, pi).",
                        r.id
                    )
                )
            );
            Ok(())
        }
    }
}
