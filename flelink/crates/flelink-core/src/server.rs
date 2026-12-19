use crate::plan::Plan;
use anyhow::{bail, Context, Result};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

pub struct Server {
    pub child: Child,
    pub base: String,
    pub log: std::path::PathBuf,
    home: std::path::PathBuf,
    /// The address that answers once the model is loaded (`/health` for llama-server; an engine may name another).
    pub health: String,
    counted: bool,
}

static STOP: AtomicBool = AtomicBool::new(false);
static ENGINES: AtomicUsize = AtomicUsize::new(0);
static OWN_GROUP: AtomicBool = AtomicBool::new(false);
/// The engines this program started and still owns (not those kept running): pid and data folder.
static OWNED: std::sync::Mutex<Vec<(u32, std::path::PathBuf)>> = std::sync::Mutex::new(Vec::new());

/// The API key of the engine this program started last, when it asks for one (see [`crate::plan::secure_listen`]).
static API_KEY: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);

/// The data folder whose `engine-api-key` this program uses (`--home`); default: [`crate::data_dir`].
static KEY_DIR: std::sync::Mutex<Option<std::path::PathBuf>> = std::sync::Mutex::new(None);

/// Remember the API key of the engine just started (None: it asks for none). Every start sets it, so a start on
/// loopback clears the key of the one before.
pub fn set_api_key(key: Option<String>) {
    *API_KEY.lock().unwrap_or_else(|e| e.into_inner()) = key;
}

/// The API key of the engine this program started last, None when it asks for none.
pub fn started_key() -> Option<String> {
    API_KEY.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// The data folder of this program (`--home`), for the stored engine key.
pub fn use_key_dir(dir: &Path) {
    *KEY_DIR.lock().unwrap_or_else(|e| e.into_inner()) = Some(dir.to_path_buf());
}

/// The data folder the stored engine key lives in.
pub fn key_dir() -> std::path::PathBuf {
    KEY_DIR
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
        .unwrap_or_else(crate::data_dir)
}

/// The API key of the engine this program started, else the one FLE Link keeps in the data folder (an engine an
/// earlier `flelink` left running on the network asks for that one).
pub fn api_key() -> Option<String> {
    API_KEY
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
        .or_else(|| crate::plan::read_api_key(&key_dir()))
}

/// Headers for requests to an engine on this machine at `base`: the API key as a Bearer token, when there is one.
/// The chat, the terminal's live numbers and `flelink connect` send them, so an engine that listens on the network with
/// a key still answers them. A server on another machine never gets the key.
pub fn auth_headers_for(base: &str) -> reqwest::header::HeaderMap {
    let mut h = reqwest::header::HeaderMap::new();
    if !crate::plan::is_loopback(&crate::plan::base_host(base)) {
        return h;
    }
    if let Some(v) = api_key().and_then(|k| format!("Bearer {k}").parse().ok()) {
        h.insert(reqwest::header::AUTHORIZATION, v);
    }
    h
}

fn owned() -> std::sync::MutexGuard<'static, Vec<(u32, std::path::PathBuf)>> {
    OWNED.lock().unwrap_or_else(|e| e.into_inner())
}

/// For a signal handler, from any thread: stop every engine this program still owns the way `Server::stop` does
/// (SIGTERM, up to ten seconds, then SIGKILL), before the program ends. The TUI needs this: after a closed terminal its
/// main thread is stuck reading the dead terminal, so no `Server` would ever be dropped.
pub fn stop_all() {
    let engines = std::mem::take(&mut *owned());
    for (pid, home) in engines {
        #[cfg(unix)]
        // SAFETY: plain signals to, and a non-blocking wait for, our own child
        unsafe {
            let pid = pid as i32;
            libc::kill(pid, libc::SIGTERM);
            let t = Instant::now();
            let mut status = 0;
            while libc::waitpid(pid, &mut status, libc::WNOHANG) == 0
                && t.elapsed() < Duration::from_secs(10)
            {
                std::thread::sleep(Duration::from_millis(50));
            }
            if t.elapsed() >= Duration::from_secs(10) {
                libc::kill(pid, libc::SIGKILL);
            }
        }
        crate::orphans::forget(&home, pid);
    }
}

/// Engines started from now on get a process group of their own (Unix), so they can outlive the terminal; the caller
/// then stops them itself on SIGHUP and SIGTERM. The TUI turns this on.
pub fn own_process_group(on: bool) {
    OWN_GROUP.store(on, Ordering::SeqCst);
}

/// A stop signal arrived. True when an engine of this program must be ended first; false when the program can simply go.
pub fn request_stop() -> bool {
    STOP.store(true, Ordering::SeqCst);
    ENGINES.load(Ordering::SeqCst) > 0
}

pub fn stop_requested() -> bool {
    STOP.load(Ordering::SeqCst)
}

impl Server {
    pub fn start(server: &Path, plan: &Plan, log_dir: &Path) -> Result<Server> {
        std::fs::create_dir_all(log_dir)?;
        let log = log_dir.join("engine.log");
        let mut out = std::fs::File::create(&log)?;
        if let Some(note) = crate::system::allow_memlock(&plan.env) {
            use std::io::Write;
            let _ = writeln!(out, "{note}");
            eprintln!("{note}");
        }
        let mut cmd = Command::new(server);
        cmd.args(&plan.args)
            .stdout(Stdio::from(out.try_clone()?))
            .stderr(Stdio::from(out))
            .stdin(Stdio::null());
        for (k, v) in &plan.env {
            cmd.env(k, v);
        }
        // for the TUI, a process group of its own: a closed terminal sends SIGHUP to the terminal's group, so without this
        // an engine kept running (`Server::keep_running`) died with the window. The TUI stops its engines itself on
        // SIGHUP and SIGTERM (`stop_all`). Other commands (`ask`, `code`) still let Ctrl+C reach the engine directly.
        #[cfg(unix)]
        if OWN_GROUP.load(Ordering::SeqCst) {
            use std::os::unix::process::CommandExt;
            cmd.process_group(0);
        }
        if let Some(dir) = server.parent() {
            // the engine's shared libraries sit next to it
            #[cfg(target_os = "macos")]
            cmd.env("DYLD_LIBRARY_PATH", dir);
            #[cfg(target_os = "linux")]
            cmd.env("LD_LIBRARY_PATH", dir);
            #[cfg(not(any(target_os = "macos", target_os = "linux")))]
            let _ = dir; // Windows loads the engine's DLLs from the folder of the program itself
        }
        // the data folder: an engine left behind by a program that died is stopped before a second one loads
        let home = log_dir.parent().unwrap_or(log_dir).to_path_buf();
        crate::orphans::reap(&home);
        // a start right after the last one: the store recipes plan with nearly all GPU memory
        if plan.env.iter().any(|(k, _)| k == "FLE_MOE_STORE_GB") {
            crate::launch::wait_gpu_memory_settled(Duration::from_secs(15));
        }
        ENGINES.fetch_add(1, Ordering::SeqCst);
        let child = match cmd.spawn() {
            Ok(c) => c,
            Err(e) => {
                ENGINES.fetch_sub(1, Ordering::SeqCst);
                return Err(e).with_context(|| format!("could not start {}", server.display()));
            }
        };
        crate::orphans::record(&home, child.id());
        owned().push((child.id(), home.clone()));
        Ok(Server {
            child,
            base: format!("http://127.0.0.1:{}", plan.port),
            log,
            home,
            health: "/health".into(),
            counted: true,
        })
    }

    /// Wait until the engine answers /health. `tick` gets the last interesting log line about once a second.
    pub fn wait_ready(&mut self, timeout: Duration, tick: &mut dyn FnMut(&str)) -> Result<()> {
        let c = reqwest::blocking::Client::builder()
            .timeout(Duration::from_secs(3))
            .build()?;
        let start = Instant::now();
        loop {
            if STOP.load(Ordering::SeqCst) {
                bail!("stopped while the model was loading"); // dropping the Server ends the engine
            }
            if let Some(st) = self.child.try_wait()? {
                bail!(
                    "the engine stopped ({st}); see {}\n{}",
                    self.log.display(),
                    self.tail(6)
                );
            }
            if c.get(format!("{}{}", self.base, self.health))
                .send()
                .is_ok_and(|r| r.status().is_success())
            {
                return Ok(());
            }
            tick(self.last_line().as_str());
            if start.elapsed() > timeout {
                bail!(
                    "the engine did not become ready in {} s; see {}",
                    timeout.as_secs(),
                    self.log.display()
                );
            }
            std::thread::sleep(Duration::from_millis(700));
        }
    }

    pub fn tail(&self, n: usize) -> String {
        let t = std::fs::read_to_string(&self.log).unwrap_or_default();
        let lines: Vec<&str> = t.lines().collect();
        lines[lines.len().saturating_sub(n)..].join("\n")
    }

    fn last_line(&self) -> String {
        self.tail(40)
            .lines()
            .rev()
            .find(|l| {
                [
                    "load",
                    "Load",
                    "ggml_metal",
                    "llama_",
                    "sched",
                    "init",
                    "warming",
                ]
                .iter()
                .any(|k| l.contains(k))
            })
            .unwrap_or("starting the engine ...")
            .chars()
            .take(120)
            .collect()
    }

    /// The polite stop: SIGTERM lets llama-server finish its cleanup (and FLE save its expert profile), then SIGKILL after
    /// ten seconds for an engine that hangs on the way out.
    pub fn stop(&mut self) {
        #[cfg(unix)]
        if matches!(self.child.try_wait(), Ok(None)) {
            // SAFETY: a plain signal to our own child
            unsafe {
                libc::kill(self.child.id() as i32, libc::SIGTERM);
            }
            let t = std::time::Instant::now();
            while matches!(self.child.try_wait(), Ok(None))
                && t.elapsed() < std::time::Duration::from_secs(10)
            {
                std::thread::sleep(std::time::Duration::from_millis(50));
            }
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
        crate::orphans::forget(&self.home, self.child.id());
        let pid = self.child.id();
        owned().retain(|(p, _)| *p != pid);
        if std::mem::take(&mut self.counted) {
            ENGINES.fetch_sub(1, Ordering::SeqCst);
        }
    }
}

impl Server {
    /// Let the engine run on after this program ends (`flelink` closed with "keep it running"); its note says so, so
    /// the next `flelink` finds it and can stop it. Returns the engine's pid.
    pub fn keep_running(mut self) -> u32 {
        let pid = self.child.id();
        crate::orphans::keep(&self.home, pid, &self.base);
        owned().retain(|(p, _)| *p != pid);
        if std::mem::take(&mut self.counted) {
            ENGINES.fetch_sub(1, Ordering::SeqCst);
        }
        std::mem::forget(self); // no Drop: that would stop it
        pid
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        self.stop();
    }
}
