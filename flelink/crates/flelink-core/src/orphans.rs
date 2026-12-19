//! Engines whose program died without stopping them (`kill -9`, a crash, a closed laptop lid at the wrong moment).
//! Each running engine has a file `<data>/run/engine-<engine pid>` that holds the pid of the program that started it.
//! Before an engine starts, files whose program is gone are cleared up and their engine, if it still runs, is stopped:
//! without that a second start loads the model a second time next to the first. (PR_SET_PDEATHSIG does not fit here: it
//! fires when the starting *thread* ends, and the TUI starts the engine from a worker thread. On Windows the app's job
//! object ends the engine with the app.)
//! The same for the agent FLE Link starts (FLE Durable): `<data>/run/agent-<pid>` with its program's pid and a part of
//! its command line.
use std::path::{Path, PathBuf};

fn dir(home: &Path) -> PathBuf {
    home.join("run")
}

/// Note that `engine_pid` belongs to this process.
pub fn record(home: &Path, engine_pid: u32) {
    let d = dir(home);
    if std::fs::create_dir_all(&d).is_ok() {
        let _ = std::fs::write(
            d.join(format!("engine-{engine_pid}")),
            std::process::id().to_string(),
        );
    }
}

/// The engine was stopped on purpose.
pub fn forget(home: &Path, engine_pid: u32) {
    let _ = std::fs::remove_file(dir(home).join(format!("engine-{engine_pid}")));
}

/// The engine stays when its program ends, on purpose (`flelink` closed with "keep it running"). Its file then holds
/// `kept <address>` instead of a program's pid: `kept` finds it again, and the next engine start still stops it, as it
/// would any engine left behind (one model at a time).
pub fn keep(home: &Path, engine_pid: u32, base: &str) {
    let _ = std::fs::write(
        dir(home).join(format!("engine-{engine_pid}")),
        format!("kept {base}"),
    );
}

/// The engines kept running on purpose that still run: (pid, address).
pub fn kept(home: &Path) -> Vec<(u32, String)> {
    let Ok(rd) = std::fs::read_dir(dir(home)) else {
        return vec![];
    };
    rd.flatten()
        .filter_map(|e| {
            let pid = e
                .file_name()
                .to_string_lossy()
                .strip_prefix("engine-")?
                .parse::<u32>()
                .ok()?;
            let base = kept_base(&std::fs::read_to_string(e.path()).ok()?)?;
            alive(pid).then_some((pid, base))
        })
        .collect()
}

fn kept_base(note: &str) -> Option<String> {
    Some(note.trim().strip_prefix("kept ")?.trim().to_string())
}

/// Stop an engine kept running earlier (only if it still is an engine) and clear its file.
pub fn stop_kept(home: &Path, engine_pid: u32) {
    if alive(engine_pid) && is_engine(engine_pid) {
        terminate(engine_pid);
    }
    forget(home, engine_pid);
}

/// Stop the engines whose program no longer runs. Returns their pids.
pub fn reap(home: &Path) -> Vec<u32> {
    let mut stopped = vec![];
    let Ok(rd) = std::fs::read_dir(dir(home)) else {
        return stopped;
    };
    for e in rd.flatten() {
        let name = e.file_name().to_string_lossy().to_string();
        let Some(pid) = name
            .strip_prefix("engine-")
            .and_then(|p| p.parse::<u32>().ok())
        else {
            continue;
        };
        let owner = std::fs::read_to_string(e.path())
            .ok()
            .and_then(|t| t.trim().parse::<u32>().ok());
        if !alive(pid) {
            let _ = std::fs::remove_file(e.path()); // the engine has ended; only its note was left
            continue;
        }
        if owner.is_some_and(alive) {
            continue; // its program still runs (another Studio or `flelink run` on the same data folder)
        }
        if is_engine(pid) {
            terminate(pid);
            stopped.push(pid);
        }
        let _ = std::fs::remove_file(e.path());
    }
    stopped
}

/// Note that the agent `agent_pid` (FLE Durable, a node process) belongs to this process. `marker` is a part of its
/// command line (the path of its main.js): only a process that still shows it is stopped later.
pub fn record_agent(home: &Path, agent_pid: u32, marker: &str) {
    let d = dir(home);
    if std::fs::create_dir_all(&d).is_ok() {
        let _ = std::fs::write(
            d.join(format!("agent-{agent_pid}")),
            format!("{}\n{marker}", std::process::id()),
        );
    }
}

/// The agent was stopped on purpose.
pub fn forget_agent(home: &Path, agent_pid: u32) {
    let _ = std::fs::remove_file(dir(home).join(format!("agent-{agent_pid}")));
}

/// Stop the agents whose program no longer runs: after `kill -9` or a crash the node process lives on, and a second
/// agent on the same queue and SQLite file would run events twice. Returns their pids.
pub fn reap_agents(home: &Path) -> Vec<u32> {
    let mut stopped = vec![];
    let Ok(rd) = std::fs::read_dir(dir(home)) else {
        return stopped;
    };
    for e in rd.flatten() {
        let name = e.file_name().to_string_lossy().to_string();
        let Some(pid) = name
            .strip_prefix("agent-")
            .and_then(|p| p.parse::<u32>().ok())
        else {
            continue;
        };
        let note = std::fs::read_to_string(e.path()).unwrap_or_default();
        let mut lines = note.lines();
        let owner = lines.next().and_then(|t| t.trim().parse::<u32>().ok());
        let marker = lines.next().unwrap_or("").trim().to_string();
        if !alive(pid) {
            let _ = std::fs::remove_file(e.path());
            continue;
        }
        if owner.is_some_and(alive) {
            continue; // its FLE Link still runs
        }
        if !marker.is_empty() && command_has(pid, &marker) {
            terminate(pid);
            stopped.push(pid);
        }
        let _ = std::fs::remove_file(e.path());
    }
    stopped
}

fn engine_running(home: &Path) -> bool {
    std::fs::read_dir(dir(home)).is_ok_and(|rd| {
        rd.flatten().any(|e| {
            e.file_name()
                .to_string_lossy()
                .strip_prefix("engine-")
                .and_then(|p| p.parse::<u32>().ok())
                .is_some_and(alive)
        })
    })
}

/// A start right after a stop finds the port still held by the engine on its way out. Wait for it, but only while an
/// engine of this data folder runs: a port some other program holds is not going to come free.
pub fn wait_for_port(home: &Path, port: u16, max: std::time::Duration) {
    reap(home);
    let start = std::time::Instant::now();
    while start.elapsed() < max
        && engine_running(home)
        && std::net::TcpListener::bind(("127.0.0.1", port)).is_err()
    {
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
}

#[cfg(unix)]
fn alive(pid: u32) -> bool {
    std::process::Command::new("kill")
        .args(["-0", &pid.to_string()])
        .stderr(std::process::Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

#[cfg(unix)]
fn is_engine(pid: u32) -> bool {
    // a pid can be reused by an unrelated program; only a llama-server is stopped
    std::process::Command::new("ps")
        .args(["-p", &pid.to_string(), "-o", "comm="])
        .output()
        .is_ok_and(|o| String::from_utf8_lossy(&o.stdout).contains("llama-server"))
}

/// Whether the command line of `pid` contains `marker` (a pid can be reused by an unrelated program).
#[cfg(unix)]
fn command_has(pid: u32, marker: &str) -> bool {
    std::process::Command::new("ps")
        .args(["-p", &pid.to_string(), "-o", "command="])
        .output()
        .is_ok_and(|o| String::from_utf8_lossy(&o.stdout).contains(marker))
}

#[cfg(not(unix))]
fn command_has(_pid: u32, _marker: &str) -> bool {
    false
}

#[cfg(unix)]
fn terminate(pid: u32) {
    use std::time::{Duration, Instant};
    let send = |sig: &str| {
        let _ = std::process::Command::new("kill")
            .args([sig, &pid.to_string()])
            .stderr(std::process::Stdio::null())
            .status();
    };
    send("-TERM");
    let start = Instant::now();
    while alive(pid) && start.elapsed() < Duration::from_secs(5) {
        std::thread::sleep(Duration::from_millis(100));
    }
    if alive(pid) {
        send("-KILL");
    }
}

#[cfg(not(unix))]
fn alive(_pid: u32) -> bool {
    false // Windows: the app's job object ends the engine with the app; the files are only cleared up
}

#[cfg(all(test, unix))]
mod port_tests {
    use super::*;
    use std::time::{Duration, Instant};

    #[test]
    fn it_waits_only_for_an_engine_of_this_data_folder() {
        let home = std::env::temp_dir().join(format!("flelink-port-{}", std::process::id()));
        let held = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = held.local_addr().unwrap().port();

        let t = Instant::now();
        wait_for_port(&home, port, Duration::from_secs(5));
        assert!(t.elapsed() < Duration::from_secs(2), "no engine, no wait");

        let me = std::process::id();
        record(&home, me);
        let t = Instant::now();
        wait_for_port(&home, port, Duration::from_millis(400));
        assert!(t.elapsed() >= Duration::from_millis(400), "waited for it");

        drop(held);
        let t = Instant::now();
        wait_for_port(&home, port, Duration::from_secs(5));
        assert!(t.elapsed() < Duration::from_secs(2), "free port, no wait");
        let _ = std::fs::remove_dir_all(home);
    }
}

#[cfg(not(unix))]
fn is_engine(_pid: u32) -> bool {
    false
}

#[cfg(not(unix))]
fn terminate(_pid: u32) {}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    #[test]
    fn an_agent_whose_program_is_gone_is_stopped_and_one_with_a_live_program_stays() {
        let home = std::env::temp_dir().join(format!("fle-agent-orphans-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&home);
        std::fs::create_dir_all(dir(&home)).unwrap();
        let spawn = || {
            std::process::Command::new("sleep")
                .arg("300")
                .spawn()
                .unwrap()
        };
        // its program (this test) lives: kept
        let mut kept = spawn();
        record_agent(&home, kept.id(), "sleep 300");
        assert!(reap_agents(&home).is_empty());
        assert!(alive(kept.id()));
        // its program is gone (pid 999999999 does not run): stopped, the note goes
        let mut orphan = spawn();
        std::fs::write(
            dir(&home).join(format!("agent-{}", orphan.id())),
            "999999999\nsleep 300",
        )
        .unwrap();
        // another program now has the pid of an old agent (the marker is not in its command line): left alone
        let mut other = spawn();
        std::fs::write(
            dir(&home).join(format!("agent-{}", other.id())),
            "999999999\n/x/fle-durable/src/main.js",
        )
        .unwrap();
        assert_eq!(reap_agents(&home), vec![orphan.id()]);
        let _ = orphan.wait();
        assert!(alive(other.id()) && alive(kept.id()));
        assert!(!dir(&home).join(format!("agent-{}", orphan.id())).exists());
        assert!(!dir(&home).join(format!("agent-{}", other.id())).exists());
        forget_agent(&home, kept.id());
        assert!(!dir(&home).join(format!("agent-{}", kept.id())).exists());
        for c in [&mut kept, &mut other] {
            let _ = c.kill();
            let _ = c.wait();
        }
        let _ = std::fs::remove_dir_all(&home);
    }

    #[test]
    fn notes_of_ended_engines_go_and_a_live_one_stays() {
        let home = std::env::temp_dir().join(format!("fle-orphans-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&home);
        std::fs::create_dir_all(dir(&home)).unwrap();
        // pid 999999998 does not run: nothing to stop, the note goes
        std::fs::write(dir(&home).join("engine-999999998"), "999999999").unwrap();
        // this test process stands in for a running engine whose program (also this process) is alive: kept
        let me = std::process::id();
        record(&home, me);
        assert!(reap(&home).is_empty());
        assert!(!dir(&home).join("engine-999999998").exists());
        assert!(dir(&home).join(format!("engine-{me}")).exists());
        forget(&home, me);
        assert!(!dir(&home).join(format!("engine-{me}")).exists());
        let _ = std::fs::remove_dir_all(&home);
    }

    #[test]
    fn a_kept_engine_is_found_again_until_it_ends() {
        let home = std::env::temp_dir().join(format!("fle-kept-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&home);
        std::fs::create_dir_all(dir(&home)).unwrap();
        // this test process stands in for the engine that was kept running
        let me = std::process::id();
        record(&home, me);
        assert!(kept(&home).is_empty()); // a normal note is not a kept one
        keep(&home, me, "http://127.0.0.1:8642");
        assert_eq!(kept(&home), vec![(me, "http://127.0.0.1:8642".to_string())]);
        // one that has ended is not offered
        keep(&home, 999999997, "http://127.0.0.1:8643");
        assert_eq!(kept(&home).len(), 1);
        assert_eq!(kept_base("999"), None);
        forget(&home, me);
        assert!(kept(&home).is_empty());
        let _ = std::fs::remove_dir_all(&home);
    }
}
