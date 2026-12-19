//! Two anonymous counts: how many installations there are, and how many of them got an answer from a model. Nothing else.
//!
//! The first time FLE Link starts with a data folder, and the first time a model answers there, it sends one request each
//! to flelink.run:
//!
//! ```text
//! GET https://flelink.run/c/first-start?v=0.1.20&os=linux&arch=x86_64&app=cli
//! GET https://flelink.run/c/first-answer?v=0.1.20&os=linux&arch=x86_64&app=cli
//! ```
//!
//! No ID, no cookie, no user agent, no hardware, no model or file names, no text. The server counts the line and does not
//! log the address the request came from. The files `first-start` and `first-answer` in the data folder are written before
//! the request goes out, so each goes out at most once per data folder, also when the network is down. Nothing is sent, and
//! no file written, while DO_NOT_TRACK or FLE_NO_COUNT is set (to anything but 0/false/no), and nothing in CI (CI set).
//! The second count tells how many people get from installing to a working model (decision 2226).

use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::Duration;

pub const URL: &str = "https://flelink.run/c/first-start";
pub const MARK: &str = "first-start";
pub const ANSWER_URL: &str = "https://flelink.run/c/first-answer";
pub const ANSWER_MARK: &str = "first-answer";

/// The data folder and the program (cli or desktop) of this process, from `first_start`: the answer count uses them.
static STARTED: OnceLock<(PathBuf, &'static str)> = OnceLock::new();

/// Why no request goes out (the name of the variable that stops it), or None when it may.
pub fn stopped_by(env: &dyn Fn(&str) -> Option<String>) -> Option<&'static str> {
    let set = |k: &str| {
        env(k)
            .map(|v| {
                let v = v.trim().to_ascii_lowercase();
                !v.is_empty() && v != "0" && v != "false" && v != "no"
            })
            .unwrap_or(false)
    };
    ["DO_NOT_TRACK", "FLE_NO_COUNT", "CI"]
        .into_iter()
        .find(|k| set(k))
}

/// The whole request: version, operating system, processor family, and whether the terminal program or the app started.
pub fn url(base: &str, app: &str) -> String {
    format!(
        "{base}?v={}&os={}&arch={}&app={app}",
        env!("CARGO_PKG_VERSION"),
        std::env::consts::OS,
        std::env::consts::ARCH
    )
}

/// Writes the mark and returns the URL to call, or None (already counted, switched off, or the mark cannot be written:
/// without it every start would count again). FLE_COUNT_URL replaces the address for tests; empty switches it off.
pub fn prepare(home: &Path, app: &str, env: &dyn Fn(&str) -> Option<String>) -> Option<String> {
    prepare_at(
        home,
        app,
        env,
        MARK,
        env("FLE_COUNT_URL").unwrap_or_else(|| URL.into()),
    )
}

/// The same for the first answer; FLE_COUNT_ANSWER_URL replaces its address (tests), empty switches it off.
pub fn prepare_answer(
    home: &Path,
    app: &str,
    env: &dyn Fn(&str) -> Option<String>,
) -> Option<String> {
    let base = env("FLE_COUNT_ANSWER_URL").unwrap_or_else(|| ANSWER_URL.into());
    prepare_at(home, app, env, ANSWER_MARK, base)
}

fn prepare_at(
    home: &Path,
    app: &str,
    env: &dyn Fn(&str) -> Option<String>,
    mark_name: &str,
    base: String,
) -> Option<String> {
    let mark = home.join(mark_name);
    if mark.exists() {
        return None;
    }
    if stopped_by(env).is_some() || base.trim().is_empty() {
        // switched off: no request and no file, so the folder stays as it was (and CI test folders stay clean)
        return None;
    }
    let call = url(base.trim(), app);
    let text = format!(
        "sent once, anonymously (no ID, no address logged): {call}\nNothing is sent when DO_NOT_TRACK=1 is set.\n"
    );
    std::fs::create_dir_all(home).ok()?;
    std::fs::write(&mark, text).ok()?;
    Some(call)
}

/// Called at every program start; returns at once. The request runs on its own thread with a short timeout and its
/// answer is ignored, so a slow or missing network never holds FLE Link up.
pub fn first_start(home: &Path, app: &'static str) {
    let _ = STARTED.set((home.to_path_buf(), app));
    // only release builds count: `cargo run` and the tests that start the binary send nothing
    if cfg!(debug_assertions) {
        return;
    }
    let env = |k: &str| std::env::var(k).ok();
    if let Some(call) = prepare(home, app, &env) {
        send(call);
    }
}

/// Called when a model finished an answer with at least one token (the terminal chat, `flelink ask`, the Studio and the
/// app); returns at once. Counts once per data folder, like `first_start`, and only after it ran in this process.
pub fn first_answer() {
    if cfg!(debug_assertions) {
        return;
    }
    let Some((home, app)) = STARTED.get() else {
        return;
    };
    if home.join(ANSWER_MARK).exists() {
        return; // the usual case: one stat per answer, nothing else
    }
    let env = |k: &str| std::env::var(k).ok();
    if let Some(call) = prepare_answer(home, app, &env) {
        send(call);
    }
}

fn send(call: String) {
    std::thread::spawn(move || {
        if let Ok(client) = reqwest::blocking::Client::builder()
            .timeout(Duration::from_secs(5))
            .build()
        {
            let _ = client.get(call).send();
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn env_of(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
        let m: HashMap<String, String> = pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        move |k: &str| m.get(k).cloned()
    }

    fn home() -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!(
            "flelink-count-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&d);
        d
    }

    #[test]
    fn counts_once_per_data_folder() {
        let h = home();
        let env = env_of(&[]);
        let call = prepare(&h, "cli", &env).expect("first start counts");
        assert!(call.starts_with("https://flelink.run/c/first-start?v="));
        assert!(call.ends_with("&app=cli"));
        assert!(
            prepare(&h, "cli", &env).is_none(),
            "second start sends nothing"
        );
        assert!(
            prepare(&h, "desktop", &env).is_none(),
            "the app after the terminal sends nothing either"
        );
        let _ = std::fs::remove_dir_all(&h);
    }

    #[test]
    fn the_request_carries_no_id() {
        let call = url(URL, "desktop");
        let q = call.split_once('?').unwrap().1;
        let keys: Vec<&str> = q.split('&').map(|p| p.split('=').next().unwrap()).collect();
        assert_eq!(keys, ["v", "os", "arch", "app"]);
    }

    #[test]
    fn do_not_track_and_ci_send_nothing_and_write_nothing() {
        for (k, v) in [
            ("DO_NOT_TRACK", "1"),
            ("FLE_NO_COUNT", "yes"),
            ("CI", "true"),
            ("FLE_COUNT_URL", ""),
        ] {
            let h = home();
            assert!(
                prepare(&h, "cli", &env_of(&[(k, v)])).is_none(),
                "{k}={v} sends nothing"
            );
            assert!(
                !h.join(MARK).exists(),
                "{k}={v} leaves the data folder as it was"
            );
            let _ = std::fs::remove_dir_all(&h);
        }
    }

    #[test]
    fn zero_false_and_no_do_not_stop_it() {
        for v in ["0", "false", "no", ""] {
            assert_eq!(
                stopped_by(&env_of(&[("DO_NOT_TRACK", v)])),
                None,
                "DO_NOT_TRACK={v:?}"
            );
        }
    }

    #[test]
    fn the_first_answer_counts_once_on_its_own() {
        let h = home();
        let env = env_of(&[]);
        assert!(prepare(&h, "cli", &env).is_some());
        let call = prepare_answer(&h, "desktop", &env).expect("first answer counts");
        assert!(call.starts_with("https://flelink.run/c/first-answer?v="));
        assert!(call.ends_with("&app=desktop"));
        assert!(h.join(ANSWER_MARK).exists());
        assert!(
            prepare_answer(&h, "desktop", &env).is_none(),
            "the second answer sends nothing"
        );
        for (k, v) in [("DO_NOT_TRACK", "1"), ("FLE_COUNT_ANSWER_URL", "")] {
            let h2 = home();
            assert!(
                prepare_answer(&h2, "cli", &env_of(&[(k, v)])).is_none(),
                "{k}={v} sends nothing"
            );
            assert!(!h2.join(ANSWER_MARK).exists());
            let _ = std::fs::remove_dir_all(&h2);
        }
        let _ = std::fs::remove_dir_all(&h);
    }

    #[test]
    fn a_test_address_replaces_the_real_one() {
        let h = home();
        let call = prepare(
            &h,
            "cli",
            &env_of(&[("FLE_COUNT_URL", "http://127.0.0.1:9/c")]),
        )
        .unwrap();
        assert!(call.starts_with("http://127.0.0.1:9/c?v="));
        let _ = std::fs::remove_dir_all(&h);
    }
}
