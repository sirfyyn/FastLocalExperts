//! `flelink status`: what the engine that serves on this machine is doing.
//!
//! The server is the one `flelink` itself would open: an address given, else one an earlier `flelink` kept running, else
//! what `flelink connect` finds (the Studio's or the app's engine, then ports 8642–8645 and 8080–8089). A Studio or app is
//! asked for its engine's own address (`/api/engine`), because `/metrics` and `/slots` are the engine's.
//!
//! On a terminal the screen is the engine's own `fle-status` (FLE 2.0 ships it beside `llama-server`), else FLE Link's
//! Running screen attached to that server (quitting leaves it running). `--once` and `--json` read the engine twice, one
//! second apart, and print one text block or one JSON object: for scripts, ssh and a terminal without a screen.
use anyhow::Result;
use flelink_api::live::{fle_detail, parse_prometheus};
use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::io::IsTerminal;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// `http://host:port`, without a trailing slash or `/v1`; a bare `host:port` gets `http://`.
pub fn normalize(url: &str) -> String {
    let u = url.trim().trim_end_matches('/');
    let u = u.strip_suffix("/v1").unwrap_or(u);
    if u.contains("://") {
        u.to_string()
    } else {
        format!("http://{u}")
    }
}

fn client(base: &str, ms: u64) -> Option<reqwest::blocking::Client> {
    reqwest::blocking::Client::builder()
        .timeout(Duration::from_millis(ms))
        .danger_accept_invalid_certs(flelink_core::plan::is_loopback(
            &flelink_core::plan::base_host(base),
        )) // a Studio's own certificate
        .default_headers(flelink_core::server::auth_headers_for(base))
        .build()
        .ok()
}

/// A Studio or the app (it answers `/api/engine`) stands in front of its engine: the engine's address, when one is loaded.
fn engine_behind(base: &str) -> Option<String> {
    let c = client(base, 1500)?;
    let v: Value = c
        .get(format!("{base}/api/engine"))
        .send()
        .ok()?
        .error_for_status()
        .ok()?
        .json()
        .ok()?;
    v["base_url"]
        .as_str()
        .filter(|s| !s.is_empty())
        .map(normalize)
}

/// The engine to show: `url`, else the one `flelink` would open. A Studio's address becomes its engine's.
pub fn find(home: &Path, url: Option<&str>) -> Option<String> {
    let base = match url {
        Some(u) => normalize(u),
        None => flelink_core::orphans::kept(home)
            .into_iter()
            .find_map(|(_, b)| flelink_core::connect::model_at(&b).map(|_| b))
            .or_else(|| flelink_core::connect::find_running().map(|f| f.0))
            .map(|b| normalize(&b))?,
    };
    Some(engine_behind(&base).unwrap_or(base))
}

/// `fle-status` beside a `llama-server` FLE Link knows (the newest engine first), else on the PATH.
pub fn fle_status_binary(home: &Path) -> Option<PathBuf> {
    let exe = if cfg!(windows) {
        "fle-status.exe"
    } else {
        "fle-status"
    };
    let beside = flelink_core::launch::engine_candidates(&super::plancmd::installed(home))
        .into_iter()
        .filter_map(|s| Path::new(&s).parent().map(|d| d.join(exe)))
        .find(|p| p.is_file());
    beside.or_else(|| {
        std::env::var_os("PATH").and_then(|paths| {
            std::env::split_paths(&paths)
                .map(|d| d.join(exe))
                .find(|p| p.is_file())
        })
    })
}

/// One reading of the engine: `/metrics` (needed), `/slots` and `/props` (when the engine has them).
struct Reading {
    counters: HashMap<String, f64>,
    detail: Map<String, Value>,
    slots: Option<Value>,
    at: Instant,
}

fn read(c: &reqwest::blocking::Client, base: &str) -> Option<Reading> {
    let get = |path: &str| {
        c.get(format!("{base}{path}"))
            .send()
            .ok()
            .filter(|r| r.status().is_success())
    };
    let text = get("/metrics")?.text().ok()?;
    Some(Reading {
        counters: parse_prometheus(&text),
        detail: fle_detail(&text),
        slots: get("/slots").and_then(|r| r.json().ok()),
        at: Instant::now(),
    })
}

/// The busy slot, else the first.
fn slot(slots: &Value) -> Option<&Value> {
    let a = slots.as_array()?;
    a.iter()
        .find(|s| s["is_processing"] == true)
        .or_else(|| a.first())
}

fn decoded(s: &Value) -> f64 {
    s["next_token"]
        .get(0)
        .and_then(|t| t["n_decoded"].as_f64())
        .unwrap_or(0.0)
}

/// Everything `--once` and `--json` print, from two readings (`a` before `b`) and `/props`.
pub fn summary(
    base: &str,
    model: &str,
    props: &Value,
    a: Option<&ReadingView>,
    b: &ReadingView,
) -> Value {
    let k = |r: &ReadingView, name: &str| r.counters.get(&format!("llamacpp:{name}")).copied();
    let secs = a.map(|a| (b.at_ms - a.at_ms) / 1000.0).filter(|s| *s > 0.0);
    let busy = b.slot.as_ref().is_some_and(|s| s["is_processing"] == true);
    let writing = busy && b.slot.as_ref().is_some_and(|s| decoded(s) > 0.0);
    let state = match (b.slot.is_some(), busy, writing) {
        (false, _, _) => "unknown",
        (true, false, _) => "idle",
        (true, true, false) => "reading",
        (true, true, true) => "writing",
    };
    // While an answer is written the counters stand still (they move when it ends): the busy slot's decoded tokens over the
    // wall clock, when both readings saw the same task.
    let same_task = |x: &ReadingView| {
        x.slot
            .as_ref()
            .zip(b.slot.as_ref())
            .is_some_and(|(p, q)| p["id_task"] == q["id_task"] && q["is_processing"] == true)
    };
    let decode_now = match (a, secs) {
        (Some(a), Some(s)) if writing && same_task(a) => {
            let d = decoded(b.slot.as_ref().unwrap()) - decoded(a.slot.as_ref().unwrap());
            (d > 0.0).then(|| d / s)
        }
        _ => None,
    };
    let mean = |tok: &str, sec: &str| match (k(b, tok), k(b, sec)) {
        (Some(t), Some(s)) if s > 0.0 => Some(t / s),
        _ => None,
    };
    let context = b.slot.as_ref().and_then(|s| {
        let n = |key: &str| s.get(key).and_then(Value::as_f64);
        let prompt = match (n("n_prompt_tokens_processed"), n("n_prompt_tokens_cache")) {
            (Some(p), c) => Some(p + c.unwrap_or(0.0)),
            _ => n("n_prompt_tokens"),
        };
        let n_ctx = n("n_ctx").filter(|c| *c > 0.0)?;
        Some(json!({"used": prompt.map(|p| p + decoded(s)), "size": n_ctx}))
    });
    let accept = match (b.detail.get("drafts"), b.detail.get("accepted")) {
        (Some(d), Some(acc)) => match (d.as_f64(), acc.as_f64()) {
            (Some(d), Some(acc)) if d > 0.0 => Some(json!({"drafts": d, "accepted": acc})),
            _ => None,
        },
        _ => None,
    };
    // a server started by hand reports its file: the name reads better than the path
    let model = model
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(model)
        .trim_end_matches(".gguf");
    json!({
        "url": base,
        "model": model,
        "build": props.get("build_info").cloned().unwrap_or(Value::Null),
        "state": state,
        "decode_now": decode_now,
        "decode_mean": mean("tokens_predicted_total", "tokens_predicted_seconds_total"),
        "prefill_mean": mean("prompt_tokens_total", "prompt_seconds_total"),
        "context": context,
        "slots": props.get("total_slots").cloned().unwrap_or(Value::Null),
        "requests": {"processing": k(b, "requests_processing"), "waiting": k(b, "requests_deferred")},
        "tokens": {"prompt": k(b, "prompt_tokens_total"), "generated": k(b, "tokens_predicted_total")},
        "draft": accept,
        "expert_cache": b.detail.get("moe").cloned(),
        "devices": b.detail.get("devices").cloned(),
        "uptime": b.detail.get("uptime").cloned(),
        "rss": b.detail.get("rss").cloned(),
    })
}

/// The parts of a reading `summary` uses (also built by the tests).
pub struct ReadingView {
    pub counters: HashMap<String, f64>,
    pub detail: Map<String, Value>,
    pub slot: Option<Value>,
    pub at_ms: f64,
}

impl ReadingView {
    fn of(r: &Reading, t0: Instant) -> ReadingView {
        ReadingView {
            counters: r.counters.clone(),
            detail: r.detail.clone(),
            slot: r.slots.as_ref().and_then(slot).cloned(),
            at_ms: r.at.duration_since(t0).as_secs_f64() * 1000.0,
        }
    }
}

fn gib(bytes: f64) -> String {
    format!("{:.1} GiB", bytes / 1024f64.powi(3))
}

fn tps(v: &Value) -> Option<String> {
    v.as_f64().map(|x| format!("{x:.1} tok/s"))
}

fn duration(s: f64) -> String {
    let s = s as u64;
    match (s / 86400, s / 3600 % 24, s / 60 % 60) {
        (0, 0, 0) => "less than a minute".into(),
        (0, 0, m) => format!("{m} min"),
        (0, h, m) => format!("{h} h {m} min"),
        (d, h, _) => format!("{d} d {h} h"),
    }
}

/// The text of `--once`: one line per thing the engine reports, nothing for what it does not.
pub fn text(s: &Value) -> String {
    let mut out = vec![];
    let mut line = |k: &str, v: String| out.push(format!("{k:<10}{v}"));
    line("server", s["url"].as_str().unwrap_or("").to_string());
    line("model", s["model"].as_str().unwrap_or("").to_string());
    if let Some(b) = s["build"].as_str().filter(|b| !b.is_empty()) {
        line("engine", b.to_string());
    }
    let mut st = s["state"].as_str().unwrap_or("unknown").to_string();
    if let (Some(p), Some(w)) = (
        s["requests"]["processing"].as_f64(),
        s["requests"]["waiting"].as_f64(),
    ) {
        if p > 0.0 || w > 0.0 {
            st += &format!(" ({p} running, {w} waiting)");
        }
    }
    line("state", st);
    match (tps(&s["decode_now"]), tps(&s["decode_mean"])) {
        (Some(now), Some(mean)) => line("decode", format!("{now} now, {mean} mean of the answers")),
        (Some(now), None) => line("decode", format!("{now} now")),
        (None, Some(mean)) => line("decode", format!("{mean} mean of the answers")),
        _ => {}
    }
    if let Some(p) = tps(&s["prefill_mean"]) {
        line("prefill", format!("{p} mean"));
    }
    if let Some(n) = s["context"]["size"].as_f64() {
        match s["context"]["used"].as_f64() {
            Some(u) => line(
                "context",
                format!("{u} of {n} tokens ({:.0} %)", 100.0 * u / n),
            ),
            None => line("context", format!("{n} tokens")),
        }
    }
    if let (Some(d), Some(a)) = (
        s["draft"]["drafts"].as_f64(),
        s["draft"]["accepted"].as_f64(),
    ) {
        line(
            "draft",
            format!("{a} tokens accepted in {d} drafts ({:.2} per draft)", a / d),
        );
    }
    if let Some(m) = s["expert_cache"].as_object() {
        let g = |k: &str| m.get(k).and_then(Value::as_f64).unwrap_or(0.0);
        let total = g("hits") + g("misses");
        if total > 0.0 {
            line(
                "experts",
                format!(
                    "{:.1} % from the GPU cache ({} misses, {} on the CPU)",
                    100.0 * g("hits") / total,
                    g("misses"),
                    g("misses_cpu")
                ),
            );
        }
    }
    if let Some(ds) = s["devices"].as_array() {
        for d in ds {
            // the CPU "device" of a GPU build holds nothing worth a line
            if let (Some(u), Some(t)) =
                (d["used"].as_f64().filter(|u| *u > 0.0), d["total"].as_f64())
            {
                line(
                    "memory",
                    format!(
                        "{}: {} of {}",
                        d["name"].as_str().unwrap_or("device"),
                        gib(u),
                        gib(t)
                    ),
                );
            }
        }
    }
    if let Some(r) = s["rss"].as_f64() {
        line("process", format!("{} in RAM", gib(r)));
    }
    if let (Some(p), Some(g)) = (
        s["tokens"]["prompt"].as_f64(),
        s["tokens"]["generated"].as_f64(),
    ) {
        line("tokens", format!("{p} read, {g} written since the start"));
    }
    if let Some(u) = s["uptime"].as_f64() {
        line("up", duration(u));
    }
    out.join("\n")
}

/// `flelink status`. Exit status 0, or 1 when no engine answers.
pub fn run(
    home: &Path,
    url: Option<&str>,
    once: bool,
    as_json: bool,
    interval: Option<f64>,
) -> Result<i32> {
    let Some(base) = find(home, url) else {
        eprintln!(
            "Nothing is serving on this machine (looked for a model kept running, the Studio, ports 8642-8645 and 8080-8089). \
             Start one with `flelink run <recipe>`, or give the address: `flelink status http://HOST:PORT`."
        );
        return Ok(1);
    };
    let c = client(&base, 2000).ok_or_else(|| anyhow::anyhow!("no HTTP client"))?;
    if !once && !as_json && std::io::stdout().is_terminal() {
        // FLE's own screen when it is there and can reach the server (it speaks plain http), else FLE Link's Running screen
        if let Some(bin) = fle_status_binary(home).filter(|_| base.starts_with("http://")) {
            let mut cmd = std::process::Command::new(&bin);
            cmd.arg("--url").arg(&base);
            if let Some(i) = interval {
                cmd.arg("--interval").arg(i.to_string());
            }
            let local = flelink_core::plan::is_loopback(&flelink_core::plan::base_host(&base));
            if let Some(k) = local.then(flelink_core::server::api_key).flatten() {
                cmd.arg("--api-key").arg(k);
            }
            let st = cmd.status()?;
            return Ok(st.code().unwrap_or(1));
        }
        if read(&c, &base).is_none() {
            eprintln!(
                "{base} answers, but not with an engine's /metrics (is it a llama-server or FLE?)."
            );
            return Ok(1);
        }
        super::tui::run(home, Some(&base))?;
        return Ok(0);
    }
    let t0 = Instant::now();
    let Some(first) = read(&c, &base) else {
        eprintln!("No engine answers at {base} (no /metrics). Is the address right, and was the engine started with --metrics?");
        return Ok(1);
    };
    std::thread::sleep(Duration::from_secs_f64(
        interval.unwrap_or(1.0).clamp(0.2, 10.0),
    ));
    let second = read(&c, &base);
    let props: Value = c
        .get(format!("{base}/props"))
        .send()
        .ok()
        .and_then(|r| r.json().ok())
        .unwrap_or(json!({}));
    let model = super::tui::model_name(&base);
    let a = ReadingView::of(&first, t0);
    let s = match &second {
        Some(b) => summary(&base, &model, &props, Some(&a), &ReadingView::of(b, t0)),
        None => summary(&base, &model, &props, None, &a),
    };
    if as_json {
        println!("{}", serde_json::to_string_pretty(&s)?);
    } else {
        println!("{}", text(&s));
    }
    Ok(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn view(counters: &[(&str, f64)], slot: Value, at_ms: f64, metrics: &str) -> ReadingView {
        ReadingView {
            counters: counters
                .iter()
                .map(|(k, v)| (format!("llamacpp:{k}"), *v))
                .collect(),
            detail: fle_detail(metrics),
            slot: Some(slot),
            at_ms,
        }
    }

    #[test]
    fn addresses_are_normalized() {
        assert_eq!(normalize("127.0.0.1:8080"), "http://127.0.0.1:8080");
        assert_eq!(normalize("http://h:1/v1/"), "http://h:1");
        assert_eq!(normalize("https://h:1"), "https://h:1");
    }

    #[test]
    fn writing_speed_comes_from_the_busy_slot() {
        let busy = |n: f64| json!({"id_task": 7, "is_processing": true, "n_ctx": 65536, "n_prompt_tokens_processed": 1000, "next_token": [{"n_decoded": n}]});
        let a = view(&[], busy(100.0), 0.0, "");
        let b = view(
            &[
                ("tokens_predicted_total", 2000.0),
                ("tokens_predicted_seconds_total", 10.0),
            ],
            busy(330.0),
            1000.0,
            "",
        );
        let s = summary(
            "http://x",
            "/m/Tess-35B.gguf",
            &json!({"total_slots": 1}),
            Some(&a),
            &b,
        );
        assert_eq!(s["model"], "Tess-35B");
        assert_eq!(s["state"], "writing");
        assert_eq!(s["decode_now"], json!(230.0));
        assert_eq!(s["decode_mean"], json!(200.0));
        assert_eq!(s["context"], json!({"used": 1330.0, "size": 65536.0}));
        let t = text(&s);
        assert!(t.contains("230.0 tok/s now, 200.0 tok/s mean"), "{t}");
        assert!(t.contains("1330 of 65536 tokens (2 %)"), "{t}");
    }

    #[test]
    fn another_task_gives_no_speed_and_idle_says_so() {
        let a = view(
            &[],
            json!({"id_task": 1, "is_processing": true, "n_ctx": 10, "next_token": [{"n_decoded": 5}]}),
            0.0,
            "",
        );
        let b = view(
            &[],
            json!({"id_task": 2, "is_processing": true, "n_ctx": 10, "next_token": [{"n_decoded": 9}]}),
            1000.0,
            "",
        );
        assert_eq!(
            summary("u", "m", &json!({}), Some(&a), &b)["decode_now"],
            Value::Null
        );
        let idle = view(
            &[],
            json!({"id_task": 2, "is_processing": false, "n_ctx": 10}),
            0.0,
            "",
        );
        let s = summary("u", "m", &json!({}), None, &idle);
        assert_eq!(s["state"], "idle");
        assert!(!text(&s).contains("decode"));
    }

    #[test]
    fn fle_series_show_up_and_others_are_left_out() {
        let metrics = "llamacpp:moe_cache_hits_total{model=\"target\"} 900\nllamacpp:moe_cache_misses_total{model=\"target\"} 100\n\
                       llamacpp:moe_cache_misses_cpu_total{model=\"target\"} 10\n\
                       llamacpp:device_memory_used_bytes{device=\"CUDA0\",type=\"gpu\"} 26843545600\n\
                       llamacpp:device_memory_total_bytes{device=\"CUDA0\",type=\"gpu\"} 34359738368\nllamacpp:uptime_seconds 3720\n";
        let b = view(
            &[],
            json!({"id_task": 1, "is_processing": false, "n_ctx": 8}),
            0.0,
            metrics,
        );
        let t = text(&summary(
            "u",
            "m",
            &json!({"build_info": "b1-abc"}),
            None,
            &b,
        ));
        assert!(
            t.contains("90.0 % from the GPU cache (100 misses, 10 on the CPU)"),
            "{t}"
        );
        assert!(t.contains("CUDA0: 25.0 GiB of 32.0 GiB"), "{t}");
        assert!(t.contains("engine    b1-abc"), "{t}");
        assert!(t.contains("up        1 h 2 min"), "{t}");
        let plain = view(
            &[],
            json!({"id_task": 1, "is_processing": false, "n_ctx": 8}),
            0.0,
            "",
        );
        let t = text(&summary("u", "m", &json!({}), None, &plain));
        assert!(
            !t.contains("experts") && !t.contains("memory") && !t.contains("engine"),
            "{t}"
        );
    }
}
