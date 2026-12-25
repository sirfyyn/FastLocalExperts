//! `flelink bench`: how fast a model runs on this machine and whether it still knows simple things, as one record that
//! can go into the open quant database on flelink.run (Nr. 1802 of 07.12.2026, Nr. 2270 of 17.12.2026).
//!
//! The record names the machine (GPU, CPU, RAM, system), the engine, the model (file, quant types, size) and the results:
//! prompt reading (prefill) and writing (decode) in tokens per second, the share of draft tokens accepted, memory, and a
//! short knowledge probe (48 plain questions in English and German, CC0). It never holds a path, a host name or anything
//! else that names the person; [`public`] is exactly what `--share` shows before it asks and sends.
use crate::system::SysInfo;
use anyhow::{bail, Result};
use serde_json::{json, Map, Value};
use std::time::{Duration, Instant};

/// Version of the record; the receiver refuses others.
pub const SCHEMA: u32 = 1;
/// Where `--share` sends a record (FLE_BENCH_URL overrides it, for tests).
pub const SHARE_URL: &str = "https://flelink.run/api/bench";
/// The prompt for prefill: about 1,300 tokens of plain prose, written for FLE (CC0).
pub const TEXT: &str = include_str!("bench_data/text_cc0.txt");
const KNOWLEDGE: &str = include_str!("bench_data/knowledge_cc0.json");
const DECODE_PROMPT: &str =
    "Write a long, detailed essay about the history of bridges, from tree trunks over streams to modern suspension bridges.";
const PROBE_SYSTEM: &str =
    "Answer with the shortest correct answer only: a name, a number or a few words. No explanation.";

pub struct Params {
    pub runs: usize,
    pub warmup: usize,
    /// tokens to write per decode run
    pub max_tokens: u64,
    /// ask the knowledge questions too
    pub probe: bool,
    pub timeout: Duration,
}

impl Default for Params {
    fn default() -> Self {
        Params {
            runs: 3,
            warmup: 1,
            max_tokens: 256,
            probe: true,
            timeout: Duration::from_secs(900),
        }
    }
}

fn client(timeout: Duration, base: &str) -> Result<reqwest::blocking::Client> {
    Ok(reqwest::blocking::Client::builder()
        .timeout(timeout)
        .default_headers(crate::server::auth_headers_for(base))
        .build()?)
}

fn post(c: &reqwest::blocking::Client, base: &str, body: &Value) -> Result<Value> {
    let r = c
        .post(format!("{base}/v1/chat/completions"))
        .json(body)
        .send()?;
    let status = r.status();
    let text = r.text()?;
    if !status.is_success() {
        bail!(
            "the engine answered HTTP {}: {}",
            status.as_u16(),
            text.chars().take(300).collect::<String>()
        );
    }
    Ok(serde_json::from_str(&text)?)
}

fn f(v: &Value) -> f64 {
    v.as_f64().unwrap_or(0.0)
}

pub fn median(mut v: Vec<f64>) -> Option<f64> {
    v.retain(|x| x.is_finite() && *x > 0.0);
    if v.is_empty() {
        return None;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = v.len();
    Some(if n % 2 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) / 2.0
    })
}

fn round(x: f64, digits: i32) -> f64 {
    let m = 10f64.powi(digits);
    (x * m).round() / m
}

/// One request; prefill and decode speed from the engine's own timings (llama.cpp `timings`), the wall clock when an
/// engine gives none.
fn one(
    c: &reqwest::blocking::Client,
    base: &str,
    model: &str,
    prompt: &str,
    max_tokens: u64,
) -> Result<Value> {
    let body = json!({"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
        "temperature": 0, "stream": false, "cache_prompt": false, "chat_template_kwargs": {"enable_thinking": false}});
    let t0 = Instant::now();
    let r = post(c, base, &body)?;
    let wall = t0.elapsed().as_secs_f64();
    let (t, u) = (&r["timings"], &r["usage"]);
    let written = t["predicted_n"]
        .as_f64()
        .or(u["completion_tokens"].as_f64())
        .unwrap_or(0.0);
    let read = t["prompt_n"]
        .as_f64()
        .or(u["prompt_tokens"].as_f64())
        .unwrap_or(0.0);
    let decode = match f(&t["predicted_per_second"]) {
        x if x > 0.0 => x,
        _ if wall > 0.0 => written / wall,
        _ => 0.0,
    };
    let drafted = f(&t["draft_n"]);
    Ok(json!({
        "prompt_tokens": read, "prefill_tps": f(&t["prompt_per_second"]),
        "tokens": written, "decode_tps": decode, "wall_s": round(wall, 3),
        "accept": if drafted > 0.0 { json!(round(f(&t["draft_n_accepted"]) / drafted, 4)) } else { Value::Null },
        "finish": r["choices"][0]["finish_reason"].as_str().unwrap_or(""),
    }))
}

/// Measure: warm-up, then `runs` times a long prompt to read (prefill) and a long answer to write (decode).
pub fn measure(base: &str, model: &str, p: &Params, say: &mut dyn FnMut(&str)) -> Result<Value> {
    let c = client(p.timeout, base)?;
    let prefill_prompt = format!("Summarise this text in one sentence.\n\n{TEXT}");
    let mut prefill = vec![];
    let mut decode = vec![];
    for i in 0..p.warmup + p.runs.max(1) {
        let warm = i < p.warmup;
        say(&if warm {
            "warming up".to_string()
        } else {
            format!("run {}/{}", i + 1 - p.warmup, p.runs.max(1))
        });
        let a = one(&c, base, model, &prefill_prompt, 16)?;
        let b = one(&c, base, model, DECODE_PROMPT, p.max_tokens)?;
        if !warm {
            prefill.push(a);
            decode.push(b);
        }
    }
    let med = |v: &[Value], k: &str| median(v.iter().map(|x| f(&x[k])).collect());
    let accept = median(decode.iter().filter_map(|x| x["accept"].as_f64()).collect());
    let mut out = json!({
        "prefill_tps": med(&prefill, "prefill_tps").map(|x| round(x, 1)),
        "prefill_tokens": prefill.first().map(|x| x["prompt_tokens"].clone()),
        "decode_tps": med(&decode, "decode_tps").map(|x| round(x, 1)),
        "decode_tokens": med(&decode, "tokens"),
        "decode_min_tps": decode.iter().map(|x| f(&x["decode_tps"])).fold(f64::INFINITY, f64::min),
        "decode_max_tps": decode.iter().map(|x| f(&x["decode_tps"])).fold(0.0, f64::max),
        "accept": accept.map(|x| round(x, 3)),
        "runs": p.runs.max(1),
        "decode_runs": decode.iter().map(|x| round(f(&x["decode_tps"]), 2)).collect::<Vec<_>>(),
        "prefill_runs": prefill.iter().map(|x| round(f(&x["prefill_tps"]), 1)).collect::<Vec<_>>(),
    });
    if let Some(m) = out["decode_min_tps"].as_f64() {
        out["decode_min_tps"] = json!(round(m, 1));
        out["decode_max_tps"] = json!(round(f(&out["decode_max_tps"]), 1));
    }
    if p.probe {
        out["knowledge"] = probe(&c, base, model, say)?;
    }
    Ok(out)
}

/// Today as YYYY-MM-DD (UTC); only the day goes into a record.
pub fn today() -> String {
    let days = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() / 86_400)
        .unwrap_or(0) as i64;
    // civil from days (Howard Hinnant)
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!("{y:04}-{m:02}-{d:02}")
}

fn get_ok(base: &str, path: &str) -> Option<reqwest::blocking::Response> {
    reqwest::blocking::Client::builder()
        .timeout(std::time::Duration::from_secs(10))
        .default_headers(crate::server::auth_headers_for(base))
        .build()
        .ok()?
        .get(format!("{base}{path}"))
        .send()
        .ok()
        .filter(|r| r.status().is_success())
}

/// Resident memory of a process in bytes (`ps`, macOS and Linux).
pub fn rss(pid: u32) -> Option<u64> {
    let o = std::process::Command::new("ps")
        .args(["-o", "rss=", "-p", &pid.to_string()])
        .output()
        .ok()?;
    String::from_utf8_lossy(&o.stdout)
        .trim()
        .parse::<u64>()
        .ok()
        .map(|k| k * 1024)
}

/// GPU memory a process holds on NVIDIA cards, in bytes.
pub fn gpu_mem(pid: u32) -> Option<u64> {
    let o = std::process::Command::new("nvidia-smi")
        .args([
            "--query-compute-apps=pid,used_memory",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()?;
    let mib: u64 = String::from_utf8_lossy(&o.stdout)
        .lines()
        .filter_map(|l| l.split_once(','))
        .filter(|(p, _)| p.trim() == pid.to_string())
        .filter_map(|(_, m)| m.trim().parse::<u64>().ok())
        .sum();
    (mib > 0).then_some(mib << 20)
}

fn gib(b: u64) -> f64 {
    (b as f64 / 1_073_741_824.0 * 100.0).round() / 100.0
}

/// FLE answers `/fle/log` with or without `--metrics` (501 when metrics are off); plain llama.cpp has no such page (404).
fn has_fle_log(base: &str) -> bool {
    client(Duration::from_secs(5), base)
        .ok()
        .and_then(|c| c.get(format!("{base}/fle/log")).send().ok())
        .is_some_and(|r| matches!(r.status().as_u16(), 200 | 501))
}

/// What to measure: the server, the model name it answers to, and what is known about the model and the process.
pub struct Target {
    pub base: String,
    pub name: String,
    /// the model file, when it is on this machine
    pub path: Option<std::path::PathBuf>,
    pub sha256: Option<String>,
    /// recipe id and its `run.args`, when FLE Link started it from a recipe
    pub recipe: Option<(String, Vec<String>)>,
    pub pid: Option<u32>,
}

/// The model file a llama.cpp server names in `/props`, when it is on this machine.
pub fn served_model_path(base: &str) -> Option<std::path::PathBuf> {
    let props: Value = get_ok(base, "/props")?.json().ok()?;
    props["model_path"]
        .as_str()
        .map(std::path::PathBuf::from)
        .filter(|p| p.is_file())
}

/// Measure `t` and build the whole record (with a `local` part that [`public`] drops). `say` gets "Measuring …" first,
/// then each step.
pub fn record(sys: &SysInfo, t: &Target, p: &Params, say: &mut dyn FnMut(&str)) -> Result<Value> {
    // a measurement (and `flelink tune`, which makes many) must not be cut by the computer going to sleep
    let props: Value = get_ok(&t.base, "/props")
        .and_then(|r| r.json().ok())
        .unwrap_or(json!({}));
    let metrics = get_ok(&t.base, "/metrics")
        .and_then(|r| r.text().ok())
        .unwrap_or_default();
    let model = match t.path.as_deref().map(crate::gguf::read_model) {
        Some(Ok(m)) => model_record(&m, t.sha256.as_deref()),
        _ => json!({"name": t.name}),
    };
    say(&format!(
        "Measuring {} on {} …",
        model["name"].as_str().unwrap_or(&t.name),
        t.base
    ));
    let results = measure(&t.base, &t.name, p, say)?;
    let resident = t.pid.and_then(rss).or_else(|| {
        metrics
            .lines()
            .find(|l| {
                l.starts_with("process_resident_bytes") || l.contains(":process_resident_bytes")
            })
            .and_then(|l| l.split_whitespace().last()?.parse::<f64>().ok())
            .map(|x| x as u64)
    });
    let gpu = t.pid.and_then(gpu_mem);
    let gen = &props["default_generation_settings"];
    Ok(json!({
        "schema": SCHEMA,
        "date": today(),
        "flelink": env!("CARGO_PKG_VERSION"),
        "hardware": hardware(sys),
        "engine": {"build": props["build_info"].as_str().unwrap_or(""), "fle": metrics.contains("fle_") || has_fle_log(&t.base)},
        "model": model,
        "settings": {"recipe": t.recipe.as_ref().map(|r| r.0.clone()), "args": t.recipe.as_ref().map(|r| r.1.clone()),
            "n_ctx": gen["n_ctx"].as_u64().or(props["n_ctx"].as_u64()), "slots": props["total_slots"]},
        "results": results,
        "memory": {"process_gib": resident.map(gib), "gpu_gib": gpu.map(gib)},
        "local": {"base": t.base, "path": t.path.as_ref().map(|p| p.display().to_string())},
    }))
}

/// What others measured with a recipe (the open quant database): the records whose recipe id matches, or whose model
/// file has one of the recipe's SHA-256. Writing speed as the median over all, and over those with a GPU of the same name as
/// one of `my_gpus` when there are any. None when nobody measured it.
pub fn community(
    records: &[Value],
    recipe_id: &str,
    shas: &[String],
    my_gpus: &[String],
) -> Option<Value> {
    let mine: Vec<String> = my_gpus.iter().map(|g| g.to_lowercase()).collect();
    let hits: Vec<&Value> = records
        .iter()
        .filter(|r| {
            r["settings"]["recipe"].as_str() == Some(recipe_id)
                || r["model"]["sha256"]
                    .as_str()
                    .is_some_and(|s| shas.iter().any(|x| x == s))
        })
        .filter(|r| r["results"]["decode_tps"].as_f64().is_some_and(|x| x > 0.0))
        .collect();
    if hits.is_empty() {
        return None;
    }
    let gpu_of = |r: &Value| -> Vec<String> {
        r["hardware"]["gpus"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|g| g["name"].as_str().map(|n| n.to_lowercase()))
            .collect()
    };
    let decode = |v: &[&Value]| {
        median(
            v.iter()
                .filter_map(|r| r["results"]["decode_tps"].as_f64())
                .collect(),
        )
    };
    let same: Vec<&Value> = hits
        .iter()
        .copied()
        .filter(|r| gpu_of(r).iter().any(|g| mine.contains(g)))
        .collect();
    Some(json!({
        "n": hits.len(),
        "decode_tps": decode(&hits).map(|x| round(x, 1)),
        "same_gpu": if same.is_empty() { Value::Null } else { json!({"n": same.len(), "decode_tps": decode(&same).map(|x| round(x, 1)),
            "gpu": same[0]["hardware"]["gpus"][0]["name"]}) },
    }))
}

/// A against B from paired blocks (`flelink bench A --compare B`, run in the order A, B, B, A so a warming card or a busy
/// machine hits both alike): the difference of B over A in percent with a 95 % interval (Welch, normal approximation for
/// the degrees of freedom), from the decode speed of every measured run.
pub fn compare(a: &[f64], b: &[f64]) -> Option<Value> {
    if a.len() < 2 || b.len() < 2 {
        return None;
    }
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    let var =
        |v: &[f64], m: f64| v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (v.len() - 1) as f64;
    let (ma, mb) = (mean(a), mean(b));
    if ma <= 0.0 {
        return None;
    }
    let se = (var(a, ma) / a.len() as f64 + var(b, mb) / b.len() as f64).sqrt();
    // t for 95 % at small n (Welch df rarely below 4 here): 2.78 at 4, 2.23 at 10, 1.96 at large n
    let df = a.len() + b.len() - 2;
    let t = match df {
        0..=4 => 2.78,
        5..=7 => 2.45,
        8..=10 => 2.23,
        11..=20 => 2.09,
        _ => 1.96,
    };
    let d = mb - ma;
    Some(json!({
        "a_tps": round(ma, 1), "b_tps": round(mb, 1),
        "diff_pct": round(d / ma * 100.0, 1),
        "ci95_pct": [round((d - t * se) / ma * 100.0, 1), round((d + t * se) / ma * 100.0, 1)],
        "n": [a.len(), b.len()],
        // the interval leaves out 0: B is really faster (or slower) on this machine
        "clear": (d - t * se) > 0.0 || (d + t * se) < 0.0,
    }))
}

/// Lower case, accents gone, punctuation as spaces: `Zürich!` and `zurich` are the same.
pub fn normalize(text: &str) -> String {
    let mut s = String::with_capacity(text.len());
    for ch in text.to_lowercase().chars() {
        let plain = match ch {
            'à' | 'á' | 'â' | 'ã' | 'ä' | 'å' => "a",
            'ç' => "c",
            'è' | 'é' | 'ê' | 'ë' => "e",
            'ì' | 'í' | 'î' | 'ï' => "i",
            'ñ' => "n",
            'ò' | 'ó' | 'ô' | 'õ' | 'ö' => "o",
            'ù' | 'ú' | 'û' | 'ü' => "u",
            'ý' | 'ÿ' => "y",
            'ß' => "ss",
            c if c.is_alphanumeric() => {
                s.push(c);
                continue;
            }
            _ => " ",
        };
        s.push_str(plain);
    }
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// True when the answer holds one of the accepted answers as whole words.
pub fn is_correct(answer: &str, accepted: &[String]) -> bool {
    let hay = format!(" {} ", normalize(answer));
    accepted
        .iter()
        .map(|a| normalize(a))
        .filter(|n| !n.is_empty())
        .any(|n| hay.contains(&format!(" {n} ")))
}

/// 95 % interval of a share (Wilson score): honest for small n and for shares near 0 or 1.
pub fn wilson(correct: usize, n: usize) -> (f64, f64) {
    if n == 0 {
        return (0.0, 1.0);
    }
    let z = 1.96f64;
    let (nf, p) = (n as f64, correct as f64 / n as f64);
    let denom = 1.0 + z * z / nf;
    let centre = (p + z * z / (2.0 * nf)) / denom;
    let half = z * (p * (1.0 - p) / nf + z * z / (4.0 * nf * nf)).sqrt() / denom;
    ((centre - half).max(0.0), (centre + half).min(1.0))
}

/// The 48 built-in questions, one by one, at temperature 0 without thinking.
fn probe(
    c: &reqwest::blocking::Client,
    base: &str,
    model: &str,
    say: &mut dyn FnMut(&str),
) -> Result<Value> {
    let set: Value = serde_json::from_str(KNOWLEDGE)?;
    let qs = set["questions"].as_array().cloned().unwrap_or_default();
    let mut correct = 0;
    let mut empty = 0;
    for (i, q) in qs.iter().enumerate() {
        say(&format!("knowledge {}/{}", i + 1, qs.len()));
        let body = json!({"model": model, "messages": [{"role": "system", "content": PROBE_SYSTEM},
            {"role": "user", "content": q["q"]}], "max_tokens": 64, "temperature": 0, "seed": i, "stream": false,
            "chat_template_kwargs": {"enable_thinking": false}});
        let r = post(c, base, &body)?;
        let answer = r["choices"][0]["message"]["content"].as_str().unwrap_or("");
        if answer.trim().is_empty() {
            empty += 1;
        }
        let accepted: Vec<String> = q["a"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|a| a.as_str().map(String::from))
            .collect();
        if is_correct(answer, &accepted) {
            correct += 1;
        }
    }
    let (lo, hi) = wilson(correct, qs.len());
    Ok(
        json!({"set": "fle-knowledge-cc0-v1", "n": qs.len(), "correct": correct,
        "score": round(correct as f64 / qs.len().max(1) as f64, 4), "ci95": [round(lo, 4), round(hi, 4)],
        // a model that only thinks within 64 tokens answers nothing: then the score says nothing about the quant
        "empty_answers": empty}),
    )
}

/// The machine without anything personal: GPU names and memory, CPU name and cores, RAM, system.
pub fn hardware(s: &SysInfo) -> Value {
    json!({
        "os": s.os, "arch": s.arch, "cpu": s.cpu, "cores": s.cores, "ram_gib": round(s.ram_bytes as f64 / 1073741824.0, 1),
        "gpus": s.gpus.iter().map(|g| json!({"vendor": g.vendor, "name": g.name,
            "vram_gib": g.vram_bytes.map(|b| round(b as f64 / 1073741824.0, 1))})).collect::<Vec<_>>(),
    })
}

/// The model as its file says: name, architecture, size, quant types by bytes (largest first), experts. Only file names.
pub fn model_record(m: &crate::gguf::Model, sha256: Option<&str>) -> Value {
    let mut types: Vec<(String, u64)> = m
        .type_histogram
        .iter()
        .map(|(t, (_, b))| (t.clone(), *b))
        .collect();
    types.sort_by_key(|t| std::cmp::Reverse(t.1));
    let total: u64 = types.iter().map(|t| t.1).sum::<u64>().max(1);
    let mut mix = Map::new();
    for (t, b) in &types {
        mix.insert(t.clone(), json!(round(*b as f64 / total as f64, 3)));
    }
    let gib = |b: u64| round(b as f64 / 1073741824.0, 2);
    json!({
        "name": m.name, "arch": m.arch, "file": m.first.file_name().map(|n| n.to_string_lossy().to_string()),
        "parts": m.parts.len(), "size_gib": gib(m.size), "main_type": types.first().map(|t| t.0.clone()),
        "type_share": mix, "expert_gib": gib(m.expert_bytes), "experts": m.experts(),
        "sha256": sha256, "head_sha256": head_hash(&m.first),
    })
}

/// SHA-256 of the first 8 MiB and the size: tells two files apart without reading 60 GB. The header holds every tensor's
/// name, type and offset, so two quants of one model differ here.
pub fn head_hash(path: &std::path::Path) -> Option<String> {
    use sha2::Digest;
    use std::io::Read;
    let mut f = std::fs::File::open(path).ok()?;
    let len = f.metadata().ok()?.len();
    let mut buf = vec![0u8; 8 << 20];
    let mut n = 0;
    while n < buf.len() {
        match f.read(&mut buf[n..]) {
            Ok(0) => break,
            Ok(k) => n += k,
            Err(_) => return None,
        }
    }
    let mut h = sha2::Sha256::new();
    h.update(&buf[..n]);
    h.update(len.to_le_bytes());
    Some(hex::encode(h.finalize()))
}

/// What `--share` shows and sends: the record without anything local (no paths, no addresses), under CC0.
pub fn public(record: &Value) -> Value {
    let mut r = record.clone();
    if let Some(o) = r.as_object_mut() {
        o.remove("local");
    }
    // a model given as a file may carry paths in its start arguments: only the file name leaves the machine
    if let Some(args) = r["settings"]["args"].as_array_mut() {
        for x in args {
            let Some(t) = x.as_str() else { continue };
            let b = t.as_bytes();
            let absolute = t.starts_with('/')
                || t.starts_with('~')
                || t.starts_with("\\\\")
                || (b.len() > 2 && b[1] == b':' && (b[2] == b'\\' || b[2] == b'/'));
            if absolute {
                let name = t.rsplit(['/', '\\']).next().unwrap_or("").to_string();
                *x = json!(name);
            }
        }
    }
    r["schema"] = json!(SCHEMA);
    r["license"] = json!("CC0-1.0");
    r
}

/// Checks the receiver makes too, so a broken record is caught before it is sent.
pub fn plausible(r: &Value) -> Result<()> {
    if r["schema"] != json!(SCHEMA) {
        bail!("unknown record version");
    }
    let tps = |k: &str| r["results"][k].as_f64();
    match tps("decode_tps") {
        Some(x) if x > 0.0 && x < 5000.0 => {}
        _ => bail!("no plausible decode speed"),
    }
    if let Some(x) = tps("prefill_tps") {
        if !(0.0..200_000.0).contains(&x) {
            bail!("no plausible prefill speed");
        }
    }
    if r["model"]["head_sha256"]
        .as_str()
        .is_none_or(|s| s.len() != 64)
        && r["model"]["sha256"].is_null()
    {
        bail!("the model is not identified");
    }
    let text = r.to_string();
    if text.len() > 16_000 {
        bail!("record too large");
    }
    for bad in ["/Users/", "/home/", "C:\\\\", "\\\\Users\\\\"] {
        if text.contains(bad) {
            bail!("the record holds a local path");
        }
    }
    Ok(())
}

/// Send a record; the answer names where it will appear.
pub fn share(record: &Value) -> Result<Value> {
    plausible(record)?;
    let url = std::env::var("FLE_BENCH_URL").unwrap_or_else(|_| SHARE_URL.to_string());
    let r = reqwest::blocking::Client::builder()
        .timeout(Duration::from_secs(30))
        .build()?
        .post(&url)
        .json(record)
        .send()?;
    let status = r.status();
    let body: Value = r.json().unwrap_or(json!({}));
    if !status.is_success() {
        bail!(
            "flelink.run did not take it (HTTP {}): {}",
            status.as_u16(),
            body["error"].as_str().unwrap_or("")
        );
    }
    Ok(body)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn public_keeps_no_absolute_path_in_the_arguments() {
        let r = json!({"schema": 1, "local": {"path": "/mnt/x/a.gguf"},
            "settings": {"args": ["-md", "/mnt/models/me/head.gguf", "C:\\\\Users\\\\me\\\\b.gguf", "{draft}", "-c", "4096"]}});
        let p = public(&r);
        assert_eq!(
            p["settings"]["args"],
            json!(["-md", "head.gguf", "b.gguf", "{draft}", "-c", "4096"])
        );
        assert!(p.get("local").is_none());
    }

    #[test]
    fn fle_is_told_from_llama_cpp_without_metrics() {
        use std::io::{Read, Write};
        for (status, fle) in [
            ("200 OK", true),
            ("501 Not Implemented", true),
            ("404 Not Found", false),
        ] {
            let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let base = format!("http://{}", l.local_addr().unwrap());
            let h = std::thread::spawn(move || {
                let (mut s, _) = l.accept().unwrap();
                let mut b = [0u8; 2048];
                let n = s.read(&mut b).unwrap();
                write!(
                    s,
                    "HTTP/1.1 {status}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                )
                .unwrap();
                String::from_utf8_lossy(&b[..n]).into_owned()
            });
            assert_eq!(has_fle_log(&base), fle, "{status}");
            assert!(h.join().unwrap().starts_with("GET /fle/log"));
        }
    }

    #[test]
    fn answers_are_matched_by_whole_words() {
        let a = vec!["Zürich".to_string()];
        assert!(is_correct("It is zurich.", &a));
        assert!(is_correct("ZÜRICH!", &a));
        assert!(!is_correct("Zurichsee", &a));
        assert_eq!(normalize("Straße, Köln"), "strasse koln");
    }

    #[test]
    fn the_knowledge_set_is_sound() {
        let set: Value = serde_json::from_str(KNOWLEDGE).unwrap();
        assert_eq!(set["license"], "CC0-1.0");
        let qs = set["questions"].as_array().unwrap();
        assert_eq!(qs.len(), 48);
        assert!(qs
            .iter()
            .all(|q| q["q"].is_string() && q["a"].as_array().is_some_and(|a| !a.is_empty())));
        assert!(TEXT.split_whitespace().count() > 900);
    }

    #[test]
    fn records_with_paths_or_nonsense_are_refused() {
        let ok = json!({"schema": SCHEMA, "results": {"decode_tps": 50.0, "prefill_tps": 900.0},
            "model": {"head_sha256": "a".repeat(64)}});
        plausible(&ok).unwrap();
        let mut path = ok.clone();
        path["model"]["file"] = json!("/Users/max/m.gguf");
        assert!(plausible(&path).is_err());
        let mut fast = ok.clone();
        fast["results"]["decode_tps"] = json!(99999.0);
        assert!(plausible(&fast).is_err());
        let mut anon = ok.clone();
        anon["model"]["head_sha256"] = Value::Null;
        assert!(plausible(&anon).is_err());
        let p = public(&json!({"local": {"path": "/x"}, "a": 1}));
        assert!(p.get("local").is_none() && p["license"] == "CC0-1.0");
    }

    #[test]
    fn today_looks_like_a_date() {
        let d = today();
        assert_eq!(d.len(), 10);
        assert!(d.starts_with("20"));
    }

    #[test]
    fn community_numbers_match_by_recipe_or_file() {
        let rec = |recipe: &str, sha: &str, gpu: &str, tps: f64| {
            json!({"settings": {"recipe": recipe}, "model": {"sha256": sha},
                "hardware": {"gpus": [{"name": gpu}]}, "results": {"decode_tps": tps}})
        };
        let all = vec![
            rec("tess", "", "NVIDIA GeForce RTX 4090", 180.0),
            rec("other", "abc", "NVIDIA GeForce RTX 3060", 60.0),
            rec("tess", "", "NVIDIA GeForce RTX 3060", 70.0),
            rec("x", "", "Apple M2", 20.0),
        ];
        let c = community(
            &all,
            "tess",
            &["abc".into()],
            &["NVIDIA GeForce RTX 3060".into()],
        )
        .unwrap();
        assert_eq!(c["n"], 3);
        assert_eq!(c["decode_tps"], 70.0);
        assert_eq!(c["same_gpu"]["n"], 2);
        assert_eq!(c["same_gpu"]["decode_tps"], 65.0);
        assert!(community(&all, "nobody", &[], &[]).is_none());
    }

    #[test]
    fn compare_finds_a_clear_gain_and_no_gain() {
        let a = [100.0, 101.0, 99.0, 100.5, 99.5, 100.0];
        let b = [110.0, 111.0, 109.0, 110.5, 109.5, 110.0];
        let c = compare(&a, &b).unwrap();
        assert_eq!(c["diff_pct"], 10.0);
        assert_eq!(c["clear"], true);
        let same = compare(&a, &[100.2, 99.8, 100.1, 99.9, 100.0, 100.4]).unwrap();
        assert_eq!(same["clear"], false);
        assert!(compare(&[1.0], &a).is_none());
    }

    #[test]
    fn median_ignores_empty_runs() {
        assert_eq!(median(vec![3.0, 0.0, 1.0, 2.0]), Some(2.0));
        assert_eq!(median(vec![]), None);
    }
}
