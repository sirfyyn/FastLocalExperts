//! `flelink bench [MODEL]`: measure a model on this machine (prefill, decode, drafts, memory, a short knowledge probe) and,
//! with `--share`, offer the record to the open quant database on flelink.run (Nr. 1802, Nr. 2270). Without a model it
//! measures what already serves here (the same search as `flelink status`).
use anyhow::Result;
use flelink_core::{bench, recipe::Recipe, system};
use serde_json::Value;
use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};

pub struct Opts {
    pub url: Option<String>,
    pub runs: usize,
    pub quick: bool,
    pub json: bool,
    pub output: Option<PathBuf>,
    pub share: bool,
    pub yes: bool,
}

pub fn run(
    home: &Path,
    started: Option<(Recipe, flelink_core::server::Server)>,
    o: &Opts,
) -> Result<i32> {
    let sys = system::detect(home);
    let (base, name, path, sha, recipe, pid) = match &started {
        Some((r, srv)) => {
            let file = r.model.files.first().cloned().unwrap_or_default();
            (
                srv.base.clone(),
                r.id.clone(),
                Some(r.file_path(home, &file)),
                r.model.sha256.get(&file).cloned(),
                Some(r),
                Some(srv.child.id()),
            )
        }
        None => {
            let Some(base) = super::statuscmd::find(home, o.url.as_deref()) else {
                eprintln!("Nothing is serving here. Give a model (`flelink bench llama-3.2-1b`, `flelink bench ./model.gguf`) or an address (`--url http://HOST:PORT`).");
                return Ok(1);
            };
            let name = super::tui::model_name(&base);
            let path = bench::served_model_path(&base);
            (base, name, path, None, None, None)
        }
    };
    let target = bench::Target {
        base,
        name,
        path,
        sha256: sha,
        recipe: recipe.map(|r| (r.id.clone(), r.run.args.clone())),
        pid,
    };
    let p = bench::Params {
        runs: o.runs.max(1),
        probe: !o.quick,
        ..Default::default()
    };
    let tty = std::io::stderr().is_terminal();
    let record = bench::record(&sys, &target, &p, &mut |s| {
        if tty {
            eprint!("\r\x1b[2K  {s}");
            let _ = std::io::stderr().flush();
        } else if s.starts_with("Measuring") {
            eprintln!("{s}");
        }
    })?;
    if tty {
        eprint!("\r\x1b[2K");
    }
    drop(started); // a model `bench` loaded stops here
    if let Some(out) = &o.output {
        std::fs::write(out, serde_json::to_string_pretty(&record)? + "\n")?;
    }
    if o.json {
        println!("{}", serde_json::to_string_pretty(&record)?);
    } else {
        println!("{}", text(&record));
    }
    if !o.share {
        if !o.json {
            eprintln!("Share it with the open quant database on flelink.run: `flelink bench … --share` (asks first, CC0).");
        }
        return Ok(0);
    }
    let public = bench::public(&record);
    if let Err(e) = bench::plausible(&public) {
        eprintln!("Not shared: {e}.");
        return Ok(1);
    }
    eprintln!("\nThis is everything that would be sent to flelink.run (no path, no address, no account):\n");
    eprintln!("{}", serde_json::to_string_pretty(&public)?);
    eprintln!("\nIt is published in the open FLE Link quant database (flelink.run/data, Hugging Face) under CC0: anyone may use it.");
    eprintln!("flelink.run keeps no IP address with it.");
    let yes = if o.yes {
        true
    } else if std::io::stdin().is_terminal() {
        eprint!("Publish it? [y/N] ");
        std::io::stderr().flush()?;
        let mut a = String::new();
        std::io::stdin().read_line(&mut a)?;
        matches!(a.trim(), "y" | "Y" | "yes" | "j" | "J" | "ja")
    } else {
        eprintln!("Not shared: no terminal to ask in (add --yes once you have read the record).");
        return Ok(1);
    };
    if !yes {
        eprintln!("Not shared.");
        return Ok(0);
    }
    let answer = bench::share(&public)?;
    eprintln!(
        "Thank you. It goes into the database with the next daily update{}.",
        answer["id"]
            .as_str()
            .map(|i| format!(" (record {i})"))
            .unwrap_or_default()
    );
    Ok(0)
}

/// The record as a few lines for people.
pub fn text(r: &Value) -> String {
    let res = &r["results"];
    let n = |v: &Value| v.as_f64().map(|x| format!("{x:.1}")).unwrap_or("-".into());
    let mut out = vec![];
    let m = &r["model"];
    out.push(format!(
        "{}{}",
        m["name"].as_str().unwrap_or("model"),
        m["main_type"]
            .as_str()
            .map(|t| format!("  ({t}, {} GiB)", m["size_gib"]))
            .unwrap_or_default()
    ));
    let gpus: Vec<String> = r["hardware"]["gpus"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|g| g["name"].as_str().unwrap_or("").to_string())
        .collect();
    out.push(format!(
        "  machine   {} · {} · {} GiB RAM",
        if gpus.is_empty() {
            "no GPU".into()
        } else {
            gpus.join(", ")
        },
        r["hardware"]["cpu"].as_str().unwrap_or(""),
        r["hardware"]["ram_gib"]
    ));
    out.push(format!(
        "  writing   {} tok/s (median of {}, {}–{})",
        n(&res["decode_tps"]),
        res["runs"],
        n(&res["decode_min_tps"]),
        n(&res["decode_max_tps"])
    ));
    out.push(format!(
        "  reading   {} tok/s ({} tokens of prompt)",
        n(&res["prefill_tps"]),
        res["prefill_tokens"]
            .as_f64()
            .map(|x| format!("{x:.0}"))
            .unwrap_or("-".into())
    ));
    if let Some(a) = res["accept"].as_f64() {
        out.push(format!("  drafts    {:.0} % accepted", a * 100.0));
    }
    let mem = &r["memory"];
    if mem["process_gib"].is_number() || mem["gpu_gib"].is_number() {
        out.push(format!(
            "  memory    {} GiB RAM{}",
            mem["process_gib"],
            mem["gpu_gib"]
                .as_f64()
                .map(|g| format!(", {g} GiB on the GPU"))
                .unwrap_or_default()
        ));
    }
    let k = &res["knowledge"];
    if k.is_object() {
        out.push(format!(
            "  knowledge {} of {} right (95 %: {:.0}–{:.0} %){}",
            k["correct"],
            k["n"],
            k["ci95"][0].as_f64().unwrap_or(0.0) * 100.0,
            k["ci95"][1].as_f64().unwrap_or(0.0) * 100.0,
            if k["empty_answers"].as_u64().unwrap_or(0) > 0 {
                format!(
                    " · {} empty answers (a thinking model?)",
                    k["empty_answers"]
                )
            } else {
                String::new()
            }
        ));
    }
    out.join("\n")
}

/// `flelink bench A --compare B`: A, B, B, A, each loaded on its own and measured for speed (no questions); the
/// difference of B over A with a 95 % interval. Nothing of this is shared.
pub fn compare(
    home: &Path,
    a: &Recipe,
    b: &Recipe,
    runs: usize,
    as_json: bool,
    start: &mut dyn FnMut(&Recipe) -> Result<flelink_core::server::Server>,
) -> Result<i32> {
    let sys = system::detect(home);
    let p = bench::Params {
        runs: runs.max(2),
        probe: false,
        ..Default::default()
    };
    let (mut ra, mut rb) = (vec![], vec![]);
    for (i, r) in [a, b, b, a].into_iter().enumerate() {
        let arm = if std::ptr::eq(r, a) { "A" } else { "B" };
        eprintln!("\n== block {} of 4: {arm} = {}", i + 1, r.id);
        let srv = start(r)?;
        let file = r.model.files.first().cloned().unwrap_or_default();
        let t = bench::Target {
            base: srv.base.clone(),
            name: r.id.clone(),
            path: Some(r.file_path(home, &file)),
            sha256: r.model.sha256.get(&file).cloned(),
            recipe: Some((r.id.clone(), r.run.args.clone())),
            pid: Some(srv.child.id()),
        };
        let rec = bench::record(&sys, &t, &p, &mut |s| eprintln!("  {s}"))?;
        drop(srv);
        let runs: Vec<f64> = rec["results"]["decode_runs"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|x| x.as_f64())
            .collect();
        eprintln!("  {arm}: {:?} tok/s", runs);
        if arm == "A" {
            ra.extend(runs)
        } else {
            rb.extend(runs)
        }
    }
    let Some(c) = bench::compare(&ra, &rb) else {
        eprintln!("Too few runs to compare.");
        return Ok(1);
    };
    if as_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({"a": a.id, "b": b.id, "compare": c}))?
        );
    } else {
        println!(
            "A {}: {} tok/s\nB {}: {} tok/s\nB against A: {:+.1} % (95 %: {:+.1} to {:+.1} %){}",
            a.id,
            c["a_tps"],
            b.id,
            c["b_tps"],
            c["diff_pct"].as_f64().unwrap_or(0.0),
            c["ci95_pct"][0].as_f64().unwrap_or(0.0),
            c["ci95_pct"][1].as_f64().unwrap_or(0.0),
            if c["clear"] == true {
                ""
            } else {
                "  - not clearly different here"
            }
        );
    }
    Ok(0)
}
