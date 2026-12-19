//! The whole way from nothing to an answering model, as one function that reports events.
use crate::{catalog, engines, plan, server::Server, system, Event};
use anyhow::{bail, Context, Result};
use std::path::Path;
use std::time::Duration;

/// Where a catalog model's main file lives; the same place a recipe puts it (subfolders of the repo are kept, so the
/// parts of a split model sit together).
pub fn model_path(home: &Path, m: &catalog::Model) -> std::path::PathBuf {
    home.join("models")
        .join(m.repo.replace('/', "__"))
        .join(m.file)
}

/// Why a recipe is refused: what this machine has and, when the recipe says so, what it asks for.
fn too_big_text(r: &crate::recipe::Recipe, sys: &system::SysInfo) -> String {
    let wanted: Vec<String> = [
        r.requires.ram_gib.map(|g| format!("{g} GB RAM")),
        r.requires.vram_gib.map(|g| format!("{g} GB GPU memory")),
    ]
    .into_iter()
    .flatten()
    .collect();
    let asks = if wanted.is_empty() {
        String::new()
    } else {
        format!("; the recipe asks for {}", wanted.join(", "))
    };
    format!(
        "{} does not fit this machine ({} RAM, {} GPU memory, {} free on disk{asks}). `flelink recipes` shows what fits.",
        r.title,
        system::gib(sys.ram_bytes),
        system::gib(sys.gpu_usable_bytes),
        system::gib(sys.disk_free_bytes)
    )
}

/// Engine downloads and installs report to the same event.
fn progress(emit: &mut dyn FnMut(Event)) -> impl FnMut(&str, u64, u64) + '_ {
    move |label: &str, done, total| {
        emit(Event::Progress {
            label: label.into(),
            done,
            total,
        })
    }
}

/// Install the engine for this machine if needed, download the model if needed (resumable, checked), start the engine
/// with automatic settings and wait until it answers.
pub fn ensure_and_start_recipe(
    home: &Path,
    r: &crate::recipe::Recipe,
    emit: &mut dyn FnMut(Event),
) -> Result<Server> {
    let sys = system::detect(home);
    // the recipe's start values for this GPU (`[[run.variant]]`)
    let r = &r.for_gpu(sys.gpu_usable_bytes);
    // copies already on this machine first: the fit check then counts only what is really missing
    crate::locate::adopt(r, home, &home.join("models"), &mut |e| emit(e));
    if r.fit(&home.join("models"), &sys) == catalog::Fit::TooBig {
        bail!("{}", too_big_text(r, &sys));
    }
    // an engine a plugin brings, when the recipe prefers one and no built-in engine comes before it
    let builtin_first = r
        .engine
        .prefer
        .iter()
        .position(|w| engines::variants(&sys).iter().any(|v| v.kind == w.as_str()));
    let plugin_first = r
        .engine
        .prefer
        .iter()
        .position(|w| crate::plugin::engine(home, w).is_some());
    if let Some(pi) = plugin_first.filter(|pi| builtin_first.is_none_or(|bi| *pi < bi)) {
        let (m, e) = crate::plugin::engine(home, &r.engine.prefer[pi]).unwrap();
        emit(Event::Step(format!(
            "Engine: {} (plugin {})",
            e.label, m.id
        )));
        let server_bin =
            crate::plugin::server(home, &e, &sys.os, &sys.arch, &mut progress(&mut *emit))?;
        return start_with(
            home,
            r,
            &sys,
            &server_bin,
            "custom",
            &e.label,
            Some(&e),
            emit,
        );
    }
    let variants = engines::variants(&sys);
    // the recipe's preference first, in its order; otherwise (and unless strict) the best for this machine
    let preferred = r
        .engine
        .prefer
        .iter()
        .find_map(|want| variants.iter().find(|v| v.kind == want.as_str()));
    let v = match preferred {
        Some(v) => v.clone(),
        None if r.engine.strict => bail!(
            "{} needs the {} engine, which does not fit this machine",
            r.title,
            r.engine.prefer.join(" or ")
        ),
        None => variants
            .first()
            .cloned()
            .context("no engine fits this machine")?,
    };
    emit(Event::Step(format!("Engine: {} - {}", v.label, v.why)));
    // the FLE engine has two lines without shared code (moe, dense): only a build of the recipe's line counts, and only
    // releases of that line are installed for it; a build of the other line stays where it is, for its own recipes
    let spec = &r.engine;
    let fle = v.kind == "fle";
    if fle {
        emit(Event::Step(format!(
            "Engine line: {} ({})",
            spec.line,
            spec.line.range()
        )));
    }
    // FLE 2.x: the engine that came in the same package first, when the recipe may use it; no download
    if fle {
        if let Some((name, p)) = engines::bundled().filter(|(n, _)| {
            spec.admits(n)
                && !spec
                    .min_version
                    .as_deref()
                    .is_some_and(|min| crate::recipe::engine_too_old(n, min))
        }) {
            emit(Event::Step(format!(
                "Engine: {name} from this package ({})",
                p.display()
            )));
            if v.backend == "cuda" {
                cuda_runtime(&p, &sys, emit);
            }
            return start_with(home, r, &sys, &p, v.kind, v.label, None, emit);
        }
    }
    let existing = engines::newest_installed_for(home, &v, spec);
    let server_bin = match existing {
        // a recipe's numbers belong to an engine: a newer release is only taken when this recipe needs it (the old folder
        // stays, so a failed update keeps it)
        Some((name, p)) => match engines::update_available(home, &v, &name, spec) {
            Some(tag)
                if !r
                    .engine
                    .min_version
                    .as_deref()
                    .is_some_and(|min| crate::recipe::engine_too_old(&name, min)) =>
            {
                emit(Event::Step(format!(
                    "{} {tag} is available; this start stays on {name} (install it on the Engine page)",
                    v.label
                )));
                p
            }
            Some(tag) => {
                emit(Event::Step(format!("Updating {} to {tag}", v.label)));
                let updated = engines::install(
                    home,
                    &v,
                    &sys,
                    fle.then_some(spec),
                    &mut progress(&mut *emit),
                );
                match updated {
                    Ok(p2) => p2,
                    Err(e) => {
                        emit(Event::Log(format!(
                            "update failed, staying on {name}: {e:#}"
                        )));
                        p
                    }
                }
            }
            None => p,
        },
        None => {
            emit(Event::Step(
                "Installing the engine (checked against the SHA-256 GitHub publishes)".into(),
            ));
            engines::install(
                home,
                &v,
                &sys,
                fle.then_some(spec),
                &mut progress(&mut *emit),
            )?
        }
    };
    if v.backend == "cuda" {
        cuda_runtime(&server_bin, &sys, emit);
    }
    start_with(home, r, &sys, &server_bin, v.kind, v.label, None, emit)
}

/// The CUDA runtime beside a CUDA engine (see [`engines::ensure_cuda_runtime`]): installed when missing, and a plain
/// warning when that fails, because the engine then runs on the CPU.
fn cuda_runtime(server: &Path, sys: &system::SysInfo, emit: &mut dyn FnMut(Event)) {
    let missing = engines::missing_cuda_libs(server);
    if missing.is_empty() {
        return;
    }
    emit(Event::Step(format!(
        "Installing the CUDA runtime the engine needs ({}), once",
        missing.join(", ")
    )));
    let done = engines::ensure_cuda_runtime(server, sys, &mut progress(&mut *emit));
    if let Err(e) = done {
        emit(Event::Step(format!(
            "Warning: without the CUDA runtime the engine computes on the CPU and is much slower ({e:#}). \
             Install the NVIDIA CUDA runtime, or run again to retry."
        )));
    }
}

/// Download what is missing, plan, start and wait until the engine answers.
#[allow(clippy::too_many_arguments)]
fn start_with(
    home: &Path,
    r: &crate::recipe::Recipe,
    sys: &system::SysInfo,
    server_bin: &Path,
    engine_kind: &str,
    engine_label: &str,
    plugin: Option<&crate::plugin::PluginEngine>,
    emit: &mut dyn FnMut(Event),
) -> Result<Server> {
    crate::orphans::wait_for_port(home, 8080, Duration::from_secs(12));
    // the model's licence before anything is downloaded
    emit(Event::Step(r.license_line()));
    let parts = r.model.files.len();
    let fetches = r.fetches();
    let draft_local = r
        .draft
        .as_ref()
        .map(|_| r.draft_path(Path::new("")).unwrap_or_default());
    // before the first byte: how much comes, and how long that takes, so nobody starts 23 GB without knowing
    let missing: Vec<usize> = (0..fetches.len())
        .filter(|&i| !home.join("models").join(&fetches[i].local).exists())
        .collect();
    let bytes: u64 = missing
        .iter()
        .map(|&i| match fetches[i].size {
            0 if i < parts && r.model.size > 0 => r.model.size / parts as u64,
            s => s,
        })
        .sum();
    if let Some(line) = download_plan(missing.len(), bytes) {
        emit(Event::Step(line));
    }
    let mut nth = 0;
    for (i, x) in fetches.iter().enumerate() {
        let path = home.join("models").join(&x.local);
        let f = &x.file;
        if path.exists() {
            continue;
        }
        nth += 1;
        let of = if missing.len() > 1 {
            format!(" {nth}/{}", missing.len())
        } else {
            String::new()
        };
        // after the model's parts come the profile, the draft model, the vision encoder and the `[[extra]]` files: each is
        // named by its file, only the draft model as such
        let is_draft = i >= parts && draft_local.as_deref() == Some(x.local.as_path());
        let what = if is_draft {
            format!("{} (draft model)", r.title)
        } else if i >= parts {
            format!(
                "{} ({})",
                r.title,
                Path::new(f)
                    .file_name()
                    .unwrap_or_default()
                    .to_string_lossy()
            )
        } else if parts > 1 {
            format!("{} (part {} of {parts})", r.title, i + 1)
        } else {
            r.title.clone()
        };
        let size = if i >= parts && x.size > 0 {
            format!(" ({})", system::gib(x.size))
        } else if parts == 1 && i == 0 && r.model.size > 0 {
            format!(" ({})", system::gib(r.model.size))
        } else {
            String::new()
        };
        // say it in words when an earlier download is picked up (seen on 3 Nov: the bar started at 45 % without a word)
        let have = std::fs::metadata(crate::download::part_path(&path))
            .map(|m| m.len())
            .unwrap_or(0);
        if have > 0 {
            emit(Event::Step(format!(
                "Resuming the download of {what}: {} already here",
                system::gib(have)
            )));
        } else {
            emit(Event::Step(format!("Downloading {what}{size}")));
        }
        let url = format!(
            "https://huggingface.co/{}/resolve/{}/{}",
            x.repo, x.revision, f
        );
        let sha = x.sha256.as_deref();
        crate::download::fetch(&url, &path, sha, &mut |d, t| {
            emit(Event::Progress {
                label: format!(
                    "file{of} {}",
                    Path::new(f)
                        .file_name()
                        .unwrap_or_default()
                        .to_string_lossy()
                ),
                done: d,
                total: t,
            })
        })?;
        if let Some(s) = sha {
            emit(Event::Step("Checked: the file matches its SHA-256".into()));
            crate::locate::remember_checked(home, &path, s);
        }
    }
    let path = r.main_file(home);
    emit(Event::Step("Choosing settings for this machine".into()));
    let size = if r.model.size > 0 {
        r.model.size
    } else {
        r.model
            .files
            .iter()
            .map(|f| {
                std::fs::metadata(r.file_path(home, f))
                    .map(|m| m.len())
                    .unwrap_or(0)
            })
            .sum()
    };
    // an engine with its own start command fills its template; every other engine gets the llama-server arguments
    let (program, mut pl, health) = match plugin.filter(|e| !e.command.is_empty()) {
        Some(e) => {
            let port = plan::free_port(8080);
            let ctx = r.run.context.unwrap_or(8192);
            let filled =
                crate::plugin::fill_command(e, server_bin, &path, "127.0.0.1", port, ctx, &r.id);
            let first = std::path::PathBuf::from(&filled[0]);
            let program = if first.is_absolute() {
                first
            } else {
                crate::launch::which(&filled[0])
                    .with_context(|| format!("{} is not on the PATH", filled[0]))?
            };
            let env = e.env.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
            let pl = plan::Plan {
                env,
                args: filled[1..].to_vec(),
                port,
                ctx,
            };
            (program, pl, e.health.clone())
        }
        None => {
            let mut pl = plan::auto_plan(sys, engine_kind, &path, size, &r.id);
            if let Some(e) = plugin {
                pl.args.extend(e.args.iter().cloned());
                for (k, v) in &e.env {
                    pl.env.push((k.clone(), v.clone()));
                }
            }
            let health = plugin
                .map(|e| e.health.clone())
                .unwrap_or_else(|| "/health".into());
            (server_bin.to_path_buf(), pl, health)
        }
    };
    r.apply(&mut pl, &home.join("models"));
    // how the model fits at this start's context, from its header (an estimate; a mixture-of-experts model that is too
    // big for the GPU as a whole can still run with its experts in RAM, and the engine's own fit places them)
    if let Ok(m) = crate::gguf::read_model(&path) {
        let (k, v) = crate::fitcheck::cache_types(&pl.args);
        let mut shape = crate::fitcheck::Shape::from_gguf(&m, &k, &v);
        // the draft model sits on the GPU next to the dense part (Tess' MTP head: 1.9 GiB)
        shape.total += r
            .draft_path(&home.join("models"))
            .and_then(|p| std::fs::metadata(p).ok())
            .map_or(0, |md| md.len());
        let c = crate::fitcheck::check(&shape, pl.ctx, sys);
        emit(Event::Step(c.line()));
        // the verdict above goes by the card's total memory (so the lists stay the same); a start needs it now, so say when
        // other programs hold too much of it (the card the verdict went by: the biggest visible one)
        if let Some(g) = crate::launch::nvidia_gpus()
            .into_iter()
            .max_by_key(|g| g.memory_total)
        {
            if let Some(h) = crate::fitcheck::busy_hint(&c, g.index, g.memory_total, g.memory_used)
            {
                emit(Event::Step(h));
            }
        }
    }
    // less context than the recipe's use needs (agent work by default): say so before the start, not after a failed step
    if let Some(w) = plan::context_warning(pl.ctx, r.min_context()) {
        emit(Event::Step(w));
    }
    // the engine port: 8080, or the next free one when something else holds it (and then say so)
    if pl.port != 8080 {
        emit(Event::Step(format!(
            "Port 8080 is taken, so the engine uses port {}",
            pl.port
        )));
    }
    // an engine other machines can reach (a recipe's `--host 0.0.0.0`) answers only with a key; the chat and the live
    // numbers of this program send it
    // (only a llama-server knows `--api-key`; a plugin's own program is left as it is). The key is kept in the data
    // folder, so it stays the same from start to start; the ready line and the terminal's API view (Ctrl+O) show it.
    let host = plan::listen_host(&pl.args, &pl.env);
    let key = if plan::is_llama_server(&program) {
        plan::secure_listen(&mut pl.args, &pl.env, || plan::stored_api_key(home))
    } else {
        None
    };
    if let Some(k) = &key {
        emit(Event::Step(plan::api_key_note(&host, k)));
    }
    let key_text = key.as_ref().map(|k| k.key.clone()).unwrap_or_default();
    crate::server::set_api_key(key.map(|k| k.key));
    // which draft head runs, part of why this recipe is fast
    if let Some(d) = plan::drafter(&pl.args) {
        emit(Event::Step(d.line()));
    }
    // the command as shown (ready line, Ctrl+O): the key stands on its own line there, not in the command
    let command = plan::mask_key(&pl.command_line(&program), &key_text);
    // a fresh Linux (a container, a minimal server) can lack a library the engine links, libgomp above all: say which and
    // the command that brings it, instead of "the engine stopped (exit status 127)" (seen 16 Dec 2026 on Ubuntu 24.04)
    if let Some(e) = missing_libs_error(&missing_libs(&program)) {
        return Err(e.into());
    }
    emit(Event::Step(format!(
        "Starting the engine (context {} tokens)",
        pl.ctx
    )));
    let mut srv = Server::start(&program, &pl, &home.join("logs"))?;
    srv.health = health;
    srv.wait_ready(Duration::from_secs(900), &mut |l| {
        emit(Event::Log(l.to_string()))
    })?;
    // a recipe can ask for a log line before it counts as ready (an expert store that fills after the server is up)
    if let Some(want) = r.run.ready_log.as_deref() {
        emit(Event::Step(format!(
            "Warming up (waiting for \u{201c}{want}\u{201d} in the log)"
        )));
        let t0 = std::time::Instant::now();
        loop {
            if crate::server::stop_requested() {
                anyhow::bail!("stopped while the model was warming up"); // dropping the Server ends the engine
            }
            let log = std::fs::read_to_string(&srv.log).unwrap_or_default();
            if log.contains(want) {
                break;
            }
            if t0.elapsed() > Duration::from_secs(900) {
                anyhow::bail!("the engine log never showed \u{201c}{want}\u{201d} (15 min)");
            }
            if let Some(st) = srv.child.try_wait()? {
                anyhow::bail!("the engine stopped while warming up ({st})");
            }
            std::thread::sleep(Duration::from_millis(500));
        }
    }
    emit(Event::Ready {
        base: srv.base.clone(),
        engine: engine_label.into(),
        model: r.id.clone(),
        command,
    });
    Ok(srv)
}

/// One line before a download: how much, in how many files, and roughly how long at a common line speed. None for
/// nothing (or a size nobody knows).
pub fn download_plan(files: usize, bytes: u64) -> Option<String> {
    if files == 0 || bytes == 0 {
        return None;
    }
    // 100 Mbit/s is a common home line; the bar shows the real speed once it runs
    let mins = |mbit: f64| (bytes as f64 * 8.0 / (mbit * 1e6) / 60.0).ceil().max(1.0) as u64;
    let time = |m: u64| {
        if m >= 90 {
            format!("{:.1} h", m as f64 / 60.0)
        } else {
            format!("{m} min")
        }
    };
    let n = if files == 1 {
        "1 file".to_string()
    } else {
        format!("{files} files")
    };
    Some(format!(
        "To download: {} in {n}, about {} at 100 Mbit/s ({} at 1 Gbit/s). If it stops, the next start picks it up again.",
        system::gib(bytes),
        time(mins(100.0)),
        time(mins(1000.0))
    ))
}

/// Linux: the shared libraries `program` needs that this computer does not have (`ldd` says "not found"). The CUDA
/// libraries are left out: FLE Link brings the CUDA runtime itself, and the driver is a different story. Empty elsewhere,
/// and when `ldd` is not there.
pub fn missing_libs(program: &Path) -> Vec<String> {
    if !cfg!(target_os = "linux") {
        return vec![];
    }
    let Ok(out) = std::process::Command::new("ldd").arg(program).output() else {
        return vec![];
    };
    parse_ldd_missing(&String::from_utf8_lossy(&out.stdout))
}

/// The names `ldd` marks as "not found", without the CUDA ones.
pub fn parse_ldd_missing(ldd: &str) -> Vec<String> {
    let mut v: Vec<String> = ldd
        .lines()
        .filter(|l| l.contains("=> not found"))
        .filter_map(|l| l.split_whitespace().next().map(String::from))
        .filter(|n| {
            !["libcud", "libcublas", "libnvidia", "libnvrtc"]
                .iter()
                .any(|p| n.starts_with(p))
        })
        .collect();
    v.dedup();
    v
}

/// The package that brings a library, per package manager (apt, dnf, pacman, zypper).
fn lib_package(lib: &str) -> Option<[&'static str; 4]> {
    Some(match lib.split(".so").next()? {
        "libgomp" => ["libgomp1", "libgomp", "gcc-libs", "libgomp1"],
        "libstdc++" => ["libstdc++6", "libstdc++", "gcc-libs", "libstdc++6"],
        "libcurl" => ["libcurl4", "libcurl", "curl", "libcurl4"],
        "libvulkan" => [
            "libvulkan1",
            "vulkan-loader",
            "vulkan-icd-loader",
            "libvulkan1",
        ],
        "libssl" | "libcrypto" => ["libssl3", "openssl-libs", "openssl", "libopenssl3"],
        _ => return None,
    })
}

/// The error for missing libraries: which ones, and the one command that installs them here.
pub fn missing_libs_error(missing: &[String]) -> Option<crate::FleError> {
    if missing.is_empty() {
        return None;
    }
    let managers = [
        ("apt-get", "sudo apt install"),
        ("dnf", "sudo dnf install"),
        ("pacman", "sudo pacman -S"),
        ("zypper", "sudo zypper install"),
    ];
    let have = |b: &str| {
        ["/usr/bin", "/bin", "/usr/sbin"]
            .iter()
            .any(|d| Path::new(d).join(b).exists())
    };
    let pick = managers.iter().position(|(b, _)| have(b));
    let pkgs: Vec<&str> = missing
        .iter()
        .filter_map(|l| lib_package(l))
        .map(|p| p[pick.unwrap_or(0)])
        .collect();
    let hint = match (pick, pkgs.is_empty()) {
        (Some(i), false) => format!(
            "Install it once with `{} {}`, then start again.",
            managers[i].1,
            pkgs.join(" ")
        ),
        (None, false) => format!(
            "Install the package that brings it ({} on Debian and Ubuntu), then start again.",
            pkgs.join(" ")
        ),
        _ => "Install the package that brings it with your package manager, then start again."
            .to_string(),
    };
    Some(crate::FleError::new(
        format!(
            "The engine needs {}, which this computer does not have yet.",
            missing.join(", ")
        ),
        hint,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_missing_system_library_is_named_with_its_package() {
        let ldd = "\tlinux-vdso.so.1 (0x00007ffd)\n\tlibgomp.so.1 => not found\n\tlibcudart.so.13 => not found\n\tlibm.so.6 => /lib/x86_64-linux-gnu/libm.so.6 (0x7f)\n";
        let m = parse_ldd_missing(ldd);
        assert_eq!(m, ["libgomp.so.1"], "CUDA is FLE Link's own business");
        let e = missing_libs_error(&m).unwrap();
        assert!(e.message.contains("libgomp.so.1"), "{}", e.message);
        assert!(e.hint.contains("libgomp"), "{}", e.hint);
        assert!(missing_libs_error(&[]).is_none());
    }

    #[test]
    fn the_download_is_announced_with_its_size_and_time() {
        let l = download_plan(3, 23_400_000_000).unwrap();
        assert!(
            l.contains("in 3 files")
                && l.contains("32 min at 100 Mbit/s")
                && l.contains("4 min at 1 Gbit/s"),
            "{l}"
        );
        assert!(download_plan(1, 300_000_000_000).unwrap().contains("6.7 h"));
        assert!(download_plan(0, 5).is_none() && download_plan(2, 0).is_none());
    }

    #[test]
    fn a_refusal_names_the_gpu_memory_and_what_was_measured() {
        let r = crate::recipe::builtin()
            .into_iter()
            .find(|r| r.id == "katy-27b-dflash")
            .unwrap();
        let sys = system::SysInfo {
            os: "linux".into(),
            arch: "x64".into(),
            cpu: String::new(),
            cores: 8,
            ram_bytes: 64 << 30,
            disk_free_bytes: 500 << 30,
            avx2: true,
            gpus: vec![],
            gpu_usable_bytes: 8 << 30,
        };
        let t = too_big_text(&r, &sys);
        assert!(t.contains("8.0 GiB GPU memory"), "{t}");
        assert!(t.contains("asks for 24 GB RAM, 12 GB GPU memory"), "{t}");
    }
}
