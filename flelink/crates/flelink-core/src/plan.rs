use crate::policy::FLE_POLICY_ENV;
use crate::system::SysInfo;
use std::path::Path;

/// A complete start: environment, arguments, and the one-line command a person could paste into a terminal.
/// Nobody has to type this; it is shown so nothing is hidden.
#[derive(Debug, Clone)]
pub struct Plan {
    pub env: Vec<(String, String)>,
    pub args: Vec<String>,
    pub port: u16,
    pub ctx: u32,
}

impl Plan {
    pub fn command_line(&self, server: &Path) -> String {
        let q = |s: &str| {
            if s.chars()
                .all(|c| c.is_ascii_alphanumeric() || "-_./=:,".contains(c))
            {
                s.to_string()
            } else {
                format!("'{s}'")
            }
        };
        let mut out: Vec<String> = self
            .env
            .iter()
            .map(|(k, v)| format!("{k}={}", q(v)))
            .collect();
        out.push(q(&server.to_string_lossy()));
        out.extend(self.args.iter().map(|a| q(a)));
        out.join(" ")
    }
}

/// The least context agent use needs when a recipe does not say (`run.min_context`). A coding agent (Claude Code, Codex,
/// OpenCode, pi) sends its system prompt and the definitions of its tools before the first file is read, and keeps the
/// files it read and the command output in the conversation; with less than 32k tokens such a session hits the end of
/// the context after a few steps. It is the most the automatic plan gives, so a recipe that sets no context of its own
/// is not warned about on a large machine. A chat needs far less: the warning says so.
pub const AGENT_MIN_CONTEXT: u32 = 32768;

/// A warning when a start gets less context than `min` (None when it gets enough).
pub fn context_warning(ctx: u32, min: u32) -> Option<String> {
    (ctx < min).then(|| {
        format!(
            "Context {ctx} tokens is below the {min} that agent use needs: fine for a chat, but a coding agent runs out of context after a few steps. A recipe with a larger `run.context`, a smaller quant or more GPU memory gives more."
        )
    })
}

/// The value of the last `name` flag in `args` (`--host X` or `--host=X`).
fn last_flag(args: &[String], names: &[&str]) -> Option<String> {
    let mut v = None;
    for (i, a) in args.iter().enumerate() {
        match a.split_once('=') {
            Some((k, val)) if names.contains(&k) => v = Some(val.to_string()),
            _ if names.contains(&a.as_str()) => v = args.get(i + 1).cloned(),
            _ => {}
        }
    }
    v
}

/// A variable of the start: its own environment first, then the one the engine inherits from this process.
fn env_of(env: &[(String, String)], name: &str) -> Option<String> {
    env.iter()
        .rev()
        .find(|(k, _)| k == name)
        .map(|(_, v)| v.clone())
        .or_else(|| std::env::var(name).ok())
}

/// The address an engine start listens on: its last `--host`, else `LLAMA_ARG_HOST` (the start's environment or this
/// process'), else llama-server's default `127.0.0.1`.
pub fn listen_host(args: &[String], env: &[(String, String)]) -> String {
    last_flag(args, &["--host"])
        .or_else(|| env_of(env, "LLAMA_ARG_HOST"))
        .unwrap_or_else(|| "127.0.0.1".into())
}

/// Only this machine can reach it: `localhost`, a loopback address (`127.x.x.x`, `::1`, `::ffff:127.0.0.1`), or a Unix
/// socket path.
pub fn is_loopback(host: &str) -> bool {
    let h = host.trim().trim_start_matches('[').trim_end_matches(']');
    h.eq_ignore_ascii_case("localhost")
        || h.ends_with(".sock")
        || h.parse::<std::net::IpAddr>().is_ok_and(|ip| match ip {
            std::net::IpAddr::V4(v4) => v4.is_loopback(),
            std::net::IpAddr::V6(v6) => {
                v6.is_loopback() || v6.to_ipv4_mapped().is_some_and(|v4| v4.is_loopback())
            }
        })
}

/// The host of a base address (`http://127.0.0.1:8080/v1` → `127.0.0.1`, `http://[::1]:8080` → `::1`).
pub fn base_host(base: &str) -> String {
    let rest = base.split_once("://").map_or(base, |(_, r)| r);
    let auth = rest.split('/').next().unwrap_or("");
    let auth = auth.rsplit_once('@').map_or(auth, |(_, h)| h);
    if let Some(v6) = auth.strip_prefix('[') {
        return v6.split(']').next().unwrap_or("").to_string();
    }
    auth.split(':').next().unwrap_or("").to_string()
}

/// Is `binary` a llama-server (FLE or upstream)? Only those understand `--api-key`; a plugin's own program or template
/// gets nothing added.
pub fn is_llama_server(binary: &Path) -> bool {
    binary
        .file_name()
        .map(|n| n.to_string_lossy().to_ascii_lowercase())
        .is_some_and(|n| n.starts_with("llama-server"))
}

/// The file in the data folder that keeps the engine's API key between starts.
pub const API_KEY_FILE: &str = "engine-api-key";

/// The API key FLE Link gives an engine on the network: the one kept in `<dir>/engine-api-key`, or a new one written
/// there (readable by this user only). Kept, so clients set up once keep working after a restart, and a later
/// `flelink` finds the engine it left running.
pub fn stored_api_key(dir: &Path) -> String {
    let path = dir.join(API_KEY_FILE);
    if let Some(k) = read_api_key(dir) {
        return k;
    }
    let key = new_api_key();
    let _ = std::fs::create_dir_all(dir);
    let mut o = std::fs::OpenOptions::new();
    o.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        o.mode(0o600);
    }
    if let Ok(mut f) = o.open(&path) {
        use std::io::Write;
        let _ = f.write_all(key.as_bytes());
    }
    key
}

/// The key kept in `<dir>/engine-api-key`, if there is one.
pub fn read_api_key(dir: &Path) -> Option<String> {
    let k = std::fs::read_to_string(dir.join(API_KEY_FILE)).ok()?;
    let k = k.trim();
    (k.len() >= 16 && k.chars().all(|c| c.is_ascii_alphanumeric())).then(|| k.to_string())
}

/// `text` with the key replaced, for logs and status pages (the key is shown where it is meant to be read).
pub fn mask_key(text: &str, key: &str) -> String {
    if key.is_empty() {
        text.to_string()
    } else {
        text.replace(key, "••••")
    }
}

/// The key an engine that listens beyond this machine asks for.
#[derive(Debug, Clone, PartialEq)]
pub struct ApiKey {
    pub key: String,
    /// FLE Link added it (the start named none)
    pub added: bool,
}

/// A new API key: 16 random bytes as 32 hex digits.
pub fn new_api_key() -> String {
    let mut b = [0u8; 16];
    getrandom::getrandom(&mut b).expect("random bytes");
    hex::encode(b)
}

/// An engine that other machines can reach answers only with a key. When a start listens beyond loopback and names no
/// key (`--api-key`, `LLAMA_API_KEY`, `--api-key-file`, in the start or in this process' environment), `new_key()` is
/// added to `args` (usually [`stored_api_key`]). Returns the key the engine then wants (its own or the added one; the
/// first of a list), None when it listens on loopback without a key or reads its keys from a file. An empty
/// `--api-key ''` keeps an engine on the network open on purpose: nothing is added then. `/health` stays open without a
/// key, so the ready check needs none. Only for a llama-server ([`is_llama_server`]); the caller checks that.
pub fn secure_listen(
    args: &mut Vec<String>,
    env: &[(String, String)],
    new_key: impl FnOnce() -> String,
) -> Option<ApiKey> {
    let own = last_flag(args, &["--api-key"]).or_else(|| env_of(env, "LLAMA_API_KEY"));
    if let Some(k) = own {
        let first = k.split(',').map(str::trim).find(|k| !k.is_empty())?;
        return Some(ApiKey {
            key: first.to_string(),
            added: false,
        });
    }
    if last_flag(args, &["--api-key-file"]).is_some()
        || env_of(env, "LLAMA_ARG_API_KEY_FILE").is_some()
        || is_loopback(&listen_host(args, env))
    {
        return None;
    }
    let key = new_key();
    args.extend(["--api-key".to_string(), key.clone()]);
    Some(ApiKey { key, added: true })
}

/// What a start says about its key, for the start log and the running view: the key itself, so it can be copied into
/// a client.
pub fn api_key_note(host: &str, k: &ApiKey) -> String {
    if k.added {
        format!(
            "The engine listens on {host}, so other machines can reach it: it asks for the API key {} (kept in the data folder, file {API_KEY_FILE}). Clients send it as `Authorization: Bearer <key>`.",
            k.key
        )
    } else {
        format!(
            "The engine listens on {host} and asks for the API key the start sets ({}).",
            k.key
        )
    }
}

/// What drafts tokens for speculative decoding in a start, read from its arguments.
#[derive(Debug, Clone, PartialEq)]
pub struct Drafter {
    /// the kinds of `--spec-type` in words ("MTP head", "DSpark draft model", "n-gram lookup"), in order
    pub kinds: Vec<String>,
    /// the draft model's file name (`-md`), without its folder
    pub file: Option<String>,
    /// the most drafted tokens per step (`--spec-draft-n-max`)
    pub n_max: Option<u32>,
}

impl Drafter {
    /// A short name for a narrow column: "MTP", "DSpark", "DFlash", "n-gram", "Draft".
    pub fn short(&self) -> &'static str {
        let k = self.kinds.first().map(String::as_str).unwrap_or("");
        if k.starts_with("MTP") {
            "MTP"
        } else if k.starts_with("DSpark") {
            "DSpark"
        } else if k.starts_with("DFlash") {
            "DFlash"
        } else if k.starts_with("n-gram") {
            "n-gram"
        } else {
            "Draft"
        }
    }

    /// One line for the start log: which draft head runs and how far it drafts.
    pub fn line(&self) -> String {
        let file = self
            .file
            .as_deref()
            .map(|f| format!(" ({f})"))
            .unwrap_or_default();
        let n = self
            .n_max
            .map(|n| format!(", up to {n} drafted tokens per step"))
            .unwrap_or_default();
        format!(
            "Draft head: {}{file}{n}. It proposes tokens the model checks in one step: the more it gets accepted, the faster the answer (the live numbers show the share).",
            self.kinds.join(" + ")
        )
    }
}

fn draft_kind(t: &str) -> String {
    match t {
        "draft-mtp" | "mtp" => "MTP head".into(),
        "draft-dspark" => "DSpark draft model".into(),
        "draft-dflash" => "DFlash draft model".into(),
        "draft" | "draft-simple" => "draft model".into(),
        t if t.starts_with("ngram") => "n-gram lookup".into(),
        t => t.to_string(),
    }
}

/// The draft head of a start (`--spec-type`, `-md`, `--spec-draft-n-max`), None when it drafts nothing.
pub fn drafter(args: &[String]) -> Option<Drafter> {
    let file = last_flag(args, &["-md", "--model-draft", "--spec-draft-model"]).map(|f| {
        f.rsplit(['/', '\\'])
            .next()
            .unwrap_or(f.as_str())
            .to_string()
    });
    let kinds: Vec<String> = match last_flag(args, &["--spec-type"]) {
        Some(t) => t
            .split(',')
            .map(str::trim)
            .filter(|k| !k.is_empty() && *k != "none")
            .map(draft_kind)
            .collect(),
        None if file.is_some() => vec!["draft model".into()],
        None => vec![],
    };
    if kinds.is_empty() {
        return None;
    }
    let n_max = last_flag(
        args,
        &["--spec-draft-n-max", "--draft-max", "--draft-n", "--draft"],
    )
    .and_then(|v| v.parse().ok());
    Some(Drafter { kinds, file, n_max })
}

/// The share of drafted tokens the model accepted, from the engine's counters (`spec_decode_num_draft_tokens_total`,
/// `spec_decode_num_accepted_tokens_total`); None before anything was drafted.
pub fn acceptance(drafted: f64, accepted: f64) -> Option<f64> {
    (drafted > 0.0 && accepted >= 0.0).then(|| (accepted / drafted).min(1.0))
}

/// The words of a command line as [`Plan::command_line`] writes it (single quotes around what needs them).
pub fn split_command(line: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let (mut quoted, mut any) = (false, false);
    for c in line.chars() {
        match c {
            '\'' => {
                quoted = !quoted;
                any = true;
            }
            c if c.is_whitespace() && !quoted => {
                if any {
                    out.push(std::mem::take(&mut cur));
                    any = false;
                }
            }
            c => {
                cur.push(c);
                any = true;
            }
        }
    }
    if any {
        out.push(cur);
    }
    out
}

pub fn free_port(preferred: u16) -> u16 {
    if preferred != 0 && std::net::TcpListener::bind(("127.0.0.1", preferred)).is_ok() {
        return preferred;
    }
    std::net::TcpListener::bind(("127.0.0.1", 0))
        .and_then(|l| l.local_addr())
        .map(|a| a.port())
        .unwrap_or(preferred)
}

/// Automatic settings for this machine. The context is sized from the memory the model leaves free; on the FLE engine
/// the policy variables are set for the user (the same table FLE Studio uses).
pub fn auto_plan(
    s: &SysInfo,
    engine_kind: &str,
    model: &Path,
    model_bytes: u64,
    alias: &str,
) -> Plan {
    let port = free_port(8080);
    let gpu = !s.gpus.is_empty();
    let have = if gpu && s.gpu_usable_bytes > 0 {
        s.gpu_usable_bytes
    } else {
        s.ram_bytes / 2
    };
    // about 150 MB of KV cache per 1k tokens is a safe upper bound for small dense models; MoE/linear-attention models need less
    let spare = have.saturating_sub((model_bytes as f64 * 1.15) as u64);
    let ctx = ((spare as f64 / 150e6) * 1024.0).clamp(2048.0, 32768.0) as u32;
    let ctx = ctx / 1024 * 1024;
    let mut args: Vec<String> = vec![
        "-m".into(),
        model.to_string_lossy().into(),
        "--host".into(),
        "127.0.0.1".into(),
        "--port".into(),
        port.to_string(),
        "-c".into(),
        ctx.to_string(),
        "--jinja".into(),
        "--metrics".into(),
        "-a".into(),
        alias.into(),
    ];
    if gpu {
        args.extend(["-ngl".into(), "99".into()]);
    }
    let mut env = Vec::new();
    if crate::adapter::applies_fle_policy(engine_kind) {
        env.extend(
            FLE_POLICY_ENV
                .iter()
                .map(|(k, v)| (k.to_string(), v.to_string())),
        );
        args.extend(["-fit".into(), "on".into()]);
    }
    Plan {
        env,
        args,
        port,
        ctx,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::system::{Gpu, SysInfo};
    use std::path::Path;

    fn sys(gpu: bool, ram_gib: u64, usable_gib: u64) -> SysInfo {
        SysInfo {
            os: "linux".into(),
            arch: "x64".into(),
            cpu: "x".into(),
            cores: 8,
            ram_bytes: ram_gib << 30,
            disk_free_bytes: 100 << 30,
            avx2: true,
            gpus: if gpu {
                vec![Gpu {
                    vendor: "nvidia".into(),
                    name: "g".into(),
                    vram_bytes: Some(usable_gib << 30),
                }]
            } else {
                vec![]
            },
            gpu_usable_bytes: usable_gib << 30,
        }
    }

    #[test]
    fn gpu_machine_offloads_everything_and_sets_no_fle_variables_for_upstream() {
        let p = auto_plan(
            &sys(true, 16, 8),
            "upstream",
            Path::new("/m/a.gguf"),
            800_000_000,
            "a",
        );
        assert!(p.args.windows(2).any(|w| w[0] == "-ngl" && w[1] == "99"));
        assert!(p.env.is_empty());
        assert!(p.args.iter().any(|a| a == "--jinja"));
    }
    #[test]
    fn cpu_machine_does_not_ask_for_gpu_layers() {
        let p = auto_plan(
            &sys(false, 16, 0),
            "upstream",
            Path::new("/m/a.gguf"),
            800_000_000,
            "a",
        );
        assert!(!p.args.iter().any(|a| a == "-ngl"));
    }
    #[test]
    fn the_fle_engine_gets_its_policy_variables_without_the_user_typing_them() {
        let p = auto_plan(
            &sys(true, 128, 32),
            "fle",
            Path::new("/m/a.gguf"),
            88_000_000_000,
            "fle",
        );
        assert!(p.env.iter().any(|(k, v)| k == "FLE_MC_OVERLAP" && v == "2"));
        assert!(p.env.iter().any(|(k, _)| k == "FLE_MOE_CACHE_BUDGET_FIT"));
        assert!(p.args.windows(2).any(|w| w[0] == "-fit" && w[1] == "on"));
    }
    #[test]
    fn context_is_clamped_and_a_multiple_of_1024() {
        for (ram, usable, size) in [
            (8, 5, 800_000_000u64),
            (8, 5, 5_000_000_000),
            (192, 32, 1_000_000_000),
        ] {
            let p = auto_plan(
                &sys(true, ram, usable),
                "upstream",
                Path::new("/m/a.gguf"),
                size,
                "a",
            );
            assert!((2048..=32768).contains(&p.ctx), "{}", p.ctx);
            assert_eq!(p.ctx % 1024, 0);
        }
    }
    #[test]
    fn command_line_quotes_what_needs_quoting() {
        let p = Plan {
            env: vec![("A".into(), "x y".into())],
            args: vec!["-m".into(), "/My Models/a.gguf".into()],
            port: 1,
            ctx: 2048,
        };
        let c = p.command_line(Path::new("/opt/llama-server"));
        assert_eq!(c, "A='x y' /opt/llama-server -m '/My Models/a.gguf'");
    }
    #[test]
    fn a_context_below_the_agent_minimum_is_warned_about() {
        assert_eq!(context_warning(32768, AGENT_MIN_CONTEXT), None);
        assert_eq!(context_warning(65536, AGENT_MIN_CONTEXT), None);
        let w = context_warning(8192, AGENT_MIN_CONTEXT).unwrap();
        assert!(w.contains("8192") && w.contains("32768"), "{w}");
        // the automatic plan of a small machine gets less than an agent needs
        let p = auto_plan(
            &sys(true, 8, 5),
            "upstream",
            Path::new("/m/a.gguf"),
            5_000_000_000,
            "a",
        );
        assert!(
            context_warning(p.ctx, AGENT_MIN_CONTEXT).is_some(),
            "{}",
            p.ctx
        );
    }
    #[test]
    fn an_engine_on_the_network_gets_a_key_and_one_on_loopback_does_not() {
        let v = |s: &str| s.split(' ').map(String::from).collect::<Vec<_>>();
        // loopback: nothing added
        for host in ["127.0.0.1", "localhost", "::1", "[::1]", "127.0.0.2"] {
            let mut a = v(&format!("-m x --host {host}"));
            assert_eq!(secure_listen(&mut a, &[], new_api_key), None, "{host}");
            assert!(!a.iter().any(|x| x == "--api-key"));
        }
        // no --host: llama-server's default is loopback
        let mut a = v("-m x");
        assert_eq!(secure_listen(&mut a, &[], new_api_key), None);
        // the whole network: a new key, added to the arguments
        for host in ["0.0.0.0", "192.168.1.20", "::"] {
            let mut a = v(&format!("-m x --host {host}"));
            let k = secure_listen(&mut a, &[], new_api_key).unwrap();
            assert!(k.added);
            assert_eq!(k.key.len(), 32);
            assert!(k.key.chars().all(|c| c.is_ascii_hexdigit()));
            assert_eq!(a[a.len() - 2..], ["--api-key".to_string(), k.key.clone()]);
        }
        // the host from the environment counts too, the last --host wins
        let mut a = v("-m x");
        let env = vec![("LLAMA_ARG_HOST".to_string(), "0.0.0.0".to_string())];
        assert!(secure_listen(&mut a, &env, new_api_key).is_some_and(|k| k.added));
        let mut a = v("--host 0.0.0.0 -m x --host=127.0.0.1");
        assert_eq!(secure_listen(&mut a, &[], new_api_key), None);
        // a key of its own is kept and reported, the first of a list
        let mut a = v("--host 0.0.0.0 --api-key a1,b2");
        let k = secure_listen(&mut a, &[], new_api_key).unwrap();
        assert_eq!((k.key.as_str(), k.added), ("a1", false));
        assert_eq!(a.len(), 4);
        let env = vec![("LLAMA_API_KEY".to_string(), "e".to_string())];
        let mut a = v("--host 0.0.0.0");
        assert_eq!(secure_listen(&mut a, &env, new_api_key).unwrap().key, "e");
        // keys from a file: unknown here, nothing added
        let mut a = v("--host 0.0.0.0 --api-key-file /k");
        assert_eq!(secure_listen(&mut a, &[], new_api_key), None);
        assert_eq!(a.len(), 4);
        // an empty key on purpose: the engine stays open, nothing is added
        let mut a = vec![
            "--host".to_string(),
            "0.0.0.0".into(),
            "--api-key".into(),
            String::new(),
        ];
        assert_eq!(secure_listen(&mut a, &[], new_api_key), None);
        assert_eq!(a.len(), 4);
        // two keys differ
        assert_ne!(new_api_key(), new_api_key());
        // the key a start gets is the one passed in (the stored one)
        let mut a = v("--host 0.0.0.0");
        let k = secure_listen(&mut a, &[], || "0123456789abcdef".into()).unwrap();
        assert_eq!(k.key, "0123456789abcdef");
    }
    #[test]
    fn loopback_hosts_and_bases() {
        for h in [
            "127.0.0.1",
            "localhost",
            "::1",
            "[::1]",
            "::ffff:127.0.0.1",
            "/tmp/x.sock",
        ] {
            assert!(is_loopback(h), "{h}");
        }
        for h in ["0.0.0.0", "::", "192.168.1.20", "::ffff:10.0.0.1", "titan"] {
            assert!(!is_loopback(h), "{h}");
        }
        assert_eq!(base_host("http://127.0.0.1:8080/v1"), "127.0.0.1");
        assert_eq!(base_host("https://[::1]:8642"), "::1");
        assert_eq!(base_host("http://titan:8080"), "titan");
        assert!(is_llama_server(Path::new("/opt/fle/bin/llama-server")));
        assert!(is_llama_server(Path::new("C:\\fle\\llama-server.exe")) || cfg!(unix));
        assert!(!is_llama_server(Path::new("/usr/bin/vllm")));
        assert_eq!(mask_key("--api-key abc123", "abc123"), "--api-key ••••");
        assert_eq!(mask_key("x", ""), "x");
    }
    #[test]
    fn the_key_is_kept_between_starts() {
        let d = std::env::temp_dir().join(format!("fle-key-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        assert_eq!(read_api_key(&d), None);
        let k = stored_api_key(&d);
        assert_eq!(k.len(), 32);
        assert_eq!(stored_api_key(&d), k);
        assert_eq!(read_api_key(&d).as_deref(), Some(k.as_str()));
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let m = std::fs::metadata(d.join(API_KEY_FILE))
                .unwrap()
                .permissions()
                .mode();
            assert_eq!(m & 0o777, 0o600);
        }
        let _ = std::fs::remove_dir_all(&d);
    }
    #[test]
    fn the_draft_head_is_read_from_the_arguments() {
        let v = |s: &str| s.split(' ').map(String::from).collect::<Vec<_>>();
        assert_eq!(drafter(&v("-m x -c 4096")), None);
        // Tess: the MTP head with three tokens
        let d = drafter(&v(
            "-m x --spec-type draft-mtp -md /models/t/Tess-MTPv2-Q8_0.gguf --spec-draft-n-max 3",
        ))
        .unwrap();
        assert_eq!(d.kinds, ["MTP head"]);
        assert_eq!(d.file.as_deref(), Some("Tess-MTPv2-Q8_0.gguf"));
        assert_eq!(d.n_max, Some(3));
        assert_eq!(d.short(), "MTP");
        let l = d.line();
        assert!(
            l.contains("MTP head (Tess-MTPv2-Q8_0.gguf), up to 3 drafted"),
            "{l}"
        );
        // Kate: DFlash with n-gram lookup
        let d = drafter(&v(
            "-md k.gguf --spec-type draft-dflash,ngram-mod --spec-draft-n-max 15",
        ))
        .unwrap();
        assert_eq!(d.kinds, ["DFlash draft model", "n-gram lookup"]);
        assert_eq!(d.short(), "DFlash");
        // a draft model without a type, and a type without a model
        assert_eq!(drafter(&v("-md d.gguf")).unwrap().kinds, ["draft model"]);
        assert_eq!(
            drafter(&v("--spec-type ngram-simple")).unwrap().short(),
            "n-gram"
        );
        assert_eq!(drafter(&v("--spec-type none")), None);
    }
    #[test]
    fn acceptance_is_accepted_over_drafted() {
        assert_eq!(acceptance(0.0, 0.0), None);
        assert_eq!(acceptance(200.0, 170.0), Some(0.85));
        assert_eq!(acceptance(10.0, 12.0), Some(1.0));
    }
    #[test]
    fn a_command_line_splits_back_into_its_words() {
        let p = Plan {
            env: vec![],
            args: vec![
                "-m".into(),
                "/My Models/a.gguf".into(),
                "--spec-type".into(),
                "draft-mtp".into(),
                "-md".into(),
                "/m/d.gguf".into(),
            ],
            port: 1,
            ctx: 2048,
        };
        let line = p.command_line(Path::new("/opt/llama-server"));
        let words = split_command(&line);
        assert_eq!(words[0], "/opt/llama-server");
        assert_eq!(words[1..], p.args[..]);
        assert_eq!(drafter(&words).unwrap().file.as_deref(), Some("d.gguf"));
    }
    #[test]
    fn free_port_returns_something_bindable() {
        let p = free_port(0);
        assert!(p > 0);
    }
}
