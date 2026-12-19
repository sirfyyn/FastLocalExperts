//! Start FLE Studio's server: `fle studio`. Port of `fle_studio/__main__.py` for the local mode (the network mode with TLS,
//! pairing and updates comes with the remote stage).
use crate::server::{new_studio, serve_listener, Options};
use serde_json::Value;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::time::Duration;

/// The version the page is told (the Python Studio this server replaces).
pub const STUDIO_VERSION: &str = "0.4.1";

#[derive(Default, Clone)]
pub struct RunOptions {
    pub home: Option<PathBuf>,
    pub host: Option<String>,
    pub port: Option<u16>,
    pub no_browser: bool,
    /// host mode: plain http (default is https with a certificate of its own)
    pub no_tls: bool,
    /// use an already running llama.cpp / FLE server
    pub attach: String,
    /// serve the page from this folder instead of the copy inside the binary
    pub web_dir: Option<PathBuf>,
}

/// Where the Studio keeps its files: the same folder as the terminal (`flelink_core::data_dir`).
pub fn data_dir() -> PathBuf {
    flelink_core::data_dir()
}

/// The address other machines on the network reach this one by: the source address of the default route.
/// Connecting a UDP socket sends nothing; it only makes the system pick the outgoing interface.
/// This machine's address on the local network, as text (for the host's address hints).
pub fn lan_ip_string() -> Option<String> {
    lan_address().map(|a| a.to_string())
}

fn lan_address() -> Option<std::net::IpAddr> {
    let s = std::net::UdpSocket::bind("0.0.0.0:0").ok()?;
    s.connect("192.0.2.1:9").ok()?;
    s.local_addr()
        .ok()
        .map(|a| a.ip())
        .filter(|ip| !ip.is_loopback() && !ip.is_unspecified())
}

/// A new access key: 12 random bytes in URL-safe base64 (16 characters), like `secrets.token_urlsafe(12)`.
fn new_access_key() -> String {
    use base64::Engine as _;
    let mut b = [0u8; 12];
    getrandom::getrandom(&mut b).expect("random bytes");
    base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(b)
}

/// Where to listen: the address named by `--host` / settings (`0.0.0.0` for the whole network), loopback for the local names.
fn bind_addr(host: &str, port: u16) -> SocketAddr {
    let ip: std::net::IpAddr = match host {
        "localhost" | "" => [127, 0, 0, 1].into(),
        h => h
            .trim_matches(|c| c == '[' || c == ']')
            .parse()
            .unwrap_or([127, 0, 0, 1].into()),
    };
    SocketAddr::new(ip, port)
}

/// Is an FLE Studio already answering on this port?
fn running(port: u16) -> bool {
    let agent = crate::http::agent()
        .timeout(Duration::from_millis(1500))
        .build();
    match agent
        .get(&format!("http://127.0.0.1:{port}/api/ping"))
        .call()
    {
        Ok(r) => r
            .into_string()
            .ok()
            .and_then(|t| serde_json::from_str::<Value>(&t).ok())
            .map(|v| v["app"] == "fle-studio")
            .unwrap_or(false),
        Err(_) => false,
    }
}

pub fn open_browser(url: &str) {
    let (cmd, args): (&str, Vec<&str>) = if cfg!(target_os = "macos") {
        ("open", vec![url])
    } else if cfg!(windows) {
        ("cmd", vec!["/c", "start", "", url])
    } else {
        ("xdg-open", vec![url])
    };
    let _ = std::process::Command::new(cmd)
        .args(args)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn();
}

/// Run the server until Ctrl+C or SIGTERM. Returns the exit code.
pub fn run(o: RunOptions) -> i32 {
    let home = o
        .home
        .clone()
        .map(|h| match h.to_string_lossy().strip_prefix("~/") {
            Some(r) => dirs::home_dir().unwrap_or_default().join(r),
            None => h.clone(),
        });
    let home = home.unwrap_or_else(data_dir);
    let _ = std::fs::create_dir_all(&home);
    let st = new_studio(Options {
        home: home.clone(),
        web_dir: o.web_dir.clone(),
        version: STUDIO_VERSION.into(),
        github_api: github_api(),
    });
    let cfg = |k: &str| st.config.lock().unwrap().get(k).cloned();
    let host = o.host.clone().unwrap_or_else(|| {
        cfg("server.host")
            .and_then(|v| v.as_str().map(String::from))
            .unwrap_or_else(|| "127.0.0.1".into())
    });
    let port = o
        .port
        .filter(|p| *p != 0)
        .unwrap_or_else(|| cfg("server.port").and_then(|v| v.as_u64()).unwrap_or(8642) as u16);
    let local = matches!(host.as_str(), "127.0.0.1" | "localhost" | "::1");
    if !local {
        st.set_lan(true);
        let have = cfg("access_key")
            .and_then(|v| v.as_str().map(|s| !s.is_empty()))
            .unwrap_or(false);
        if !have {
            let key = new_access_key();
            let mut patch = serde_json::Map::new();
            patch.insert("access_key".into(), Value::String(key.clone()));
            let _ = st.config.lock().unwrap().update(&patch);
            println!("FLE Link is open to the network. Access key for other machines (also in Settings → Network):");
            println!("  {key}");
        }
    }
    if local && running(port) {
        let url = format!("http://127.0.0.1:{port}/");
        println!("FLE Link is already running: {url}");
        if !o.no_browser {
            open_browser(&url);
        }
        return 0;
    }
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("runtime");
    let result: Result<(), String> = rt.block_on(async {
        // the port, or the next free one above it (up to 20 tries); 0 asks the system
        let mut bound = None;
        let mut last = None;
        let tries: Vec<u16> = if port == 0 {
            vec![0]
        } else {
            (port..port.saturating_add(20)).collect()
        };
        for p in tries {
            match tokio::net::TcpListener::bind(bind_addr(&host, p)).await {
                Ok(l) => {
                    bound = Some(l);
                    break;
                }
                Err(e) => last = Some(e),
            }
        }
        let Some(listener) = bound else {
            return Err(format!(
                "FLE Link could not start its web server: {}",
                last.map(|e| e.to_string()).unwrap_or_default()
            ));
        };
        let actual = listener.local_addr().map(|a| a.port()).unwrap_or(port);
        let identity = if local || o.no_tls {
            None
        } else {
            match crate::tls::load_or_create(&home.join("tls")) {
                Ok(i) => Some(i),
                Err(e) => return Err(format!("could not set up TLS: {e}")),
            }
        };
        if let Some(i) = &identity {
            *st.tls_fingerprint.lock().unwrap() = crate::remote::normalize_fp(&i.fingerprint);
        }
        *st.listen.lock().unwrap() =
            serde_json::json!({"host": host, "port": actual, "tls": identity.is_some()});
        let scheme = if identity.is_some() { "https" } else { "http" };
        let url = format!("{scheme}://127.0.0.1:{actual}/");
        println!("FLE Link {} — {url}", env!("CARGO_PKG_VERSION"));
        if !local {
            if let Some(ip) = lan_address() {
                println!("Other machines: {scheme}://{ip}:{actual}/");
            }
        }
        if let Some(i) = &identity {
            println!("Certificate fingerprint (SHA-256): {}", i.fingerprint);
        } else if !local {
            println!("Host mode without TLS: the access key travels in the clear. Use it on a network you trust.");
        }
        println!("Data folder: {}", home.display());
        announce(&home, &url, &st.token);
        println!("Press Ctrl+C to stop (this also stops a model FLE Link started).");
        let key = cfg("attach_key")
            .and_then(|v| v.as_str().map(String::from))
            .unwrap_or_default();
        let (mut attach_url, mut attach_unit) = (o.attach.clone(), String::new());
        if attach_url.is_empty()
            && cfg("attach_auto")
                .and_then(|v| v.as_bool())
                .unwrap_or(false)
        {
            // connected when FLE Studio last ran
            attach_url = cfg("attach_url")
                .and_then(|v| v.as_str().map(String::from))
                .unwrap_or_default();
            attach_unit = cfg("attach_service")
                .and_then(|v| v.as_str().map(String::from))
                .unwrap_or_default();
        }
        // Nothing to connect to and no model of its own to load: a server that already runs on this machine is found
        // and connected (local_servers.rs), also when no page is open.
        let will_autostart = cfg("launch.autostart")
            .and_then(|v| v.as_bool())
            .unwrap_or(false)
            && cfg("last_model")
                .and_then(|v| v.as_str().map(|s| !s.is_empty()))
                .unwrap_or(false);
        st.engine.configure_find(
            crate::local_servers::wanted(cfg("attach_found").and_then(|v| v.as_bool())),
            actual,
        );
        if attach_url.is_empty() && attach_unit.is_empty() && !will_autostart {
            let engine = st.engine.clone();
            std::thread::spawn(move || engine.look_for_servers());
        }
        if !attach_url.is_empty() || !attach_unit.is_empty() {
            let shown = if attach_unit.is_empty() {
                attach_url.clone()
            } else {
                attach_unit.clone()
            };
            match st.engine.attach(&attach_url, &key, &attach_unit) {
                Ok(_) => println!("Connected to {shown}"),
                Err(e) => eprintln!(
                    "Could not connect to {shown}: {}",
                    match e {
                        crate::engine::EngineErr::Busy(m)
                        | crate::engine::EngineErr::Invalid(m) => m,
                    }
                ),
            }
        } else if cfg("launch.autostart")
            .and_then(|v| v.as_bool())
            .unwrap_or(false)
            && cfg("last_model")
                .and_then(|v| v.as_str().map(|s| !s.is_empty()))
                .unwrap_or(false)
        {
            let st2 = st.clone();
            std::thread::spawn(move || {
                let model = st2
                    .config
                    .lock()
                    .unwrap()
                    .get("last_model")
                    .and_then(|v| v.as_str().map(String::from))
                    .unwrap_or_default();
                let profile = st2.config.lock().unwrap().get("launch.profile").cloned();
                match st2.make_plan(&model, profile.as_ref()) {
                    Ok(plan) => {
                        let name = plan.model["name"].as_str().unwrap_or("").to_string();
                        match st2.engine.start(plan) {
                            Ok(()) => println!("Loading {name} …"),
                            Err(e) => eprintln!(
                                "Autostart failed: {}",
                                match e {
                                    crate::engine::EngineErr::Busy(m)
                                    | crate::engine::EngineErr::Invalid(m) => m,
                                }
                            ),
                        }
                    }
                    Err(e) => eprintln!("Autostart failed: {}", e.1),
                }
            });
        }
        let open = cfg("server.open_browser")
            .and_then(|v| v.as_bool())
            .unwrap_or(true)
            && !o.no_browser;
        if open {
            let u = url.clone();
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(800));
                open_browser(&u);
            });
        }
        let stop = async {
            #[cfg(unix)]
            {
                let mut term =
                    tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
                        .expect("signal");
                tokio::select! { _ = tokio::signal::ctrl_c() => {}, _ = term.recv() => {} }
            }
            #[cfg(not(unix))]
            {
                let _ = tokio::signal::ctrl_c().await;
            }
        };
        match identity {
            Some(i) => crate::tls::serve_tls(st.clone(), listener, i.config, stop).await,
            None => serve_listener(st.clone(), listener, stop).await,
        }
        .map_err(|e| e.to_string())?;
        println!("Stopping FLE Link …");
        st.agent.stop();
        st.engine.shutdown();
        st.toolbox.mcp.close_all();
        st.hosts.shutdown();
        Ok(())
    });
    retire(&home);
    match result {
        Ok(()) => 0,
        Err(m) => {
            eprintln!("{m}");
            1
        }
    }
}

/// A Studio server that lives inside another program (the desktop app): own thread, own runtime, a free port on the loopback
/// address. `stop` ends the server and any model it started.
pub struct Embedded {
    pub url: String,
    pub port: u16,
    pub home: PathBuf,
    stop: Option<tokio::sync::oneshot::Sender<()>>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Embedded {
    pub fn stop(&mut self) {
        if let Some(tx) = self.stop.take() {
            let _ = tx.send(());
        }
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

impl Drop for Embedded {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Start the server on `127.0.0.1:<free port>` and return when it accepts connections.
/// GitHub's API (`FLE_GITHUB_API` points it at another server, for tests).
fn github_api() -> String {
    std::env::var("FLE_GITHUB_API")
        .ok()
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| crate::engines::GITHUB_API.into())
}

pub fn start_embedded(home: Option<PathBuf>, web_dir: Option<PathBuf>) -> Result<Embedded, String> {
    let home = home.unwrap_or_else(data_dir);
    let _ = std::fs::create_dir_all(&home);
    // the desktop app: one anonymous count per data folder (flelink_core::count)
    flelink_core::count::first_start(&home, "desktop");
    let st = new_studio(Options {
        home: home.clone(),
        web_dir,
        version: STUDIO_VERSION.into(),
        github_api: github_api(),
    });
    let home_a = home.clone();
    let (stop_tx, stop_rx) = tokio::sync::oneshot::channel::<()>();
    let (ready_tx, ready_rx) = std::sync::mpsc::channel::<Result<u16, String>>();
    let thread = std::thread::spawn(move || {
        let rt = match tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
        {
            Ok(r) => r,
            Err(e) => {
                let _ = ready_tx.send(Err(e.to_string()));
                return;
            }
        };
        rt.block_on(async {
            // 8642 first, like `flelink studio`: coding agents set up with `flelink connect` keep one address across
            // restarts of the app; a free port only when another FLE Link holds it
            let bound =
                match tokio::net::TcpListener::bind(SocketAddr::from(([127, 0, 0, 1], 8642))).await
                {
                    Ok(l) => Ok(l),
                    Err(_) => {
                        tokio::net::TcpListener::bind(SocketAddr::from(([127, 0, 0, 1], 0))).await
                    }
                };
            let listener = match bound {
                Ok(l) => l,
                Err(e) => {
                    let _ = ready_tx.send(Err(format!("no port for the web server: {e}")));
                    return;
                }
            };
            let port = listener.local_addr().map(|a| a.port()).unwrap_or(0);
            let _ = ready_tx.send(Ok(port));
            // the Remote access section reads this; without it the app said "Listening on :0"
            *st.listen.lock().unwrap() =
                serde_json::json!({"host": "127.0.0.1", "port": port, "tls": false});
            announce(&home_a, &format!("http://127.0.0.1:{port}/"), &st.token);
            let _ = serve_listener(st.clone(), listener, async {
                let _ = stop_rx.await;
            })
            .await;
            st.agent.stop();
            st.engine.shutdown();
            st.toolbox.mcp.close_all();
            st.hosts.shutdown();
            retire(&home_a);
        });
    });
    match ready_rx.recv_timeout(Duration::from_secs(15)) {
        Ok(Ok(port)) => Ok(Embedded {
            url: format!("http://127.0.0.1:{port}/"),
            port,
            home,
            stop: Some(stop_tx),
            thread: Some(thread),
        }),
        Ok(Err(e)) => Err(e),
        Err(_) => Err("the web server did not start in time".into()),
    }
}

/// Where a running Studio says where it is: `<data>/studio.json` with its address, the page token for changing requests,
/// and the process. Only this user may read it (the token allows what the page allows). `flelink mcp` and
/// `flelink connect` read it; a crashed Studio leaves a stale file, which readers recognise because the address no
/// longer answers.
pub fn announce(home: &std::path::Path, url: &str, token: &str) {
    let path = home.join("studio.json");
    let text =
        serde_json::json!({"url": url, "token": token, "pid": std::process::id()}).to_string();
    #[cfg(unix)]
    {
        use std::io::Write;
        use std::os::unix::fs::OpenOptionsExt;
        let _ = std::fs::remove_file(&path);
        if let Ok(mut f) = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&path)
        {
            let _ = f.write_all(text.as_bytes());
        }
    }
    #[cfg(not(unix))]
    {
        let _ = std::fs::write(&path, text);
    }
}

/// Removes `studio.json` when it is this process's.
pub fn retire(home: &std::path::Path) {
    let path = home.join("studio.json");
    let ours = std::fs::read_to_string(&path)
        .ok()
        .and_then(|t| serde_json::from_str::<Value>(&t).ok())
        .is_some_and(|v| v["pid"].as_u64() == Some(std::process::id() as u64));
    if ours {
        let _ = std::fs::remove_file(path);
    }
}
