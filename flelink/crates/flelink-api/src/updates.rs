//! Update check and one-click update of FLE Link itself. The idea of `fle_studio_updater/updates.py`, for a single file.
//!
//! The check asks GitHub (no login, nothing but the usual request headers) for the latest release of FLE Link and, when
//! an FLE engine is installed, for the latest FLE engine. It runs at most once a day, can be turned off in Settings, keeps
//! its answer in `<data>/flelink-update-check.json` and stays quiet without network. (Not `update-check.json`: the data
//! folder can still be FLE Studio's, and that file holds the Python Studio's own update answer, from another repository.)
//!
//! The one-click update works for the `flelink` file the installer put into a folder the user can write: it downloads the
//! release archive for this machine, checks it against the SHA-256 file of the release, puts the new `flelink` (and
//! `fle`) next to the old one and starts again with the same arguments. The desktop app, a build from source and a
//! program in a system folder get the command or the page that fits, to do it themselves. Nothing from the network is
//! rendered as HTML: the notes are plain text, the release link is built from a tag that passed a strict pattern.
use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

pub const REPO: &str = "sirfyyn/flelink";
const ENGINE_REPO: &str = "sirfyyn/FastLocalExperts";
/// seconds between two automatic checks
const CHECK_EVERY: f64 = 24.0 * 3600.0;
/// when the last try found no network at all
const RETRY_OFFLINE: f64 = 3600.0;
const MANUAL_GAP: f64 = 5.0;
const NOTES_MAX: usize = 4000;
/// `<data>/flelink-fle2-later`: the FLE 2 version the person answered "not now" to
const FLE2_LATER: &str = "flelink-fle2-later";

fn now() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

/// `v2.0.0` or `2.0.0` and nothing else (a FLE 2 release is never a test build).
fn plain_tag(t: &str) -> bool {
    regex::Regex::new(r"^v?\d+\.\d+\.\d+$").unwrap().is_match(t)
}

fn safe_tag(t: &str) -> bool {
    regex::Regex::new(r"^v?\d+\.\d+\.\d+(?:[-.][A-Za-z0-9.]{1,20})?$")
        .unwrap()
        .is_match(t)
}

/// (major, minor, patch, no pre-release part, pre-release text): a release without a pre-release part sorts above one with it.
type VersionKey = (u64, u64, u64, bool, String);

fn version_key(t: &str) -> Option<VersionKey> {
    let t = t.trim_start_matches('v');
    let (core, pre) = match t.split_once(['-', '+']) {
        Some((c, p)) => (c, p.to_string()),
        None => (t, String::new()),
    };
    let mut it = core.split('.').map(|p| p.parse::<u64>().ok());
    let (a, b, c) = (it.next()??, it.next()??, it.next()??);
    Some((a, b, c, pre.is_empty(), pre))
}

pub fn is_newer(candidate: &str, current: &str) -> bool {
    match (version_key(candidate), version_key(current)) {
        (Some(a), Some(b)) => a > b,
        _ => false,
    }
}

// ------------------------------------------------------------------------------------------------ the bridge to FLE 2.0

/// The newest stable FLE 2.x release of FastLocalExperts' release list (decision E3, "FLE 2.0" is one package of engine,
/// FLE Link and monitor, published there). Drafts, pre-releases and every 1.x release are skipped: while there is no 2.x,
/// this is `None` and FLE Link says nothing.
pub fn pick_fle2(releases: &Value) -> Option<Value> {
    let mut best: Option<(VersionKey, Value)> = None;
    for rel in releases.as_array()? {
        if rel["draft"] == true || rel["prerelease"] == true {
            continue;
        }
        let tag = rel["tag_name"].as_str().unwrap_or("");
        let Some(key) = version_key(tag).filter(|k| plain_tag(tag) && k.3 && k.0 >= 2) else {
            continue;
        };
        if best.as_ref().is_none_or(|(k, _)| key > *k) {
            best = Some((
                key,
                json!({"version": tag.trim_start_matches('v'), "tag": tag,
                    "url": format!("https://github.com/{ENGINE_REPO}/releases/tag/{tag}"),
                    "notes": clean_notes(&rel["body"]),
                    "published": rel["published_at"].as_str().unwrap_or("").chars().take(25).collect::<String>()}),
            ));
        }
    }
    best.map(|(_, v)| v)
}

/// The command that installs FLE 2.0 (the 2.0 version of the installers on flelink.run). FLE Link 0.1.x only shows it:
/// it installs nothing of 2.0 by itself (that would mean different steps on every system).
pub fn installer_command() -> &'static str {
    if cfg!(windows) {
        "irm https://flelink.run/install.ps1 | iex"
    } else {
        "curl -fsSL https://flelink.run/install.sh | sh"
    }
}

/// A found 2.x release as the notice to show, or `None` when it does not apply to this program: the tag is checked again
/// (the file in the data folder is not trusted), and the link is built from it. A program that is 2.x itself hears of a newer 2.x
/// the same way: these releases are in FastLocalExperts, `flelink update` looks at FLE Link 0.1.x.
fn fle2_notice_from(found: &Value) -> Option<Value> {
    let tag = found["tag"].as_str().filter(|t| plain_tag(t))?;
    let version = tag.trim_start_matches('v');
    let current = env!("CARGO_PKG_VERSION");
    if !is_newer(version, current) {
        return None;
    }
    let mut out = found.clone();
    out["version"] = json!(version);
    out["url"] = json!(format!(
        "https://github.com/{ENGINE_REPO}/releases/tag/{tag}"
    ));
    out["command"] = json!(installer_command());
    Some(out)
}

/// The words for a terminal: what 2.0 is, that nothing changes without a yes, and the command.
pub fn fle2_text(notice: &Value) -> String {
    format!(
        "FLE {} is out: {}\n\
         It is one package: the engine, FLE Link and the monitor. Your models, chats and settings stay where they are, and \
         this version keeps working if you stay. FLE Link installs nothing by itself; to install it, run:\n  {}",
        notice["version"].as_str().unwrap_or(""),
        notice["url"].as_str().unwrap_or(""),
        notice["command"].as_str().unwrap_or("")
    )
}

/// What the terminal screen shows at its start.
#[derive(Debug, Clone, PartialEq)]
pub struct Fle2Notice {
    pub version: String,
    pub url: String,
    pub command: String,
}

/// FLE 2.0 for the terminal screen: asks GitHub at most once a day (the same switch as the other update checks, and
/// `FLE_NO_UPDATE`), and answers `None` while there is no FLE 2.x release or the person said "later" to this version.
pub fn bridge_notice(data_dir: &Path, github_api: &str) -> Option<Fle2Notice> {
    if std::env::var_os("FLE_NO_UPDATE").is_some_and(|v| !v.is_empty()) {
        return None;
    }
    let config = Value::Object(crate::settings::Config::load(&data_dir.join("settings.json")).data);
    let u = Updates::new(data_dir, github_api);
    u.check_fle2(&config, false);
    let n = u.fle2_view(&config).filter(|n| n["later"] != true)?;
    Some(Fle2Notice {
        version: n["version"].as_str()?.to_string(),
        url: n["url"].as_str()?.to_string(),
        command: n["command"].as_str()?.to_string(),
    })
}

/// "Not now" for the FLE 2 version the last check found.
pub fn bridge_later(data_dir: &Path) -> Result<(), String> {
    Updates::new(data_dir, "").dismiss_fle2()
}

fn clean_notes(body: &Value) -> String {
    let text = body
        .as_str()
        .unwrap_or("")
        .replace("\r\n", "\n")
        .replace('\r', "\n");
    let text: String = text
        .chars()
        .filter(|c| *c == '\n' || *c == '\t' || (*c as u32) >= 32)
        .collect::<String>()
        .trim()
        .to_string();
    if text.chars().count() <= NOTES_MAX {
        return text;
    }
    let cut: String = text.chars().take(NOTES_MAX).collect();
    let cut = match cut.rfind("\n\n").filter(|i| *i > cut.len() / 2) {
        Some(i) => cut[..i].to_string(),
        None => cut,
    };
    format!("{}\n…", cut.trim_end())
}

/// The newest usable release of one release object or a list: drafts skipped, pre-releases only on request.
pub fn pick_release(releases: &Value, include_pre: bool) -> Option<Value> {
    let items = match releases {
        Value::Array(a) => a.clone(),
        v => vec![v.clone()],
    };
    let mut best: Option<(VersionKey, Value)> = None;
    for rel in items {
        if rel["draft"] == true {
            continue;
        }
        let tag = rel["tag_name"].as_str().unwrap_or("");
        let Some(key) = version_key(tag).filter(|_| safe_tag(tag)) else {
            continue;
        };
        let pre = rel["prerelease"] == true || !key.3;
        if pre && !include_pre {
            continue;
        }
        if best.as_ref().is_none_or(|(k, _)| key > *k) {
            let version = tag.trim_start_matches('v').to_string();
            best = Some((
                key,
                json!({"version": version, "tag": tag, "url": format!("https://github.com/{REPO}/releases/tag/{tag}"),
                    "notes": clean_notes(&rel["body"]),
                    "published": rel["published_at"].as_str().unwrap_or("").chars().take(25).collect::<String>(),
                    "prerelease": pre}),
            ));
        }
    }
    best.map(|(_, v)| v)
}

// ------------------------------------------------------------------------------------------------ this install

/// The name of the release archive for this machine.
pub fn asset_name() -> Option<String> {
    let target = match (std::env::consts::OS, std::env::consts::ARCH) {
        ("macos", "aarch64") => "aarch64-apple-darwin",
        ("macos", "x86_64") => "x86_64-apple-darwin",
        ("linux", "x86_64") => "x86_64-unknown-linux-gnu",
        ("linux", "aarch64") => "aarch64-unknown-linux-gnu",
        ("windows", "x86_64") => "x86_64-pc-windows-msvc",
        _ => return None,
    };
    Some(if cfg!(windows) {
        format!("flelink-{target}.zip")
    } else {
        format!("flelink-{target}.tar.gz")
    })
}

/// Where a desktop app lives that can replace itself: the bundle on macOS, the AppImage file on Linux, the program the
/// Windows setup put in place (the release's setup installs over it). An app from a package (deb, rpm) or the msi belongs
/// to the system's installer and is not one of these: the msi goes to a folder the user cannot write, so it fails the
/// writable test of `advice`.
#[derive(Debug, Clone, PartialEq)]
pub enum AppPlace {
    MacBundle(PathBuf),
    AppImage(PathBuf),
    WindowsSetup(PathBuf),
}

impl AppPlace {
    fn path(&self) -> &Path {
        match self {
            AppPlace::MacBundle(p) | AppPlace::AppImage(p) | AppPlace::WindowsSetup(p) => p,
        }
    }
}

/// The setup that `restart` starts on Windows after this program has ended (set by `install_app`).
static PENDING_SETUP: Mutex<Option<PathBuf>> = Mutex::new(None);

/// `exe` is the running program, `appimage` what the AppImage runtime says in `APPIMAGE` (the file the user started).
pub fn app_place_of(os: &str, exe: &Path, appimage: Option<&str>) -> Option<AppPlace> {
    match os {
        "macos" => {
            // …/FLE Link.app/Contents/MacOS/flelink-app
            let macos = exe.parent()?;
            let contents = macos.parent()?;
            let bundle = contents.parent()?;
            (macos.file_name()? == "MacOS"
                && contents.file_name()? == "Contents"
                && bundle.extension()? == "app")
                .then(|| AppPlace::MacBundle(bundle.to_path_buf()))
        }
        "linux" => {
            // a full path as the AppImage runtime gives it (not `is_absolute`: the tests ask this on Windows too)
            let f = appimage.filter(|a| a.starts_with('/'))?;
            Some(AppPlace::AppImage(PathBuf::from(f)))
        }
        // …\FLE Link\flelink-app.exe, where the setup put it
        "windows" => exe
            .extension()
            .is_some_and(|x| x.eq_ignore_ascii_case("exe"))
            .then(|| AppPlace::WindowsSetup(exe.to_path_buf())),
        _ => None,
    }
}

fn app_place(exe: &Path) -> Option<AppPlace> {
    app_place_of(
        std::env::consts::OS,
        exe,
        std::env::var("APPIMAGE").ok().as_deref(),
    )
}

/// The release file of the desktop app for this machine (the names `install.sh` takes too).
pub fn app_asset(os: &str, arch: &str, tag: &str) -> Option<String> {
    match (os, arch) {
        ("macos", "aarch64") => Some("FLE.Link_aarch64.app.tar.gz".into()),
        ("macos", "x86_64") => Some("FLE.Link_x64.app.tar.gz".into()),
        ("linux", "x86_64") => Some(format!(
            "FLE.Link_{}_amd64.AppImage",
            tag.trim_start_matches('v')
        )),
        ("windows", "x86_64") => Some(format!(
            "FLE.Link_{}_x64-setup.exe",
            tag.trim_start_matches('v')
        )),
        _ => None,
    }
}

/// `FLE_UPDATE_FORCE=1` offers the newest release again although it is the running version: the way to try the whole
/// update (download, signature, replacement, restart) without waiting for the next release.
fn worth_installing(candidate: &str) -> bool {
    let current = env!("CARGO_PKG_VERSION");
    is_newer(candidate, current)
        || (std::env::var("FLE_UPDATE_FORCE").as_deref() == Ok("1")
            && version_key(candidate).is_some()
            && version_key(candidate) == version_key(current))
}

/// One file of a release, at most 200 MB.
fn fetch(base: &str, name: &str) -> Result<Vec<u8>, String> {
    use std::io::Read;
    let mut buf = vec![];
    crate::http::agent()
        .timeout(Duration::from_secs(600))
        .build()
        .get(&format!("{base}/{name}"))
        .call()
        .map_err(|e| format!("The download of {name} failed: {e}."))?
        .into_reader()
        .take(200_000_000)
        .read_to_end(&mut buf)
        .map_err(|e| format!("The download of {name} failed: {e}."))?;
    Ok(buf)
}

/// A release file that matches the signed checksum list, or the reason it does not.
fn fetch_checked(base: &str, asset: &str) -> Result<Vec<u8>, String> {
    use sha2::Digest;
    let (sums, signature) = (
        fetch(base, "SHA256SUMS")?,
        fetch(base, "SHA256SUMS.minisig")?,
    );
    let want = flelink_core::signature::signed_sha(&sums, &signature, asset).map_err(|e| {
        format!("This update is not signed correctly ({e:#}); nothing was changed.")
    })?;
    let data = fetch(base, asset)?;
    let got = hex::encode(sha2::Sha256::digest(&data));
    if want.len() != 64 || want != got {
        return Err(format!(
            "The download does not match its checksum (wanted {want}, got {got}); nothing was changed."
        ));
    }
    Ok(data)
}

/// Put the app of `archive` (the release's .app.tar.gz) where `bundle` is. The new one is unpacked beside it first; the
/// old one comes back if the last step fails.
pub fn swap_bundle(bundle: &Path, archive: &[u8]) -> Result<(), String> {
    let parent = bundle.parent().ok_or("The app has no folder.")?;
    let name = bundle
        .file_name()
        .ok_or("The app has no name.")?
        .to_string_lossy()
        .to_string();
    let stage = parent.join(format!(".flelink-update-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&stage);
    std::fs::create_dir_all(&stage).map_err(|e| e.to_string())?;
    let clean = |r: Result<(), String>| {
        let _ = std::fs::remove_dir_all(&stage);
        r
    };
    let mut t = tar::Archive::new(flate2::read::GzDecoder::new(std::io::Cursor::new(archive)));
    t.set_preserve_permissions(true);
    if let Err(e) = t.unpack(&stage) {
        return clean(Err(format!("The app archive could not be unpacked: {e}.")));
    }
    let fresh = std::fs::read_dir(&stage)
        .ok()
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .find(|p| p.extension().is_some_and(|x| x == "app") && p.join("Contents/MacOS").is_dir());
    let Some(fresh) = fresh else {
        return clean(Err("The archive has no app in it.".into()));
    };
    let old = parent.join(format!(".{name}.old-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&old);
    if let Err(e) = std::fs::rename(bundle, &old) {
        return clean(Err(format!(
            "The running app could not be moved aside: {e}."
        )));
    }
    if let Err(e) = std::fs::rename(&fresh, bundle) {
        let _ = std::fs::rename(&old, bundle);
        return clean(Err(format!("The new app could not be put in place: {e}.")));
    }
    let _ = std::fs::remove_dir_all(&old);
    clean(Ok(()))
}

/// Replace one program file (the AppImage): written beside it, then renamed over it.
pub fn swap_file(file: &Path, data: &[u8]) -> Result<(), String> {
    let dir = file.parent().ok_or("The program has no folder.")?;
    let name = file
        .file_name()
        .ok_or("The program has no name.")?
        .to_string_lossy()
        .to_string();
    let new = dir.join(format!(".{name}.new"));
    std::fs::write(&new, data).map_err(|e| e.to_string())?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&new, std::fs::Permissions::from_mode(0o755))
            .map_err(|e| e.to_string())?;
    }
    std::fs::rename(&new, file).map_err(|e| {
        let _ = std::fs::remove_file(&new);
        e.to_string()
    })
}

/// Started by a service manager. systemd's variables alone do not say so: a shell in a desktop terminal inherits them
/// from the terminal's own unit, so a Studio started by hand there counted as a service and lost its update button.
fn in_service() -> bool {
    use std::io::IsTerminal;
    std::env::var_os("FLE_STUDIO_SERVICE").is_some()
        || ((std::env::var_os("INVOCATION_ID").is_some()
            || std::env::var_os("JOURNAL_STREAM").is_some())
            && !std::io::stdout().is_terminal())
}

fn writable(dir: &Path) -> bool {
    let probe = dir.join(format!(".flelink-write-{}", std::process::id()));
    let ok = std::fs::write(&probe, b"").is_ok();
    let _ = std::fs::remove_file(&probe);
    ok
}

/// How this FLE Link was installed: {kind: binary | app | cargo | source, service, exe}.
pub fn detect_install() -> Value {
    let exe = std::env::current_exe().unwrap_or_default();
    let name = exe
        .file_stem()
        .map(|s| s.to_string_lossy().to_lowercase())
        .unwrap_or_default();
    let path = exe.to_string_lossy().replace('\\', "/");
    let kind = if path.contains("/target/debug/") || path.contains("/target/release/") {
        "source"
    } else if name != "flelink" && name != "fle" {
        "app" // the desktop app runs the server inside its own program
    } else if path.contains("/.cargo/bin/") {
        "cargo"
    } else {
        "binary"
    };
    json!({"kind": kind, "source": kind, "service": in_service(), "exe": exe.to_string_lossy()})
}

/// Whether the one-click update is possible and, when it is not, what to do instead.
pub fn advice(install: &Value, tag: &str) -> Value {
    let kind = install["kind"].as_str().unwrap_or("");
    let exe = PathBuf::from(install["exe"].as_str().unwrap_or(""));
    let shell = if cfg!(windows) {
        "irm https://flelink.run/install.ps1 | iex"
    } else {
        "curl -fsSL https://flelink.run/install.sh | sh"
    };
    let (reason, command): (String, String) = match kind {
        // the bundle (macOS) or the AppImage replaces itself; an app from a package or the Windows setup does not
        "app" => {
            let by_hand = format!("The desktop app updates by installing the new version from https://github.com/{REPO}/releases/tag/{tag}.");
            match app_place(&exe) {
                Some(place)
                    if app_asset(std::env::consts::OS, std::env::consts::ARCH, tag).is_some() =>
                {
                    if place.path().parent().is_some_and(writable) {
                        (String::new(), String::new())
                    } else {
                        (
                            format!(
                                "FLE Link cannot write to {}, so the app cannot replace itself. Install the new version from https://github.com/{REPO}/releases/tag/{tag}.",
                                place.path().parent().map_or(String::new(), |p| p.display().to_string())
                            ),
                            String::new(),
                        )
                    }
                }
                _ => (by_hand, String::new()),
            }
        }
        "source" => (
            "This copy was built from source. Update the checkout with git and build again.".into(),
            "git pull && cargo build --release -p flelink".into(),
        ),
        "cargo" => (
            "This copy was installed with cargo, so cargo updates it.".into(),
            format!("cargo install --git https://github.com/{REPO} --tag {tag} flelink"),
        ),
        // Unix replaces the process in place (same pid), which a service manager does not notice; Windows starts a new
        // process, which the task that started the old one does not own
        _ if install["service"] == true && cfg!(windows) => (
            "FLE Link runs as a service here. Update it with the installer, then restart the service.".into(),
            shell.into(),
        ),
        _ if asset_name().is_none() => ("There is no release build for this machine.".into(), String::new()),
        _ if !exe.parent().is_some_and(writable) => (
            format!(
                "FLE Link cannot write to {}, so it cannot replace itself. Update it with the installer.",
                exe.parent().map_or(String::new(), |p| p.display().to_string())
            ),
            shell.into(),
        ),
        _ => (String::new(), String::new()),
    };
    json!({"can_auto": reason.is_empty(), "reason": reason, "command": command})
}

// ------------------------------------------------------------------------------------------------ the service

pub struct Updates {
    file: PathBuf,
    result_file: PathBuf,
    /// present: new versions are installed without a click (not in settings.json, which mirrors the Python Studio's)
    auto_file: PathBuf,
    /// the FLE 2 version the person said "not now" to
    later_file: PathBuf,
    api: String,
    state: Mutex<Value>,
    checking: Mutex<bool>,
    last_manual: Mutex<f64>,
    pub run: Arc<Mutex<Value>>,
}

fn idle() -> Value {
    json!({"state": "idle", "tag": "", "message": "", "tail": []})
}

impl Updates {
    pub fn new(data_dir: &Path, github_api: &str) -> Updates {
        let file = data_dir.join("flelink-update-check.json");
        let state = std::fs::read_to_string(&file)
            .ok()
            .and_then(|t| serde_json::from_str::<Value>(&t).ok())
            .filter(|v| v["v"] == 1)
            .unwrap_or(json!({}));
        Updates {
            file,
            result_file: data_dir.join("flelink-update-result.json"),
            auto_file: data_dir.join("flelink-update-auto"),
            later_file: data_dir.join(FLE2_LATER),
            api: github_api.trim_end_matches('/').to_string(),
            state: Mutex::new(state),
            checking: Mutex::new(false),
            last_manual: Mutex::new(0.0),
            run: Arc::new(Mutex::new(idle())),
        }
    }

    fn get(&self, path: &str) -> Result<Value, (bool, String)> {
        let agent = crate::http::agent()
            .timeout(Duration::from_secs(15))
            .build();
        match agent
            .get(&format!("{}/{path}", self.api))
            .set("Accept", "application/vnd.github+json")
            .set(
                "User-Agent",
                &format!("flelink/{}", env!("CARGO_PKG_VERSION")),
            )
            .call()
        {
            Ok(r) => r
                .into_string()
                .ok()
                .and_then(|t| serde_json::from_str(&t).ok())
                .ok_or((false, "GitHub's answer could not be read".into())),
            // 403/429: the hourly limit of GitHub's API without sign-in; like "no network" this is tried again in an hour
            Err(ureq::Error::Status(c, _)) if c == 403 || c == 429 => {
                Err((true, format!("GitHub answered {c} (request limit)")))
            }
            Err(ureq::Error::Status(c, _)) => Err((false, format!("GitHub answered {c}"))),
            Err(e) => Err((true, format!("No connection ({e})"))),
        }
    }

    fn enabled(config: &Value) -> bool {
        config["updates"]["check"] != false
    }

    pub fn due(&self, config: &Value) -> bool {
        if !Self::enabled(config) {
            return false;
        }
        let s = self.state.lock().unwrap();
        let last = s["attempt"].as_f64().unwrap_or(0.0);
        let wait = if s["offline"] == true {
            RETRY_OFFLINE
        } else {
            CHECK_EVERY
        };
        now() - last >= wait
    }

    /// Ask GitHub unless the answer is fresh (or `force`). Err only when checking is off.
    pub fn check(&self, config: &Value, installed: &[Value], force: bool) -> Result<(), String> {
        if !Self::enabled(config) {
            return Err("Update checks are turned off in Settings.".into());
        }
        {
            let mut c = self.checking.lock().unwrap();
            if *c {
                return Ok(());
            }
            if force {
                let mut last = self.last_manual.lock().unwrap();
                if now() - *last < MANUAL_GAP {
                    return Ok(());
                }
                *last = now();
            } else if !self.due(config) {
                return Ok(());
            }
            *c = true;
        }
        self.ask(config, installed);
        *self.checking.lock().unwrap() = false;
        Ok(())
    }

    fn ask(&self, config: &Value, installed: &[Value]) {
        let pre = config["updates"]["prereleases"] == true;
        let old = self.state.lock().unwrap().clone();
        let mut state = json!({"v": 1, "attempt": now(), "pre": pre, "offline": false, "error": "",
            "checked": old["checked"], "app": old["app"], "engines": old.get("engines").cloned().unwrap_or(json!([]))});
        // the FLE 2 check keeps its own answer and clock (`check_fle2`); `write_state` takes them from the file
        for k in ["fle2", "fle2_attempt", "fle2_offline"] {
            state[k] = old[k].clone();
        }
        let path = if pre {
            format!("{REPO}/releases?per_page=15")
        } else {
            format!("{REPO}/releases/latest")
        };
        match self.get(&path) {
            Ok(v) => {
                state["app"] = pick_release(&v, pre).unwrap_or(Value::Null);
                state["checked"] = json!(now());
            }
            Err((offline, e)) => {
                state["offline"] = json!(offline);
                state["error"] = json!(e);
            }
        }
        let fle: Vec<&Value> = installed.iter().filter(|e| e["kind"] == "fle").collect();
        if state["error"] == "" && !fle.is_empty() {
            // the release list, not the latest release: the FLE engine has two lines (moe, dense), each build is updated
            // within its own
            state["engines"] = match self.get(&format!("{ENGINE_REPO}/releases?per_page=100")) {
                Ok(list) => json!(engine_updates(&fle, &list)),
                Err(_) => json!([]), // the engine notice is a bonus; a failure is not shown
            };
        } else if fle.is_empty() {
            state["engines"] = json!([]);
        }
        let state = self.write_state(&state, false);
        *self.state.lock().unwrap() = state;
    }

    /// The newest FLE 2.x release of FastLocalExperts; `Ok(None)` while there is none.
    pub fn fetch_fle2(&self) -> Result<Option<Value>, (bool, String)> {
        self.get(&format!("{ENGINE_REPO}/releases?per_page=100"))
            .map(|list| pick_fle2(&list))
    }

    /// Ask GitHub whether FLE 2.x exists, at most once a day (an hour after a try without network), with its own clock in
    /// the same file as the other update answer. `force`: now, but not twice within a few seconds. Quiet on any failure,
    /// and nothing at all when update checks are off.
    pub fn check_fle2(&self, config: &Value, force: bool) {
        if !Self::enabled(config) {
            return;
        }
        {
            let s = self.state.lock().unwrap();
            let age = now() - s["fle2_attempt"].as_f64().unwrap_or(0.0);
            let wait = if force {
                MANUAL_GAP
            } else if s["fle2_offline"] == true {
                RETRY_OFFLINE
            } else {
                CHECK_EVERY
            };
            if age < wait {
                return;
            }
        }
        let found = self.fetch_fle2();
        let mut s = self.state.lock().unwrap();
        if !s.is_object() {
            *s = json!({});
        }
        s["v"] = json!(1);
        s["fle2_attempt"] = json!(now());
        match found {
            Ok(release) => {
                s["fle2"] = release.unwrap_or(Value::Null);
                s["fle2_offline"] = json!(false);
            }
            // the old answer stays; a failed try is not shown
            Err((offline, _)) => s["fle2_offline"] = json!(offline),
        }
        let merged = self.write_state(&s, true);
        *s = merged;
    }

    /// Save the state without losing what another FLE Link (a terminal and a Studio can run together) wrote meanwhile:
    /// the file is read again first. `fle2_ours`: the FLE 2 answer is ours and everything else is the file's; otherwise
    /// everything is ours and the FLE 2 answer is the file's. Written to a file of its own and renamed over the old one.
    /// Returns what is saved.
    fn write_state(&self, ours: &Value, fle2_ours: bool) -> Value {
        const FLE2_KEYS: [&str; 3] = ["fle2", "fle2_attempt", "fle2_offline"];
        let disk = std::fs::read_to_string(&self.file)
            .ok()
            .and_then(|t| serde_json::from_str::<Value>(&t).ok())
            .filter(|v| v["v"] == 1)
            .unwrap_or(json!({"v": 1}));
        let (mut out, from) = if fle2_ours {
            (disk, ours)
        } else {
            (ours.clone(), &disk)
        };
        for k in FLE2_KEYS {
            out[k] = from[k].clone();
        }
        out["v"] = json!(1);
        let tmp = self
            .file
            .with_extension(format!("{}.tmp", std::process::id()));
        let text = serde_json::to_string_pretty(&out).unwrap_or_default();
        if std::fs::write(&tmp, text).is_ok() && std::fs::rename(&tmp, &self.file).is_err() {
            let _ = std::fs::remove_file(&tmp);
        }
        out
    }

    /// The FLE 2.0 notice, or `None` (checks off, no 2.x release found, this program is 2.x already). `later` says the
    /// person answered "not now" to exactly this version; a newer 2.x asks again.
    pub fn fle2_view(&self, config: &Value) -> Option<Value> {
        if !Self::enabled(config) {
            return None;
        }
        let found = self.state.lock().unwrap()["fle2"].clone();
        let mut n = fle2_notice_from(&found)?;
        let version = n["version"].as_str().unwrap_or("").to_string();
        n["later"] = json!(self.fle2_later() == version);
        Some(n)
    }

    #[cfg(test)]
    fn fle2_due_for_test(&self) -> bool {
        let s = self.state.lock().unwrap();
        let wait = if s["fle2_offline"] == true {
            RETRY_OFFLINE
        } else {
            CHECK_EVERY
        };
        now() - s["fle2_attempt"].as_f64().unwrap_or(0.0) >= wait
    }

    fn fle2_later(&self) -> String {
        std::fs::read_to_string(&self.later_file)
            .map(|t| t.trim().to_string())
            .unwrap_or_default()
    }

    /// Remember "not now" for the FLE 2 version the last check found.
    pub fn dismiss_fle2(&self) -> Result<(), String> {
        let found = self.state.lock().unwrap()["fle2"].clone();
        let Some(n) = fle2_notice_from(&found) else {
            return Err("No FLE 2.0 release is known yet, so there is nothing to put off.".into());
        };
        std::fs::write(
            &self.later_file,
            format!("{}\n", n["version"].as_str().unwrap_or("")),
        )
        .map_err(|e| e.to_string())
    }

    fn result(&self) -> Value {
        std::fs::read_to_string(&self.result_file)
            .ok()
            .and_then(|t| serde_json::from_str(&t).ok())
            .unwrap_or(Value::Null)
    }

    pub fn view(&self, config: &Value) -> Value {
        let s = self.state.lock().unwrap().clone();
        let current = env!("CARGO_PKG_VERSION");
        let install = detect_install();
        let dismissed = config["updates"]["dismissed"].as_str().unwrap_or("");
        let hidden: Vec<&str> = config["updates"]["dismissed_engines"]
            .as_str()
            .unwrap_or("")
            .split(',')
            .filter(|x| !x.is_empty())
            .collect();
        let engines: Vec<Value> = s["engines"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|e| {
                let mut e = e.clone();
                e["dismissed"] = json!(hidden.contains(&e["id"].as_str().unwrap_or("")));
                e
            })
            .collect();
        let mut app = Value::Null;
        if let Some(a) = s["app"]
            .as_object()
            .filter(|a| worth_installing(a["version"].as_str().unwrap_or("")))
        {
            let mut a = Value::Object(a.clone());
            a["dismissed"] = json!(a["version"] == dismissed);
            let tag = a["tag"].as_str().unwrap_or("").to_string();
            if let Some(adv) = advice(&install, &tag).as_object() {
                for (k, v) in adv {
                    a[k] = v.clone();
                }
            }
            app = a;
        }
        let mut out = json!({"enabled": Self::enabled(config), "auto": self.auto(),
            "prereleases": config["updates"]["prereleases"] == true,
            "current": current, "checked": s["checked"], "checking": *self.checking.lock().unwrap(),
            "error": s["error"].as_str().unwrap_or(""), "app": app, "engines": engines,
            "install": {"kind": install["kind"], "source": install["source"], "service": install["service"]},
            "run": self.run.lock().unwrap().clone(), "result": self.result()});
        // only when FLE 2.x exists: until then the answer has the shape it always had
        if let Some(f) = self.fle2_view(config) {
            out["fle2"] = f;
        }
        out
    }

    /// Whether new versions are installed by themselves (off unless the person turned it on in Settings).
    pub fn auto(&self) -> bool {
        self.auto_file.exists()
    }

    pub fn set_auto(&self, on: bool) -> Result<(), String> {
        if on {
            std::fs::write(&self.auto_file, b"on\n").map_err(|e| e.to_string())
        } else {
            match std::fs::remove_file(&self.auto_file) {
                Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e.to_string()),
                _ => Ok(()),
            }
        }
    }

    pub fn dismiss_patch(&self, version: &str, engines: bool) -> Map<String, Value> {
        let mut patch = Map::new();
        if !version.is_empty() {
            patch.insert("dismissed".into(), json!(version));
        }
        if engines {
            let ids: Vec<String> = self.state.lock().unwrap()["engines"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|e| e["id"].as_str().map(String::from))
                .collect();
            patch.insert("dismissed_engines".into(), json!(ids.join(",")));
        }
        patch
    }

    pub fn ack(&self) {
        let _ = std::fs::remove_file(&self.result_file);
        let mut run = self.run.lock().unwrap();
        if run["state"] == "failed" || run["state"] == "done" {
            *run = idle();
        }
    }

    /// Check that `tag` is the version the last check found and this install can replace itself; the archive URL base.
    pub fn prepare(&self, config: &Value, tag: &str) -> Result<String, String> {
        let app = self.state.lock().unwrap()["app"].clone();
        if !Self::enabled(config)
            || app["tag"] != tag
            || !worth_installing(app["version"].as_str().unwrap_or(""))
        {
            return Err(
                "That version is not the one the last check found. Check again first.".into(),
            );
        }
        if matches!(
            self.run.lock().unwrap()["state"].as_str(),
            Some("running" | "restarting")
        ) {
            return Err("An update is already running.".into());
        }
        let adv = advice(&detect_install(), tag);
        if adv["can_auto"] != true {
            return Err(adv["reason"]
                .as_str()
                .unwrap_or("This install cannot update itself.")
                .to_string());
        }
        *self.run.lock().unwrap() = json!({"state": "running", "tag": tag, "message": "Downloading the new version …", "tail": []});
        // FLE_RELEASE_BASE points the download at another server (tests)
        Ok(
            match std::env::var("FLE_RELEASE_BASE")
                .ok()
                .filter(|v| !v.is_empty())
            {
                Some(b) => format!("{}/{tag}", b.trim_end_matches('/')),
                None => format!("https://github.com/{REPO}/releases/download/{tag}"),
            },
        )
    }

    fn fail(&self, message: &str) {
        *self.run.lock().unwrap() =
            json!({"state": "failed", "tag": "", "message": message, "tail": []});
    }

    /// Download, check and put the new program in place; Ok means the caller restarts.
    pub fn install(&self, base: &str, tag: &str) -> Result<(), String> {
        let r = self.install_inner(base, tag);
        if let Err(e) = &r {
            self.fail(&format!("{e} The old version keeps running."));
        }
        r
    }

    /// The desktop app replaces its bundle (macOS) or its AppImage file (Linux) with the release's, checked like the program.
    fn install_app(&self, base: &str, tag: &str, exe: &Path) -> Result<(), String> {
        let place = app_place(exe).ok_or("This copy of the app cannot replace itself.")?;
        let asset = app_asset(std::env::consts::OS, std::env::consts::ARCH, tag)
            .ok_or("There is no app build for this machine.")?;
        let data = fetch_checked(base, &asset)?;
        *self.run.lock().unwrap() = json!({"state": "running", "tag": tag, "message": "Installing the new version …", "tail": []});
        let mut done =
            json!({"status": "done", "tag": tag, "from": env!("CARGO_PKG_VERSION"), "at": now()});
        match &place {
            AppPlace::MacBundle(bundle) => swap_bundle(bundle, &data)?,
            AppPlace::AppImage(file) => swap_file(file, &data)?,
            // a running program cannot be replaced on Windows: the checked setup waits in a folder of its own and
            // `restart` starts it once this app has ended
            AppPlace::WindowsSetup(_) => {
                let dir =
                    std::env::temp_dir().join(format!("flelink-update-{}", std::process::id()));
                let _ = std::fs::remove_dir_all(&dir);
                std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
                let setup = dir.join(&asset);
                std::fs::write(&setup, &data)
                    .map_err(|e| format!("The setup could not be saved: {e}."))?;
                done["setup"] = json!(setup.to_string_lossy());
                *PENDING_SETUP.lock().unwrap() = Some(setup);
            }
        }
        let _ = std::fs::write(&self.result_file, done.to_string());
        *self.run.lock().unwrap() = json!({"state": "restarting", "tag": tag, "message": "FLE Link starts again with the new version …", "tail": []});
        Ok(())
    }

    fn install_inner(&self, base: &str, tag: &str) -> Result<(), String> {
        let exe = std::env::current_exe().map_err(|e| e.to_string())?;
        if detect_install()["kind"] == "app" {
            return self.install_app(base, tag, &exe);
        }
        let asset = asset_name().ok_or("There is no release build for this machine.")?;
        let dir = exe
            .parent()
            .ok_or("The program has no folder.")?
            .to_path_buf();
        let archive = fetch_checked(base, &asset)?;
        *self.run.lock().unwrap() = json!({"state": "running", "tag": tag, "message": "Installing the new version …", "tail": []});
        let names: Vec<String> = ["flelink", "fle"]
            .iter()
            .map(|n| {
                if cfg!(windows) {
                    format!("{n}.exe")
                } else {
                    n.to_string()
                }
            })
            .collect();
        let mut files: Vec<(String, Vec<u8>)> = vec![];
        if asset.ends_with(".zip") {
            let mut z =
                zip::ZipArchive::new(std::io::Cursor::new(&archive)).map_err(|e| e.to_string())?;
            for n in &names {
                if let Ok(mut f) = z.by_name(n) {
                    let mut buf = vec![];
                    std::io::Read::read_to_end(&mut f, &mut buf).map_err(|e| e.to_string())?;
                    files.push((n.clone(), buf));
                }
            }
        } else {
            let gz = flate2::read::GzDecoder::new(std::io::Cursor::new(&archive));
            let mut t = tar::Archive::new(gz);
            for entry in t.entries().map_err(|e| e.to_string())? {
                let mut entry = entry.map_err(|e| e.to_string())?;
                let path = entry.path().map_err(|e| e.to_string())?.to_path_buf();
                let name = path
                    .file_name()
                    .map(|n| n.to_string_lossy().to_string())
                    .unwrap_or_default();
                if names.contains(&name) {
                    let mut buf = vec![];
                    std::io::Read::read_to_end(&mut entry, &mut buf).map_err(|e| e.to_string())?;
                    files.push((name, buf));
                }
            }
        }
        let main = names[0].clone();
        if !files.iter().any(|(n, _)| *n == main) {
            return Err(format!("The archive has no {main}."));
        }
        // the running program keeps its file open: the new one is written beside it and renamed over it
        for (name, data) in &files {
            let target = if *name == main {
                exe.clone()
            } else {
                dir.join(name)
            };
            let new = dir.join(format!(".{name}.new"));
            std::fs::write(&new, data).map_err(|e| e.to_string())?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                std::fs::set_permissions(&new, std::fs::Permissions::from_mode(0o755))
                    .map_err(|e| e.to_string())?;
            }
            if cfg!(windows) && target.exists() {
                // Windows cannot replace a running program, but it can rename it
                let old = dir.join(format!("{name}.old"));
                let _ = std::fs::remove_file(&old);
                std::fs::rename(&target, &old).map_err(|e| e.to_string())?;
            }
            std::fs::rename(&new, &target).map_err(|e| e.to_string())?;
        }
        let _ = std::fs::write(
            &self.result_file,
            json!({"status": "done", "tag": tag, "from": env!("CARGO_PKG_VERSION"), "at": now()})
                .to_string(),
        );
        *self.run.lock().unwrap() = json!({"state": "restarting", "tag": tag, "message": "FLE Link starts again with the new version …", "tail": []});
        Ok(())
    }
}

/// `flelink update`: the Studio's check and its signed replacement, from the terminal. `check_only` only says what there
/// is. The text to print; Err when the check or the installation failed (nothing was changed then).
pub fn cli(
    data_dir: &Path,
    github_api: &str,
    check_only: bool,
    pre: bool,
) -> Result<String, String> {
    let u = Updates::new(data_dir, github_api);
    let path = if pre {
        format!("{REPO}/releases?per_page=15")
    } else {
        format!("{REPO}/releases/latest")
    };
    let found = u
        .get(&path)
        .map_err(|(_, e)| format!("The check failed: {e}."))?;
    let app = pick_release(&found, pre).ok_or("GitHub lists no release of FLE Link.")?;
    let (version, tag) = (
        app["version"].as_str().unwrap_or(""),
        app["tag"].as_str().unwrap_or(""),
    );
    let current = env!("CARGO_PKG_VERSION");
    // the bridge to FLE 2.0: said under the answer, only when a 2.x release exists (a failed look is not mentioned)
    // (the same switches and the same daily answer as the screens: Settings, FLE_NO_UPDATE, one request a day)
    let bridge = if std::env::var_os("FLE_NO_UPDATE").is_some_and(|v| !v.is_empty()) {
        String::new()
    } else {
        let config =
            Value::Object(crate::settings::Config::load(&data_dir.join("settings.json")).data);
        u.check_fle2(&config, false);
        u.fle2_view(&config)
            .map(|n| format!("\n\n{}", fle2_text(&n)))
            .unwrap_or_default()
    };
    if !is_newer(version, current) {
        if !bridge.is_empty() {
            return Ok(format!(
                "This is FLE Link {current}. {}",
                bridge.trim_start()
            ));
        }
        return Ok(format!("FLE Link {current} is the newest version."));
    }
    if check_only {
        return Ok(format!(
            "FLE Link {version} is out (this is {current}): {}\nInstall it with: flelink update{bridge}",
            app["url"].as_str().unwrap_or("")
        ));
    }
    // from the terminal the program replaces its own file; whether a service runs it does not matter here
    let mut install = detect_install();
    install["service"] = json!(false);
    let adv = advice(&install, tag);
    if adv["can_auto"] != true {
        let cmd = adv["command"].as_str().unwrap_or("");
        return Err(format!(
            "{}{}",
            adv["reason"]
                .as_str()
                .unwrap_or("This install cannot update itself."),
            if cmd.is_empty() {
                String::new()
            } else {
                format!("\n  {cmd}")
            }
        ));
    }
    let base = match std::env::var("FLE_RELEASE_BASE")
        .ok()
        .filter(|v| !v.is_empty())
    {
        Some(b) => format!("{}/{tag}", b.trim_end_matches('/')),
        None => format!("https://github.com/{REPO}/releases/download/{tag}"),
    };
    u.install_inner(&base, tag)?;
    Ok(format!(
        "FLE Link {version} is installed (was {current}), checked against the signed list of the release.\n\
         A Studio, app or service that is running keeps the old version until it starts again.{bridge}"
    ))
}

/// FLE engines that have a newer build in `releases` (GitHub's release list), one entry per installed variant and engine
/// line: a moe build (v1.2.x) is offered the newest moe release, a dense build (v1.3.0 and newer) the newest dense one,
/// never the other line's.
fn engine_updates(installed: &[&Value], releases: &Value) -> Vec<Value> {
    use flelink_core::recipe::{EngineLine, EngineSpec};
    let ok = regex::Regex::new(r"^[A-Za-z0-9][A-Za-z0-9._+-]{0,60}$").unwrap();
    let tags: Vec<&str> = releases
        .as_array()
        .into_iter()
        .flatten()
        .filter(|r| r["draft"] != true && r["prerelease"] != true)
        .filter_map(|r| r["tag_name"].as_str())
        .filter(|t| ok.is_match(t))
        // FLE 2.x is the bridge's business (`pick_fle2`), not an engine update
        .filter(|t| flelink_core::recipe::engine_version(t).is_none_or(|v| v.0 < 2))
        .collect();
    let mut groups: Vec<(String, EngineLine)> = installed
        .iter()
        .filter_map(|e| {
            let v = e["variant"].as_str()?;
            let line = EngineLine::of(&crate::engines::entry_release(e)).unwrap_or_default();
            Some((v.to_string(), line))
        })
        .collect();
    groups.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.as_str().cmp(b.1.as_str())));
    groups.dedup();
    let mut out = vec![];
    for (v, line) in groups {
        let spec = EngineSpec {
            line,
            ..EngineSpec::default()
        };
        let Some(latest) = flelink_core::engines::pick_tag(tags.iter().copied(), &spec) else {
            continue;
        };
        let have: Vec<&&Value> = installed
            .iter()
            .filter(|e| {
                e["variant"] == v.as_str()
                    && EngineLine::of(&crate::engines::entry_release(e)).unwrap_or_default() == line
            })
            .collect();
        if have.iter().any(|e| e["tag"] == latest.as_str()) {
            continue;
        }
        let newest = have
            .iter()
            .max_by(|a, b| {
                flelink_core::recipe::engine_version(&crate::engines::entry_release(a))
                    .cmp(&flelink_core::recipe::engine_version(
                        &crate::engines::entry_release(b),
                    ))
                    .then(
                        a["installed"]
                            .as_f64()
                            .unwrap_or(0.0)
                            .total_cmp(&b["installed"].as_f64().unwrap_or(0.0)),
                    )
            })
            .unwrap();
        let installed_tag = newest["tag"].as_str().unwrap_or("");
        if !flelink_core::engines::newer_in_line(&format!("x-{installed_tag}"), &latest, &spec) {
            continue;
        }
        let backend = newest["backend"].as_str().unwrap_or(&v).to_string();
        out.push(
            json!({"id": format!("{v}@{latest}"), "variant": v, "line": line.as_str(),
            "label": format!("FLE engine ({backend}, {line} line)"),
            "installed": installed_tag, "latest": latest,
            "url": format!("https://github.com/{ENGINE_REPO}/releases/tag/{latest}")}),
        );
    }
    out
}

#[cfg(test)]
mod engine_line_tests {
    use super::*;

    #[test]
    fn each_installed_line_is_offered_the_newest_release_of_its_own() {
        let e = |tag: &str| json!({"variant": "fle-cuda", "kind": "fle", "backend": "cuda", "tag": tag, "installed": 1.0});
        let rels = json!([
            {"tag_name": "v1.3.1"}, {"tag_name": "v1.3.0"}, {"tag_name": "v1.2.7"},
            {"tag_name": "v1.2.6"}, {"tag_name": "v1.4.0", "draft": true}
        ]);
        let (a, b) = (e("v1.2.6"), e("v1.3.0"));
        let out = engine_updates(&[&a, &b], &rels);
        assert_eq!(out.len(), 2, "{out:?}");
        let moe = out.iter().find(|x| x["line"] == "moe").unwrap();
        assert_eq!(
            (moe["installed"].as_str(), moe["latest"].as_str()),
            (Some("v1.2.6"), Some("v1.2.7"))
        );
        let dense = out.iter().find(|x| x["line"] == "dense").unwrap();
        assert_eq!(dense["latest"], "v1.3.1");
        // only a moe build installed and no newer moe release: v1.3.x is not offered as its update
        let only = engine_updates(&[&e("v1.2.7")], &rels);
        assert!(only.is_empty(), "{only:?}");
    }
}

/// Start this program again with the same arguments (no second browser tab). Unix replaces the process; Windows starts a
/// new one a moment after this one has ended.
pub fn restart() -> ! {
    #[cfg(windows)]
    if let Some(setup) = PENDING_SETUP.lock().unwrap().take() {
        run_setup(&setup);
    }
    let exe = std::env::current_exe().unwrap_or_default();
    #[cfg(unix)]
    if detect_install()["kind"] == "app" {
        if let Some(place) = app_place(&exe) {
            relaunch_app(&place);
        }
    }
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().is_some_and(|a| a == "studio") && !args.iter().any(|a| a == "--no-browser") {
        args.push("--no-browser".into());
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        let e = std::process::Command::new(&exe).args(&args).exec();
        eprintln!("flelink: could not start the new version: {e}");
        std::process::exit(1);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        let line = std::iter::once(format!("\"{}\"", exe.display()))
            .chain(args.iter().map(|a| format!("\"{a}\"")))
            .collect::<Vec<_>>()
            .join(" ");
        let _ = std::process::Command::new("cmd")
            .args([
                "/C",
                &format!("timeout /t 2 /nobreak >nul & start \"\" {line}"),
            ])
            .creation_flags(0x0800_0000 | 0x0000_0008)
            .spawn();
        std::process::exit(0);
    }
}

/// Windows: end this app and let the release's setup (checked by `install_app`) install over it, without questions (`/P`
/// shows only its progress, `/UPDATE` keeps the shortcuts) and start the new app afterwards (`/R`): the flags of Tauri's
/// NSIS installer. A shell waits two seconds first, so this app is gone when the setup looks for it; `ping` waits because
/// `timeout` wants a console. The app keeps its children in a job that ends them with it, so the shell breaks away from
/// it (main.rs of the app allows that); where that is refused it starts inside, as the CLI's own restart does.
#[cfg(windows)]
fn run_setup(setup: &Path) -> ! {
    use std::os::windows::process::CommandExt;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    const CREATE_BREAKAWAY_FROM_JOB: u32 = 0x0100_0000;
    let line = format!(
        "/C ping -n 3 127.0.0.1 >nul & start \"\" \"{}\" /P /UPDATE /R",
        setup.display()
    );
    let spawn = |flags: u32| {
        std::process::Command::new("cmd")
            .raw_arg(&line)
            .env_remove("FLE_UPDATE_FORCE")
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .creation_flags(flags)
            .spawn()
    };
    if let Err(e) =
        spawn(CREATE_NO_WINDOW | CREATE_BREAKAWAY_FROM_JOB).or_else(|_| spawn(CREATE_NO_WINDOW))
    {
        eprintln!(
            "flelink: could not start the setup {}: {e}; start it by hand",
            setup.display()
        );
    }
    std::process::exit(0);
}

/// Start the replaced app and end this one. The app allows one instance, so the new one starts a moment after this one
/// is gone; the shell that waits is in its own process group and outlives it.
#[cfg(unix)]
fn relaunch_app(place: &AppPlace) -> ! {
    use std::os::unix::process::CommandExt;
    let script = match place {
        AppPlace::MacBundle(_) => "sleep 2; /usr/bin/open \"$0\"",
        // (a Windows setup never gets here: run_setup)
        AppPlace::AppImage(_) | AppPlace::WindowsSetup(_) => "sleep 2; \"$0\" >/dev/null 2>&1 &",
    };
    let started = std::process::Command::new("/bin/sh")
        .arg("-c")
        .arg(script)
        .arg(place.path())
        .env_remove("FLE_UPDATE_FORCE")
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .process_group(0)
        .spawn();
    if let Err(e) = started {
        eprintln!("flelink: could not start the new app: {e}; open it again by hand");
    }
    std::process::exit(0);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_app_knows_where_it_lives_and_which_file_replaces_it() {
        let exe = Path::new("/Applications/FLE Link.app/Contents/MacOS/flelink-app");
        assert_eq!(
            app_place_of("macos", exe, None),
            Some(AppPlace::MacBundle("/Applications/FLE Link.app".into()))
        );
        // a build run from the source tree is not a bundle, and a Linux app from a package has no AppImage file
        assert_eq!(
            app_place_of("macos", Path::new("/x/target/release/flelink-app"), None),
            None
        );
        assert_eq!(
            app_place_of("linux", Path::new("/usr/bin/flelink-app"), None),
            None
        );
        assert_eq!(
            app_place_of(
                "linux",
                Path::new("/tmp/.mount_x/usr/bin/flelink-app"),
                Some("/home/u/.local/bin/flelink-app")
            ),
            Some(AppPlace::AppImage("/home/u/.local/bin/flelink-app".into()))
        );
        // Windows: the program the setup installed, which the release's setup installs over
        let win = Path::new(r"C:\Users\u\AppData\Local\FLE Link\flelink-app.exe");
        assert_eq!(
            app_place_of("windows", win, None),
            Some(AppPlace::WindowsSetup(win.to_path_buf()))
        );
        assert_eq!(app_place_of("windows", exe, None), None);
        assert_eq!(
            app_asset("macos", "aarch64", "v0.1.11").as_deref(),
            Some("FLE.Link_aarch64.app.tar.gz")
        );
        assert_eq!(
            app_asset("linux", "x86_64", "v0.1.11").as_deref(),
            Some("FLE.Link_0.1.11_amd64.AppImage")
        );
        // the name the release has (FLE.Link_0.1.14_x64-setup.exe) and install.ps1 takes
        assert_eq!(
            app_asset("windows", "x86_64", "v0.1.14").as_deref(),
            Some("FLE.Link_0.1.14_x64-setup.exe")
        );
        assert_eq!(app_asset("windows", "aarch64", "v0.1.14"), None);
    }

    /// A .app.tar.gz like the release's, with one program file that says `text`.
    #[cfg(unix)]
    fn app_archive(text: &str) -> Vec<u8> {
        let mut b = tar::Builder::new(flate2::write::GzEncoder::new(
            vec![],
            flate2::Compression::fast(),
        ));
        let mut put = |path: &str, data: &[u8], mode: u32| {
            let mut h = tar::Header::new_gnu();
            h.set_size(data.len() as u64);
            h.set_mode(mode);
            h.set_cksum();
            b.append_data(&mut h, path, data).unwrap();
        };
        put(
            "FLE Link.app/Contents/MacOS/flelink-app",
            text.as_bytes(),
            0o755,
        );
        put("FLE Link.app/Contents/Info.plist", b"<plist/>", 0o644);
        b.into_inner().unwrap().finish().unwrap()
    }

    #[cfg(unix)]
    #[test]
    fn a_bundle_is_swapped_whole_and_a_bad_archive_changes_nothing() {
        use std::os::unix::fs::PermissionsExt;
        let d = std::env::temp_dir().join(format!("flelink-swap-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        let bundle = d.join("FLE Link.app");
        std::fs::create_dir_all(bundle.join("Contents/MacOS")).unwrap();
        std::fs::write(bundle.join("Contents/MacOS/flelink-app"), "old").unwrap();
        std::fs::write(bundle.join("Contents/left-over"), "from the old version").unwrap();
        // not an archive, and an archive without an app: the old app stays as it is
        assert!(swap_bundle(&bundle, b"not a tar").is_err());
        let mut empty = tar::Builder::new(flate2::write::GzEncoder::new(
            vec![],
            flate2::Compression::fast(),
        ));
        let mut h = tar::Header::new_gnu();
        h.set_size(1);
        h.set_cksum();
        empty.append_data(&mut h, "readme.txt", &b"x"[..]).unwrap();
        let empty = empty.into_inner().unwrap().finish().unwrap();
        assert!(swap_bundle(&bundle, &empty).is_err());
        assert_eq!(
            std::fs::read_to_string(bundle.join("Contents/MacOS/flelink-app")).unwrap(),
            "old"
        );
        // the real thing: the new program, executable, and nothing of the old bundle left in it or beside it
        swap_bundle(&bundle, &app_archive("new")).unwrap();
        let exe = bundle.join("Contents/MacOS/flelink-app");
        assert_eq!(std::fs::read_to_string(&exe).unwrap(), "new");
        assert_eq!(
            std::fs::metadata(&exe).unwrap().permissions().mode() & 0o777,
            0o755
        );
        assert!(!bundle.join("Contents/left-over").exists());
        let beside: Vec<String> = std::fs::read_dir(&d)
            .unwrap()
            .flatten()
            .map(|e| e.file_name().to_string_lossy().to_string())
            .collect();
        assert_eq!(beside, vec!["FLE Link.app"], "{beside:?}");
        // one file (the AppImage)
        let file = d.join("flelink-app");
        std::fs::write(&file, "old").unwrap();
        swap_file(&file, b"new").unwrap();
        assert_eq!(std::fs::read_to_string(&file).unwrap(), "new");
        assert_eq!(
            std::fs::metadata(&file).unwrap().permissions().mode() & 0o777,
            0o755
        );
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn releases_are_picked_and_compared() {
        let rels = json!([
            {"tag_name": "v0.2.0-rc.1", "prerelease": true, "body": "rc"},
            {"tag_name": "v0.1.1", "body": "fix\r\n\r\n- one"},
            {"tag_name": "v0.3.0", "draft": true},
            {"tag_name": "nightly"}
        ]);
        assert_eq!(pick_release(&rels, false).unwrap()["tag"], "v0.1.1");
        assert_eq!(pick_release(&rels, false).unwrap()["notes"], "fix\n\n- one");
        assert_eq!(pick_release(&rels, true).unwrap()["tag"], "v0.2.0-rc.1");
        assert!(is_newer("0.1.1", "0.1.0") && !is_newer("0.1.0", "0.1.0"));
        assert!(is_newer("0.2.0", "0.2.0-rc.1") && !is_newer("0.2.0-rc.1", "0.2.0"));
        assert!(pick_release(&json!({"tag_name": "v1.0.0\"><script>"}), false).is_none());
    }

    #[test]
    fn a_source_build_says_how_to_update() {
        let a = advice(
            &json!({"kind": "source", "service": false, "exe": "/x/target/debug/flelink"}),
            "v0.1.1",
        );
        assert_eq!(a["can_auto"], false);
        assert!(a["command"].as_str().unwrap().contains("cargo build"));
        let a = advice(
            &json!({"kind": "app", "service": false, "exe": "/Applications/FLE Link.app/x"}),
            "v0.1.1",
        );
        assert!(a["reason"]
            .as_str()
            .unwrap()
            .contains("releases/tag/v0.1.1"));
    }

    #[test]
    fn the_python_studios_update_answer_is_not_ours() {
        // a data folder FLE Link took over from FLE Studio: its update-check.json names FLE Studio 0.4.0
        let d = std::env::temp_dir().join(format!("fle-upd-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(
            d.join("update-check.json"),
            r#"{"v": 1, "checked": 1, "app": {"version": "0.4.0", "tag": "v0.4.0", "url": "https://github.com/sirfyyn/fle-studio/releases/tag/v0.4.0"}}"#,
        )
        .unwrap();
        let u = Updates::new(&d, "http://127.0.0.1:9");
        assert_eq!(*u.state.lock().unwrap(), json!({}));
        let _ = std::fs::remove_dir_all(&d);
    }

    // ---------------------------------------------------------------------------------------- the bridge to FLE 2.0

    /// A GitHub that answers every request with `body` (the fake release feed); returns its address.
    fn feed(body: &str) -> String {
        feed_with(200, body)
    }

    fn feed_with(code: u16, body: &str) -> String {
        use std::io::{Read, Write};
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap();
        let body = body.to_string();
        std::thread::spawn(move || {
            for s in l.incoming() {
                let Ok(mut s) = s else { continue };
                let mut buf = [0u8; 4096];
                let _ = s.read(&mut buf);
                let _ = write!(
                    s,
                    "HTTP/1.1 {code} X\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
            }
        });
        format!("http://{addr}")
    }

    fn bridge_home(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("flelink-bridge-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn checks_on() -> Value {
        json!({"updates": {"check": true}})
    }

    #[test]
    fn the_bridge_is_silent_while_no_fle2_release_exists() {
        // 1.x releases, a draft, and pre-releases of 2.x are not "FLE 2.0 is out"
        let base = feed(
            r#"[{"tag_name": "v1.5.1"}, {"tag_name": "v1.5.0"}, {"tag_name": "v2.0.0", "draft": true},
                {"tag_name": "v2.0.0-rc.1", "prerelease": true}, {"tag_name": "v2.1.0", "prerelease": true},
                {"tag_name": "nightly"}]"#,
        );
        let d = bridge_home("silent");
        let u = Updates::new(&d, &base);
        u.check_fle2(&checks_on(), true);
        assert!(u.fle2_view(&checks_on()).is_none());
        assert!(u.view(&checks_on()).get("fle2").is_none());
        assert!(bridge_notice(&d, &base).is_none());
        // the file says the question was asked (so it is not asked again for a day) and that the answer was "none"
        let saved: Value = serde_json::from_str(
            &std::fs::read_to_string(d.join("flelink-update-check.json")).unwrap(),
        )
        .unwrap();
        assert!(saved["fle2"].is_null() && saved["fle2_attempt"].as_f64().unwrap() > 0.0);
        assert_eq!(saved["v"], 1);
        // a failed answer (rate limit) or an empty list says nothing either
        assert!(pick_fle2(&json!({"message": "API rate limit exceeded"})).is_none());
        assert!(pick_fle2(&json!([])).is_none());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    #[ignore = "FLE Link 2.x: the bridge to FLE 2.0 is for FLE Link 0.1.x; a 2.x program shows none"]
    fn a_fle2_release_shows_the_notice_with_the_install_command() {
        let base = feed(
            r#"[{"tag_name": "v2.0.1", "prerelease": true}, {"tag_name": "v2.0.0", "body": "Marble\r\n- one package"},
                {"tag_name": "v1.5.1"}]"#,
        );
        let d = bridge_home("shown");
        let u = Updates::new(&d, &base);
        u.check_fle2(&checks_on(), true);
        let n = u.fle2_view(&checks_on()).expect("FLE 2.0 is out");
        assert_eq!(n["version"], "2.0.0");
        assert_eq!(
            n["url"],
            "https://github.com/sirfyyn/FastLocalExperts/releases/tag/v2.0.0"
        );
        assert_eq!(n["command"], installer_command());
        assert_eq!(n["later"], false);
        assert_eq!(n["notes"], "Marble\n- one package");
        assert_eq!(u.view(&checks_on())["fle2"]["version"], "2.0.0");
        let text = fle2_text(&n);
        assert!(
            text.contains("FLE 2.0 is out (version 2.0.0)") && text.contains(installer_command())
        );
        assert!(text.contains("installs nothing by itself"));
        // it is kept in the data folder: the next start knows it without asking again
        let again = Updates::new(&d, "http://127.0.0.1:9");
        assert_eq!(again.fle2_view(&checks_on()).unwrap()["version"], "2.0.0");
        // the check for FLE Link itself must not lose it
        u.check(&checks_on(), &[], true).unwrap();
        assert_eq!(u.fle2_view(&checks_on()).unwrap()["version"], "2.0.0");
        // update checks off: nothing, and nothing is asked
        let off = json!({"updates": {"check": false}});
        assert!(u.fle2_view(&off).is_none());
        let fresh = bridge_home("off");
        let never = Updates::new(&fresh, "http://127.0.0.1:9");
        never.check_fle2(&off, true);
        assert!(!fresh.join("flelink-update-check.json").exists());
        let _ = std::fs::remove_dir_all(&d);
        let _ = std::fs::remove_dir_all(&fresh);
    }

    #[test]
    #[ignore = "FLE Link 2.x: the bridge to FLE 2.0 is for FLE Link 0.1.x; a 2.x program shows none"]
    fn later_is_remembered_for_that_version_only() {
        let base = feed(r#"[{"tag_name": "v2.0.0"}]"#);
        let d = bridge_home("later");
        // the terminal screen: shown once, then "later" keeps it quiet at the next starts
        let n = bridge_notice(&d, &base).expect("FLE 2.0 is out");
        assert_eq!(n.version, "2.0.0");
        assert!(n.url.ends_with("/releases/tag/v2.0.0") && !n.command.is_empty());
        bridge_later(&d).unwrap();
        assert!(bridge_notice(&d, &base).is_none());
        // the Studio sees the same answer, marked as "later" (the page keeps the details but not the card)
        let u = Updates::new(&d, &base);
        assert_eq!(u.fle2_view(&checks_on()).unwrap()["later"], true);
        // a newer FLE 2 release asks again
        let mut saved: Value = serde_json::from_str(
            &std::fs::read_to_string(d.join("flelink-update-check.json")).unwrap(),
        )
        .unwrap();
        saved["fle2"] = json!({"version": "2.0.1", "tag": "v2.0.1", "url": "", "notes": ""});
        std::fs::write(d.join("flelink-update-check.json"), saved.to_string()).unwrap();
        let u = Updates::new(&d, &base);
        assert_eq!(u.fle2_view(&checks_on()).unwrap()["later"], false);
        assert!(bridge_notice(&d, &base).is_some());
        // a file in the data folder is not trusted: an unsafe tag shows nothing
        saved["fle2"] = json!({"version": "2.0.2", "tag": "v2.0.2\"><script>", "url": "x"});
        std::fs::write(d.join("flelink-update-check.json"), saved.to_string()).unwrap();
        assert!(Updates::new(&d, &base).fle2_view(&checks_on()).is_none());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    #[ignore = "FLE Link 2.x: the bridge to FLE 2.0 is for FLE Link 0.1.x; a 2.x program shows none"]
    fn a_rate_limit_is_tried_again_in_an_hour_and_keeps_the_old_answer() {
        let d = bridge_home("limit");
        let ok = Updates::new(&d, &feed(r#"[{"tag_name": "v2.0.0"}]"#));
        ok.check_fle2(&checks_on(), true);
        assert!(ok.fle2_view(&checks_on()).is_some());
        for code in [403, 429] {
            let u = Updates::new(&d, &feed_with(code, r#"{"message": "rate limit"}"#));
            u.state.lock().unwrap()["fle2_attempt"] = json!(now() - 100.0);
            u.check_fle2(&checks_on(), true);
            let saved: Value = serde_json::from_str(
                &std::fs::read_to_string(d.join("flelink-update-check.json")).unwrap(),
            )
            .unwrap();
            assert_eq!(saved["fle2_offline"], true, "{code}");
            assert_eq!(saved["fle2"]["version"], "2.0.0");
            // an hour is the wait now, not a day: an attempt 2 hours ago is due again, one 30 minutes ago is not
            let mut s = saved.clone();
            s["fle2_attempt"] = json!(now() - 1800.0);
            *u.state.lock().unwrap() = s.clone();
            assert!(!u.fle2_due_for_test());
            s["fle2_attempt"] = json!(now() - 7200.0);
            *u.state.lock().unwrap() = s;
            assert!(u.fle2_due_for_test());
        }
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    #[ignore = "FLE Link 2.x: the bridge to FLE 2.0 is for FLE Link 0.1.x; a 2.x program shows none"]
    fn two_programs_do_not_overwrite_each_others_answers() {
        let base = feed(r#"[{"tag_name": "v2.0.0"}, {"tag_name": "v0.1.1"}]"#);
        let d = bridge_home("two");
        // both started before either wrote anything
        let studio = Updates::new(&d, &base);
        let terminal = Updates::new(&d, &base);
        terminal.check_fle2(&checks_on(), true);
        // the Studio's own check writes its whole state; the terminal's FLE 2 answer must survive it
        studio.check(&checks_on(), &[], true).unwrap();
        let saved: Value = serde_json::from_str(
            &std::fs::read_to_string(d.join("flelink-update-check.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(saved["fle2"]["version"], "2.0.0");
        assert!(saved["app"].is_object());
        assert_eq!(studio.fle2_view(&checks_on()).unwrap()["version"], "2.0.0");
        // and the other way round: the terminal writes its answer without dropping the Studio's
        let again = Updates::new(&d, &base);
        again.state.lock().unwrap()["fle2_attempt"] = json!(now() - 100.0);
        again.check_fle2(&checks_on(), true);
        let saved: Value = serde_json::from_str(
            &std::fs::read_to_string(d.join("flelink-update-check.json")).unwrap(),
        )
        .unwrap();
        assert!(saved["app"].is_object() && saved["checked"].is_number());
        // nothing is left beside the file
        let left: Vec<String> = std::fs::read_dir(&d)
            .unwrap()
            .flatten()
            .map(|e| e.file_name().to_string_lossy().to_string())
            .filter(|n| n.ends_with(".tmp"))
            .collect();
        assert!(left.is_empty(), "{left:?}");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn only_plain_release_tags_count_as_fle2_and_later_needs_a_release() {
        assert!(pick_fle2(
            &json!([{"tag_name": "v2.0.0.1"}, {"tag_name": "v2.0.0-1"}, {"tag_name": "v2.0.0+x"}])
        )
        .is_none());
        assert_eq!(
            pick_fle2(&json!([{"tag_name": "v2.0.0.1"}, {"tag_name": "v2.0.0"}])).unwrap()["tag"],
            "v2.0.0"
        );
        // "not now" with no release known writes nothing and says so (the screen then does not claim it did)
        let d = bridge_home("nolater");
        assert!(bridge_later(&d).is_err());
        assert!(!d.join(FLE2_LATER).exists());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_2x_program_hears_of_a_newer_2x_and_only_of_that() {
        let current = env!("CARGO_PKG_VERSION");
        let (major, minor) = {
            let k = version_key(current).unwrap();
            (k.0, k.1)
        };
        assert!(major >= 2);
        let newer = format!("v{major}.{}.0", minor + 1);
        let found = pick_fle2(
            &json!([{"tag_name": "v1.5.1"}, {"tag_name": newer}, {"tag_name": format!("v{current}")}]),
        );
        let n = fle2_notice_from(&found.unwrap()).expect("a newer 2.x is told");
        assert_eq!(n["tag"], newer.as_str());
        assert_eq!(n["command"], installer_command());
        assert!(n["url"].as_str().unwrap().ends_with(&newer));
        let text = fle2_text(&n);
        assert!(
            text.contains(&format!("FLE {} is out", newer.trim_start_matches('v')))
                && !text.contains("2.0 is out")
        );
        // the same version, an older one and a tag that is not a plain version say nothing
        for tag in [
            format!("v{current}"),
            "v2.0.0".into(),
            "v99.0.0-rc1".into(),
            "v99.0.0\"><script>".into(),
        ] {
            assert!(fle2_notice_from(&json!({"tag": tag})).is_none(), "{tag}");
        }
    }

    #[test]
    fn fle2_is_never_offered_as_an_engine_update() {
        let e = json!({"variant": "fle-cuda", "kind": "fle", "backend": "cuda", "tag": "v1.3.0", "installed": 1.0});
        let rels = json!([{"tag_name": "v2.0.0"}, {"tag_name": "v1.3.0"}]);
        assert!(engine_updates(&[&e], &rels).is_empty());
    }
}
