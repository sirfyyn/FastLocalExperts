//! `flelink uninstall`: the way back in one step (decision F10). It lists what FLE Link put on this computer, with the
//! size of each part, asks once, and removes it: the models (unless `--keep-models`), the engines, chats, settings and
//! logs in the data folder, the settings of the command line, the program with its short name `fle`, the app and menu
//! entry the installer added, and the line the installer wrote into the shell profile. Engines kept running are stopped
//! and the start at login is turned off first.
//!
//! Only what FLE Link put there is touched: the data folder only when it looks like one (it holds `settings.json`,
//! `engines`, `models` or `first-start`), the program only when it is not a development build and not in a system folder
//! (a package manager removes those), a profile only the two lines the installer marked.
use anyhow::Result;
use std::io::{BufRead, IsTerminal, Write};
use std::path::{Path, PathBuf};

/// The comment install.sh writes above its PATH line.
pub const PROFILE_MARK: &str = "# FLE Link (added by its installer)";

#[derive(Debug, PartialEq)]
pub enum Kind {
    /// a folder, removed with everything in it
    Dir,
    /// a single file or link
    File,
    /// several files in the folder `path` (the program and its short name)
    Files(Vec<PathBuf>),
    /// the data folder without the names listed (the models, when they stay)
    DataExcept(Vec<String>),
    /// a shell profile: only the marked lines go
    ProfileLines,
}

#[derive(Debug)]
pub struct Item {
    pub what: String,
    pub path: PathBuf,
    pub bytes: u64,
    pub kind: Kind,
}

fn user_home() -> Option<PathBuf> {
    std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .filter(|h| !h.is_empty())
        .map(PathBuf::from)
}

/// Bytes under `p`, links not followed.
pub fn size(p: &Path) -> u64 {
    let Ok(m) = std::fs::symlink_metadata(p) else {
        return 0;
    };
    if !m.is_dir() {
        return m.len();
    }
    std::fs::read_dir(p)
        .map(|rd| rd.flatten().map(|e| size(&e.path())).sum())
        .unwrap_or(0)
}

pub fn human(b: u64) -> String {
    let b = b as f64;
    if b >= 1e9 {
        format!("{:.1} GB", b / 1e9)
    } else if b >= 1e6 {
        format!("{:.0} MB", b / 1e6)
    } else if b >= 1e3 {
        format!("{:.0} kB", b / 1e3)
    } else {
        format!("{b} B")
    }
}

/// A data folder FLE Link made: never the home folder or a root, and it holds one of FLE Link's own names.
pub fn looks_like_data(home: &Path, user: Option<&Path>) -> bool {
    if home.parent().is_none() || Some(home) == user {
        return false;
    }
    [
        "settings.json",
        "engines",
        "models",
        "first-start",
        "studio.json",
    ]
    .iter()
    .any(|n| home.join(n).exists())
}

/// The profile lines install.sh added: the marker and the line after it. Returns the text without them, or None.
pub fn without_marked_lines(text: &str) -> Option<String> {
    if !text.contains(PROFILE_MARK) {
        return None;
    }
    let lines: Vec<&str> = text.lines().collect();
    let mut out: Vec<&str> = vec![];
    let mut i = 0;
    while i < lines.len() {
        if lines[i].trim() == PROFILE_MARK {
            // the blank line the installer wrote before the marker goes too
            if out.last().is_some_and(|l| l.trim().is_empty()) {
                out.pop();
            }
            i += 2;
            continue;
        }
        out.push(lines[i]);
        i += 1;
    }
    let mut s = out.join("\n");
    if text.ends_with('\n') && !s.is_empty() {
        s.push('\n');
    }
    Some(s)
}

/// The program's own folder, when the program was installed for this user (not a build, not a system folder).
fn program_dir() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?.canonicalize().ok()?;
    let dir = exe.parent()?.to_path_buf();
    let s = dir.to_string_lossy();
    if s.contains("/target/") || s.contains("\\target\\") {
        return None; // cargo run, the tests
    }
    if ["/usr/", "/opt/", "/bin", "/sbin", "C:\\Program Files"]
        .iter()
        .any(|p| s.starts_with(p))
    {
        return None;
    }
    Some(dir)
}

/// Everything there is to remove, in the order it is shown.
pub fn plan(home: &Path, keep_models: bool) -> Vec<Item> {
    let user = user_home();
    let mut items = vec![];
    fn add(items: &mut Vec<Item>, what: &str, path: PathBuf, kind: Kind) {
        if std::fs::symlink_metadata(&path).is_ok() {
            let bytes = match &kind {
                Kind::DataExcept(keep) => {
                    size(&path) - keep.iter().map(|k| size(&path.join(k))).sum::<u64>()
                }
                Kind::ProfileLines => 0,
                _ => size(&path),
            };
            items.push(Item {
                what: what.into(),
                path,
                bytes,
                kind,
            });
        }
    }
    if looks_like_data(home, user.as_deref()) {
        if keep_models {
            add(
                &mut items,
                "Engines, chats, settings, logs",
                home.to_path_buf(),
                Kind::DataExcept(vec!["models".into()]),
            );
        } else {
            add(&mut items, "Models", home.join("models"), Kind::Dir);
            add(
                &mut items,
                "Engines, chats, settings, logs",
                home.to_path_buf(),
                Kind::DataExcept(vec!["models".into()]),
            );
        }
    }
    let cfg = flelink_core::config::config_path(None);
    match cfg.parent() {
        Some(d) if d.file_name().is_some_and(|n| n == "fle") => add(
            &mut items,
            "Settings of the command line",
            d.to_path_buf(),
            Kind::Dir,
        ),
        _ => add(
            &mut items,
            "Settings of the command line",
            cfg.clone(),
            Kind::File,
        ),
    }
    if let Some(dir) = program_dir() {
        let exe = if cfg!(windows) { ".exe" } else { "" };
        let files: Vec<PathBuf> = ["flelink", "fle", "flelink-app"]
            .iter()
            .map(|n| dir.join(format!("{n}{exe}")))
            .filter(|p| std::fs::symlink_metadata(p).is_ok())
            .collect();
        if !files.is_empty() {
            let names: Vec<String> = files
                .iter()
                .filter_map(|p| p.file_name().map(|n| n.to_string_lossy().to_string()))
                .collect();
            let bytes = files.iter().map(|p| size(p)).sum();
            items.push(Item {
                what: format!("Program ({})", names.join(", ")),
                path: dir,
                bytes,
                kind: Kind::Files(files),
            });
        }
    }
    if let Some(u) = &user {
        add(
            &mut items,
            "Menu entry",
            u.join(".local/share/applications/flelink.desktop"),
            Kind::File,
        );
        add(
            &mut items,
            "Desktop app",
            u.join("Applications/FLE Link.app"),
            Kind::Dir,
        );
        add(
            &mut items,
            "PATH line (fish)",
            u.join(".config/fish/conf.d/flelink.fish"),
            Kind::File,
        );
        for p in [".zshrc", ".bashrc", ".bash_profile", ".profile"] {
            let path = u.join(p);
            if std::fs::read_to_string(&path).is_ok_and(|t| t.contains(PROFILE_MARK)) {
                add(&mut items, "PATH line", path, Kind::ProfileLines);
            }
        }
    }
    if cfg!(target_os = "macos") {
        add(
            &mut items,
            "Desktop app",
            PathBuf::from("/Applications/FLE Link.app"),
            Kind::Dir,
        );
    }
    items
}

fn remove(item: &Item) -> std::io::Result<()> {
    match &item.kind {
        Kind::Dir => std::fs::remove_dir_all(&item.path),
        Kind::File => remove_file(&item.path),
        Kind::Files(files) => files.iter().try_for_each(|f| remove_file(f)),
        Kind::DataExcept(keep) => {
            for e in std::fs::read_dir(&item.path)?.flatten() {
                if keep.iter().any(|k| e.file_name() == k.as_str()) {
                    continue;
                }
                let p = e.path();
                if e.file_type()?.is_dir() {
                    std::fs::remove_dir_all(&p)?;
                } else {
                    std::fs::remove_file(&p)?;
                }
            }
            // empty now (nothing kept): the folder goes too
            let _ = std::fs::remove_dir(&item.path);
            Ok(())
        }
        Kind::ProfileLines => {
            let t = std::fs::read_to_string(&item.path)?;
            match without_marked_lines(&t) {
                Some(s) => std::fs::write(&item.path, s),
                None => Ok(()),
            }
        }
    }
}

/// A running program cannot delete itself on Windows: a second process removes it a moment after this one ends.
#[cfg(windows)]
fn remove_file(p: &Path) -> std::io::Result<()> {
    if std::env::current_exe().is_ok_and(|e| e == p) {
        use std::os::windows::process::CommandExt;
        let cmd = format!("ping -n 3 127.0.0.1 >nul & del /f /q \"{}\"", p.display());
        std::process::Command::new("cmd")
            .args(["/c", &cmd])
            .creation_flags(0x0800_0008) // DETACHED_PROCESS | CREATE_NO_WINDOW
            .spawn()?;
        return Ok(());
    }
    std::fs::remove_file(p)
}

#[cfg(not(windows))]
fn remove_file(p: &Path) -> std::io::Result<()> {
    std::fs::remove_file(p)
}

/// Windows: the installer put the program's folder into the user PATH; take it out again.
#[cfg(windows)]
fn windows_path_entry(dir: &Path) {
    let d = dir.display().to_string().replace('\'', "''");
    let ps = format!(
        "$k=[Microsoft.Win32.Registry]::CurrentUser.OpenSubKey('Environment',$true); \
         $v=$k.GetValue('Path','',[Microsoft.Win32.RegistryValueOptions]::DoNotExpandEnvironmentNames); \
         $n=($v -split ';' | Where-Object {{ $_ -and ($_ -ne '{d}') -and ($_ -ne '{d}\\') }}) -join ';'; \
         if ($n -ne $v) {{ $k.SetValue('Path',$n,[Microsoft.Win32.RegistryValueKind]::ExpandString) }}"
    );
    let _ = std::process::Command::new("powershell")
        .args(["-NoProfile", "-NonInteractive", "-Command", &ps])
        .status();
}

/// A path as people read it: the home folder as ~.
fn short(p: &Path) -> String {
    match user_home().and_then(|h| p.strip_prefix(&h).ok().map(Path::to_path_buf)) {
        Some(rest) => format!("~/{}", rest.display()),
        None => p.display().to_string(),
    }
}

/// `flelink uninstall`. 0 removed, 1 the person said no, 2 not asked (no terminal and no --yes) or a part failed.
pub fn run(home: &Path, keep_models: bool, yes: bool) -> Result<i32> {
    let items = plan(home, keep_models);
    let kept = flelink_core::orphans::kept(home);
    let service = flelink_core::service::installed();
    if items.is_empty() && kept.is_empty() && !service {
        println!(
            "Nothing of FLE Link found on this computer (data folder {}).",
            home.display()
        );
        return Ok(0);
    }
    println!("This removes FLE Link from this computer:\n");
    if service {
        println!("  {:<32}{:>9}", "Start at login", "off");
    }
    if !kept.is_empty() {
        println!(
            "  {:<32}{:>9}",
            "Models still running",
            format!("{} stop", kept.len())
        );
    }
    for i in &items {
        let size = if i.kind == Kind::ProfileLines {
            "1 line".into()
        } else {
            human(i.bytes)
        };
        println!("  {:<32}{:>9}   {}", i.what, size, short(&i.path));
    }
    let total: u64 = items.iter().map(|i| i.bytes).sum();
    println!("\nFrees {}.", human(total));
    if keep_models {
        println!("The models stay in {}.", short(&home.join("models")));
    } else if home.join("models").exists() {
        println!("To keep the models for later: flelink uninstall --keep-models");
    }
    if cfg!(windows) {
        println!("A desktop app installed from the .msi or .exe is removed under Settings > Apps.");
    }
    if !yes {
        if !std::io::stdin().is_terminal() {
            eprintln!("\nNothing removed. Run it in a terminal, or add --yes.");
            return Ok(2);
        }
        print!("\nRemove it? [y/N] ");
        std::io::stdout().flush()?;
        let mut answer = String::new();
        std::io::stdin().lock().read_line(&mut answer)?;
        if !matches!(
            answer.trim().to_ascii_lowercase().as_str(),
            "y" | "yes" | "j" | "ja"
        ) {
            println!("Nothing removed.");
            return Ok(1);
        }
    }
    if service {
        let agent = flelink_api::agent::Agent::new(home);
        let mut config = flelink_api::settings::Config::load(&home.join("settings.json"));
        if let Err(e) = flelink_api::agent::set_always_on(home, &mut config, &agent, false, false) {
            eprintln!("  could not turn off the start at login: {e}");
        }
    }
    for (pid, _) in &kept {
        flelink_core::orphans::stop_kept(home, *pid);
    }
    #[cfg(windows)]
    if let Some(dir) = program_dir() {
        windows_path_entry(&dir);
    }
    let mut failed = 0;
    for i in &items {
        if let Err(e) = remove(i) {
            failed += 1;
            eprintln!("  could not remove {}: {e}", i.path.display());
        }
    }
    if failed > 0 {
        eprintln!("\n{failed} part(s) are still there (see above); remove them by hand.");
        return Ok(2);
    }
    println!(
        "\nDone: FLE Link is removed, {} freed. Thanks for trying it.",
        human(total)
    );
    if items.iter().any(|i| i.kind == Kind::ProfileLines) {
        println!("Terminals that are open still know the old PATH until you close them.");
    }
    Ok(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_marked_lines_leave_the_profile() {
        let t = "alias ll='ls -l'\n\n# FLE Link (added by its installer)\nexport PATH=\"/h/.local/bin:$PATH\"\nexport EDITOR=vi\n";
        assert_eq!(
            without_marked_lines(t).unwrap(),
            "alias ll='ls -l'\nexport EDITOR=vi\n"
        );
        assert!(without_marked_lines("export PATH=\"/h/.local/bin:$PATH\"\n").is_none());
    }

    #[test]
    fn a_folder_is_only_data_when_it_looks_like_ours() {
        let d = std::env::temp_dir().join(format!("flelink-uninstall-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        assert!(!looks_like_data(&d, None), "an empty folder is not ours");
        std::fs::create_dir_all(d.join("models")).unwrap();
        assert!(looks_like_data(&d, None));
        assert!(!looks_like_data(&d, Some(&d)), "never the home folder");
        assert!(!looks_like_data(Path::new("/"), None));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn keep_models_keeps_them() {
        let d = std::env::temp_dir().join(format!("flelink-uninstall-k-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(d.join("models/a")).unwrap();
        std::fs::create_dir_all(d.join("engines/x")).unwrap();
        std::fs::write(d.join("models/a/m.gguf"), vec![0u8; 3000]).unwrap();
        std::fs::write(d.join("engines/x/llama-server"), vec![0u8; 1000]).unwrap();
        std::fs::write(d.join("settings.json"), "{}").unwrap();
        let item = Item {
            what: "rest".into(),
            path: d.clone(),
            bytes: 0,
            kind: Kind::DataExcept(vec!["models".into()]),
        };
        remove(&item).unwrap();
        assert!(d.join("models/a/m.gguf").exists());
        assert!(!d.join("engines").exists() && !d.join("settings.json").exists());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn sizes_read_well() {
        assert_eq!(human(23_400_000_000), "23.4 GB");
        assert_eq!(human(5_300_000), "5 MB");
        assert_eq!(human(900), "900 B");
    }
}
