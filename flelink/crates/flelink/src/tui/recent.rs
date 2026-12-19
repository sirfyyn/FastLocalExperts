//! The models this window started, newest first, in `<data>/recent.json`: the recipe id, when, and the speed of the last
//! reply measured here (your own number, not the recipe author's). The Start screen lists them first; Enter starts one
//! as last time.
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

/// How many models the list keeps.
const KEEP: usize = 5;

#[derive(Clone, Debug, PartialEq)]
pub struct Used {
    pub id: String,
    /// seconds since 1970
    pub at: u64,
    /// decode speed of the last reply measured here
    pub tok_s: Option<f64>,
}

fn file(home: &Path) -> PathBuf {
    home.join("recent.json")
}

fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

pub fn load(home: &Path) -> Vec<Used> {
    let Ok(t) = std::fs::read_to_string(file(home)) else {
        return vec![];
    };
    let Ok(v) = serde_json::from_str::<serde_json::Value>(&t) else {
        return vec![];
    };
    v.as_array()
        .map(|a| {
            a.iter()
                .filter_map(|e| {
                    Some(Used {
                        id: e["id"].as_str()?.to_string(),
                        at: e["at"].as_u64().unwrap_or(0),
                        tok_s: e["tok_s"].as_f64(),
                    })
                })
                .take(KEEP)
                .collect()
        })
        .unwrap_or_default()
}

fn save(home: &Path, list: &[Used]) {
    let v: Vec<serde_json::Value> = list
        .iter()
        .map(|u| serde_json::json!({"id": u.id, "at": u.at, "tok_s": u.tok_s}))
        .collect();
    if let Ok(t) = serde_json::to_string_pretty(&v) {
        let _ = std::fs::write(file(home), t);
    }
}

/// A start: the model moves to the front (its last speed stays until a new reply measures one).
pub fn started(home: &Path, id: &str) -> Vec<Used> {
    let mut list = load(home);
    let old = list.iter().position(|u| u.id == id).map(|i| list.remove(i));
    list.insert(
        0,
        Used {
            id: id.to_string(),
            at: now(),
            tok_s: old.and_then(|u| u.tok_s),
        },
    );
    list.truncate(KEEP);
    save(home, &list);
    list
}

/// A reply finished: its decode speed becomes the model's number (only for a model in the list).
pub fn measured(home: &Path, id: &str, tok_s: f64) -> Vec<Used> {
    let mut list = load(home);
    if let Some(u) = list.iter_mut().find(|u| u.id == id) {
        u.tok_s = Some(tok_s);
        save(home, &list);
    }
    list
}

/// "today", "yesterday", "3 days ago", …
pub fn ago(at: u64) -> String {
    let days = now().saturating_sub(at) / 86_400;
    match days {
        0 => "today".into(),
        1 => "yesterday".into(),
        d => format!("{d} days ago"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_last_started_comes_first_and_keeps_its_own_speed() {
        let home = std::env::temp_dir().join(format!("flelink-recent-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&home);
        std::fs::create_dir_all(&home).unwrap();
        assert!(load(&home).is_empty());
        started(&home, "tess");
        measured(&home, "tess", 238.4);
        measured(&home, "not-started", 1.0); // only models in the list get a number
        started(&home, "kate");
        let l = started(&home, "tess");
        assert_eq!(
            l.iter().map(|u| u.id.as_str()).collect::<Vec<_>>(),
            ["tess", "kate"]
        );
        assert_eq!(l[0].tok_s, Some(238.4));
        assert_eq!(l[1].tok_s, None);
        for i in 0..8 {
            started(&home, &format!("m{i}"));
        }
        assert_eq!(load(&home).len(), KEEP);
        assert_eq!(ago(now()), "today");
        assert_eq!(ago(now() - 86_400 * 3), "3 days ago");
        let _ = std::fs::remove_dir_all(&home);
    }
}
