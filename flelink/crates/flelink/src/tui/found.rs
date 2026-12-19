//! Models that are not built in: the ones already in the models folder (a row each in the model table) and the ones a
//! search on Hugging Face finds (turned into a recipe for the quantisation that fits).
use flelink_core::catalog;
use std::path::{Path, PathBuf};

/// 12345 -> "12k", 3400000 -> "3.4M"
pub fn compact(n: u64) -> String {
    if n >= 1_000_000 {
        format!("{:.1}M", n as f64 / 1e6)
    } else if n >= 1_000 {
        format!("{}k", n / 1_000)
    } else {
        n.to_string()
    }
}

/// The quantisation to load from a found repo: Q4_K_M when it fits (at most 95 % of the memory), otherwise the largest
/// model file group that does. Groups are what `hf::gguf_groups` returns; only plain model files count.
pub fn pick_group(groups: &[serde_json::Value], ram: u64) -> Option<&serde_json::Value> {
    let limit = ram / 100 * 95;
    let fits = |g: &&serde_json::Value| {
        g["kind"] == "model" && g["size"].as_u64().is_some_and(|s| s > 0 && s <= limit)
    };
    groups
        .iter()
        .filter(fits)
        .find(|g| {
            g["name"]
                .as_str()
                .is_some_and(|n| n.eq_ignore_ascii_case("Q4_K_M"))
        })
        .or_else(|| {
            groups
                .iter()
                .filter(fits)
                .max_by_key(|g| g["size"].as_u64().unwrap_or(0))
        })
}

/// The models in the models folder that are neither catalog models nor built-in recipes: downloaded in the Studio
/// (`<models>/<owner>/<name>/…`) or by a search here (`<models>/<owner>__<name>/…`). Each becomes a recipe row; the start
/// finds the files where they are (flow: `locate::adopt`), nothing is downloaded.
pub fn on_disk(
    home: &Path,
    models: &[catalog::Model],
    rezepte: &[flelink_core::recipe::Recipe],
) -> Vec<flelink_core::recipe::Recipe> {
    let root = home.join("models");
    let lib = flelink_api::library::Library::new(home);
    let mut out: Vec<flelink_core::recipe::Recipe> = vec![];
    for m in lib.scan(&root) {
        if m["complete"] != true || !m["catalog_id"].is_null() || m["kind"] != "model" {
            continue;
        }
        let folder = PathBuf::from(m["folder"].as_str().unwrap_or(""));
        let Ok(rel) = folder.strip_prefix(&root) else {
            continue; // a file added from somewhere else: the Studio starts those
        };
        let parts: Vec<String> = rel
            .components()
            .map(|c| c.as_os_str().to_string_lossy().to_string())
            .collect();
        let repo = match parts.as_slice() {
            [one] => match one.split_once("__") {
                Some((o, n)) => format!("{o}/{n}"),
                None => continue,
            },
            [owner, name] => format!("{owner}/{name}"),
            _ => continue,
        };
        let files: Vec<String> = m["parts"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|p| p["name"].as_str().map(String::from))
            .collect();
        if files.is_empty()
            || models
                .iter()
                .any(|c| c.repo == repo && files.contains(&c.file.to_string()))
            || rezepte
                .iter()
                .any(|r| r.model.repo == repo && r.model.files.iter().any(|f| files.contains(f)))
        {
            continue;
        }
        let size = m["size"].as_u64().unwrap_or(0);
        let Ok(mut r) =
            flelink_core::recipe::Recipe::parse(&recipe_toml(&repo, &files, size), "library")
        else {
            continue;
        };
        if out.iter().any(|x| x.id == r.id) {
            r.id = format!("{}-{}", r.id, out.len());
        }
        r.title = format!("{} ({repo})", m["name"].as_str().unwrap_or(&repo));
        r.note = format!("On this machine: {}", m["path"].as_str().unwrap_or(""));
        out.push(r);
    }
    out
}

/// A recipe for a found repo: the files of one quantisation, the default engine choice, nothing else.
pub fn recipe_toml(repo: &str, files: &[String], size: u64) -> String {
    let id: String = repo
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '.' || c == '_' || c == '-' {
                c
            } else {
                '-'
            }
        })
        .collect();
    let list = files
        .iter()
        .map(|f| format!("\"{f}\""))
        .collect::<Vec<_>>()
        .join(", ");
    format!(
        "id = \"hf-{id}\"\ntitle = \"{repo}\"\n[model]\nrepo = \"{repo}\"\nfiles = [{list}]\nsize = {size}\n[engine]\nprefer = [\"fle\", \"upstream\"]\n"
    )
}

#[cfg(test)]
mod search_tests {
    use super::*;
    use serde_json::json;

    fn g(name: &str, size: u64, kind: &str) -> serde_json::Value {
        json!({"name": name, "size": size, "kind": kind, "files": [{"path": format!("{name}.gguf")}]})
    }

    #[test]
    fn q4_k_m_is_taken_when_it_fits_else_the_largest_that_does() {
        let gb = 1u64 << 30;
        let groups = vec![
            g("Q8_0", 20 * gb, "model"),
            g("Q4_K_M", 12 * gb, "model"),
            g("Q2_K", 6 * gb, "model"),
            g("mmproj-f16", gb, "mmproj"),
        ];
        assert_eq!(pick_group(&groups, 32 * gb).unwrap()["name"], "Q4_K_M");
        // 16 GB of memory: Q4_K_M (12 GB) still fits within 95 %
        assert_eq!(pick_group(&groups, 16 * gb).unwrap()["name"], "Q4_K_M");
        // 10 GB: only Q2_K fits
        assert_eq!(pick_group(&groups, 10 * gb).unwrap()["name"], "Q2_K");
        // 4 GB: nothing fits (the mmproj file is not a model)
        assert!(pick_group(&groups, 4 * gb).is_none());
    }

    #[test]
    fn a_found_repo_becomes_a_valid_recipe() {
        let t = recipe_toml(
            "owner/My Model-GGUF",
            &[
                "Q4/a-00001-of-00002.gguf".into(),
                "Q4/a-00002-of-00002.gguf".into(),
            ],
            123,
        );
        let r = flelink_core::recipe::Recipe::parse(&t, "test");
        assert!(r.is_err(), "a repo name with a space is not a valid repo");
        let t = recipe_toml(
            "owner/My-Model-GGUF",
            &[
                "Q4/a-00001-of-00002.gguf".into(),
                "Q4/a-00002-of-00002.gguf".into(),
            ],
            123,
        );
        let r = flelink_core::recipe::Recipe::parse(&t, "test").unwrap();
        assert_eq!(r.id, "hf-owner-My-Model-GGUF");
        assert_eq!(r.model.files.len(), 2);
    }

    #[test]
    fn download_counts_are_short() {
        assert_eq!(compact(950), "950");
        assert_eq!(compact(12_400), "12k");
        assert_eq!(compact(3_400_000), "3.4M");
    }
}
