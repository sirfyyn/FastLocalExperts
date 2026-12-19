//! Which recipe the terminal suggests first, and the measured speed it shows: the same rule as the web page
//! (`web/studio/js/pick.js`: `recommended`, `speedFor`, `cardSize`, `smallest`), so both name the same model.
//!
//! The fit is the web page's too (`recipe_fit` in flelink-api's server): a recipe with `[requires]` is judged by what it
//! was measured with (`Recipe::fit`), every other one by the Studio's size rule (`flelink_api::catalog::fit`).
use flelink_core::recipe::{Measured, Recipe};
use flelink_core::system::SysInfo;
use serde_json::Value;
use std::path::Path;

/// Downloads of 60 GB and more (the big mixture-of-experts models with experts in RAM) are never the first suggestion.
const FIRST_DOWNLOAD_MAX: f64 = 60e9;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    Good,
    Tight,
    TooBig,
    /// a recipe without a size: nothing to judge
    Unknown,
}

impl Verdict {
    fn from_api(v: &Value) -> Verdict {
        match v.as_str() {
            Some("good") => Verdict::Good,
            Some("tight") => Verdict::Tight,
            Some("too_big") => Verdict::TooBig,
            _ => Verdict::Unknown,
        }
    }
}

/// A recipe's fit on this machine, as the web page gets it from `/api/recipes`.
#[derive(Debug, Clone)]
pub struct FitInfo {
    pub verdict: Verdict,
    /// judged by the recipe's `[requires]` (the web page's `fit.kind == "recipe"`)
    pub by_recipe: bool,
    pub vram_gib: f64,
    pub ram_gib: f64,
    /// what the size rule says when it does not simply fit (empty otherwise)
    pub advice: String,
}

/// `recipe_fit` of the server, with the machine given (core `SysInfo` and the API's system JSON of the same machine).
pub fn fit_of(r: &Recipe, models: &Path, sys: &SysInfo, sysj: &Value) -> FitInfo {
    if r.requires.ram_gib.is_some() || r.requires.vram_gib.is_some() {
        use flelink_core::catalog::Fit;
        let verdict = match r.fit(models, sys) {
            Fit::Fits => Verdict::Good,
            Fit::Tight => Verdict::Tight,
            Fit::TooBig => Verdict::TooBig,
        };
        return FitInfo {
            verdict,
            by_recipe: true,
            vram_gib: r.requires.vram_gib.unwrap_or(0) as f64,
            ram_gib: r.requires.ram_gib.unwrap_or(0) as f64,
            advice: String::new(),
        };
    }
    if r.model.size == 0 {
        return FitInfo {
            verdict: Verdict::Unknown,
            by_recipe: false,
            vram_gib: 0.0,
            ram_gib: 0.0,
            advice: String::new(),
        };
    }
    let f = flelink_api::catalog::fit(r.model.size as i64, sysj);
    FitInfo {
        verdict: Verdict::from_api(&f["verdict"]),
        by_recipe: false,
        vram_gib: 0.0,
        ram_gib: 0.0,
        advice: f["advice"].as_str().unwrap_or("").to_string(),
    }
}

/// The index of the recipe to suggest first (`recommended` in pick.js). Among the recipes measured with `[requires]`
/// that fit well and download less than 60 GB, the highest GPU requirement wins, then the higher RAM requirement, then
/// the bigger file; without one, the smallest model that fits. Ties keep the list order, as JavaScript's stable sort.
/// A recipe offered on request only (`on_request`, Tess v2's 16 GB quality recipe) is never the suggestion; it stays in
/// the list with its own verdict, which its `[requires] ram_gib` decides.
pub fn recommended(items: &[(&Recipe, &FitInfo)]) -> Option<usize> {
    let fits: Vec<usize> = (0..items.len())
        .filter(|&i| items[i].1.verdict == Verdict::Good && !items[i].0.on_request)
        .collect();
    let mut measured: Vec<usize> = fits
        .iter()
        .copied()
        .filter(|&i| items[i].1.by_recipe && (items[i].0.model.size as f64) < FIRST_DOWNLOAD_MAX)
        .collect();
    if !measured.is_empty() {
        measured.sort_by(|&a, &b| {
            let (fa, fb) = (items[a].1, items[b].1);
            fb.vram_gib
                .total_cmp(&fa.vram_gib)
                .then(fb.ram_gib.total_cmp(&fa.ram_gib))
                .then(items[b].0.model.size.cmp(&items[a].0.model.size))
        });
        return measured.first().copied();
    }
    smallest_of(items, &fits)
}

/// The smallest model that fits, to try FLE Link with a quick download (`smallest` in pick.js); None when it is the
/// recommended one anyway.
pub fn smallest(items: &[(&Recipe, &FitInfo)], besides: Option<usize>) -> Option<usize> {
    let fits: Vec<usize> = (0..items.len())
        .filter(|&i| items[i].1.verdict == Verdict::Good)
        .collect();
    smallest_of(items, &fits).filter(|&s| Some(s) != besides)
}

fn smallest_of(items: &[(&Recipe, &FitInfo)], fits: &[usize]) -> Option<usize> {
    let mut v = fits.to_vec();
    v.sort_by_key(|&i| items[i].0.model.size);
    v.first().copied()
}

/// The measured speed to show for a recipe on this machine (`speedFor`): the entry whose GPU range holds the largest
/// NVIDIA card and whose RAM minimum the machine has, the fastest if several do, with `true`. Otherwise the fastest
/// entry with `false`, so the screen names the card size it was measured on instead of promising it here.
pub fn speed_for(r: &Recipe, sysj: &Value) -> Option<(Measured, bool)> {
    if r.measured.is_empty() {
        return None;
    }
    let gib = |b: f64| b / (1u64 << 30) as f64;
    let gpu = sysj["gpus"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|g| g["vendor"] == "nvidia")
        .map(|g| gib(g["memory_total"].as_f64().unwrap_or(0.0)))
        .fold(0.0f64, f64::max);
    let ram = gib(sysj["memory"]["total"].as_f64().unwrap_or(0.0));
    let holds = |m: &&Measured| {
        gpu > 0.0
            && gpu >= m.gpu_gib
            && (m.gpu_gib_max == 0.0 || gpu < m.gpu_gib_max)
            && ram >= m.ram_gib
    };
    let fastest = |xs: Vec<&Measured>| {
        let mut xs = xs;
        xs.sort_by(|a, b| b.tok_s.total_cmp(&a.tok_s));
        xs.first().map(|m| (*m).clone())
    };
    let here: Vec<&Measured> = r.measured.iter().filter(holds).collect();
    if here.is_empty() {
        fastest(r.measured.iter().collect()).map(|m| (m, false))
    } else {
        fastest(here).map(|m| (m, true))
    }
}

/// The card size an entry was measured on, as people name cards (`cardSize`): a closed range is the usual size above
/// its lower end (15–20 GiB: "16 GB"), an open one from 30 GiB the 32 GB card, any other open one "20+ GB".
pub fn card_size(m: &Measured) -> String {
    const SIZES: [f64; 8] = [8.0, 12.0, 16.0, 24.0, 32.0, 48.0, 80.0, 96.0];
    let lo = m.gpu_gib;
    let up = SIZES
        .iter()
        .copied()
        .find(|s| *s >= lo + 0.5)
        .unwrap_or(lo.round());
    if m.gpu_gib_max != 0.0 || lo >= 30.0 {
        format!("{up} GB")
    } else {
        format!("{}+ GB", lo.round())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use flelink_core::system::Gpu;
    use serde_json::json;

    const GIB: u64 = 1 << 30;

    /// A machine with 128 GB RAM and one NVIDIA card of `vram` GiB (none for 0), as core and as the API see it.
    fn machine(vram: u64) -> (SysInfo, Value) {
        machine_with(vram, 128)
    }

    /// The same with `ram` GiB of RAM.
    fn machine_with(vram: u64, ram: u64) -> (SysInfo, Value) {
        let gpus = if vram > 0 {
            vec![Gpu {
                vendor: "nvidia".into(),
                name: "Test GPU".into(),
                vram_bytes: Some(vram * GIB),
            }]
        } else {
            vec![]
        };
        let sys = SysInfo {
            os: "linux".into(),
            arch: "x64".into(),
            cpu: "test".into(),
            cores: 16,
            ram_bytes: ram * GIB,
            disk_free_bytes: 0,
            avx2: true,
            gpus,
            gpu_usable_bytes: vram * GIB,
        };
        let gj: Vec<Value> = if vram > 0 {
            vec![json!({"vendor": "nvidia", "name": "Test GPU", "memory_total": vram * GIB})]
        } else {
            vec![]
        };
        (sys, json!({"memory": {"total": ram * GIB}, "gpus": gj}))
    }

    fn pick_on(vram: u64) -> String {
        pick_on_with(vram, 128)
    }

    fn pick_on_with(vram: u64, ram: u64) -> String {
        let (sys, sysj) = machine_with(vram, ram);
        let models = std::env::temp_dir().join("flelink-pick-test-no-models");
        let all = flelink_core::recipe::builtin();
        let fits: Vec<FitInfo> = all
            .iter()
            .map(|r| fit_of(r, &models, &sys, &sysj))
            .collect();
        let items: Vec<(&Recipe, &FitInfo)> = all.iter().zip(fits.iter()).collect();
        let i = recommended(&items).expect("something fits");
        all[i].id.clone()
    }

    /// Tess v2 on 16 GB: the recipe with everything on the card is the suggestion; the quality recipe
    /// (the 24 GB file, experts in RAM) is offered on request only, and only as fitting when the machine has the RAM its
    /// `[requires] ram_gib` names (a floor: pinned experts cannot be swapped out). The value is read from the recipe, so
    /// the test holds whatever the release measurement sets ({{RAM_16B_GIB}}).
    #[test]
    fn quality_on_16gb_only_on_request_and_only_with_enough_ram() {
        let all = flelink_core::recipe::builtin();
        let q = all
            .iter()
            .find(|r| r.id == "tess-35b-a3b-16gb-quality")
            .unwrap();
        assert!(q.on_request && q.requires.ram_is_minimum);
        let need = u64::from(
            q.requires
                .ram_gib
                .expect("the quality recipe names its RAM"),
        );
        let models = std::env::temp_dir().join("flelink-pick-test-no-models");
        let verdict = |ram: u64| {
            let (sys, sysj) = machine_with(16, ram);
            fit_of(q, &models, &sys, &sysj).verdict
        };
        // enough RAM: offered (fits), still not the suggestion, however much RAM there is
        for ram in [need, need * 2, 256] {
            assert_eq!(verdict(ram), Verdict::Good, "{ram} GiB");
            assert_eq!(
                pick_on_with(16, ram.max(need)),
                "tess-35b-a3b-16gb",
                "{ram} GiB"
            );
        }
        // less RAM than the recipe names is too little, not tight (90 % would be tight without the floor)
        assert_eq!(verdict(need * 9 / 10), Verdict::TooBig);
        assert_eq!(verdict(need / 2), Verdict::TooBig);
        // a larger card picks its own recipe, the quality one never
        assert_eq!(pick_on(24), "tess-35b-a3b-24gb");
        assert_eq!(pick_on(32), "tess-35b-a3b");
    }

    #[test]
    fn the_suggestion_matches_the_web_page_for_each_card_size() {
        assert_eq!(pick_on(32), "tess-35b-a3b");
        assert_eq!(pick_on(24), "tess-35b-a3b-24gb");
        // Tess v2 has its own 16 GB recipe
        assert_eq!(pick_on(16), "tess-35b-a3b-16gb");
        assert_eq!(pick_on(12), "kate-27b-dspine");
        // without an NVIDIA card no measured recipe fits: the smallest model, for a quick first try
        let (sys, sysj) = machine(0);
        let models = std::env::temp_dir().join("flelink-pick-test-no-models");
        let all = flelink_core::recipe::builtin();
        let fits: Vec<FitInfo> = all
            .iter()
            .map(|r| fit_of(r, &models, &sys, &sysj))
            .collect();
        let items: Vec<(&Recipe, &FitInfo)> = all.iter().zip(fits.iter()).collect();
        let i = recommended(&items).unwrap();
        let smallest_size = all
            .iter()
            .zip(fits.iter())
            .filter(|(_, f)| f.verdict == Verdict::Good)
            .map(|(r, _)| r.model.size)
            .min()
            .unwrap();
        assert_eq!(all[i].model.size, smallest_size);
        assert!(all[i].model.size < 5_000_000_000);
    }

    #[test]
    fn the_speed_is_the_one_measured_for_this_card() {
        let all = flelink_core::recipe::builtin();
        // Tess v2 carries its release measurement: on a 24 GB card the 24 GB recipe shows its own number, the 32 GB recipe the
        // number of the larger card it was measured on (marked as not for this card)
        let (_, on24) = machine(24);
        let get = |id: &str| all.iter().find(|r| r.id == id).unwrap();
        let (m24, here24) = speed_for(get("tess-35b-a3b-24gb"), &on24).unwrap();
        assert!(
            here24 && (m24.tok_s - 313.2).abs() < 0.05,
            "24 GB: {}",
            m24.tok_s
        );
        let (m32, here32) = speed_for(get("tess-35b-a3b"), &on24).unwrap();
        assert!(
            !here32 && (m32.tok_s - 297.5).abs() < 0.05,
            "32 GB: {}",
            m32.tok_s
        );
        // the ranges of Tess v1's 24/16 GB recipe (244 tok/s from 23 GiB, 76.1 on 16 GB), on a recipe of their own
        let mut tess = all
            .iter()
            .find(|r| r.id == "kate-27b-dspine")
            .unwrap()
            .clone();
        let at = |tok_s: f64, gpu_gib: f64, gpu_gib_max: f64| Measured {
            tok_s,
            gpu_gib,
            gpu_gib_max,
            ram_gib: 0.0,
            on: "Tess v1, 7 Dec 2026".into(),
        };
        tess.measured = vec![at(244.0, 23.0, 30.0), at(76.1, 15.0, 20.0)];
        let (m, here) = speed_for(&tess, &on24).unwrap();
        assert!(here);
        assert_eq!(m.tok_s, 244.0);
        assert_eq!(card_size(&m), "24 GB");
        let (_, on16) = machine(16);
        let (m, here) = speed_for(&tess, &on16).unwrap();
        assert!(here && m.tok_s == 76.1);
        assert_eq!(card_size(&m), "16 GB");
        // a 32 GB card is above both ranges: the fastest entry, not promised here
        let (_, on32) = machine(32);
        let (m, here) = speed_for(&tess, &on32).unwrap();
        assert!(!here && m.tok_s == 244.0);
        let open = Measured {
            tok_s: 1.0,
            gpu_gib: 30.0,
            gpu_gib_max: 0.0,
            ram_gib: 0.0,
            on: "x".into(),
        };
        assert_eq!(card_size(&open), "32 GB");
        let low = Measured {
            gpu_gib: 20.0,
            ..open
        };
        assert_eq!(card_size(&low), "20+ GB");
    }
}
