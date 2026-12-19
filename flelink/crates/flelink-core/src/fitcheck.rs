//! Does a model fit this machine, and how: whole on the GPU, with its experts in RAM, or not at all.
//!
//! A mixture-of-experts model (Qwen4-35B-A3B: 35B parameters, 3B active per token) does not need all of its weights on
//! the GPU. The engine keeps the routed experts in RAM (`-cmoe`, `-fit on`) and the dense part, the KV cache and the
//! compute buffers on the card. Judged by its file size alone such a model looks "too big" for a card it runs on well,
//! the mistake other runners made with Qwen4-35B-A3B. This check counts the expert bytes the GGUF header names (or the
//! recipe gives, before the download) and the KV cache for the chosen context.
//!
//! The numbers are an estimate, not a measurement: a recipe's measured `[requires]` always wins over it.
use crate::system::{gib, SysInfo};

const GIB: u64 = 1 << 30;
/// Compute buffers and the engine's own allocations on the GPU besides the weights and the KV cache.
pub const BUFFERS: u64 = GIB;
/// What the system and other programs keep of the RAM when the experts live there.
pub const RAM_RESERVE: u64 = 4 * GIB;
/// KV cache bytes per token when the header is not known: the rule of thumb of the automatic plan (150 MB per 1k
/// tokens, a safe upper bound for small dense models).
pub const KV_PER_TOKEN_UNKNOWN: f64 = 150e6 / 1024.0;
/// The context the check assumes when a recipe sets none: the most the automatic plan gives.
pub const DEFAULT_CTX: u32 = 32768;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    /// weights, KV cache and buffers fit the memory the GPU may use
    Whole,
    /// only the dense part, the KV cache and the buffers fit the GPU; the routed experts stay in RAM
    ExpertsInRam,
    /// neither
    No,
}

impl Verdict {
    pub fn label(self) -> &'static str {
        match self {
            Verdict::Whole => "fits whole",
            Verdict::ExpertsInRam => "fits with the experts in RAM",
            Verdict::No => "does not fit the GPU",
        }
    }

    /// The three-step fit of the lists. Experts in RAM run (slower than whole on the GPU), so they fit.
    pub fn fit(self) -> crate::catalog::Fit {
        match self {
            Verdict::Whole | Verdict::ExpertsInRam => crate::catalog::Fit::Fits,
            Verdict::No => crate::catalog::Fit::TooBig,
        }
    }
}

/// What the check needs to know about a model.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Shape {
    /// bytes of all weights
    pub total: u64,
    /// bytes of the routed expert tensors; 0 for a dense model
    pub experts: u64,
    /// KV cache bytes per token for the cache types of the start; 0 when not known
    pub kv_per_token: f64,
}

impl Shape {
    /// From a model's header (no weights are read). `type_k`/`type_v`: the KV cache types of the start (`f16`, `q8_0`).
    pub fn from_gguf(m: &crate::gguf::Model, type_k: &str, type_v: &str) -> Shape {
        Shape {
            total: m.size,
            experts: if m.is_moe() { m.expert_bytes } else { 0 },
            kv_per_token: m.kv_bytes_per_token(type_k, type_v),
        }
    }

    pub fn is_moe(&self) -> bool {
        self.experts > 0
    }

    /// KV cache bytes for `ctx` tokens.
    pub fn kv_bytes(&self, ctx: u32) -> u64 {
        let per = if self.kv_per_token > 0.0 {
            self.kv_per_token
        } else {
            KV_PER_TOKEN_UNKNOWN
        };
        (per * f64::from(ctx)) as u64
    }
}

/// The answer with the numbers behind it.
#[derive(Debug, Clone, PartialEq)]
pub struct FitCheck {
    pub verdict: Verdict,
    pub ctx: u32,
    /// KV cache for `ctx`
    pub kv: u64,
    /// on the GPU: everything (whole), or the dense part with KV cache and buffers
    pub whole_need: u64,
    pub dense_need: u64,
    /// RAM the experts take with the reserve for the system (0 for a dense model)
    pub ram_need: u64,
    pub gpu_have: u64,
    pub ram_have: u64,
    pub experts: u64,
    /// the GPU has memory of its own (NVIDIA, AMD): only then can the experts sit in RAM next to it
    pub discrete: bool,
    /// no GPU at all (or CUDA_VISIBLE_DEVICES hides them): the model runs on the CPU from RAM
    pub no_gpu: bool,
}

impl FitCheck {
    /// One sentence with the numbers, for the terminal and the start log.
    pub fn line(&self) -> String {
        match self.verdict {
            Verdict::Whole if self.no_gpu => format!(
                "Fits in RAM: {} with the KV cache for {} tokens, {} usable (no GPU here, so it runs on the CPU).",
                gib(self.whole_need),
                self.ctx,
                gib(self.gpu_have)
            ),
            Verdict::No if self.no_gpu => format!(
                "Does not fit in RAM: needs {} with the KV cache for {} tokens, {} usable (no GPU here); a smaller context or quant helps.",
                gib(self.whole_need),
                self.ctx,
                gib(self.gpu_have)
            ),
            Verdict::Whole => format!(
                "Fits whole on the GPU: {} with the KV cache for {} tokens, {} usable.",
                gib(self.whole_need),
                self.ctx,
                gib(self.gpu_have)
            ),
            Verdict::ExpertsInRam => format!(
                "Fits with the experts in RAM: {} on the GPU (dense part, KV cache for {} tokens; {} usable) and {} of experts in RAM ({} there). Slower than whole on the GPU, which would need {}.",
                gib(self.dense_need),
                self.ctx,
                gib(self.gpu_have),
                gib(self.experts),
                gib(self.ram_have),
                gib(self.whole_need)
            ),
            Verdict::No if self.experts > 0 && self.discrete => format!(
                "Does not fit the GPU: whole it needs {} there ({} usable); with the experts in RAM {} on the GPU and {} of RAM ({} there). The engine can still run the rest on the CPU, much slower; a smaller context or quant helps.",
                gib(self.whole_need),
                gib(self.gpu_have),
                gib(self.dense_need),
                gib(self.ram_need),
                gib(self.ram_have)
            ),
            Verdict::No => format!(
                "Does not fit the GPU whole: needs {} with the KV cache for {} tokens, {} usable. The engine can still run the layers that do not fit on the CPU, much slower; a smaller context or quant helps.",
                gib(self.whole_need),
                self.ctx,
                gib(self.gpu_have)
            ),
        }
    }
}

/// Fit of a model of `shape` with `ctx` tokens of context on this machine.
pub fn check(shape: &Shape, ctx: u32, s: &SysInfo) -> FitCheck {
    let kv = shape.kv_bytes(ctx);
    // a card with memory of its own; on a Mac the GPU shares the RAM, so "experts in RAM" frees nothing
    // an NVIDIA card has memory of its own; an integrated GPU (Apple, Intel, AMD APU) shares the RAM, so "experts in
    // RAM" frees nothing there
    let discrete = s.gpu_usable_bytes > 0 && s.gpus.iter().any(|g| g.vendor == "nvidia");
    // what the model may use: the GPU's memory, or without a GPU half the RAM (the rule of `catalog::fit_size`)
    let gpu_have = if s.gpu_usable_bytes > 0 {
        s.gpu_usable_bytes
    } else {
        s.ram_bytes / 2
    };
    let whole_need = shape.total + kv + BUFFERS;
    let dense_need = shape.total.saturating_sub(shape.experts) + kv + BUFFERS;
    let ram_need = if shape.experts > 0 {
        shape.experts + RAM_RESERVE
    } else {
        0
    };
    let verdict = if whole_need <= gpu_have {
        Verdict::Whole
    } else if discrete && shape.experts > 0 && dense_need <= gpu_have && ram_need <= s.ram_bytes {
        Verdict::ExpertsInRam
    } else {
        Verdict::No
    };
    FitCheck {
        verdict,
        ctx,
        kv,
        whole_need,
        dense_need,
        ram_need,
        gpu_have,
        ram_have: s.ram_bytes,
        experts: shape.experts,
        discrete,
        no_gpu: s.gpu_usable_bytes == 0,
    }
}

/// What the start adds to the fit line when the card is busy right now. The check itself (and every list: `flelink models`,
/// `flelink recipes`, the Studio's cards) judges by the card's TOTAL memory (`SysInfo::gpu_usable_bytes`), so that the list
/// does not flip with whatever else uses the GPU at the moment. Only a start, which needs the memory now, looks at what is
/// free: `gpu` is the card the check went by (its index, total and used memory in bytes). None when the model has room
/// there now, or when the check said it does not fit the card at all (then the line says so already).
pub fn busy_hint(c: &FitCheck, gpu: i64, total: u64, used: u64) -> Option<String> {
    if c.no_gpu || !c.discrete {
        return None;
    }
    let need = match c.verdict {
        Verdict::Whole => c.whole_need,
        Verdict::ExpertsInRam => c.dense_need,
        Verdict::No => return None,
    };
    let free = total.saturating_sub(used);
    if need <= free {
        return None;
    }
    Some(format!(
        "Fits GPU {gpu} ({} in all), but not right now: it needs {} there and only {} are free ({} in use by other programs). It fits once {} more are free on GPU {gpu}.",
        gib(total),
        gib(need),
        gib(free),
        gib(used),
        gib(need - free)
    ))
}

/// The KV cache types a start asks for (`-ctk`/`--cache-type-k`, `-ctv`/`--cache-type-v`; the last value wins),
/// `f16` when it names none (llama.cpp's default).
pub fn cache_types(args: &[String]) -> (String, String) {
    let last = |names: &[&str]| {
        let mut v = None;
        for (i, a) in args.iter().enumerate() {
            if let Some((k, val)) = a.split_once('=') {
                if names.contains(&k) {
                    v = Some(val.to_string());
                }
            } else if names.contains(&a.as_str()) {
                if let Some(n) = args.get(i + 1) {
                    v = Some(n.clone());
                }
            }
        }
        v.unwrap_or_else(|| "f16".into())
    };
    (
        last(&["-ctk", "--cache-type-k"]),
        last(&["-ctv", "--cache-type-v"]),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::system::Gpu;

    fn pc(gpu_gib: u64, ram_gib: u64) -> SysInfo {
        SysInfo {
            os: "linux".into(),
            arch: "x64".into(),
            cpu: "x".into(),
            cores: 16,
            ram_bytes: ram_gib << 30,
            disk_free_bytes: 500 << 30,
            avx2: true,
            gpus: vec![Gpu {
                vendor: "nvidia".into(),
                name: "RTX".into(),
                vram_bytes: Some(gpu_gib << 30),
            }],
            gpu_usable_bytes: gpu_gib << 30,
        }
    }

    /// A 35B-A3B quant of about 21 GiB with 18 GiB of routed experts and Qwen-like KV (10 full-attention layers).
    fn a3b() -> Shape {
        Shape {
            total: 21 << 30,
            experts: 18 << 30,
            kv_per_token: 20_480.0,
        }
    }

    #[test]
    fn without_a_gpu_the_line_speaks_of_ram_not_of_a_gpu() {
        // 13 Dec 2026: with CUDA_VISIBLE_DEVICES empty the start said "Fits whole on the GPU" on a CPU run
        let mut s = pc(0, 120);
        s.gpus.clear();
        let small = Shape {
            total: 1 << 30,
            experts: 0,
            kv_per_token: 32_768.0,
        };
        let c = check(&small, 32768, &s);
        assert_eq!(c.verdict, Verdict::Whole);
        let line = c.line();
        assert!(
            line.starts_with("Fits in RAM") && !line.contains("GPU:"),
            "{line}"
        );
        let big = Shape {
            total: 90 << 30,
            experts: 0,
            kv_per_token: 32_768.0,
        };
        assert!(check(&big, 32768, &s)
            .line()
            .starts_with("Does not fit in RAM"));
    }

    #[test]
    fn an_a3b_model_is_not_too_big_for_a_16_gb_card() {
        let c = check(&a3b(), 32768, &pc(16, 64));
        assert_eq!(c.verdict, Verdict::ExpertsInRam);
        assert_eq!(c.verdict.fit(), crate::catalog::Fit::Fits);
        let line = c.line();
        assert!(line.contains("experts in RAM"), "{line}");
        assert!(line.contains("18.0 GiB of experts"), "{line}");
    }

    #[test]
    fn tess_for_24_and_16_gb_matches_how_it_was_measured() {
        // header of Tess-Qwen4-35B-A3B-24GB-16GB.gguf (`flelink inspect --json`, Titan, 13 Dec 2026) plus its MTP head;
        // the recipe measured it whole on a 24 GB card (server peak 23.7 GB at 64k) and with the experts in RAM on the
        // 16 GB RTX PRO 2000 (40k)
        let tess = Shape {
            total: 21_024_985_248 + 2_006_806_272,
            experts: 17_540_579_328,
            kv_per_token: 20_480.0,
        };
        let mut s = pc(16, 120);
        s.gpu_usable_bytes = 24_564 << 20;
        let c = check(&tess, 65536, &s);
        assert_eq!(c.verdict, Verdict::Whole, "{}", c.line());
        s.gpu_usable_bytes = 15 << 30;
        let c = check(&tess, 40960, &s);
        assert_eq!(c.verdict, Verdict::ExpertsInRam, "{}", c.line());
    }

    #[test]
    fn the_verdict_goes_by_the_total_memory_and_a_busy_card_only_adds_a_hint() {
        // the list must not flip when another program holds 14 GiB of the card: the check takes the total only
        let s = pc(24, 64);
        let c = check(&a3b(), 32768, &s);
        assert_eq!(c.verdict, Verdict::Whole, "{}", c.line());
        // idle card: no hint
        assert_eq!(busy_hint(&c, 0, 24 << 30, 0), None);
        // 14 GiB in use: still "fits" for the list, the start says what has to be freed
        let h = busy_hint(&c, 0, 24 << 30, 14 << 30).unwrap();
        assert!(
            h.contains("GPU 0") && h.contains("14.0 GiB in use") && h.contains("not right now"),
            "{h}"
        );
        // whole needs 21 + 0.6 (KV) + 1 = about 22.6 GiB; 10 GiB free: 12.6 GiB more
        assert!(h.contains("more are free"), "{h}");
        // the same check object is untouched by the load
        assert_eq!(check(&a3b(), 32768, &s).verdict, Verdict::Whole);
    }

    #[test]
    fn a_busy_card_with_experts_in_ram_counts_the_dense_part() {
        let s = pc(16, 64);
        let c = check(&a3b(), 32768, &s);
        assert_eq!(c.verdict, Verdict::ExpertsInRam);
        // dense part about 3 + 0.6 + 1 GiB: 8 GiB free is enough, 3 GiB free is not
        assert_eq!(busy_hint(&c, 1, 16 << 30, 8 << 30), None);
        assert!(busy_hint(&c, 1, 16 << 30, 13 << 30)
            .unwrap()
            .contains("GPU 1"));
    }

    #[test]
    fn no_hint_without_a_fit_or_without_a_discrete_gpu() {
        let no = check(&a3b(), 32768, &pc(8, 8));
        assert_eq!(no.verdict, Verdict::No);
        assert_eq!(busy_hint(&no, 0, 8 << 30, 7 << 30), None);
        let mut cpu = pc(0, 120);
        cpu.gpus.clear();
        let c = check(&a3b(), 32768, &cpu);
        assert_eq!(busy_hint(&c, 0, 0, 0), None);
    }

    #[test]
    fn the_same_model_fits_whole_on_a_32_gb_card() {
        assert_eq!(check(&a3b(), 65536, &pc(32, 64)).verdict, Verdict::Whole);
    }

    #[test]
    fn experts_in_ram_need_the_ram() {
        // 18 GiB of experts plus the reserve do not fit 16 GiB of RAM
        let c = check(&a3b(), 32768, &pc(16, 16));
        assert_eq!(c.verdict, Verdict::No);
        assert!(c.line().contains("with the experts in RAM"), "{}", c.line());
    }

    #[test]
    fn a_dense_model_of_the_same_size_does_not_fit_16_gb() {
        let dense = Shape {
            experts: 0,
            ..a3b()
        };
        let c = check(&dense, 32768, &pc(16, 64));
        assert_eq!(c.verdict, Verdict::No);
        assert!(!c.line().contains("experts"), "{}", c.line());
    }

    #[test]
    fn the_context_counts() {
        // 1M tokens of KV at 20 KiB each is 20 GiB: no longer whole on 32 GB, the experts go to RAM
        assert_eq!(
            check(&a3b(), 1 << 20, &pc(32, 64)).verdict,
            Verdict::ExpertsInRam
        );
    }

    #[test]
    fn a_mac_has_no_separate_ram_for_the_experts() {
        let mut s = pc(16, 24);
        s.gpus[0].vendor = "apple".into();
        assert_eq!(check(&a3b(), 32768, &s).verdict, Verdict::No);
    }

    #[test]
    fn unknown_kv_uses_the_rule_of_thumb() {
        let s = Shape {
            total: 1 << 30,
            experts: 0,
            kv_per_token: 0.0,
        };
        assert_eq!(s.kv_bytes(1024), 150_000_000);
    }

    #[test]
    fn cache_types_take_the_last_value_and_default_to_f16() {
        let a = |s: &str| s.split(' ').map(String::from).collect::<Vec<_>>();
        assert_eq!(cache_types(&a("-m x")), ("f16".into(), "f16".into()));
        assert_eq!(
            cache_types(&a("-ctk q8_0 -ctv q8_0 --cache-type-k=f16")),
            ("f16".into(), "q8_0".into())
        );
    }
}
