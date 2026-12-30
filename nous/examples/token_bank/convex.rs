//! The convex mixture: argument parsing, fit, tuning and dispatch.

use crate::*;

/// A convex mixture of proper distributions, scored only at the observed token.
///
/// # The read
///
/// Every component is a proper distribution over the alphabet:
///
/// ```text
/// p0(c)    = the frozen KN base
/// p_doc(c) = (n_doc(c) + alpha*p0(c)) / (n_doc + alpha)
/// p_tau(c) = (n_tau(c) + alpha*p0(c)) / (M_tau + alpha)      n_tau = sum exp(-(t-i)/tau)
/// p_n(c)   = (n_doc(c | context_n) + alpha*p0(c)) / (n_context + alpha)
/// p(c)     = sum_k w_k p_k(c),   w on the simplex
/// ```
///
/// The mixture is normalized by construction, so the score reads `p(y)` at the observed token only:
/// no candidate set, no normalizer over retained candidates, and no `tune_cache`. The weights are
/// the EM fixed point of the mixture likelihood on the tune half, initialized uniform.
///
/// # Why a mixture and not the log-linear gate
///
/// `p0 * exp(lambda*ln(p_cache/p0))` is `p0^(1-lambda) p_cache^lambda`, a geometric interpolation:
/// when the base predicts 0.9 and the cache 0.01 it *vetoes* the base, and a rare repeat with
/// `p0 = 1e-6` gains only `(p_cache/p0)^lambda`. The convex form is linear in the probabilities, so
/// the rare repeat gets its full mass and a sharp base prediction keeps its own.
///
/// # Complexity
///
/// Time `O(tokens * kn_order)` for the base walk plus `O(1)` expected for each cache; space is the
/// KN tables plus `MAX_EXPERTS` `f32` per sampled tune token.
pub(crate) fn convex(args: &[String]) -> Result<(), Box<dyn Error>> {
    let mut fit_path = String::new();
    let mut val_path = String::new();
    let mut tokenizer = String::new();
    let mut kn_order = 4usize;
    let mut kn_min_total = 1u32;
    let mut kn_deep_min_total = 12u32;
    let mut kn_cuts: Vec<(usize, u32)> = Vec::new();
    let mut kn_stride = 1usize;
    let mut kn_gain_pairs: Option<u64> = None;
    let mut kn_deep_rank = nous::token_kn::DeepRank::Gain;
    let mut kn_local = 0.0f64;
    let mut ablate = false;
    let mut mle_unigram = false;
    let mut oracle = false;
    let mut drop_experts: Vec<usize> = Vec::new();
    let mut decay = vec![64.0f64, 512.0];
    let mut orders: Vec<usize> = Vec::new();
    let mut extra: Vec<Vec<u8>> = Vec::new();
    let mut alpha = ALPHA;
    let mut attn_alpha = ATTN_ALPHA;
    let mut attn_power = ATTN_POWER;
    let mut attn_bandwidth = ATTN_BANDWIDTH;
    let mut attn_bits = ATTN_BITS;
    // A uniform dial stated on the command line beats the default spread, so an arm that says
    // `--attn-bandwidth 0.3` gets 0.3 on every expert instead of the first of a sweep.
    let mut attn_bandwidth_given = false;
    let mut attn_power_given = false;
    let mut sample = 4usize;
    let mut threads = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
    let mut iters = 32usize;
    let mut buckets = 1usize;
    let mut bucket_mode = 0u8;
    let mut phase_bits = 0u32;
    let mut phase_shift = 13usize;
    let mut phase_lags = 4usize;
    let mut phase_alpha = 0.0f64;
    let mut doc_discount = 0.0f64;
    let mut depth_experts = 0usize;
    let mut dump_path: Option<String> = None;
    let mut class_k = 0usize;
    let mut plan_k = 0usize;
    let mut plan_dims = 16usize;
    let mut plan_iters = 3usize;
    let mut plan_alpha = 1.0f64;
    let mut tape_order = 0usize;
    let mut tape_stop = 256usize;
    let mut tape_top = 8usize;
    let mut tape_min = 2u32;
    let mut tape_alpha = 0.5f64;
    let mut reverse = false;
    // One expert per occurrence of `--count-attn`. They share one lattice and one window profile
    // and differ only in the dials that reweight it, so a second expert costs a kernel pass.
    let mut count_attn = 0usize;
    let mut attn_bandwidths: Vec<f64> = Vec::new();
    let mut attn_powers: Vec<u32> = Vec::new();
    let mut token_gate_flag = false;
    let mut low_rank_flag = false;
    let mut low_probe = false;
    let mut low_ns = NsMode::Off;
    let mut tune_only = false;
    let mut long_head_flag = false;
    let mut long_candidates_n = 16usize;
    let mut low_d = 32usize;
    let mut low_iters = 2usize;
    let mut low_cells = 0usize;
    let mut low_budget = 55.0f64;
    let mut low_seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut soft_flag = false;
    let mut soft_probe = false;
    let mut count_softmax_flag = false;
    let mut rerank_probe_n = 0usize;
    let mut rerank_mass_n = 0usize;
    let mut rerank_fit_n = 0usize;
    let mut pool_probe_n = 0usize;
    let mut pool_tune_n = 512usize;
    let mut pool_ridge = 1.0f64;
    let mut pool_interact = false;
    let mut smooth_flag = false;
    let mut soft_d = 48usize;
    let mut soft_iters = 4usize;
    let mut soft_cells = 8_000_000usize;
    let mut soft_budget = 55.0f64;
    let mut soft_seed = 0x5EED_5EED_5EED_5EEDu64;
    let mut soft_seeds = 1usize;
    let mut soft_eps = 0.05f32;
    let mut soft_smooth = 1e-3f32;
    let mut soft_ds: Vec<usize> = Vec::new();
    let mut res_flag = false;
    let mut res_probe = false;
    let mut res_alpha = 1.0f64;
    let mut res_ridge = 1e-3f64;
    let mut res_n = 2000usize;
    let mut res_gammas: Vec<f32> = vec![0.0, 0.25, 0.5, 0.75, 1.0];
    let mut gate_iters = 100usize;
    let mut gate_lr = 0.02f64;
    let mut gate_l2 = 1e-4f64;
    let mut attn_copy = false;
    let mut turn_table = false;
    let mut corpus_span_flag = false;
    let mut corpus_relation = false;
    let mut class_dims = 32usize;
    let mut class_iters = 6usize;
    let mut stall: Option<(f64, f64, bool)> = None;
    let mut stall_fit = false;
    let mut mmap_tokens = false;
    let mut gen_prompt: Option<String> = None;
    let mut gen_tokens = 0usize;
    let mut gen_temp = 0.0f64;
    let mut gen_top_k = 0usize;
    let mut gen_seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut gen_show_top = 0usize;
    let mut gen_no_repeat = 0usize;
    let mut gen_attempts = 1usize;
    let mut gen_no_abstain = false;
    let mut gen_exact_base = false;
    let mut gen_exact_depth = 0usize;
    let mut gen_suffix = false;
    let mut gen_suffix_order = 16usize;
    let mut gen_suffix_floor = 6usize;
    let mut gen_suffix_min = 4u32;
    let mut gen_story = false;
    let mut gen_story_span = 400usize;
    let mut gen_story_alpha = 0.05f64;
    let mut gen_story_weight: Option<f64> = None;
    let mut gen_story_beta = 0.0f64;
    let mut gen_story_window = 16usize;
    let mut gen_story_slot = false;
    let mut gen_story_slot_depth = 1usize;
    let mut gen_story_stitch = false;
    let mut gen_story_gate_depth = 1usize;
    let mut gen_story_anchor = false;
    let mut gen_story_anchor_gap = 6usize;
    let mut gen_story_anchor_depth = 1usize;
    let mut gen_story_opener = 0usize;
    let mut gen_story_opener_chunks = false;
    let mut gen_story_clause = 0usize;
    let mut gen_story_lead = 1.0f64;
    let mut gen_story_content_depth: Option<usize> = None;
    let mut gen_story_run_cap = 0usize;
    let mut gen_story_content_gate = false;
    let mut gen_story_force_open = false;
    let mut gen_story_bag_force = false;
    let mut gen_story_kn = false;
    let mut gen_story_smooth = 0.0f64;
    let mut gen_prompt_weight = 0.0f64;
    let mut gen_prompt_file: Option<String> = None;
    let mut gen_out: Option<String> = None;
    let mut gen_local_match_weight = 0.0f64;
    let mut gen_retrieval_weight = 0.0f64;
    let mut gen_retrieval_k = 8usize;
    let mut gen_retrieval_buckets = 128usize;
    let mut gen_retrieval_position_weight = 0.0f64;
    let mut gen_retrieval_window = 2usize;
    let mut gen_block_role = false;
    let mut gen_retrieval_debug = false;
    let mut gen_retrieval_sparse = false;
    let mut gen_ledger = false;
    let mut gen_ledger_interval = 40usize;
    let mut session_path: Option<String> = None;
    let mut ttt = false;
    let mut selector = false;
    let mut it = args.iter().skip(2);
    while let Some(flag) = it.next() {
        let mut value = || it.next().ok_or_else(|| format!("{flag} needs a value"));
        match flag.as_str() {
            "--fit" => fit_path.clone_from(value()?),
            "--val" => val_path.clone_from(value()?),
            "--tokenizer" => tokenizer.clone_from(value()?),
            "--kn" => kn_order = value()?.parse()?,
            "--kn-min-total" => kn_min_total = value()?.parse()?,
            "--kn-deep-min-total" => kn_deep_min_total = value()?.parse()?,
            "--kn-cut" => {
                kn_cuts.clear();
                for part in value()?.split(',') {
                    let (depth, cut) = part
                        .split_once(':')
                        .ok_or("--kn-cut wants depth:cut pairs")?;
                    kn_cuts.push((depth.parse()?, cut.parse()?));
                }
            }
            "--kn-stride" => kn_stride = value()?.parse()?,
            "--kn-local" => kn_local = value()?.parse()?,
            "--kn-gain-pairs" => kn_gain_pairs = Some(value()?.parse()?),
            "--kn-deep-rank" => {
                kn_deep_rank = match value()?.as_str() {
                    "gain" => nous::token_kn::DeepRank::Gain,
                    "count" => nous::token_kn::DeepRank::Count,
                    _ => return Err("--kn-deep-rank wants gain or count".into()),
                }
            }
            "--ablate" => ablate = true,
            "--mle-unigram" => mle_unigram = true,
            "--oracle" => oracle = true,
            "--drop" => {
                drop_experts = value()?
                    .split(',')
                    .filter(|part| !part.is_empty())
                    .map(str::parse)
                    .collect::<Result<Vec<usize>, _>>()?;
            }
            "--decay" => {
                decay = value()?
                    .split(',')
                    .map(str::parse)
                    .collect::<Result<Vec<f64>, _>>()?;
            }
            "--alpha" => alpha = value()?.parse()?,
            "--orders" => {
                orders = value()?
                    .split(',')
                    .map(str::parse)
                    .collect::<Result<Vec<usize>, _>>()?;
            }
            "--patterns" => {
                extra = value()?
                    .split(';')
                    .map(|pattern| {
                        pattern
                            .split('+')
                            .map(str::parse)
                            .collect::<Result<Vec<u8>, _>>()
                    })
                    .collect::<Result<Vec<_>, _>>()?;
            }
            "--sample" => sample = value()?.parse()?,
            "--threads" => threads = value()?.parse()?,
            "--iters" => iters = value()?.parse()?,
            "--phase-bits" => phase_bits = value()?.parse()?,
            "--phase-shift" => phase_shift = value()?.parse()?,
            "--phase-lags" => phase_lags = value()?.parse()?,
            "--phase-alpha" => phase_alpha = value()?.parse()?,
            "--doc-discount" => doc_discount = value()?.parse()?,
            "--depth-experts" => depth_experts = value()?.parse()?,
            "--dump" => dump_path = Some(value()?.clone()),
            "--class-k" => class_k = value()?.parse()?,
            "--plan-k" => plan_k = value()?.parse()?,
            "--plan-dims" => plan_dims = value()?.parse()?,
            "--plan-iters" => plan_iters = value()?.parse()?,
            "--plan-alpha" => plan_alpha = value()?.parse()?,
            "--tape-order" => tape_order = value()?.parse()?,
            "--tape-stop" => tape_stop = value()?.parse()?,
            "--tape-top" => tape_top = value()?.parse()?,
            "--tape-min" => tape_min = value()?.parse()?,
            "--tape-alpha" => tape_alpha = value()?.parse()?,
            "--reverse" => reverse = true,
            "--count-attn" => count_attn += 1,
            "--attn-bandwidths" => {
                attn_bandwidths = value()?
                    .split(',')
                    .filter(|part| !part.is_empty())
                    .map(str::parse)
                    .collect::<Result<Vec<f64>, _>>()?;
            }
            "--attn-powers" => {
                attn_powers = value()?
                    .split(',')
                    .filter(|part| !part.is_empty())
                    .map(str::parse)
                    .collect::<Result<Vec<u32>, _>>()?;
            }
            "--attn-alpha" => attn_alpha = value()?.parse()?,
            "--attn-power" => {
                attn_power = value()?.parse()?;
                attn_power_given = true;
            }
            "--attn-bandwidth" => {
                attn_bandwidth = value()?.parse()?;
                attn_bandwidth_given = true;
            }
            "--attn-bits" => attn_bits = value()?.parse()?,
            "--token-gate" => token_gate_flag = true,
            "--low-rank" => low_rank_flag = true,
            "--low-probe" => low_probe = true,
            "--low-ns" => {
                low_ns = match value()?.as_str() {
                    "off" => NsMode::Off,
                    "gauge" => NsMode::Gauge,
                    "project" => NsMode::Project,
                    other => {
                        return Err(
                            format!("--low-ns must be off, gauge or project, not {other}").into(),
                        );
                    }
                };
            }
            "--tune-only" => tune_only = true,
            "--long-head" => long_head_flag = true,
            "--long-candidates" => long_candidates_n = value()?.parse()?,
            "--low-d" => low_d = value()?.parse()?,
            "--low-iters" => low_iters = value()?.parse()?,
            "--low-cells" => low_cells = value()?.parse()?,
            "--low-budget" => low_budget = value()?.parse()?,
            "--low-seed" => low_seed = value()?.parse()?,
            "--soft" => soft_flag = true,
            "--count-softmax" => count_softmax_flag = true,
            "--soft-probe" => soft_probe = true,
            "--rerank-probe" => rerank_probe_n = value()?.parse()?,
            "--rerank-mass" => rerank_mass_n = value()?.parse()?,
            "--rerank-fit" => rerank_fit_n = value()?.parse()?,
            "--pool-probe" => pool_probe_n = value()?.parse()?,
            "--pool-tune" => pool_tune_n = value()?.parse()?,
            "--pool-ridge" => pool_ridge = value()?.parse()?,
            "--pool-interact" => pool_interact = true,
            "--smooth" => smooth_flag = true,
            "--soft-d" => soft_d = value()?.parse()?,
            "--soft-iters" => soft_iters = value()?.parse()?,
            "--soft-cells" => soft_cells = value()?.parse()?,
            "--soft-budget" => soft_budget = value()?.parse()?,
            "--soft-seed" => soft_seed = value()?.parse()?,
            "--soft-seeds" => soft_seeds = value()?.parse()?,
            "--soft-eps" => soft_eps = value()?.parse()?,
            "--soft-smooth" => soft_smooth = value()?.parse()?,
            "--soft-ds" => {
                soft_ds = value()?
                    .split(',')
                    .map(str::parse)
                    .collect::<Result<Vec<usize>, _>>()?;
            }
            "--kn-res" => res_flag = true,
            "--res-probe" => res_probe = true,
            "--res-alpha" => res_alpha = value()?.parse()?,
            "--res-ridge" => res_ridge = value()?.parse()?,
            "--res-n" => res_n = value()?.parse()?,
            "--res-gammas" => {
                res_gammas = value()?
                    .split(',')
                    .map(str::parse)
                    .collect::<Result<Vec<f32>, _>>()?;
            }
            "--gate-iters" => gate_iters = value()?.parse()?,
            "--gate-lr" => gate_lr = value()?.parse()?,
            "--gate-l2" => gate_l2 = value()?.parse()?,
            "--attn-copy" => attn_copy = true,
            "--turn-table" => turn_table = true,
            "--corpus-span" => corpus_span_flag = true,
            "--corpus-relation" => corpus_relation = true,
            "--class-dims" => class_dims = value()?.parse()?,
            "--class-iters" => class_iters = value()?.parse()?,
            "--stall" => {
                let raw = value()?;
                if raw == "fit" {
                    stall_fit = true;
                } else {
                    let parts: Vec<&str> = raw.split(',').collect();
                    if parts.len() != 3 {
                        return Err("--stall takes fit or THRESHOLD,BLEND,above|below".into());
                    }
                    let threshold: f64 = parts[0].parse()?;
                    let blend: f64 = parts[1].parse()?;
                    let above = match parts[2] {
                        "above" => true,
                        "below" => false,
                        _ => return Err("--stall direction takes above or below".into()),
                    };
                    stall = Some((threshold, blend, above));
                }
            }
            "--buckets" => buckets = value()?.parse()?,
            "--bucket" => {
                bucket_mode = match value()?.as_str() {
                    "load" => 1,
                    "pos" => 2,
                    "kn" => 3,
                    _ => return Err("--bucket takes load, pos or kn".into()),
                };
            }
            "--mmap" => mmap_tokens = true,
            "--prompt" => gen_prompt = Some(value()?.clone()),
            "--prompt-file" => gen_prompt_file = Some(value()?.clone()),
            "--out" => gen_out = Some(value()?.clone()),
            "--local-match-weight" => gen_local_match_weight = value()?.parse()?,
            "--retrieval-weight" => gen_retrieval_weight = value()?.parse()?,
            "--retrieval-k" => gen_retrieval_k = value()?.parse()?,
            "--retrieval-buckets" => gen_retrieval_buckets = value()?.parse()?,
            "--retrieval-position-weight" => {
                gen_retrieval_position_weight = value()?.parse()?;
            }
            "--retrieval-window" => gen_retrieval_window = value()?.parse()?,
            "--retrieval-debug" => gen_retrieval_debug = true,
            "--retrieval-sparse" => gen_retrieval_sparse = true,
            "--block-role" => gen_block_role = true,
            "--ledger" => gen_ledger = true,
            "--ledger-interval" => gen_ledger_interval = value()?.parse()?,
            "--gen" => gen_tokens = value()?.parse()?,
            "--temp" => gen_temp = value()?.parse()?,
            "--top-k" => gen_top_k = value()?.parse()?,
            "--seed" => gen_seed = value()?.parse()?,
            "--show-top" => gen_show_top = value()?.parse()?,
            "--no-repeat" => gen_no_repeat = value()?.parse()?,
            "--attempts" => gen_attempts = value()?.parse()?,
            "--no-abstain" => gen_no_abstain = true,
            "--exact-base" => gen_exact_base = true,
            "--exact-depth" => gen_exact_depth = value()?.parse()?,
            "--suffix" => gen_suffix = true,
            "--suffix-order" => gen_suffix_order = value()?.parse()?,
            "--suffix-floor" => gen_suffix_floor = value()?.parse()?,
            "--suffix-min" => gen_suffix_min = value()?.parse()?,
            "--story" => gen_story = true,
            "--story-span" => gen_story_span = value()?.parse()?,
            "--story-alpha" => gen_story_alpha = value()?.parse()?,
            "--story-weight" => gen_story_weight = Some(value()?.parse()?),
            "--story-content" => gen_story_beta = value()?.parse()?,
            "--story-window" => gen_story_window = value()?.parse()?,
            "--story-slot" => gen_story_slot = true,
            "--story-slot-depth" => gen_story_slot_depth = value()?.parse()?,
            "--story-stitch" => gen_story_stitch = true,
            "--story-gate-depth" => gen_story_gate_depth = value()?.parse()?,
            "--story-anchor" => gen_story_anchor = true,
            "--story-anchor-gap" => gen_story_anchor_gap = value()?.parse()?,
            "--story-anchor-depth" => gen_story_anchor_depth = value()?.parse()?,
            "--story-opener" => gen_story_opener = value()?.parse()?,
            "--story-opener-chunks" => gen_story_opener_chunks = true,
            "--story-clause" => gen_story_clause = value()?.parse()?,
            "--story-lead" => gen_story_lead = value()?.parse()?,
            "--story-content-depth" => gen_story_content_depth = Some(value()?.parse()?),
            "--story-run-cap" => gen_story_run_cap = value()?.parse()?,
            "--story-content-gate" => gen_story_content_gate = true,
            "--story-force-open" => gen_story_force_open = true,
            "--story-bag-force" => gen_story_bag_force = true,
            "--story-kn" => gen_story_kn = true,
            "--story-smooth" => gen_story_smooth = value()?.parse()?,
            "--prompt-weight" => gen_prompt_weight = value()?.parse()?,
            "--session" => session_path = Some(value()?.clone()),
            "--ttt" => ttt = true,
            "--selector" => selector = true,
            _ => return Err(format!("unknown flag {flag}").into()),
        }
    }
    if fit_path.is_empty() || val_path.is_empty() || tokenizer.is_empty() {
        return Err("convex needs --fit, --val and --tokenizer".into());
    }
    if kn_order == 0 || kn_order > MAX_ORDER {
        return Err("--kn outside 1..=8".into());
    }
    if kn_min_total == 0 || kn_deep_min_total == 0 {
        return Err("--kn-min-total and --kn-deep-min-total must be at least 1".into());
    }
    if kn_gain_pairs == Some(0) {
        return Err("--kn-gain-pairs must be at least 1".into());
    }
    if gen_no_repeat == 1 {
        return Err("--no-repeat takes 0 or a window of at least 2".into());
    }
    if gen_attempts == 0 {
        return Err("--attempts must be at least 1".into());
    }
    if ttt && session_path.is_none() {
        return Err("--ttt needs --session with a store path".into());
    }
    if selector {
        // The admission numbers are the measured held-out audits: M2 session 100/100, M0 turn 85
        // fires at precision 0.129, M5 corpus 6 fires at precision 0.50. The document and tool heads
        // have no held-out instrument, so they are not admitted. The base mixture is the fallback.
        let session_admitted = session_path.is_some();
        let turn_admitted = head_admitted(85, 0.129);
        let corpus_admitted = head_admitted(6, 0.50);
        println!(
            "selector: session {}, turn {}, corpus {}, document/tool unmeasured; base mixture is \
             the fallback",
            if session_admitted {
                "admitted (100/100 M2 facts)"
            } else {
                "absent"
            },
            if turn_admitted {
                "admitted"
            } else {
                "dropped (85 fires < 100, precision 0.129 < 0.90)"
            },
            if corpus_admitted {
                "admitted"
            } else {
                "dropped (6 fires < 100, precision 0.50 < 0.90)"
            }
        );
        if !turn_admitted {
            turn_table = false;
        }
        if !corpus_admitted {
            corpus_relation = false;
            corpus_span_flag = false;
        }
    }
    if decay.is_empty() || decay.len() > MAX_EXPERTS - 2 {
        return Err(format!("--decay takes 1..={} values", MAX_EXPERTS - 2).into());
    }
    if decay.iter().any(|&tau| !(tau.is_finite() && tau > 0.0)) {
        return Err("--decay values must be positive and finite".into());
    }
    if orders.iter().any(|&order| !(2..=5).contains(&order)) {
        return Err("--orders takes context lengths in 2..=5".into());
    }
    let mut patterns: Vec<Vec<u8>> = orders
        .iter()
        .map(|&order| (0..order as u8).collect())
        .collect();
    patterns.extend(extra);
    for pattern in &patterns {
        if pattern.is_empty()
            || pattern.len() > nous::doc_cache::MAX_DOC_PATTERN
            || pattern
                .iter()
                .any(|&offset| usize::from(offset) >= nous::doc_cache::MAX_DOC_OFFSET)
        {
            return Err(format!(
                "pattern {pattern:?} must name 1..={} offsets below {}",
                nous::doc_cache::MAX_DOC_PATTERN,
                nous::doc_cache::MAX_DOC_OFFSET
            )
            .into());
        }
    }
    if depth_experts > nous::token_kn::MAX_ORDER - 1 {
        return Err("--depth-experts must be below the KN order".into());
    }
    if kn_stride == 0 {
        return Err("--kn-stride must be positive".into());
    }
    if pool_probe_n > 0 && rerank_probe_n > 0 {
        return Err("--pool-probe and --rerank-probe are separate steps; run one at a time".into());
    }
    if rerank_mass_n > 0 && (pool_probe_n > 0 || rerank_probe_n > 0) {
        return Err("--rerank-mass is a separate step; run it alone".into());
    }
    if rerank_fit_n > 0 && (pool_probe_n > 0 || rerank_probe_n > 0 || rerank_mass_n > 0) {
        return Err("--rerank-fit is a separate step; run it alone".into());
    }
    if pool_tune_n == 0 {
        return Err("--pool-tune must be positive".into());
    }
    if smooth_flag && pool_probe_n == 0 {
        return Err("--smooth is the T2 readout of --pool-probe; pass both".into());
    }
    if pool_interact && pool_probe_n == 0 {
        return Err(
            "--pool-interact is the T1 candidate feature of --pool-probe; pass both".into(),
        );
    }
    if pool_interact && smooth_flag {
        return Err("--pool-interact pools the count experts only; drop --smooth".into());
    }
    if !(kn_local.is_finite() && kn_local >= 0.0) {
        return Err("--kn-local must be finite and non-negative".into());
    }
    for &(depth, cut) in &kn_cuts {
        if depth == 0 || depth >= kn_order || cut < 2 {
            return Err("--kn-cut wants 1 <= depth < kn order and cut >= 2".into());
        }
    }
    if count_attn > ATTN_BANDWIDTH_SPREAD.len() {
        return Err(format!("--count-attn above {} experts", ATTN_BANDWIDTH_SPREAD.len()).into());
    }
    if count_attn == 0 && !(attn_bandwidths.is_empty() && attn_powers.is_empty()) {
        return Err("--attn-bandwidths/--attn-powers need --count-attn".into());
    }
    if attn_bandwidths.is_empty() {
        attn_bandwidths = (0..count_attn)
            .map(|slot| {
                if attn_bandwidth_given || count_attn == 1 {
                    attn_bandwidth
                } else {
                    ATTN_BANDWIDTH_SPREAD[slot]
                }
            })
            .collect();
    } else {
        if attn_bandwidth_given {
            return Err("--attn-bandwidth sets every expert; use --attn-bandwidths alone".into());
        }
        if attn_bandwidths.len() != count_attn {
            return Err("--attn-bandwidths needs one value per --count-attn".into());
        }
        if attn_bandwidths
            .iter()
            .any(|band| !(band.is_finite() && *band > 0.0))
        {
            return Err("--attn-bandwidths must be finite and positive".into());
        }
    }
    if attn_powers.is_empty() {
        attn_powers = vec![attn_power; count_attn];
    } else {
        if attn_power_given {
            return Err("--attn-power sets every expert; use --attn-powers alone".into());
        }
        if attn_powers.len() != count_attn {
            return Err("--attn-powers needs one value per --count-attn".into());
        }
    }
    if 2 + decay.len()
        + patterns.len()
        + usize::from(phase_bits != 0)
        + depth_experts
        + usize::from(class_k != 0)
        + usize::from(reverse)
        + count_attn
        + usize::from(count_softmax_flag)
        + usize::from(plan_k != 0)
        + usize::from(tape_order != 0)
        + usize::from(gen_story)
        > MAX_EXPERTS
    {
        return Err(format!(
            "--decay, --orders/--patterns, --phase, --plan and --tape exceed {MAX_EXPERTS} experts"
        )
        .into());
    }
    if plan_k != 0
        && (plan_dims == 0
            || plan_iters == 0
            || plan_k > 4096
            || !(plan_alpha.is_finite() && plan_alpha >= 0.0))
    {
        return Err(
            "--plan-k wants 2..=4096 states, --plan-dims/--plan-iters positive, \
             --plan-alpha finite and non-negative"
                .into(),
        );
    }
    if tape_order != 0
        && (tape_order > crate::tape::MAX_TAPE_ORDER
            || tape_top == 0
            || tape_top > crate::tape::MAX_TAPE_TOP
            || tape_min == 0
            || !(tape_alpha.is_finite() && tape_alpha >= 0.0))
    {
        return Err(
            "--tape-order 1..=4, --tape-top 1..=16, --tape-min positive, \
             --tape-alpha finite and non-negative"
                .into(),
        );
    }
    if !(alpha.is_finite() && alpha > 0.0) {
        return Err("--alpha must be positive and finite".into());
    }
    if sample == 0 || threads == 0 || iters == 0 {
        return Err("sample, threads and iters must be positive".into());
    }
    if buckets == 0 || buckets > 16 {
        return Err("--buckets outside 1..=16".into());
    }
    if attn_copy && count_attn == 0 {
        return Err("--attn-copy needs --count-attn".into());
    }
    if gate_iters == 0 || !(gate_lr.is_finite() && gate_lr > 0.0) || !gate_l2.is_finite() {
        return Err("--gate-iters, --gate-lr and --gate-l2 must be positive and finite".into());
    }
    if low_probe && !low_rank_flag {
        return Err("--low-probe needs --low-rank".into());
    }
    if low_ns != NsMode::Off && !low_rank_flag {
        return Err("--low-ns needs --low-rank".into());
    }
    if long_candidates_n == 0 {
        return Err("--long-candidates must be positive".into());
    }
    if !(1..=256).contains(&low_d)
        || low_iters == 0
        || !(low_budget.is_finite() && low_budget > 0.0)
    {
        return Err(
            "--low-d outside 1..=256, --low-iters positive, --low-budget positive and finite"
                .into(),
        );
    }
    if soft_probe && !soft_flag {
        return Err("--soft-probe needs --soft".into());
    }
    if !(1..=256).contains(&soft_d)
        || soft_ds.iter().any(|d| !(1..=256).contains(d))
        || soft_iters == 0
        || soft_seeds == 0
        || !(soft_eps.is_finite() && (0.0..1.0).contains(&soft_eps))
        || !(soft_smooth.is_finite() && soft_smooth >= 0.0)
        || !(soft_budget.is_finite() && soft_budget > 0.0)
    {
        return Err(
            "--soft-d and --soft-ds outside 1..=256, --soft-iters and --soft-seeds positive,              --soft-eps in [0, 1), --soft-smooth non-negative, --soft-budget positive and finite"
                .into(),
        );
    }
    if res_probe && !res_flag {
        return Err("--res-probe needs --kn-res".into());
    }
    if res_flag && !soft_flag {
        return Err("--kn-res reads the --soft context factors; pass --soft".into());
    }
    if !res_alpha.is_finite()
        || res_alpha < 0.0
        || !res_ridge.is_finite()
        || res_ridge < 0.0
        || res_n == 0
        || res_gammas.is_empty()
        || res_gammas.iter().any(|g| !g.is_finite() || *g < 0.0)
    {
        return Err(
            "--res-alpha and --res-ridge non-negative, --res-n positive, --res-gammas \
             non-empty and non-negative"
                .into(),
        );
    }
    if (gen_prompt.is_some() || gen_prompt_file.is_some()) && gen_tokens == 0 {
        return Err("--prompt/--prompt-file needs --gen above zero".into());
    }
    if gen_prompt.is_some() && gen_prompt_file.is_some() {
        return Err("--prompt and --prompt-file are exclusive".into());
    }
    if gen_exact_base && gen_prompt.is_none() && gen_prompt_file.is_none() {
        return Err(
            "--exact-base changes the generation read; pass --prompt or --prompt-file".into(),
        );
    }
    if gen_suffix
        && (!(1..=crate::suffix::SUFFIX_MAX_ORDER).contains(&gen_suffix_order)
            || gen_suffix_floor == 0
            || gen_suffix_floor > gen_suffix_order
            || gen_suffix_min == 0)
    {
        return Err(format!(
            "--suffix-order 1..={}, --suffix-floor in 1..=order, --suffix-min positive",
            crate::suffix::SUFFIX_MAX_ORDER
        )
        .into());
    }
    if gen_exact_depth > 8 {
        return Err("--exact-depth at most 8".into());
    }
    if gen_suffix && gen_prompt.is_none() && gen_prompt_file.is_none() {
        return Err("--suffix changes the generation read; pass a prompt".into());
    }
    if gen_story
        && (gen_story_span == 0
            || gen_story_span > 1_000_000
            || !(gen_story_alpha.is_finite() && gen_story_alpha > 0.0))
    {
        return Err("--story-span in 1..=1000000 and --story-alpha positive and finite".into());
    }
    if gen_story && gen_prompt.is_none() && gen_prompt_file.is_none() {
        return Err("--story changes the generation read; pass a prompt".into());
    }
    if gen_story_beta < 0.0 || !gen_story_beta.is_finite() {
        return Err("--story-content must be finite and non-negative".into());
    }
    if gen_story_beta > 0.0 && !gen_story {
        return Err("--story-content reweights the plan expert; pass --story".into());
    }
    if gen_story_slot && !gen_story {
        return Err("--story-slot injects the plan at a determiner; pass --story".into());
    }
    if gen_story_slot && !(1..=4).contains(&gen_story_slot_depth) {
        return Err("--story-slot-depth in 1..=4".into());
    }
    if gen_story_stitch && !gen_story {
        return Err("--story-stitch emits retrieved clauses; pass --story".into());
    }
    if gen_story_stitch && !(1..=4).contains(&gen_story_gate_depth) {
        return Err("--story-gate-depth in 1..=4".into());
    }
    if gen_story_anchor && !gen_story {
        return Err("--story-anchor injects plan nouns; pass --story".into());
    }
    if gen_story_opener != 0 && !(2..=8).contains(&gen_story_opener) {
        return Err("--story-opener in 2..=8 (0 disables)".into());
    }
    if gen_story_opener_chunks && gen_story_opener < 2 {
        return Err("--story-opener-chunks needs --story-opener 2..=8".into());
    }
    if gen_story_clause != 0 && (!(2..=16).contains(&gen_story_clause) || gen_story_opener < 2) {
        return Err("--story-clause in 2..=16 with --story-opener 2..=8".into());
    }
    if !(1.0..=1_000_000.0).contains(&gen_story_lead) {
        return Err("--story-lead in 1..=1e6".into());
    }
    let gen_story_content_depth = gen_story_content_depth.unwrap_or(if gen_exact_depth == 0 {
        kn_order
    } else {
        gen_exact_depth
    });
    if !(1..=8).contains(&gen_story_content_depth) {
        return Err("--story-content-depth in 1..=8".into());
    }
    if gen_story_run_cap != 0 && !(2..=64).contains(&gen_story_run_cap) {
        return Err("--story-run-cap in 2..=64 (0 disables)".into());
    }
    if !(gen_story_smooth.is_finite() && (0.0..1.0).contains(&gen_story_smooth)) {
        return Err("--story-smooth in 0..1, exclusive".into());
    }
    if gen_story_anchor && !(1..=4).contains(&gen_story_anchor_depth) {
        return Err("--story-anchor-depth in 1..=4".into());
    }
    if gen_story_anchor && !(1..=32).contains(&gen_story_anchor_gap) {
        return Err("--story-anchor-gap in 1..=32".into());
    }
    if gen_story_beta > 0.0 && !(2..=64).contains(&gen_story_window) {
        return Err("--story-window in 2..=64 with --story-content".into());
    }
    if let Some(weight) = gen_story_weight {
        if !(weight.is_finite() && (0.0..=1.0).contains(&weight)) {
            return Err("--story-weight outside 0..=1".into());
        }
        if !gen_story {
            return Err("--story-weight fixes the plan expert; pass --story".into());
        }
        if token_gate_flag {
            return Err("--story-weight and --token-gate cannot own the mixture together".into());
        }
    }
    for (name, weight) in [
        ("--local-match-weight", gen_local_match_weight),
        ("--retrieval-weight", gen_retrieval_weight),
        ("--retrieval-position-weight", gen_retrieval_position_weight),
    ] {
        if !(weight.is_finite() && (0.0..=1.0).contains(&weight)) {
            return Err(format!("{name} outside 0..=1").into());
        }
    }
    if gen_retrieval_k == 0 {
        return Err("--retrieval-k must be positive".into());
    }
    if gen_retrieval_window > 64 {
        return Err("--retrieval-window must be at most 64".into());
    }
    if gen_ledger_interval == 0 {
        return Err("--ledger-interval must be positive".into());
    }
    if !gen_retrieval_buckets.is_power_of_two() || !(16..=4096).contains(&gen_retrieval_buckets) {
        return Err("--retrieval-buckets must be a power of two in 16..=4096".into());
    }
    if !(gen_temp.is_finite() && gen_temp >= 0.0) {
        return Err("--temp must be finite and non-negative".into());
    }
    if !(gen_prompt_weight.is_finite() && (0.0..=1.0).contains(&gen_prompt_weight)) {
        return Err("--prompt-weight outside 0..=1".into());
    }
    if bucket_mode == 0 {
        buckets = 1;
    }
    if phase_shift >= nous::phase::DIM {
        return Err("--phase-shift must be below the phase dimension".into());
    }
    if phase_bits != 0 && !(1..=24).contains(&phase_bits) {
        return Err("--phase-bits outside 1..=24".into());
    }
    if !(phase_alpha.is_finite() && phase_alpha >= 0.0) {
        return Err("--phase-alpha must be finite and non-negative".into());
    }
    if !(doc_discount.is_finite() && (0.0..=1.0).contains(&doc_discount)) {
        return Err("--doc-discount outside 0..=1".into());
    }
    if let Some((threshold, blend, _)) = stall {
        if !(threshold.is_finite() && blend.is_finite() && (0.0..=1.0).contains(&blend)) {
            return Err("--stall needs a finite threshold and a blend in 0..=1".into());
        }
    }
    let phase_smoothing = if phase_alpha == 0.0 {
        alpha
    } else {
        phase_alpha
    };
    let experts = 2
        + decay.len()
        + patterns.len()
        + usize::from(phase_bits != 0)
        + depth_experts
        + usize::from(class_k != 0)
        + usize::from(reverse)
        + count_attn
        + usize::from(low_rank_flag)
        + usize::from(count_softmax_flag)
        + usize::from(long_head_flag)
        + usize::from(plan_k != 0)
        + usize::from(tape_order != 0)
        + usize::from(gen_story);
    let names: Vec<String> = std::iter::once("base".to_string())
        .chain(std::iter::once("doc".to_string()))
        .chain(decay.iter().map(|tau| format!("decay {tau}")))
        .chain(patterns.iter().map(|pattern| {
            format!(
                "doc {}",
                pattern
                    .iter()
                    .map(u8::to_string)
                    .collect::<Vec<_>>()
                    .join("+")
            )
        }))
        .chain(if phase_bits == 0 {
            None
        } else {
            Some(format!("phase {phase_bits}b"))
        })
        .chain((0..depth_experts).map(|depth| format!("kn depth {depth}")))
        .chain(if class_k == 0 {
            None
        } else {
            Some(format!("class {class_k}"))
        })
        .chain(if reverse {
            Some("reverse".to_string())
        } else {
            None
        })
        .chain((0..count_attn).map(|slot| format!("count attn {:.2}", attn_bandwidths[slot])))
        .chain(if low_rank_flag {
            Some("low rank".to_string())
        } else {
            None
        })
        .chain(if count_softmax_flag {
            Some(format!("count softmax {soft_d}"))
        } else {
            None
        })
        .chain(if long_head_flag {
            Some("long match".to_string())
        } else {
            None
        })
        .chain(if plan_k == 0 {
            None
        } else {
            Some(format!("plan {plan_k}"))
        })
        .chain(if tape_order == 0 {
            None
        } else {
            Some(format!("tape {tape_order}"))
        })
        .chain(if gen_story {
            Some(format!("story {gen_story_span}"))
        } else {
            None
        })
        .take(experts)
        .collect();
    if let Some(&bad) = drop_experts.iter().find(|&&index| index >= experts) {
        return Err(format!("--drop index {bad} is not below {experts} experts").into());
    }
    let bpe = Bpe::from_tokenizer_json(&tokenizer)?;
    let mapped;
    let fit_vec;
    let fit: &[u32] = if mmap_tokens {
        mapped = MappedU32::open(&fit_path)?;
        mapped.as_slice()
    } else {
        fit_vec = read_u32s(&fit_path)?;
        &fit_vec
    };
    let mut val = read_u32s(&val_path)?;
    let max_id = fit
        .iter()
        .chain(val.iter())
        .filter(|&&token| token != u32::MAX)
        .copied()
        .max()
        .unwrap_or(0);
    let vocab = max_id
        .checked_add(1)
        .ok_or("the token stream has no room for a vocabulary")?;
    if bpe.vocab_size() < vocab as usize {
        return Err(format!(
            "tokenizer has {} ids, stream needs {vocab}",
            bpe.vocab_size()
        )
        .into());
    }
    let mut meta = TokenMeta::new();
    let mut token_bytes: Vec<Vec<u8>> = Vec::with_capacity(vocab as usize);
    for id in 0..vocab {
        let bytes = bpe.decode_bytes(&[id])?;
        meta.push(&bytes);
        token_bytes.push(bytes);
    }
    // A copied span stops at a sentence end; a cue token is an answer marker the span skips.
    let stop: Vec<bool> = token_bytes
        .iter()
        .map(|bytes| bytes.iter().any(|&byte| byte == b'.' || byte == b'\n'))
        .collect();
    let cue: Vec<bool> = token_bytes
        .iter()
        .map(|bytes| {
            bytes.as_slice() == b" is" || bytes.as_slice() == b" was" || bytes.as_slice() == b" ="
        })
        .collect();
    let fit_ranges = doc_ranges(fit);
    let val_ranges = doc_ranges(&val);
    let fit_tokens: u64 = fit_ranges.iter().map(|&(a, b)| (b - a) as u64).sum();
    let val_tokens: u64 = val_ranges.iter().map(|&(a, b)| (b - a) as u64).sum();
    let mut token_freq = vec![0u64; vocab as usize];
    for &token in fit {
        if token != u32::MAX {
            token_freq[token as usize] += 1;
        }
    }
    let content_mask = rare_mask(&token_freq, fit_tokens, 1000);
    let entity_mask = rare_mask(&token_freq, fit_tokens, 200);
    let story_offsets = story_starts(fit, &fit_ranges, &token_bytes);
    let story_trace = if gen_story {
        story_offsets.clone()
    } else {
        Vec::new()
    };
    let val_story = if gen_story {
        story_starts(&val, &val_ranges, &token_bytes)
    } else {
        Vec::new()
    };
    // A token that spells a chat role is document format. The block is a decoder control, like
    // top-k: it does not change any fitted count.
    let role_block: Vec<bool> = if gen_block_role {
        token_bytes
            .iter()
            .map(|bytes| {
                let first = bytes
                    .iter()
                    .position(|byte| !byte.is_ascii_whitespace())
                    .unwrap_or(bytes.len());
                let word = &bytes[first..];
                matches!(word, b"Assistant" | b"User" | b"Assistant:" | b"User:")
            })
            .collect()
    } else {
        Vec::new()
    };
    let retrieval_index =
        if gen_retrieval_weight > 0.0 || gen_retrieval_position_weight > 0.0 || gen_story {
            Some(build_retrieval(
                fit,
                &fit_ranges,
                gen_retrieval_buckets,
                &content_mask,
                story_offsets,
                gen_retrieval_sparse,
            ))
        } else {
            None
        };
    let story_view = match (gen_story, retrieval_index.as_ref()) {
        (true, Some(index)) => Some(StoryView {
            index,
            fit_stream: fit,
            fit_ranges: &fit_ranges,
            val_story: &val_story,
            content: &content_mask,
            k: gen_retrieval_k,
            span: gen_story_span,
            alpha: gen_story_alpha,
            content_beta: gen_story_beta,
            content_window: gen_story_window,
        }),
        _ => None,
    };
    println!(
        "vocab {vocab}, fit {:.1}M tokens, val {:.1}M tokens, experts {experts} ({names:?}), \
         alpha {alpha}",
        fit_tokens as f64 / 1e6,
        val_tokens as f64 / 1e6
    );
    let suffix_started = Instant::now();
    let suffix_index = if gen_suffix {
        let index = SuffixIndex::build(fit);
        println!(
            "suffix array: {} tokens, {} MB, order {}..={}, min {}, {:.1}s",
            fit.len(),
            fit.len() / 250_000,
            gen_suffix_floor,
            gen_suffix_order,
            gen_suffix_min,
            suffix_started.elapsed().as_secs_f64()
        );
        Some(index)
    } else {
        None
    };
    let fit_docs: Vec<&[u32]> = fit_ranges.iter().map(|&(a, b)| &fit[a..b]).collect();
    let attn_started = Instant::now();
    let count_attn_read: Vec<CountAttn> = if count_attn == 0 {
        Vec::new()
    } else {
        // One corpus count and one lattice, then one instance per expert: the lattice is the
        // corpus' and the dials are the expert's, so a second expert reuses every index the first
        // built.
        let read = CountAttn::fit(&fit_docs, vocab, attn_bits, attn_alpha)?;
        let bigrams = read.bigram.len();
        let experts: Vec<CountAttn> = (0..count_attn)
            .map(|slot| {
                let mut attn = read.clone();
                attn.bandwidth = attn_bandwidths[slot];
                attn.power = attn_powers[slot];
                attn
            })
            .collect();
        println!(
            "count attention: {} experts, {} bits x {} lags, shift {}, bandwidths {:?}, powers {:?}, \
             alpha {attn_alpha}, {bigrams} bigrams, {:.1}s",
            count_attn,
            attn_bits,
            ATTN_LAGS,
            ATTN_SHIFT,
            attn_bandwidths,
            attn_powers,
            attn_started.elapsed().as_secs_f64()
        );
        experts
    };
    let turns_started = Instant::now();
    let turn_read = if turn_table {
        let table = TurnTable::fit(&fit_docs, &token_bytes);
        println!(
            "turn table fit {:.1}s",
            turns_started.elapsed().as_secs_f64()
        );
        Some(table)
    } else {
        None
    };
    let relation_started = Instant::now();
    let relation_read = if corpus_relation {
        let index = RelationIndex::fit(&fit_docs, &token_bytes, &stop);
        println!(
            "corpus relation: {} keys, {} cells, {} answer tokens, {:.1}s",
            index.totals.len(),
            index.cell_count(),
            index.answers.len(),
            relation_started.elapsed().as_secs_f64()
        );
        Some(index)
    } else {
        None
    };
    let class_started = Instant::now();
    let class_read = if class_k == 0 {
        None
    } else {
        Some(
            ClassRead::fit(&fit_docs, vocab, class_k, class_dims, class_iters, threads)
                .ok_or("class fit outside its domain")?,
        )
    };
    if let Some(class) = class_read.as_ref() {
        println!(
            "class read: {} classes x {class_dims} dims, {class_iters} sweeps, {:.1}s",
            class.classes(),
            class_started.elapsed().as_secs_f64()
        );
    }
    let plan_started = Instant::now();
    let plan_read = if plan_k == 0 {
        None
    } else {
        Some(
            PlanRead::fit(
                &fit_docs,
                &token_bytes,
                vocab,
                plan_k,
                plan_dims,
                plan_iters,
                plan_alpha,
                threads,
            )
            .ok_or("plan fit outside its domain")?,
        )
    };
    if let Some(plan) = plan_read.as_ref() {
        println!(
            "plan read: {} states x {plan_dims} dims, {plan_iters} sweeps, {} sentences, {:.1}s",
            plan.states(),
            plan.sentences(),
            plan_started.elapsed().as_secs_f64()
        );
    }
    let tape_started = Instant::now();
    let tape_read = if tape_order == 0 {
        None
    } else {
        Some(
            TapeRead::fit(
                &fit_docs,
                &token_bytes,
                vocab,
                tape_order,
                tape_stop,
                tape_top,
                tape_min,
                tape_alpha,
            )
            .ok_or("tape fit outside its domain")?,
        )
    };
    if let Some(tape) = tape_read.as_ref() {
        println!(
            "tape read: order {}, stop {}, {:.1}% events, {} keys, {:.1}s",
            tape.order(),
            tape_stop,
            100.0 * tape.events() as f64 / tape.tokens() as f64,
            tape.rows(),
            tape_started.elapsed().as_secs_f64()
        );
    }
    let mut kn = TokenKn::with_shards(
        kn_order,
        vocab,
        nous::token_kn::DEFAULT_ALPHA,
        nous::token_kn::DEFAULT_DISCOUNT,
        threads,
    )
    .ok_or("KN order outside the packing domain")?;
    let phase = Instant::now();
    kn.set_min_total(kn_min_total);
    kn.set_local_discount(kn_local);
    if !kn_cuts.is_empty() {
        println!("kn cuts {kn_cuts:?}, stride {kn_stride}");
        kn.fit_cut_parallel(&fit_docs, threads, &kn_cuts, kn_stride)
            .ok_or("KN cut fit outside its domain or a token outside the alphabet")?;
    } else if let Some(pairs) = kn_gain_pairs {
        println!("kn gain pairs {pairs} by {kn_deep_rank:?}");
        kn.fit_rank_parallel(&fit_docs, threads, kn_deep_min_total, pairs, kn_deep_rank)
            .ok_or("KN gain fit outside the alphabet or a count overflow")?;
    } else {
        kn.fit_pruned_parallel(&fit_docs, threads, kn_deep_min_total)
            .ok_or("KN fit token outside the alphabet")?;
    }
    kn.derive_discounts();
    let reverse_started = Instant::now();
    let reverse_read = if reverse {
        Some(kn.reverse_norms(threads))
    } else {
        None
    };
    if reverse_read.is_some() {
        println!(
            "reverse read: {} ids, exact normalisers, {:.1}s",
            vocab,
            reverse_started.elapsed().as_secs_f64()
        );
    }
    let phase_started = Instant::now();
    let lattice = if phase_bits == 0 {
        None
    } else {
        Some(
            PhaseCells::new(vocab, phase_bits, phase_shift, phase_lags)
                .ok_or("phase bits, shift or lags outside the lattice domain")?,
        )
    };
    let grid = lattice.as_ref().map(|phase| {
        let cells = phase.cells();
        PhaseTable::new(cells, vocab)
    });
    if let (Some(phase), Some(grid)) = (lattice.as_ref(), grid.as_ref()) {
        if !nous::phase::fold_docs(phase, grid, &fit_docs, threads) {
            return Err("phase fit token outside the alphabet".into());
        }
        println!(
            "phase {} bits x {} lags, shift {}, {} cells, {:.2} GB, {:.1}s",
            phase.bits(),
            phase.lags(),
            phase_shift,
            phase.cells(),
            grid.bytes() as f64 / 1e9,
            phase_started.elapsed().as_secs_f64()
        );
    }
    let phase_expert = lattice
        .as_ref()
        .zip(grid.as_ref())
        .map(|(lattice, grid)| (lattice, grid, phase_smoothing));
    println!(
        "kn tables: {:?} bytes, {:?} live/head pairs",
        kn.table_bytes(),
        kn.table_head()
    );
    println!(
        "kn order {kn_order}: {} tokens, {:?} entries, discounts {:?}, local {kn_local}, {:.1}s",
        kn.total(),
        kn.table_len(),
        (1..kn_order)
            .map(|depth| kn
                .discounts(depth)
                .map(|d| d.map(|d| (d * 1000.0).round() / 1000.0)))
            .collect::<Vec<_>>(),
        phase.elapsed().as_secs_f64()
    );
    // The first half of the val documents tunes the mixture; the second half is the report.
    let mut tune_ranges = Vec::new();
    let mut score_ranges = Vec::new();
    let mut seen = 0u64;
    for &(a, b) in &val_ranges {
        if seen < val_tokens / 2 {
            tune_ranges.push((a, b));
        } else {
            score_ranges.push((a, b));
        }
        seen += (b - a) as u64;
    }
    if pool_probe_n > 0 {
        // T0/T1: the convex control and the log-linear pool on one stride. The probe reads a
        // full row per position, so it is a measurement, not the production read. `--smooth`
        // fits the T2 readout on the training stream and adds it as a thirteenth expert.
        let smooth = if smooth_flag {
            Some(fit_smooth(fit, &fit_ranges, vocab as usize, threads)?)
        } else {
            None
        };
        pool_probe(
            &kn,
            &val,
            &meta.len,
            &tune_ranges,
            &score_ranges,
            pool_tune_n,
            pool_probe_n,
            threads,
            alpha,
            &decay,
            &patterns,
            doc_discount,
            depth_experts,
            pool_ridge,
            pool_interact,
            smooth.as_ref(),
        )?;
        return Ok(());
    }
    if rerank_probe_n > 0 {
        // Step 0 of the reranker: measure the cut's base mass and recall before any fit runs.
        // The probe reads a full row per sampled position, so it is a measurement, not a read.
        rerank_probe(&kn, &val, &score_ranges, rerank_probe_n, threads)?;
        return Ok(());
    }
    let long_candidates = if long_head_flag {
        Some(long_candidates_n)
    } else {
        None
    };
    let Some(factors) = fit_factors(FactorArgs {
        kn: &kn,
        kn_order,
        vocab,
        token_freq: &token_freq,
        alpha,
        threads,
        fit_docs: &fit_docs,
        val: &val,
        val_ranges: &val_ranges,
        low_rank_flag,
        low_probe,
        low_ns,
        low_d,
        low_iters,
        low_cells,
        low_budget,
        low_seed,
        soft_flag: soft_flag || count_softmax_flag,
        soft_probe,
        soft_d,
        soft_iters,
        soft_cells,
        soft_budget,
        soft_seed,
        soft_seeds,
        soft_eps,
        soft_smooth,
        soft_ds: &soft_ds,
        res_flag,
        res_probe,
        res_alpha,
        res_ridge,
        res_n,
        res_gammas: &res_gammas,
    })?
    else {
        return Ok(());
    };
    let started = Instant::now();
    // The slot is the flag's, not the fit's: `--soft` alone reports the fit and its probe and
    // leaves the mixture at the twelve it had, so a diagnostic flag never moves a score.
    let soft_model = if count_softmax_flag {
        factors.count_softmax.as_ref()
    } else {
        None
    };
    let tune = convex_pass(
        &kn,
        &val,
        &tune_ranges,
        &meta.len,
        &decay,
        &patterns,
        alpha,
        doc_discount,
        depth_experts,
        phase_expert,
        class_read.as_ref(),
        plan_read.as_ref(),
        tape_read.as_ref(),
        reverse_read
            .as_ref()
            .map(|(p1, z)| (p1.as_slice(), z.as_slice())),
        count_attn_read.as_slice(),
        factors.low_rank.as_ref(),
        soft_model,
        long_candidates,
        story_view.as_ref(),
        &[[0.0; MAX_EXPERTS]],
        None,
        experts,
        sample,
        buckets,
        bucket_mode,
        None,
        true,
        false,
        usize::MAX,
        threads,
    )?;
    let mut weights = [0.0f64; MAX_EXPERTS];
    for w in weights.iter_mut().take(experts) {
        *w = 1.0 / experts as f64;
    }
    if tune.sample_tokens == 0 || score_ranges.is_empty() {
        return Err("the val split is too short to tune and score".into());
    }
    // A dropped expert is held at zero by the multiplicative EM update, so the refit below is the
    // group ablation: the remaining experts re-allocate their mass without the dropped ones.
    for &index in &drop_experts {
        weights[index] = 0.0;
    }
    let kept: f64 = weights[..experts].iter().sum();
    for weight in weights.iter_mut().take(experts) {
        *weight /= kept;
    }
    if !drop_experts.is_empty() {
        println!(
            "drop {:?}: refit over {} experts",
            drop_experts
                .iter()
                .map(|&index| names[index].clone())
                .collect::<Vec<_>>(),
            experts - drop_experts.len()
        );
    }
    let uniform = rows_bits(&tune.rows, &weights, experts) / tune.sample_bytes as f64;
    for _ in 0..iters {
        weights = em_step(&tune.rows, &weights, experts);
    }
    let tuned = rows_bits(&tune.rows, &weights, experts) / tune.sample_bytes as f64;
    if tuned > uniform + 1e-9 {
        return Err(format!("EM raised the tune bits: {uniform:.4} -> {tuned:.4}").into());
    }
    let mut bucket_weights = vec![weights; buckets];
    if buckets > 1 {
        let mut rows: Vec<Vec<[f32; MAX_EXPERTS]>> = vec![Vec::new(); buckets];
        for (row, &bucket) in tune.rows.iter().zip(&tune.buckets) {
            rows[bucket as usize].push(*row);
        }
        for (bucket, rows) in rows.iter().enumerate() {
            if rows.len() < 10_000 {
                continue;
            }
            let mut w = weights;
            for _ in 0..iters {
                w = em_step(rows, &w, experts);
            }
            bucket_weights[bucket] = w;
        }
    }
    // A fixed weight keeps the plan a proper mixture member: the target mass goes to the plan and
    // the remaining experts are renormalised, never blended after the mixture. The fitted weight
    // optimises held-out bits; generation coherence and copy are a different objective, so the
    // arm states the weight it used.
    if let Some(target) = gen_story_weight {
        let index = experts - 1;
        let fitted = bucket_weights[0][index];
        for w in &mut bucket_weights {
            let rest: f64 = w[..experts].iter().sum::<f64>() - w[index];
            if rest > 0.0 {
                for k in 0..experts {
                    if k != index {
                        w[k] *= (1.0 - target) / rest;
                    }
                }
            } else if target < 1.0 {
                w[0] += 1.0 - target;
            }
            w[index] = target;
        }
        println!("story weight fixed at {target:.4} (fitted {fitted:.4})");
    }
    let token_gate = if token_gate_flag {
        if tune.features.len() != tune.rows.len() {
            return Err("token gate: tune features and rows disagree".into());
        }
        let gate = fit_token_gate(
            &tune.rows,
            &tune.features,
            experts,
            &weights,
            gate_iters,
            gate_lr,
            gate_l2,
            threads,
        );
        println!(
            "  token gate: {} params, tune {:.4} b/B (em {tuned:.4})",
            gate.params(),
            gate.bits(&tune.rows, &tune.features) / tune.sample_bytes as f64
        );
        Some(gate)
    } else {
        None
    };
    let stall = if stall_fit {
        fit_stall(&tune, &weights, experts)
    } else {
        stall
    };
    println!(
        "tune: {} tokens (1/{sample} stride), uniform {uniform:.4}, em {tuned:.4} b/B, \
         w [{}]",
        tune.sample_tokens,
        (0..experts)
            .map(|k| format!("{:.4}", weights[k]))
            .collect::<Vec<_>>()
            .join(", ")
    );
    for (bucket, w) in bucket_weights
        .iter()
        .enumerate()
        .skip(usize::from(buckets > 1))
    {
        println!(
            "  position bucket {bucket}: w [{}]",
            (0..experts)
                .map(|k| format!("{:.4}", w[k]))
                .collect::<Vec<_>>()
                .join(", ")
        );
    }
    if tune_only {
        // The tune half is the screen for a read whose full-row normalizer makes the score pass
        // expensive: the EM weight and the tuned bits are printed above, and the caller decides
        // whether the read earns a score run.
        return Ok(());
    }
    if rerank_mass_n > 0 {
        // The Step-0 number the first probe did not measure: the twelve-expert base's mass on the
        // buildable cut, with the fitted EM weights and the document experts the cut shares.
        rerank_mass(
            &kn,
            &val,
            &score_ranges,
            &decay,
            &patterns,
            alpha,
            doc_discount,
            depth_experts,
            &bucket_weights,
            experts,
            rerank_mass_n,
            threads,
        )?;
        return Ok(());
    }
    if rerank_fit_n > 0 {
        // The product-form reranker: the base outside the cut, a ratio of cut-mean one inside.
        // Fitted on the tune half and scored on the score half, so the delta is held out.
        rerank_fit(
            &kn,
            factors.low_rank.as_ref(),
            &val,
            &tune_ranges,
            &score_ranges,
            &decay,
            &patterns,
            alpha,
            doc_discount,
            depth_experts,
            &bucket_weights,
            experts,
            rerank_fit_n,
            {
                // The sentinel `u32::MAX` marks a document boundary and is never scored, so it is
                // excluded from the bytes-per-token rate. The rest is the corpus rate the control
                // divides by (`score.bytes / score.tokens`).
                let mut bytes = 0u64;
                let mut count = 0u64;
                for &token in &val {
                    if token != u32::MAX {
                        bytes += u64::from(meta.len[token as usize]);
                        count += 1;
                    }
                }
                if count == 0 {
                    return Err("the val stream has no tokens".into());
                }
                bytes as f64 / count as f64
            },
            threads,
        )?;
        return Ok(());
    }
    let score = convex_pass(
        &kn,
        &val,
        &score_ranges,
        &meta.len,
        &decay,
        &patterns,
        alpha,
        doc_discount,
        depth_experts,
        phase_expert,
        class_read.as_ref(),
        plan_read.as_ref(),
        tape_read.as_ref(),
        reverse_read
            .as_ref()
            .map(|(p1, z)| (p1.as_slice(), z.as_slice())),
        count_attn_read.as_slice(),
        factors.low_rank.as_ref(),
        soft_model,
        long_candidates,
        story_view.as_ref(),
        &bucket_weights,
        token_gate.as_ref(),
        experts,
        sample,
        buckets,
        bucket_mode,
        stall,
        false,
        dump_path.is_some(),
        usize::MAX,
        threads,
    )?;
    println!(
        "score: {} tokens, {:.1} MB\n  kn base     {:.4}\n  {:<10}  {:.4}",
        score.tokens,
        score.bytes as f64 / 1e6,
        score.bits_base / score.bytes as f64,
        if token_gate.is_some() {
            "token gate"
        } else {
            "convex mix"
        },
        score.bits_mix / score.bytes as f64
    );
    if let Some(path) = dump_path.as_deref() {
        std::fs::write(path, &score.dump)?;
        println!(
            "dump {path}: {} tokens, {:.1} MB",
            score.tokens,
            score.dump.len() as f64 / 1e6
        );
    }
    for k in 0..experts {
        println!(
            "  {} sole {:.4}, coverage {:.3}",
            names[k],
            score.bits_single[k] / score.bytes as f64,
            score.covered[k] as f64 / score.tokens as f64
        );
    }
    if !count_attn_read.is_empty() {
        println!(
            "count attention by read agreement (bits per token, expert 0, bandwidth {:.2}):",
            attn_bandwidths[0]
        );
        let labels = ["no fire", "q<.25", "q .25-.5", "q .5-.75", "q>=.75"];
        for bucket in 0..5 {
            let tokens = score.attn_tokens[bucket];
            if tokens == 0 {
                continue;
            }
            println!(
                "  {:<10} {:>7} tokens, head {:>6.3}, mix {:>6.3}, candidate right {:.3}",
                labels[bucket],
                tokens,
                score.attn_head_bits[bucket] / tokens as f64,
                score.attn_mix_bits[bucket] / tokens as f64,
                score.attn_right[bucket] as f64 / tokens as f64
            );
        }
    }
    let seen = score.tokens_doc.max(1);
    let novel = (score.tokens - score.tokens_doc).max(1);
    println!(
        "  doc-covered {} tokens: base {:.4}, mix {:.4}\n  novel {} tokens: base {:.4}, mix {:.4}",
        score.tokens_doc,
        score.bits_base_doc / seen as f64,
        score.bits_mix_doc / seen as f64,
        score.tokens - score.tokens_doc,
        (score.bits_base - score.bits_base_doc) / novel as f64,
        (score.bits_mix - score.bits_mix_doc) / novel as f64
    );
    if mle_unigram {
        let mut counts = vec![0u64; vocab as usize];
        for &token in fit {
            if token != u32::MAX {
                counts[token as usize] += 1;
            }
        }
        let seen: u64 = counts.iter().sum();
        let unseen = counts.iter().filter(|&&count| count == 0).count();
        let mut bits = 0.0f64;
        let mut bytes = 0u64;
        let mut tokens = 0u64;
        let mut novel = 0u64;
        let mut oracle = vec![0u32; vocab as usize];
        for &(a, b) in &score_ranges {
            for &token in &val[a..b] {
                let count = counts[token as usize];
                if count == 0 {
                    novel += 1;
                }
                // The raw MLE is zero on the tail, so the floor is the add-one estimate of the
                // same counts: an upper bound on the MLE floor, not a smoothed model.
                let p = (count as f64 + 1.0) / (seen as f64 + f64::from(vocab));
                bits -= p.log2();
                bytes += u64::from(meta.len[token as usize]);
                tokens += 1;
                oracle[token as usize] += 1;
            }
        }
        let mut oracle_bits = 0.0f64;
        for &count in &oracle {
            if count > 0 {
                let p = f64::from(count) / tokens as f64;
                oracle_bits -= f64::from(count) * p.log2();
            }
        }
        println!(
            "mle unigram add-1 {:.4} b/B ({:.4} bits/token); {:.2}% of score tokens unseen in fit, \
             {unseen} of {vocab} ids never seen; oracle val unigram {:.4} b/B",
            bits / bytes as f64,
            bits / tokens as f64,
            100.0 * novel as f64 / tokens as f64,
            oracle_bits / bytes as f64
        );
    }
    let full = score.bits_mix / score.bytes as f64;
    if score.tokens > 0 {
        let total: f64 = score.surprise_bits.iter().sum();
        for &threshold in &[1.0f64, 2.0, 4.0, 8.0, 16.0] {
            let start = ((threshold * 2.0) as usize).min(SURPRISE_BINS);
            let tokens: u64 = score.surprise_tokens[start..].iter().sum();
            let bits: f64 = score.surprise_bits[start..].iter().sum();
            println!(
                "surprise >= {threshold:>4.1} b/t: {:>6.2}% tokens, {:>6.2}% of bits",
                100.0 * tokens as f64 / score.tokens as f64,
                100.0 * bits / total.max(f64::MIN_POSITIVE)
            );
        }
    }
    if score.bad_base > 0 || score.bad_mix > 0 || score.bad_p > 0 || score.over_mix > 0 {
        println!(
            "INVALID: {} tokens with p_base = 0, {} with mix = 0, {} expert reads outside [0,1], \
             {} with mix > 1 (of {})",
            score.bad_base, score.bad_mix, score.bad_p, score.over_mix, score.tokens
        );
    }
    if oracle {
        let ceiling = score.bits_oracle / score.bytes as f64;
        let mut order: Vec<usize> = (0..experts).collect();
        order.sort_by_key(|&k| std::cmp::Reverse(score.wins[k]));
        println!(
            "expert ceiling {ceiling:.4} b/B (the reference is TinyStories-33M at 0.4782): \
             the mix is {:+.4} above it ({:+.1}% of bits), the limit of any per-token weighting \
             over the current experts; wins {:?}",
            full - ceiling,
            100.0 * (full - ceiling) / full,
            order
                .iter()
                .map(|&k| format!("{} {}", names[k], score.wins[k]))
                .collect::<Vec<_>>()
        );
    }
    let rescore = |w: &[[f64; MAX_EXPERTS]], cap: usize| {
        convex_pass(
            &kn,
            &val,
            &score_ranges,
            &meta.len,
            &decay,
            &patterns,
            alpha,
            doc_discount,
            depth_experts,
            phase_expert,
            class_read.as_ref(),
            plan_read.as_ref(),
            tape_read.as_ref(),
            reverse_read
                .as_ref()
                .map(|(p1, z)| (p1.as_slice(), z.as_slice())),
            count_attn_read.as_slice(),
            factors.low_rank.as_ref(),
            soft_model,
            long_candidates,
            story_view.as_ref(),
            w,
            None,
            experts,
            sample,
            buckets,
            bucket_mode,
            stall,
            false,
            false,
            cap,
            threads,
        )
    };
    if ablate {
        println!("ablation (leave-one-out, weights renormalised):");
        for k in 0..experts {
            let mut w = bucket_weights.clone();
            for row in &mut w {
                row[k] = 0.0;
                let sum: f64 = row[..experts].iter().sum();
                if sum > 0.0 {
                    for entry in &mut row[..experts] {
                        *entry /= sum;
                    }
                }
            }
            let without = rescore(&w, usize::MAX)?;
            let bits = without.bits_mix / without.bytes as f64;
            let delta = bits - full;
            println!(
                "  without {:<12} weight {:.4}  {:.4} b/B  {:+.4}  {:+.1}% of bits",
                names[k],
                weights[k],
                bits,
                delta,
                100.0 * delta / full
            );
        }
    }
    println!("layers (read stopped at each depth; base and mix):");
    for cap in 0..kn.order() {
        let capped = rescore(&bucket_weights, cap)?;
        let mix = capped.bits_mix / capped.bytes as f64;
        let base = capped.bits_base / capped.bytes as f64;
        println!(
            "  cap {cap}: base {base:.4}, mix {mix:.4} ({:+.4}, {:+.1}%)",
            mix - full,
            100.0 * (mix - full) / full
        );
    }
    if let Some((threshold, blend, above)) = stall {
        let fires = |load: f64| {
            if above {
                load > threshold
            } else {
                load < threshold
            }
        };
        let stalled = tune
            .deltas
            .iter()
            .filter(|&&load| fires(f64::from(load)))
            .count();
        println!(
            "  stall gate seen-rate {} {threshold:.3}, blend {blend:.2}: {:.3} of tune tokens stall",
            if above { "above" } else { "below" },
            stalled as f64 / tune.deltas.len().max(1) as f64
        );
    }
    if let Some(path) = gen_prompt_file.as_deref() {
        // The fit and the evaluation are done. Generation keeps the table, the tokenizer and the
        // decoder state; the tune rows and the score half are not part of the inference footprint.
        // Freeing them here reports that footprint and leaves the table itself uncompressed.
        drop(tune);
        drop(score);
        drop(fit_docs);
        val.clear();
        val.shrink_to_fit();
        // One fit, many prompts: the fixed-protocol run would otherwise refit the whole count
        // table for every prompt. Each line is one prompt; the output is JSONL so the metrics
        // harness can read the continuation without splitting the printed generation log.
        let gen_bpe = Bpe::from_tokenizer_json(&tokenizer)?.with_merge_cap(32_768);
        let refuse = gen_bpe.encode(" I don't know.")?;
        if let Some(&bad) = refuse.iter().find(|&&id| id >= vocab) {
            return Err(
                format!("refusal token {bad} is outside the {vocab}-token alphabet").into(),
            );
        }
        // Prompts contain blank lines (`User: ...\n\nAssistant:`), so the file separates them with
        // a sentinel line rather than a newline.
        let source = std::fs::read_to_string(path)?;
        let mut writer: Box<dyn Write> = match gen_out.as_deref() {
            Some(out) => Box::new(BufWriter::new(File::create(out)?)),
            None => Box::new(BufWriter::new(std::io::stdout())),
        };
        let mut written = 0usize;
        for (index, chunk) in source.split("\n%%%\n").enumerate() {
            let prompt = chunk.trim();
            if prompt.is_empty() {
                continue;
            }
            let prompt_ids = gen_bpe.encode(prompt)?;
            if prompt_ids.is_empty() {
                continue;
            }
            if let Some(&bad) = prompt_ids.iter().find(|&&id| id >= vocab) {
                return Err(format!(
                    "prompt {index} token {bad} is outside the {vocab}-token alphabet"
                )
                .into());
            }
            let mut ledger = if gen_ledger {
                from_prompt(prompt, &gen_bpe, &entity_mask, gen_ledger_interval, vocab)?
            } else {
                Ledger::empty(gen_ledger_interval)
            };
            if gen_ledger {
                println!(
                    "ledger {index}: {:?}",
                    ledger
                        .entities
                        .iter()
                        .map(|entity| entity.surface.as_str())
                        .collect::<Vec<_>>()
                );
            }
            if gen_retrieval_debug {
                if let Some(retrieval) = retrieval_index.as_ref() {
                    println!("retrieval {index}:");
                    for (rank, &doc) in retrieval
                        .top_k(&prompt_ids, &content_mask, gen_retrieval_k)
                        .iter()
                        .enumerate()
                    {
                        let (start, end) = fit_ranges[doc];
                        let stop = (start + 64).min(end);
                        let text = gen_bpe.decode(&fit[start..stop])?;
                        println!("  {rank}: {}", text.replace('\n', " "));
                    }
                }
            }
            let seed = gen_seed.wrapping_add((index as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let started = Instant::now();
            let run = generate_chunk(
                &kn,
                &prompt_ids,
                gen_tokens,
                gen_temp,
                gen_top_k,
                seed,
                vocab,
                &decay,
                &patterns,
                alpha,
                doc_discount,
                depth_experts,
                phase_expert,
                class_read.as_ref(),
                plan_read.as_ref(),
                tape_read.as_ref(),
                reverse_read
                    .as_ref()
                    .map(|(p1, z)| (p1.as_slice(), z.as_slice())),
                count_attn_read.as_slice(),
                factors.low_rank.as_ref(),
                soft_model,
                long_candidates,
                None,
                None,
                None,
                false,
                false,
                &stop,
                &cue,
                &token_bytes,
                &refuse,
                &bucket_weights[0],
                experts,
                0,
                gen_no_repeat,
                true,
                gen_exact_base,
                if gen_exact_depth == 0 {
                    usize::MAX
                } else {
                    gen_exact_depth
                },
                suffix_index.as_ref(),
                gen_suffix_order,
                gen_suffix_floor,
                gen_suffix_min,
                gen_story.then_some((
                    gen_story_span,
                    gen_story_alpha,
                    gen_story_beta,
                    gen_story_window,
                )),
                gen_story_slot,
                gen_story_slot_depth,
                gen_story_stitch,
                gen_story_gate_depth,
                gen_story_anchor,
                gen_story_anchor_gap,
                gen_story_anchor_depth,
                gen_story_opener,
                gen_story_opener_chunks,
                gen_story_clause,
                gen_story_lead,
                gen_story_content_depth,
                gen_story_run_cap,
                gen_story_content_gate,
                gen_story_force_open,
                gen_story_bag_force,
                gen_story_kn,
                gen_story_smooth,
                if gen_story_slot || gen_story_stitch || gen_story_anchor || gen_story_opener != 0 {
                    content_mask.as_slice()
                } else {
                    &[]
                },
                gen_prompt_weight,
                gen_local_match_weight,
                retrieval_index
                    .as_ref()
                    .map(|index| (index, fit_ranges.as_slice(), fit, content_mask.as_slice())),
                gen_retrieval_weight,
                gen_retrieval_k,
                gen_retrieval_position_weight,
                gen_retrieval_window,
                &role_block,
                &mut ledger,
                threads,
            )?;
            let seconds = started.elapsed().as_secs_f64();
            let (sampled, bits, sum_error, _top, _attn, _turn, _abstain, provenance) = &run;
            let mut all = prompt_ids.clone();
            all.extend_from_slice(sampled);
            let text = gen_bpe.decode(&all)?;
            let cont = gen_bpe.decode(sampled)?;
            // Training-copy is measured against the paragraph the plan followed, so the record
            // carries the top retrieved opening beside the continuation.
            let plan_field = if gen_story {
                let top = retrieval_index.as_ref().and_then(|index| {
                    let docs = index.top_k(&prompt_ids, &content_mask, 1);
                    let &doc = docs.first()?;
                    let (start, end) = fit_ranges[doc];
                    let offset = *story_trace.get(doc)? as usize;
                    if offset == 0 {
                        return None;
                    }
                    let base = start.checked_add(offset)?;
                    let stop = base.saturating_add(gen_story_span).min(end);
                    (base < stop).then(|| gen_bpe.decode(&fit[base..stop]).ok())?
                });
                top.map_or_else(String::new, |plan| {
                    format!(",\"plan\":{}", json_escape(&plan))
                })
            } else {
                String::new()
            };
            // Per-token pieces let the metrics harness map a token index to a character offset
            // without re-tokenizing the decoded text in another language.
            let pieces = sampled
                .iter()
                .map(|&id| {
                    String::from_utf8_lossy(&gen_bpe.decode_bytes(&[id]).unwrap_or_default())
                        .into_owned()
                })
                .map(|piece| json_escape(&piece))
                .collect::<Vec<_>>()
                .join(",");
            writeln!(
                writer,
                "{{\"i\":{index},\"seed\":{seed},\"prompt\":{},\"cont\":{},\"text\":{},\
                 \"pieces\":[{pieces}],\"bits\":{bits},\"sum_error\":{sum_error},\
                 \"seconds\":{seconds},\"provenance\":\"{provenance}\"{plan_field}}}",
                json_escape(prompt),
                json_escape(&cont),
                json_escape(&text)
            )?;
            written += 1;
        }
        writer.flush()?;
        eprintln!("prompt-file: {written} generations from {path}");
        return Ok(());
    }
    if let Some(prompt_text) = gen_prompt.as_deref() {
        let gen_bpe = Bpe::from_tokenizer_json(&tokenizer)?.with_merge_cap(32_768);
        let prompt_ids = gen_bpe.encode(prompt_text)?;
        if prompt_ids.is_empty() {
            return Err("--prompt encodes to no tokens".into());
        }
        if let Some(&bad) = prompt_ids.iter().find(|&&id| id >= vocab) {
            return Err(format!("prompt token {bad} is outside the {vocab}-token alphabet").into());
        }
        let refuse = gen_bpe.encode(" I don't know.")?;
        if let Some(&bad) = refuse.iter().find(|&&id| id >= vocab) {
            return Err(
                format!("refusal token {bad} is outside the {vocab}-token alphabet").into(),
            );
        }
        let mut ledger = if gen_ledger {
            from_prompt(
                prompt_text,
                &gen_bpe,
                &entity_mask,
                gen_ledger_interval,
                vocab,
            )?
        } else {
            Ledger::empty(gen_ledger_interval)
        };
        let mut session_store = match session_path.as_deref() {
            Some(path) => Some(match SessionStore::load(path) {
                Ok(store) => store,
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => SessionStore::new(),
                Err(error) => return Err(format!("session store {path}: {error}").into()),
            }),
            None => None,
        };
        let mut declared = 0usize;
        if ttt {
            let store = session_store
                .as_mut()
                .ok_or("--ttt needs --session with a store path")?;
            for turn in doc_turns(&prompt_ids, &token_bytes) {
                let text = tokens_text(&prompt_ids[turn.question.clone()], &token_bytes);
                if store.declare_sentence(&text) {
                    declared += 1;
                }
            }
        }
        let session_question = tokens_text(last_question(&prompt_ids, &token_bytes), &token_bytes);
        let session_value = session_store
            .as_ref()
            .and_then(|store| store.read(&session_question))
            .map(str::to_string);
        // Stage 4: the relation index returns the opposite side of a copula sentence. The older
        // sentence scan is the fallback behind `--corpus-span`. The read happens before the
        // session binding is used: a declaration the corpus contradicts is surfaced, not copied.
        let relation_span = if corpus_relation {
            relation_read.as_ref().and_then(|index| {
                index.read(last_question(&prompt_ids, &token_bytes), &token_bytes)
            })
        } else {
            None
        };
        let relation_text = relation_span.as_ref().map(|span| {
            let bytes: Vec<u8> = span
                .iter()
                .flat_map(|&id| gen_bpe.decode_bytes(&[id]).unwrap_or_default())
                .collect();
            String::from_utf8_lossy(&bytes).into_owned()
        });
        if let Some(text) = relation_text.as_ref() {
            println!("  relation span: {text:?}");
        }
        let contradiction = match (session_value.as_deref(), relation_text.as_deref()) {
            (Some(declared), Some(corpus)) => answers_contradict(declared, corpus)
                .then(|| (declared.to_string(), corpus.to_string())),
            (Some(declared), None) => corpus_contradiction(
                fit,
                &fit_ranges,
                last_question(&prompt_ids, &token_bytes),
                declared,
                &token_bytes,
                &stop,
                &cue,
            )
            .map(|value| (declared.to_string(), value)),
            _ => None,
        };
        if let Some((declared, corpus)) = contradiction.as_ref() {
            println!("  corpus contradiction: session {declared:?} vs corpus {corpus:?}, refused");
        }
        let session_answer = if contradiction.is_some() {
            None
        } else {
            session_value
                .as_deref()
                .map(|value| gen_bpe.encode(&format!(" {value}\n")))
        };
        let session_answer = match session_answer {
            Some(Ok(ids)) => {
                if let Some(&bad) = ids.iter().find(|&&id| id >= vocab) {
                    return Err(format!(
                        "session answer token {bad} is outside the {vocab}-token alphabet"
                    )
                    .into());
                }
                Some(ids)
            }
            Some(Err(error)) => return Err(format!("session answer: {error}").into()),
            None => None,
        };
        if let Some(store) = session_store.as_ref() {
            println!(
                "  session: {} slots after {declared} declarations, question {session_question:?}",
                store.slot_count()
            );
        }
        if let Some(answer) = session_answer.as_ref() {
            println!(
                "  session read: {session_question:?} -> {:?}",
                tokens_text(answer, &token_bytes)
            );
        }
        let corpus_span = if corpus_relation {
            relation_span
        } else if corpus_span_flag && answer_cue_at_end(&prompt_ids, &token_bytes) {
            corpus_sentence(
                fit,
                &fit_ranges,
                last_question(&prompt_ids, &token_bytes),
                &token_bytes,
                &stop,
                &cue,
            )
        } else {
            None
        };
        if let Some(span) = &corpus_span {
            if !corpus_relation {
                let bytes: Vec<u8> = span
                    .iter()
                    .flat_map(|&id| gen_bpe.decode_bytes(&[id]).unwrap_or_default())
                    .collect();
                println!("  corpus span: {:?}", String::from_utf8_lossy(&bytes));
            }
        }
        let gen_started = Instant::now();
        let attempts = if gen_temp > 0.0 {
            gen_attempts.max(1)
        } else {
            1
        };
        let mut runs: Vec<GenRun> = Vec::with_capacity(attempts);
        for attempt in 0..attempts {
            let seed = gen_seed.wrapping_add((attempt as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            runs.push(generate_chunk(
                &kn,
                &prompt_ids,
                gen_tokens,
                gen_temp,
                gen_top_k,
                seed,
                vocab,
                &decay,
                &patterns,
                alpha,
                doc_discount,
                depth_experts,
                phase_expert,
                class_read.as_ref(),
                plan_read.as_ref(),
                tape_read.as_ref(),
                reverse_read
                    .as_ref()
                    .map(|(p1, z)| (p1.as_slice(), z.as_slice())),
                count_attn_read.as_slice(),
                factors.low_rank.as_ref(),
                soft_model,
                long_candidates,
                session_answer.as_deref(),
                turn_read.as_ref(),
                corpus_span.as_deref(),
                contradiction.is_some(),
                attn_copy,
                &stop,
                &cue,
                &token_bytes,
                &refuse,
                &bucket_weights[0],
                experts,
                gen_show_top,
                gen_no_repeat,
                gen_no_abstain,
                gen_exact_base,
                if gen_exact_depth == 0 {
                    usize::MAX
                } else {
                    gen_exact_depth
                },
                suffix_index.as_ref(),
                gen_suffix_order,
                gen_suffix_floor,
                gen_suffix_min,
                gen_story.then_some((
                    gen_story_span,
                    gen_story_alpha,
                    gen_story_beta,
                    gen_story_window,
                )),
                gen_story_slot,
                gen_story_slot_depth,
                gen_story_stitch,
                gen_story_gate_depth,
                gen_story_anchor,
                gen_story_anchor_gap,
                gen_story_anchor_depth,
                gen_story_opener,
                gen_story_opener_chunks,
                gen_story_clause,
                gen_story_lead,
                gen_story_content_depth,
                gen_story_run_cap,
                gen_story_content_gate,
                gen_story_force_open,
                gen_story_bag_force,
                gen_story_kn,
                gen_story_smooth,
                if gen_story_slot || gen_story_stitch || gen_story_anchor || gen_story_opener != 0 {
                    content_mask.as_slice()
                } else {
                    &[]
                },
                gen_prompt_weight,
                gen_local_match_weight,
                retrieval_index
                    .as_ref()
                    .map(|index| (index, fit_ranges.as_slice(), fit, content_mask.as_slice())),
                gen_retrieval_weight,
                gen_retrieval_k,
                gen_retrieval_position_weight,
                gen_retrieval_window,
                &role_block,
                &mut ledger,
                threads,
            )?);
        }
        let gen_wall = gen_started.elapsed().as_secs_f64();
        let best = runs
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| {
                gen_rank(a)
                    .partial_cmp(&gen_rank(b))
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .map_or(0, |(index, _)| index);
        if attempts > 1 {
            for (index, run) in runs.iter().enumerate() {
                println!(
                    "  attempt {index}: rank {:?}, {} tokens, {:.3} bits",
                    gen_rank(run),
                    run.0.len(),
                    run.1
                );
            }
            println!("  selected attempt {best} of {attempts}");
        }
        let (sampled, bits_per_token, sum_error, top, attn_steps, turn_probe, abstain, provenance) =
            &runs[best];
        println!("  provenance: {provenance}");
        if let Some((top1, surprise)) = abstain {
            println!("  abstain: top-1 {top1:.3}, {surprise:.2} bits > {ABSTAIN_BITS:.2}, refused");
        }
        if let Some(probe) = turn_probe.as_ref() {
            let spell = |tokens: &[u32]| -> String {
                let bytes: Vec<u8> = tokens
                    .iter()
                    .flat_map(|&id| gen_bpe.decode_bytes(&[id]).unwrap_or_default())
                    .collect();
                String::from_utf8_lossy(&bytes).into_owned()
            };
            println!(
                "  turn read: {:?} u {} l {} r {:.2} -> {:?}",
                spell(&probe.key),
                probe.value,
                probe.lower,
                probe.log_odds,
                spell(&[probe.first])
            );
            println!(
                "  turn common: {:?} r {:.2} ({})",
                spell(&probe.common_key),
                probe.common_log_odds,
                if probe.common_log_odds > 0.0 {
                    "selects"
                } else {
                    "scalar axis, no read"
                }
            );
            let text: Vec<u8> = probe
                .span
                .iter()
                .flat_map(|&id| gen_bpe.decode_bytes(&[id]).unwrap_or_default())
                .collect();
            println!("  turn span: {:?}", String::from_utf8_lossy(&text));
        }
        let mut all = prompt_ids.clone();
        all.extend_from_slice(sampled);
        println!(
            "gen: prompt {} tokens, {} sampled in {gen_wall:.3} s ({:.1} tok/s), mean \
             {bits_per_token:.3} bits/mixture token, largest distribution-sum error {sum_error:.2e}",
            prompt_ids.len(),
            sampled.len(),
            sampled.len() as f64 / gen_wall.max(1e-9)
        );
        for (id, probability) in top {
            let bytes = gen_bpe.decode_bytes(&[*id])?;
            println!(
                "  first-step {probability:.4}  {:?}",
                String::from_utf8_lossy(&bytes)
            );
        }
        for (step, probe) in attn_steps.iter().enumerate() {
            let Some((id, agreement, key_count, distance, total, mix)) = probe else {
                continue;
            };
            let bytes = gen_bpe.decode_bytes(&[*id])?;
            println!(
                "  attn step {step}: mix {mix:.4}, agreement {agreement:.4}, key count \
                 {key_count}, distance {distance:.4}, weight {total:.2}, {:?}",
                String::from_utf8_lossy(&bytes)
            );
        }
        println!("{}", gen_bpe.decode(&all)?);
        if ttt {
            if let (Some(path), Some(store)) = (session_path.as_deref(), session_store.as_ref()) {
                store.save(path)?;
                println!("  session saved: {path} ({} slots)", store.slot_count());
            }
        }
    }
    println!("convex wall {:.1}s", started.elapsed().as_secs_f64());
    Ok(())
}
