//! Eagle3 vs target-only bench: greedy decode the same prompt twice
//! (target alone, then Eagle3 chain D=4) and report wall-clock tok/s.
//! Both paths use greedy argmax so the generated token sequences are
//! deterministic and identical when Eagle3 is bit-faithful.
//!
//! Skipped if either checkpoint isn't on disk:
//!   * `~/.velox/models/Llama-3.2-3B-Instruct-4bit/`
//!   * `~/.velox/models/Llama-3.2-3B-Instruct-Eagle3/`
//!
//! Run with:
//!   cargo test --release --features candle-metal \
//!     --test eagle3_vs_target_bench -- --ignored --nocapture

#![cfg(all(feature = "candle-metal", target_os = "macos"))]

use candle_core::{DType, Device, IndexOp, Tensor};
use candle_nn::VarBuilder;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;
use velox::paged::eagle3::{Eagle3Config, Eagle3Engine, Eagle3Head};
use velox::paged::llama::load_paged_llama;
use velox::paged::pages::{PagedKvCache, PagedKvConfig};
use velox::paged::qwen3::{BatchStep, PagedQwen3, SeqSlice};

const MAX_NEW: usize = 64;
const DRAFT_K: usize = 4;
const PAGE_SIZE: usize = 16;

fn model_dir(name: &str) -> Option<PathBuf> {
    let home = std::env::var("HOME").ok()?;
    let p: PathBuf = format!("{}/.velox/models/{}", home, name).into();
    if p.join("model.safetensors").exists() {
        Some(p)
    } else {
        None
    }
}

fn load_target(dir: &PathBuf, device: &Device, dtype: DType) -> Arc<PagedQwen3> {
    let vb = unsafe {
        VarBuilder::from_mmaped_safetensors(&[dir.join("model.safetensors")], dtype, device)
            .expect("VarBuilder target")
    };
    Arc::new(load_paged_llama(dir, vb).expect("load_paged_llama"))
}

fn make_pages(model: &PagedQwen3, device: &Device, dtype: DType, num_pages: usize) -> Arc<PagedKvCache> {
    let cfg = model.config();
    Arc::new(
        PagedKvCache::new(
            PagedKvConfig {
                num_layers: cfg.num_hidden_layers,
                num_kv_heads: cfg.num_key_value_heads,
                head_dim: cfg.head_dim,
                page_size: PAGE_SIZE,
                num_pages,
                dtype,
            },
            device,
        )
        .expect("pages"),
    )
}

fn argmax_u32(t: &Tensor) -> u32 {
    let v: Vec<f32> = t.to_dtype(DType::F32).unwrap().to_vec1().unwrap();
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate() {
        if x > best_v {
            best_v = x;
            best_i = i;
        }
    }
    best_i as u32
}

/// Greedy target-only decode. Returns (generated_tokens, elapsed).
fn target_only_decode(
    target: &PagedQwen3,
    pages: &PagedKvCache,
    prompt: &[u32],
    max_new: usize,
    eos: &[u32],
    device: &Device,
) -> (Vec<u32>, std::time::Duration) {
    let n = prompt.len();
    let needed_pages = (n + max_new + PAGE_SIZE - 1) / PAGE_SIZE;
    let blocks: Vec<u32> = pages.alloc(needed_pages).expect("alloc target pages");

    let prompt_t = Tensor::from_vec(prompt.to_vec(), (n,), device).unwrap();
    let pf_seqs = vec![SeqSlice {
        new_tokens: n,
        kv_offset: 0,
        block_table: &blocks,
    }];
    let pf_step = BatchStep {
        input_ids: &prompt_t,
        seqs: &pf_seqs,
    };

    // Warm-up + prefill (excluded from tok/s timer below).
    let logits_pf = target.forward(&pf_step, pages).unwrap();
    let mut last_token = argmax_u32(&logits_pf.i(0).unwrap());

    let mut generated: Vec<u32> = Vec::with_capacity(max_new);
    generated.push(last_token);
    let mut kv_len = n;

    let t0 = Instant::now();
    while generated.len() < max_new {
        if eos.contains(&last_token) {
            break;
        }
        let step_input = Tensor::from_vec(vec![last_token], (1,), device).unwrap();
        let step_seqs = vec![SeqSlice {
            new_tokens: 1,
            kv_offset: kv_len,
            block_table: &blocks,
        }];
        let step = BatchStep {
            input_ids: &step_input,
            seqs: &step_seqs,
        };
        let logits = target.forward(&step, pages).unwrap();
        last_token = argmax_u32(&logits.i(0).unwrap());
        generated.push(last_token);
        kv_len += 1;
    }
    let elapsed = t0.elapsed();

    pages.free_pages(blocks);
    (generated, elapsed)
}

#[test]
#[ignore = "needs Llama-3.2-3B-Instruct-4bit + Eagle3 head; run with --ignored"]
fn eagle3_vs_target_bench() {
    let Some(target_dir) = model_dir("Llama-3.2-3B-Instruct-4bit") else {
        eprintln!("Llama-3.2-3B-Instruct-4bit not found → skip");
        return;
    };
    let Some(head_dir) = model_dir("Llama-3.2-3B-Instruct-Eagle3") else {
        eprintln!("Llama-3.2-3B-Instruct-Eagle3 not found → skip");
        return;
    };

    let device = Device::new_metal(0).expect("metal");
    let dtype = DType::BF16;

    eprintln!("loading target {}…", target_dir.display());
    let target = load_target(&target_dir, &device, dtype);
    let pages_a = make_pages(&target, &device, dtype, 256);
    let pages_b = make_pages(&target, &device, dtype, 256);
    eprintln!(
        "target: {} layers, hidden={}, vocab={}",
        target.config().num_hidden_layers,
        target.config().hidden_size,
        target.config().vocab_size
    );

    eprintln!("loading head {}…", head_dir.display());
    let head_cfg = Eagle3Config::from_path(head_dir.join("config.json")).expect("head config");
    let head = Arc::new(
        Eagle3Head::load_from_path(&head_cfg, head_dir.join("model.safetensors"), dtype, &device)
            .expect("Eagle3Head::load_from_path"),
    );

    let n_layers = target.config().num_hidden_layers;
    let tap_layers: [usize; 3] = [2, n_layers / 2, n_layers - 3];

    // Same chat-formatted prompt as the e2e test.
    let prompt: Vec<u32> = vec![
        128000, 128006, 882, 128007, 271, 40, 1097, 264, 4221, 1646, 13, 21335, 757, 264, 2875, 22380,
        922, 264, 16013, 13, 128009, 128006, 78191, 128007, 271,
    ];
    let eos: Vec<u32> = vec![128001, 128008, 128009];

    // ---- Warm-up: small target forward to JIT pipelines. ----
    {
        let warm_blocks: Vec<u32> = pages_a.alloc(2).unwrap();
        let warm = Tensor::from_vec(prompt[..8].to_vec(), (8,), &device).unwrap();
        let seqs = vec![SeqSlice {
            new_tokens: 8,
            kv_offset: 0,
            block_table: &warm_blocks,
        }];
        let _ = target
            .forward(
                &BatchStep {
                    input_ids: &warm,
                    seqs: &seqs,
                },
                &pages_a,
            )
            .unwrap();
        pages_a.free_pages(warm_blocks);
    }

    // ---- 1) Target-only greedy decode ----
    eprintln!("\n=== Target-only greedy decode ({} new max) ===", MAX_NEW);
    let (target_gen, target_elapsed) =
        target_only_decode(&target, &pages_a, &prompt, MAX_NEW, &eos, &device);
    let target_tps = target_gen.len() as f64 / target_elapsed.as_secs_f64();
    eprintln!(
        "target-only: {} tokens in {:?} = {:.2} tok/s",
        target_gen.len(),
        target_elapsed,
        target_tps
    );
    eprintln!("  generated: {:?}", target_gen);

    // ---- 2) Eagle3 chain decode on a fresh page cache, sweeping D ----
    //
    // Different D values trade chain length (more drafts → more
    // committed tokens per round) against verify cost (D+1 target
    // forwards) and chain cost (D-1 head forwards). At our acc_0=53%
    // baseline, lower D often wins because the chain "tail" is rarely
    // accepted but always paid for.
    let mut best_eagle_tps = 0.0f64;
    let mut best_d = 0usize;
    let mut best_eagle_gen: Vec<u32> = Vec::new();
    for &d in &[2usize, 3, 4, 5] {
        eprintln!("\n=== Eagle3 chain decode (D={}) ===", d);
        // Each D run gets its own page cache (full reset).
        let pages = make_pages(&target, &device, dtype, 256);
        let engine = Eagle3Engine::new(target.clone(), pages.clone(), head.clone(), tap_layers)
            .expect("Eagle3Engine");
        let mut state = engine.prefill(&prompt).expect("prefill");

        let mut rounds = 0usize;
        let mut total_accepted = 0usize;
        let mut total_committed = 0usize;
        let mut pos_hits = vec![0usize; d];

        let t0 = Instant::now();
        while state.tokens.len() < prompt.len() + MAX_NEW {
            let outcome = engine.step(&mut state, d, &eos).expect("step");
            rounds += 1;
            total_accepted += outcome.accepted;
            total_committed += outcome.committed_tokens.len();
            for i in 0..d {
                if outcome.draft_candidates[i] == outcome.target_argmaxes[i] {
                    pos_hits[i] += 1;
                }
            }
            if outcome.stop {
                break;
            }
        }
        let eagle_elapsed = t0.elapsed();
        let eagle_new = state.tokens.len() - prompt.len();
        let eagle_tps = eagle_new as f64 / eagle_elapsed.as_secs_f64();
        let eagle_gen: Vec<u32> = state.tokens[prompt.len()..].to_vec();
        let acc_avg = total_accepted as f32 / rounds.max(1) as f32;
        let commit_avg = total_committed as f32 / rounds.max(1) as f32;

        eprintln!(
            "  D={}: {} tokens in {:?} = {:.2} tok/s",
            d, eagle_new, eagle_elapsed, eagle_tps
        );
        eprintln!(
            "  rounds={}, accepted_avg={:.2}/{}, committed_avg={:.2} tok/round",
            rounds, acc_avg, d, commit_avg
        );
        let pos_rates: Vec<String> = pos_hits
            .iter()
            .enumerate()
            .map(|(i, h)| format!("acc_{}={:.1}%", i, 100.0 * (*h as f32) / rounds as f32))
            .collect();
        eprintln!("  per-position: {}", pos_rates.join(", "));

        if eagle_tps > best_eagle_tps {
            best_eagle_tps = eagle_tps;
            best_d = d;
            best_eagle_gen = eagle_gen.clone();
        }
        engine.free(state);
    }

    // ---- 3) Side-by-side comparison ----
    let speedup = best_eagle_tps / target_tps;
    eprintln!("\n=== Comparison ===");
    eprintln!("target-only      : {:.2} tok/s", target_tps);
    eprintln!("eagle3 best D={}  : {:.2} tok/s", best_d, best_eagle_tps);
    eprintln!("speedup          : {:.2}x", speedup);

    // Bit-faithfulness check on the best Eagle3 run.
    let common = target_gen.len().min(best_eagle_gen.len());
    let mut first_diverge: Option<usize> = None;
    for i in 0..common {
        if target_gen[i] != best_eagle_gen[i] {
            first_diverge = Some(i);
            break;
        }
    }
    match first_diverge {
        None => eprintln!("\nbit-faithful over {} common tokens ✓", common),
        Some(i) => eprintln!(
            "\nDIVERGENCE at index {}: target={} eagle3={}",
            i, target_gen[i], best_eagle_gen[i]
        ),
    }

    // Don't gate the test on a hard speedup ratio while we tune
    // acceptance and verify cost — the bench is a tracker, not a
    // pass/fail gate.
    let _ = DRAFT_K; // silence unused-const lint when we sweep manually
}
