//! Eagle3 end-to-end test: loads target Llama-3.2-3B-Instruct-4bit
//! plus the matching public Eagle3 head and runs a few speculative
//! rounds to verify (a) the wiring works, (b) acceptance is non-zero,
//! (c) committed token ids are in vocab range. We log timing info but
//! don't assert speedup (single-thread CI varies).
//!
//! Skipped if either checkpoint isn't on disk:
//!   * `~/.velox/models/Llama-3.2-3B-Instruct-4bit/`
//!   * `~/.velox/models/Llama-3.2-3B-Instruct-Eagle3/`

#![cfg(all(feature = "candle-metal", target_os = "macos"))]

use candle_core::{DType, Device};
use candle_nn::VarBuilder;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;
use velox::paged::eagle3::{Eagle3Config, Eagle3Engine, Eagle3Head};
use velox::paged::llama::load_paged_llama;
use velox::paged::pages::{PagedKvCache, PagedKvConfig};
use velox::paged::qwen3::PagedQwen3;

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
                page_size: 16,
                num_pages,
                dtype,
            },
            device,
        )
        .expect("pages"),
    )
}

#[test]
#[ignore = "needs Llama-3.2-3B-Instruct-4bit + Eagle3 head on disk; run with --ignored"]
fn eagle3_e2e_runs_and_accepts() {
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
    let target_pages = make_pages(&target, &device, dtype, 256);
    eprintln!(
        "target loaded: {} layers, hidden={}, vocab={}",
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
    eprintln!(
        "head loaded: hidden={}, draft_vocab={}, target_vocab={}",
        head.cfg.hidden_size, head.cfg.draft_vocab_size, head.cfg.vocab_size
    );

    // SGLang default fusion convention for Llama (llama.py:787):
    //   layers_to_capture = [2, num_layers // 2, num_layers - 3]
    // For Llama-3.2-3B (28 layers) -> [2, 14, 25].
    // The thoughtworks/Llama-3.2-3B-Instruct-Eagle3 head is trained
    // with this exact convention, so any deviation costs acceptance.
    let n_layers = target.config().num_hidden_layers;
    let tap_layers: [usize; 3] = [2, n_layers / 2, n_layers - 3];
    eprintln!("tap layers: {:?} (out of {})", tap_layers, n_layers);

    let engine = Eagle3Engine::new(target.clone(), target_pages.clone(), head.clone(), tap_layers)
        .expect("Eagle3Engine");

    // Llama-3 chat-formatted "Tell me a short joke" prompt-ish; we
    // don't care about content, just that decoding produces sensible
    // tokens. Llama-3 BOS=128000.
    let prompt: Vec<u32> = vec![
        128000, 128006, 882, 128007, 271, 40, 1097, 264, 4221, 1646, 13, 21335, 757, 264, 2875, 22380,
        922, 264, 16013, 13, 128009, 128006, 78191, 128007, 271,
    ];
    let max_new = 32usize;
    // D=2 found to be the throughput sweet spot at our current acc_0
    // (~50 %): chain tail rarely accepted, paid for every round.
    // See `eagle3_vs_target_bench` for the full D∈{2,3,4,5} sweep.
    let draft_k = 2usize;
    let eos: Vec<u32> = vec![128001, 128008, 128009];

    eprintln!("prefill (prompt_len={})…", prompt.len());
    let t_pf = Instant::now();
    let mut state = engine.prefill(&prompt).expect("prefill");
    eprintln!(
        "prefill OK in {:?}: kv_len={}, last_token={}",
        t_pf.elapsed(),
        state.kv_len,
        state.last_token
    );
    // SGLang convention: target processes the full prompt (n tokens),
    // then we greedily commit one first_new_token from target's last
    // logit. So after prefill: kv_len == n and tokens.len() == n + 1.
    assert_eq!(state.kv_len, prompt.len());
    assert_eq!(state.tokens.len(), prompt.len() + 1);

    eprintln!("decoding {} new tokens, draft_k={}…", max_new, draft_k);
    let t0 = Instant::now();
    let mut rounds = 0usize;
    let mut total_accepted = 0usize;
    let mut total_committed = 0usize;
    // Per-position acceptance counters: pos_hits[i] = number of rounds
    // where draft candidate at position i matched the target argmax at
    // position i. Lets us spot whether acc_0 alone is broken (head bug)
    // or the chain falls off after position 0 (recurrent state bug).
    let mut pos_hits = vec![0usize; draft_k];
    while state.tokens.len() < prompt.len() + max_new {
        let outcome = engine.step(&mut state, draft_k, &eos).expect("step");
        rounds += 1;
        total_accepted += outcome.accepted;
        total_committed += outcome.committed_tokens.len();
        for i in 0..draft_k {
            if outcome.draft_candidates[i] == outcome.target_argmaxes[i] {
                pos_hits[i] += 1;
            }
        }
        if outcome.stop {
            eprintln!("EOS hit at round {}, stopping", rounds);
            break;
        }
    }
    let elapsed = t0.elapsed();

    let new_tokens = state.tokens.len() - prompt.len();
    let tps = new_tokens as f64 / elapsed.as_secs_f64();
    let acc_avg = total_accepted as f32 / rounds.max(1) as f32;
    let commit_avg = total_committed as f32 / rounds.max(1) as f32;
    eprintln!(
        "Eagle3 decode: {} new tokens in {:?} = {:.1} tok/s",
        new_tokens, elapsed, tps
    );
    eprintln!(
        "  rounds={}, accepted_avg={:.2}/{}, committed_avg={:.2} tok/round",
        rounds, acc_avg, draft_k, commit_avg
    );
    let pos_rates: Vec<String> = pos_hits
        .iter()
        .enumerate()
        .map(|(i, h)| format!("acc_{}={:.1}%", i, 100.0 * (*h as f32) / rounds as f32))
        .collect();
    eprintln!("  per-position: {}", pos_rates.join(", "));
    eprintln!("  generated: {:?}", &state.tokens[prompt.len()..]);

    // Sanity asserts.
    assert!(rounds > 0, "must have run ≥ 1 round");
    assert!(
        total_committed >= rounds,
        "every round commits ≥ 1 (bonus)"
    );
    assert!(
        total_committed <= rounds * (draft_k + 1),
        "no round can commit more than draft_k+1 tokens"
    );
    let target_vocab = target.config().vocab_size as u32;
    for &t in &state.tokens[prompt.len()..] {
        assert!(t < target_vocab, "out-of-vocab token id {}", t);
    }

    // Eagle3 with a quality-matched head should accept ≥ 1 token on
    // average for natural-language prompts. If we're below that,
    // something is very wrong (wrong fusion layers, wrong d2t, etc.).
    assert!(
        acc_avg >= 0.5,
        "acceptance avg {:.2} too low — Eagle3 wiring likely broken",
        acc_avg
    );

    engine.free(state);
}
