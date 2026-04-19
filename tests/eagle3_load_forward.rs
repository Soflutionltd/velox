//! Eagle3 head loader + single-step forward smoke test.
//!
//! Uses the public `thoughtworks/Llama-3.2-3B-Instruct-Eagle3` checkpoint
//! at `~/.velox/models/Llama-3.2-3B-Instruct-Eagle3/`. Skipped if the
//! checkpoint isn't on disk.
//!
//! What we verify in this commit (phase 1):
//!   1. The loader maps every safetensors entry without error.
//!   2. The d2t / t2d shapes match the config.
//!   3. A forward over T=4 random fused features + embeddings produces
//!      `[T, draft_vocab]` logits that are finite.
//!   4. `draft_to_target` resolves a few sample draft ids without
//!      out-of-range errors.

#![cfg(all(feature = "candle-metal", target_os = "macos"))]

use candle_core::{DType, Device, Tensor};
use std::path::PathBuf;
use velox::paged::eagle3::{Eagle3Config, Eagle3Head};

fn checkpoint_dir() -> Option<PathBuf> {
    let home = std::env::var("HOME").ok()?;
    let p: PathBuf = format!("{}/.velox/models/Llama-3.2-3B-Instruct-Eagle3", home).into();
    if p.join("model.safetensors").exists() && p.join("config.json").exists() {
        Some(p)
    } else {
        None
    }
}

#[test]
fn eagle3_head_loads_and_forwards() {
    let Some(dir) = checkpoint_dir() else {
        eprintln!("Eagle3 checkpoint not found at ~/.velox/models/Llama-3.2-3B-Instruct-Eagle3 → skip");
        return;
    };

    let device = Device::new_metal(0).expect("metal device");
    let dtype = DType::BF16;

    let cfg = Eagle3Config::from_path(dir.join("config.json")).expect("parse config");
    eprintln!(
        "config: hidden={} draft_vocab={} target_vocab={} heads={}/{}",
        cfg.hidden_size,
        cfg.draft_vocab_size,
        cfg.vocab_size,
        cfg.num_attention_heads,
        cfg.num_key_value_heads
    );

    let head = Eagle3Head::load_from_path(&cfg, dir.join("model.safetensors"), dtype, &device)
        .expect("Eagle3Head::load_from_path");

    assert_eq!(head.d2t.dims(), &[cfg.draft_vocab_size]);
    assert_eq!(head.t2d.dims(), &[cfg.vocab_size]);
    eprintln!("loader OK: d2t {:?}, t2d {:?}", head.d2t.dims(), head.t2d.dims());

    let t = 4usize;
    let h = cfg.hidden_size;
    let fused = Tensor::randn(0f32, 0.02f32, (t, 3 * h), &device)
        .expect("randn fused")
        .to_dtype(dtype)
        .unwrap();
    let embed = Tensor::randn(0f32, 0.02f32, (t, h), &device)
        .expect("randn embed")
        .to_dtype(dtype)
        .unwrap();
    let logits = head.forward_step(&fused, &embed, 0).expect("forward_step");
    assert_eq!(logits.dims(), &[t, cfg.draft_vocab_size]);

    let logits_f32 = logits.to_dtype(DType::F32).unwrap();
    let flat: Vec<f32> = logits_f32.flatten_all().unwrap().to_vec1().unwrap();
    let n_finite = flat.iter().filter(|x| x.is_finite()).count();
    assert_eq!(
        n_finite,
        flat.len(),
        "all draft logits must be finite (got {} non-finite / {})",
        flat.len() - n_finite,
        flat.len()
    );

    let mn = flat.iter().cloned().fold(f32::INFINITY, f32::min);
    let mx = flat.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mean = flat.iter().sum::<f32>() / flat.len() as f32;
    eprintln!(
        "forward_step OK: logits[{}, {}] min={:.3} max={:.3} mean={:.3}",
        t, cfg.draft_vocab_size, mn, mx, mean
    );

    let sample_ids: Vec<u32> = vec![0, 1, 100, 5000, (cfg.draft_vocab_size as u32) - 1];
    let target_ids = head.draft_to_target(&sample_ids).expect("draft_to_target");
    assert_eq!(target_ids.len(), sample_ids.len());
    for &tid in &target_ids {
        assert!((tid as usize) < cfg.vocab_size);
    }
    eprintln!("draft_to_target OK: {:?} → {:?}", sample_ids, target_ids);
}
