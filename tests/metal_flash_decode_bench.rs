//! Sprint 1 / Flash-Decoding — isolated bench.
//!
//! Measures `paged_decode_attention_flash` vs the legacy
//! `paged_decode_attention` for a range of kv_len, using chained
//! kernel calls (sync once per CHAIN) to amortize host-device sync
//! overhead — same methodology as `metal_per_kernel_gpu_bench`.

#![cfg(all(target_os = "macos", feature = "candle-metal"))]

use candle_core::{DType, Device, Tensor};
use std::time::Instant;
use velox::paged::metal_kernels::{
    flash_decode_pick_n_split, paged_decode_attention, paged_decode_attention_flash,
};

const ITERS: usize = 200;
const WARMUP: usize = 30;
const CHAIN: usize = 64;
const DTYPE: DType = DType::BF16;

fn metal_device() -> Device {
    Device::new_metal(0).unwrap()
}

fn rand_vec(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 33) as u32 as f32) / (u32::MAX as f32) - 0.5
        })
        .collect()
}

fn force_sync(t: &Tensor) {
    let _: Vec<f32> = t.flatten_all().unwrap()
        .to_dtype(DType::F32).unwrap()
        .to_vec1().unwrap();
}

fn time_chained<F: FnMut() -> Tensor>(mut f: F) -> f64 {
    for _ in 0..WARMUP {
        let mut last = f();
        for _ in 1..CHAIN {
            last = f();
        }
        force_sync(&last);
    }
    let t0 = Instant::now();
    for _ in 0..ITERS {
        let mut last = f();
        for _ in 1..CHAIN {
            last = f();
        }
        force_sync(&last);
    }
    let total_us = t0.elapsed().as_micros() as f64;
    let total_calls = (ITERS * CHAIN) as f64;
    total_us / total_calls
}

fn build_inputs(kv_len: usize) -> (Tensor, Tensor, Tensor, Tensor, Tensor, Device) {
    let dev = metal_device();
    let h_q = 16;
    let h_kv = 8;
    let head_dim = 128;
    let page_size = 16;
    let n_pages = kv_len.div_ceil(page_size).max(1);
    let max_blocks = n_pages;

    let q = Tensor::from_vec(
        rand_vec(h_q * head_dim, 1), (1, h_q, head_dim), &dev,
    ).unwrap().to_dtype(DTYPE).unwrap();
    let k_pool = Tensor::from_vec(
        rand_vec(n_pages * h_kv * page_size * head_dim, 2),
        (n_pages, h_kv, page_size, head_dim), &dev,
    ).unwrap().to_dtype(DTYPE).unwrap();
    let v_pool = Tensor::from_vec(
        rand_vec(n_pages * h_kv * page_size * head_dim, 3),
        (n_pages, h_kv, page_size, head_dim), &dev,
    ).unwrap().to_dtype(DTYPE).unwrap();
    let bt: Vec<u32> = (0..max_blocks as u32).collect();
    let bt_t = Tensor::from_vec(bt, (1, max_blocks), &dev).unwrap();
    let kv_lens = Tensor::from_vec(vec![kv_len as u32], 1, &dev).unwrap();
    (q, k_pool, v_pool, bt_t, kv_lens, dev)
}

fn bench_pair(kv_len: usize) {
    let (q, k_pool, v_pool, bt_t, kv_lens, _dev) = build_inputs(kv_len);
    let scale = 1.0 / 128.0_f32.sqrt();
    let n_split = flash_decode_pick_n_split(kv_len as u32);

    let baseline = time_chained(|| {
        paged_decode_attention(&q, &k_pool, &v_pool, &bt_t, &kv_lens, scale, 0).unwrap()
    });
    let flash = time_chained(|| {
        paged_decode_attention_flash(&q, &k_pool, &v_pool, &bt_t, &kv_lens, scale, 0, n_split)
            .unwrap()
    });

    // Also try a few hand-picked n_splits to find the sweet spot.
    let candidates: Vec<u32> = if kv_len < 64 { vec![] }
        else if kv_len < 256 { vec![2, 4, 8] }
        else if kv_len < 1024 { vec![4, 8, 16] }
        else { vec![8, 16, 32] };

    let mut best = (n_split, flash);
    for &ns in &candidates {
        if ns == n_split { continue; }
        let t = time_chained(|| {
            paged_decode_attention_flash(&q, &k_pool, &v_pool, &bt_t, &kv_lens, scale, 0, ns)
                .unwrap()
        });
        if t < best.1 { best = (ns, t); }
    }

    let speedup_default = baseline / flash;
    let speedup_best = baseline / best.1;
    println!(
        "  kv_len={:5}  baseline={:7.1} µs  | flash(n={:2})={:7.1} µs ({:.2}×)  | best(n={:2})={:7.1} µs ({:.2}×)",
        kv_len, baseline, n_split, flash, speedup_default, best.0, best.1, speedup_best,
    );
}

#[test]
fn bench_flash_decode_vs_baseline() {
    println!();
    println!("=== Sprint 1 — Flash-Decoding micro-bench (Qwen3-0.6B shapes) ===");
    println!("    h_q=16 h_kv=8 head_dim=128 page_size=16 dtype=BF16");
    println!();
    for &kv_len in &[16usize, 64, 128, 256, 512, 1024, 2048, 4096] {
        bench_pair(kv_len);
    }
    println!();
}
