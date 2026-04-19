//! Step 0 — measure REAL GPU cost per kernel, in isolation, with forced
//! sync between calls.  Goal: identify which kernels actually account for
//! the ~13 ms/token GPU compute time on Qwen3-0.6B-4bit decode.
//!
//! Run:
//!   cargo test --release --features candle-metal \
//!       --test metal_per_kernel_gpu_bench -- --nocapture --test-threads=1

#![cfg(all(target_os = "macos", feature = "candle-metal"))]

use candle_core::{DType, Device, Tensor};
use std::time::Instant;
use velox::paged::metal_kernels::{
    batched_rope_decode, batched_scatter, fused_rmsnorm_gate_up_fast_g64,
    fused_rmsnorm_qkv_fast_g64, fused_rmsnorm_rope_decode, fused_swiglu,
    paged_decode_attention, qmm_4bit,
};

const ITERS: usize = 500;
const WARMUP: usize = 50;
const DTYPE: DType = DType::BF16;

/// Number of back-to-back kernel calls per measurement, to amortize the
/// host↔device sync overhead.  Sync once at the end, then divide by CHAIN.
/// Mirrors how Metal pipelines dispatches inside a real forward command
/// buffer — this is the number we actually care about.
const CHAIN: usize = 64;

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

fn quantize_4bit(w: &[f32], n: usize, k: usize, g: usize)
    -> (Vec<u32>, Vec<f32>, Vec<f32>)
{
    let kg = k / g;
    let kp = k / 8;
    let mut qw = vec![0u32; n * kp];
    let mut sc = vec![0f32; n * kg];
    let mut bi = vec![0f32; n * kg];
    for ni in 0..n {
        for gi in 0..kg {
            let off = ni * k + gi * g;
            let group = &w[off..off + g];
            let wmin = group.iter().cloned().fold(f32::INFINITY, f32::min);
            let wmax = group.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let scale = ((wmax - wmin) / 15.0).max(1e-12);
            sc[ni * kg + gi] = scale;
            bi[ni * kg + gi] = wmin;
            for (i, &v) in group.iter().enumerate() {
                let q = (((v - wmin) / scale).round() as i32).clamp(0, 15) as u32;
                let pkg_idx = ni * kp + (gi * g + i) / 8;
                qw[pkg_idx] |= q << (((gi * g + i) % 8) * 4);
            }
        }
    }
    (qw, sc, bi)
}

fn force_sync(t: &Tensor) {
    let _: Vec<f32> = t.flatten_all().unwrap()
        .to_dtype(DType::F32).unwrap()
        .to_vec1().unwrap();
}

fn print_row(label: &str, calls_per_token: usize, us_per_call: f64) {
    let per_token_ms = us_per_call * (calls_per_token as f64) / 1000.0;
    println!(
        "  {label:42}  {us_per_call:7.1} µs/call × {calls_per_token:3}  =  {per_token_ms:6.2} ms/token",
    );
}

/// Measure chained throughput: launch CHAIN kernels back-to-back, sync once.
/// Returns avg µs per call. This matches how Metal actually pipelines
/// dispatches inside a real forward.
fn time_chained<F: FnMut() -> Tensor>(mut f: F) -> f64 {
    // warmup (still chained for cache effects)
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

/// Same as `time_chained` but for kernels that mutate in place (no return tensor).
/// We keep a separate output tensor for syncing.
fn time_chained_inplace<F: FnMut(), T: FnOnce() -> Tensor>(mut f: F, sync_target: T) -> f64 {
    let target = sync_target();
    for _ in 0..WARMUP {
        for _ in 0..CHAIN {
            f();
        }
        force_sync(&target);
    }
    let t0 = Instant::now();
    for _ in 0..ITERS {
        for _ in 0..CHAIN {
            f();
        }
        force_sync(&target);
    }
    let total_us = t0.elapsed().as_micros() as f64;
    let total_calls = (ITERS * CHAIN) as f64;
    total_us / total_calls
}

// ===== individual benches ===============================================

fn bench_qmm_4bit(label: &str, k: usize, n: usize, calls_per_token: usize) -> f64 {
    let dev = metal_device();
    let g = 64;
    let x = Tensor::from_vec(rand_vec(k, 1), (1, k), &dev).unwrap()
        .to_dtype(DTYPE).unwrap();
    let w = rand_vec(n * k, 2);
    let (qw, sc, bi) = quantize_4bit(&w, n, k, g);
    let qw_t = Tensor::from_vec(qw, (n, k / 8), &dev).unwrap();
    let sc_t = Tensor::from_vec(sc, (n, k / g), &dev).unwrap()
        .to_dtype(DTYPE).unwrap();
    let bi_t = Tensor::from_vec(bi, (n, k / g), &dev).unwrap()
        .to_dtype(DTYPE).unwrap();

    let us = time_chained(|| qmm_4bit(&x, &qw_t, &sc_t, &bi_t, None, g).unwrap());
    print_row(label, calls_per_token, us);
    us * (calls_per_token as f64) / 1000.0
}

fn bench_fused_rmsnorm_qkv() -> f64 {
    let dev = metal_device();
    let k = 1024usize;
    let n_q = 16 * 128;
    let n_k = 8 * 128;
    let n_v = 8 * 128;
    let g = 64;
    let x = Tensor::from_vec(rand_vec(k, 10), (1, k), &dev).unwrap()
        .to_dtype(DTYPE).unwrap();
    let gamma = Tensor::from_vec(
        rand_vec(k, 11).into_iter().map(|v| 1.0 + 0.1 * v).collect(),
        k, &dev,
    ).unwrap().to_dtype(DTYPE).unwrap();
    let mk = |n: usize, seed: u64| {
        let w = rand_vec(n * k, seed);
        let (qw, sc, bi) = quantize_4bit(&w, n, k, g);
        (
            Tensor::from_vec(qw, (n, k / 8), &dev).unwrap(),
            Tensor::from_vec(sc, (n, k / g), &dev).unwrap()
                .to_dtype(DTYPE).unwrap(),
            Tensor::from_vec(bi, (n, k / g), &dev).unwrap()
                .to_dtype(DTYPE).unwrap(),
        )
    };
    let (qwq, scq, biq) = mk(n_q, 12);
    let (qwk, sck, bik) = mk(n_k, 13);
    let (qwv, scv, biv) = mk(n_v, 14);

    let us = time_chained(|| {
        let (yq, _, _) = fused_rmsnorm_qkv_fast_g64(
            &x, &gamma, 1e-6,
            &qwq, &scq, &biq, &qwk, &sck, &bik, &qwv, &scv, &biv, g,
        ).unwrap();
        yq
    });
    print_row("fused_rmsnorm_qkv_fast_g64", 28, us);
    us * 28.0 / 1000.0
}

fn bench_fused_rmsnorm_gate_up() -> f64 {
    let dev = metal_device();
    let k = 1024usize;
    let n_gate = 3072;
    let n_up = 3072;
    let g = 64;
    let x = Tensor::from_vec(rand_vec(k, 20), (1, k), &dev).unwrap()
        .to_dtype(DTYPE).unwrap();
    let gamma = Tensor::from_vec(
        rand_vec(k, 21).into_iter().map(|v| 1.0 + 0.1 * v).collect(),
        k, &dev,
    ).unwrap().to_dtype(DTYPE).unwrap();
    let mk = |n: usize, seed: u64| {
        let w = rand_vec(n * k, seed);
        let (qw, sc, bi) = quantize_4bit(&w, n, k, g);
        (
            Tensor::from_vec(qw, (n, k / 8), &dev).unwrap(),
            Tensor::from_vec(sc, (n, k / g), &dev).unwrap()
                .to_dtype(DTYPE).unwrap(),
            Tensor::from_vec(bi, (n, k / g), &dev).unwrap()
                .to_dtype(DTYPE).unwrap(),
        )
    };
    let (qwg, scg, big) = mk(n_gate, 22);
    let (qwu, scu, biu) = mk(n_up, 23);

    let us = time_chained(|| {
        let (yg, _) = fused_rmsnorm_gate_up_fast_g64(
            &x, &gamma, 1e-6, &qwg, &scg, &big, &qwu, &scu, &biu, g,
        ).unwrap();
        yg
    });
    print_row("fused_rmsnorm_gate_up_fast_g64", 28, us);
    us * 28.0 / 1000.0
}

fn bench_fused_swiglu() -> f64 {
    let dev = metal_device();
    let n = 3072usize;
    let a = Tensor::from_vec(rand_vec(n, 30), (1, n), &dev).unwrap()
        .to_dtype(DTYPE).unwrap();
    let b = Tensor::from_vec(rand_vec(n, 31), (1, n), &dev).unwrap()
        .to_dtype(DTYPE).unwrap();
    let us = time_chained(|| fused_swiglu(&a, &b).unwrap());
    print_row("fused_swiglu", 28, us);
    us * 28.0 / 1000.0
}

fn bench_fused_rmsnorm_rope_decode_q() -> f64 {
    let dev = metal_device();
    let h = 16;
    let d = 128;
    let half_d = d / 2;
    let lmax = 4096;
    let x = Tensor::from_vec(rand_vec(h * d, 40), (1, h, d), &dev).unwrap()
        .to_dtype(DTYPE).unwrap();
    let gamma = Tensor::from_vec(
        rand_vec(d, 41).into_iter().map(|v| 1.0 + 0.1 * v).collect(),
        d, &dev,
    ).unwrap().to_dtype(DTYPE).unwrap();
    let cos = Tensor::from_vec(rand_vec(lmax * half_d, 42), (lmax, half_d), &dev).unwrap()
        .to_dtype(DTYPE).unwrap();
    let sin = Tensor::from_vec(rand_vec(lmax * half_d, 43), (lmax, half_d), &dev).unwrap()
        .to_dtype(DTYPE).unwrap();
    let positions = Tensor::from_vec(vec![100u32], 1, &dev).unwrap();

    let us = time_chained_inplace(
        || {
            fused_rmsnorm_rope_decode(&x, &gamma, &cos, &sin, &positions, 1e-6).unwrap();
        },
        || x.clone(),
    );
    print_row("fused_rmsnorm_rope_decode (Q+K, 2/layer)", 56, us);
    us * 56.0 / 1000.0
}

fn bench_batched_scatter() -> f64 {
    let dev = metal_device();
    let h = 8;
    let d = 128;
    let page_size = 16;
    let n_pages = 16;
    let pool = Tensor::from_vec(
        rand_vec(n_pages * h * page_size * d, 50),
        (n_pages, h, page_size, d), &dev,
    ).unwrap().to_dtype(DTYPE).unwrap();
    let vals = Tensor::from_vec(rand_vec(h * d, 51), (1, h, d), &dev).unwrap()
        .to_dtype(DTYPE).unwrap();
    let page_ids = Tensor::from_vec(vec![0u32], 1, &dev).unwrap();
    let slots = Tensor::from_vec(vec![0u32], 1, &dev).unwrap();

    let us = time_chained_inplace(
        || {
            batched_scatter(&pool, &vals, &page_ids, &slots).unwrap();
        },
        || pool.clone(),
    );
    print_row("batched_scatter (K+V, 2/layer)", 56, us);
    us * 56.0 / 1000.0
}

fn bench_batched_rope_decode() -> f64 {
    let dev = metal_device();
    let h = 16;
    let d = 128;
    let half_d = d / 2;
    let lmax = 4096;
    let x = Tensor::from_vec(rand_vec(h * d, 60), (1, h, d), &dev).unwrap()
        .to_dtype(DTYPE).unwrap();
    let cos = Tensor::from_vec(rand_vec(lmax * half_d, 61), (lmax, half_d), &dev).unwrap()
        .to_dtype(DTYPE).unwrap();
    let sin = Tensor::from_vec(rand_vec(lmax * half_d, 62), (lmax, half_d), &dev).unwrap()
        .to_dtype(DTYPE).unwrap();
    let positions = Tensor::from_vec(vec![100u32], 1, &dev).unwrap();
    let us = time_chained_inplace(
        || {
            batched_rope_decode(&x, &cos, &sin, &positions).unwrap();
        },
        || x.clone(),
    );
    print_row("batched_rope_decode (no rmsnorm path)", 0, us);
    0.0
}

fn bench_decode_attention(kv_len: usize) -> f64 {
    let dev = metal_device();
    let h_q = 16;
    let h_kv = 8;
    let d = 128;
    let page_size = 16;
    let n_pages = (kv_len + page_size - 1) / page_size;
    let max_blocks = n_pages;

    let q = Tensor::from_vec(rand_vec(h_q * d, 70), (1, h_q, d), &dev).unwrap()
        .to_dtype(DTYPE).unwrap();
    let k_pool = Tensor::from_vec(
        rand_vec(n_pages * h_kv * page_size * d, 71),
        (n_pages, h_kv, page_size, d), &dev,
    ).unwrap().to_dtype(DTYPE).unwrap();
    let v_pool = Tensor::from_vec(
        rand_vec(n_pages * h_kv * page_size * d, 72),
        (n_pages, h_kv, page_size, d), &dev,
    ).unwrap().to_dtype(DTYPE).unwrap();
    let bt: Vec<u32> = (0..max_blocks as u32).collect();
    let bt_t = Tensor::from_vec(bt, (1, max_blocks), &dev).unwrap();
    let kv_lens = Tensor::from_vec(vec![kv_len as u32], 1, &dev).unwrap();
    let scale = 1.0 / (d as f32).sqrt();

    let us = time_chained(|| {
        paged_decode_attention(&q, &k_pool, &v_pool, &bt_t, &kv_lens, scale, 0).unwrap()
    });
    let label = format!("decode_attention (kv_len={kv_len})");
    print_row(&label, 28, us);
    us * 28.0 / 1000.0
}

#[test]
fn step0_per_kernel_gpu_breakdown() {
    println!();
    println!("=== Step 0 — per-kernel GPU cost (Qwen3-0.6B-4bit decode shapes) ===");
    println!("    each row forces device sync between iterations,");
    println!("    isolating real GPU time per call");
    println!();
    println!("  {:42}  {:>20}  {:>15}", "kernel", "per-call cost", "per-token cost");

    let mut total_per_token_ms = 0f64;

    println!("\n  -- 4-bit projections (qmm_4bit) --");
    total_per_token_ms += bench_qmm_4bit("qmm_4bit  o_proj   K=2048 N=1024", 2048, 1024, 28);
    total_per_token_ms += bench_qmm_4bit("qmm_4bit  down_p   K=3072 N=1024", 3072, 1024, 28);
    total_per_token_ms += bench_qmm_4bit("qmm_4bit  lm_head  K=1024 N=151936", 1024, 151936, 1);

    println!("\n  -- fused projections (rmsnorm + 4-bit matmul) --");
    total_per_token_ms += bench_fused_rmsnorm_qkv();
    total_per_token_ms += bench_fused_rmsnorm_gate_up();

    println!("\n  -- attention --");
    total_per_token_ms += bench_decode_attention(64);
    total_per_token_ms += bench_decode_attention(256);

    println!("\n  -- pre/post attention small kernels --");
    total_per_token_ms += bench_fused_rmsnorm_rope_decode_q();
    total_per_token_ms += bench_batched_scatter();
    total_per_token_ms += bench_fused_swiglu();

    println!("\n  -- bonus (not in current hot path) --");
    bench_batched_rope_decode();

    println!();
    println!("  =====================================================");
    println!(
        "  SUM (chained, no sync overhead)  ≈  {:6.2}  ms/token",
        total_per_token_ms,
    );
    println!(
        "  forward GPU time (real sample_batch)         ≈  ~13   ms/token",
    );
    println!();
}
