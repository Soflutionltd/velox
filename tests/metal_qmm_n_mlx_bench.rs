//! Microbench: `qmm_n_mlx_g64` (M-extended qmv) vs the existing Velox
//! dispatcher (which falls back to v2 / naive depending on M and shape).
//!
//! Forces the MLX backend via `VELOX_QMM_BACKEND={velox, mlx}` and
//! measures GPU wall time over a few hot iterations on Qwen3-shape
//! projections in the M ∈ [2, 8] band — where the Eagle3 verify pass,
//! 2-stream batched decode, and tree-attention scheduler all land.
//!
//! Run with:
//!
//!   cargo test --release --features candle-metal \
//!       --test metal_qmm_n_mlx_bench -- --nocapture --test-threads=1
//!
//! Prints a table; not gated on a perf threshold so it never fails CI.

#![cfg(all(target_os = "macos", feature = "candle-metal"))]

use candle_core::{DType, Device, Tensor};
use std::time::Instant;
use velox::paged::metal_kernels::qmm_4bit;

fn rand_vec(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 33) as u32 as f32) / (u32::MAX as f32) - 0.5
        })
        .collect()
}

fn quantize(w: &[f32], n: usize, k: usize, g: usize) -> (Vec<u32>, Vec<f32>, Vec<f32>) {
    assert_eq!(w.len(), n * k);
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

fn time_backend(
    label: &str,
    backend: &str,
    dev: &Device,
    m: usize,
    n: usize,
    k: usize,
    g: usize,
    iters: usize,
) -> f64 {
    std::env::set_var("VELOX_QMM_BACKEND", backend);
    let dtype = DType::BF16;
    let x = Tensor::from_vec(rand_vec(m * k, 1), (m, k), dev)
        .unwrap()
        .to_dtype(dtype)
        .unwrap();
    let w = rand_vec(n * k, 2);
    let (qw, sc, bi) = quantize(&w, n, k, g);
    let qw_t = Tensor::from_vec(qw, (n, k / 8), dev).unwrap();
    let sc_t = Tensor::from_vec(sc, (n, k / g), dev)
        .unwrap()
        .to_dtype(dtype)
        .unwrap();
    let bi_t = Tensor::from_vec(bi, (n, k / g), dev)
        .unwrap()
        .to_dtype(dtype)
        .unwrap();

    for _ in 0..3 {
        let y = qmm_4bit(&x, &qw_t, &sc_t, &bi_t, None, g).unwrap();
        let _ = y.to_device(&Device::Cpu).unwrap();
    }

    let start = Instant::now();
    for _ in 0..iters {
        let y = qmm_4bit(&x, &qw_t, &sc_t, &bi_t, None, g).unwrap();
        let _ = y.to_device(&Device::Cpu).unwrap();
    }
    let elapsed = start.elapsed().as_secs_f64();
    let avg_ms = elapsed * 1000.0 / iters as f64;
    println!("  {label:<14}  M={m:<3} N={n:<5} K={k:<5}  {avg_ms:>8.3} ms/iter");
    avg_ms
}

#[test]
fn bench_qmm_n_mlx_vs_velox_small_m() {
    let dev = Device::new_metal(0).unwrap();
    let g = 64;
    let iters = 50;

    // Small-M shapes that hit the verify / batched-decode regime.
    // K must be %512 and N must be %8 for the MLX kernel to be eligible.
    let cases: &[(usize, usize, usize)] = &[
        (2, 1024, 1024),   // M=2 batched decode
        (3, 1024, 1024),   // M=3 Eagle3 D=2 verify (attn proj)
        (3, 4096, 1024),   // M=3 verify (lm_head-ish narrow K)
        (3, 3072, 1024),   // M=3 verify (MLP up)
        (4, 1024, 1024),   // M=4 Eagle3 D=3 verify
        (5, 3072, 1024),   // M=5 Eagle3 D=4 verify
        (8, 1024, 1024),   // M=8 max supported
        (8, 8192, 1024),   // M=8 wide N (gate proj-ish)
    ];

    println!("\nqmm_4bit dispatcher: velox-native vs MLX-ported (qmm_n_mlx_g64)");
    for &(m, n, k) in cases {
        let v = time_backend("velox-native", "velox", &dev, m, n, k, g, iters);
        let mlx = time_backend("mlx-qmm_n",   "mlx",   &dev, m, n, k, g, iters);
        let speedup = v / mlx;
        println!(
            "  -> M={m:<3} N={n:<5} K={k:<5}  speedup mlx/velox = {:.2}x\n",
            speedup
        );
    }

    std::env::remove_var("VELOX_QMM_BACKEND");
}
