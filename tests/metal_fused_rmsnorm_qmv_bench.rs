//! Microbench: fused RMSNorm+qmv vs chained (RMSNorm; qmv_fast) — M=1.
//!
//! Both pipelines produce identical output (covered by the parity test).
//! This bench measures wall-clock per-iter latency for a single token
//! decode across realistic projection shapes.  Run with:
//!
//!   cargo test --release --features candle-metal \
//!       --test metal_fused_rmsnorm_qmv_bench -- --nocapture --test-threads=1
//!
//! Output is informational; never fails CI.

#![cfg(all(target_os = "macos", feature = "candle-metal"))]

use candle_core::{DType, Device, Tensor};
use std::time::Instant;
use velox::paged::metal_kernels::{fused_rmsnorm_qmv_fast_g64, qmv_fast_mlx_g64};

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

/// Reference chained pipeline: (rms_norm, gamma) then qmv_fast.
fn chained_rmsnorm_qmv(
    x: &Tensor,
    gamma: &Tensor,
    eps: f32,
    qweight: &Tensor,
    scales: &Tensor,
    biases: &Tensor,
    g: usize,
) -> Tensor {
    let h = candle_nn::ops::rms_norm(x, gamma, eps).unwrap();
    qmv_fast_mlx_g64(&h, qweight, scales, biases, g).unwrap()
}

fn bench_chained(
    dev: &Device,
    n: usize,
    k: usize,
    g: usize,
    iters: usize,
) -> f64 {
    let dtype = DType::BF16;
    let x = Tensor::from_vec(rand_vec(k, 1), (1, k), dev)
        .unwrap()
        .to_dtype(dtype)
        .unwrap();
    let gamma = Tensor::from_vec(
        rand_vec(k, 7).into_iter().map(|v| 1.0 + 0.1 * v).collect(),
        k,
        dev,
    )
    .unwrap()
    .to_dtype(dtype)
    .unwrap();
    let eps = 1e-6f32;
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

    for _ in 0..5 {
        let y = chained_rmsnorm_qmv(&x, &gamma, eps, &qw_t, &sc_t, &bi_t, g);
        let _ = y.to_device(&Device::Cpu).unwrap();
    }
    let start = Instant::now();
    for _ in 0..iters {
        let y = chained_rmsnorm_qmv(&x, &gamma, eps, &qw_t, &sc_t, &bi_t, g);
        let _ = y.to_device(&Device::Cpu).unwrap();
    }
    start.elapsed().as_secs_f64() * 1_000_000.0 / iters as f64
}

fn bench_fused(
    dev: &Device,
    n: usize,
    k: usize,
    g: usize,
    iters: usize,
) -> f64 {
    let dtype = DType::BF16;
    let x = Tensor::from_vec(rand_vec(k, 1), (1, k), dev)
        .unwrap()
        .to_dtype(dtype)
        .unwrap();
    let gamma = Tensor::from_vec(
        rand_vec(k, 7).into_iter().map(|v| 1.0 + 0.1 * v).collect(),
        k,
        dev,
    )
    .unwrap()
    .to_dtype(dtype)
    .unwrap();
    let eps = 1e-6f32;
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

    for _ in 0..5 {
        let y =
            fused_rmsnorm_qmv_fast_g64(&x, &gamma, eps, &qw_t, &sc_t, &bi_t, g).unwrap();
        let _ = y.to_device(&Device::Cpu).unwrap();
    }
    let start = Instant::now();
    for _ in 0..iters {
        let y =
            fused_rmsnorm_qmv_fast_g64(&x, &gamma, eps, &qw_t, &sc_t, &bi_t, g).unwrap();
        let _ = y.to_device(&Device::Cpu).unwrap();
    }
    start.elapsed().as_secs_f64() * 1_000_000.0 / iters as f64
}

#[test]
fn bench_fused_rmsnorm_qmv_decode_shapes() {
    let dev = Device::new_metal(0).unwrap();
    let g = 64;
    let iters = 300;

    // Real M=1 decode shapes (RMSNorm-fed projections only).
    // ln1 -> q_proj/k_proj/v_proj   (hidden -> n_head*d / n_kv*d)
    // ln2 -> gate_proj/up_proj      (hidden -> intermediate)
    let cases: &[(&str, usize, usize)] = &[
        ("Q3-0.6 q_proj  ", 2048, 1024),
        ("Q3-0.6 kv_proj ", 1024, 1024),
        ("Q3-0.6 gate/up ", 3072, 1024),
        ("Q3-4   q_proj  ", 2048, 2048), // hidden=2048 in some 4B variants
        ("L8     q_proj  ", 4096, 4096),
        ("L8     gate/up ", 14336, 4096),
        ("Phi3   q_proj  ", 3072, 3072),
        ("Phi3   gate/up ", 8192, 3072),
    ];

    println!(
        "\nFused RMSNorm+qmv vs chained (rms_norm + qmv_fast) — bf16, group_size=64\n\
         (lower is better; speedup = chained / fused)\n"
    );
    let mut tot_chained = 0.0f64;
    let mut tot_fused = 0.0f64;
    for &(name, n, k) in cases {
        let chained = bench_chained(&dev, n, k, g, iters);
        let fused = bench_fused(&dev, n, k, g, iters);
        let speedup = chained / fused;
        println!(
            "  {name}  N={n:<6} K={k:<5}  chained={chained:>7.1} µs   fused={fused:>7.1} µs   speedup = {speedup:.2}x"
        );
        tot_chained += chained;
        tot_fused += fused;
    }
    println!(
        "\n  TOTAL across {} cases: chained={:.1} µs   fused={:.1} µs   geomean ≈ {:.2}x\n",
        cases.len(),
        tot_chained,
        tot_fused,
        tot_chained / tot_fused
    );
}
