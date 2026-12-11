//! Microbench: 3-way fused RMSNorm+QKV vs 3 calls to the 1-way kernel.
//!
//! Measures per-iter latency for a single token decode across realistic
//! (n_q, n_k, n_v, k) combinations from popular models.
//!
//! Run with:
//!   cargo test --release --features candle-metal \
//!       --test metal_fused_rmsnorm_qkv_bench -- --nocapture --test-threads=1

#![cfg(all(target_os = "macos", feature = "candle-metal"))]

use candle_core::{DType, Device, Tensor};
use std::time::Instant;
use velox::paged::metal_kernels::{fused_rmsnorm_qkv_fast_g64, fused_rmsnorm_qmv_fast_g64};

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

struct Proj {
    qw: Tensor,
    sc: Tensor,
    bi: Tensor,
}

fn make_proj(dev: &Device, n: usize, k: usize, g: usize, dtype: DType, seed: u64) -> Proj {
    let w = rand_vec(n * k, seed);
    let (qw, sc, bi) = quantize(&w, n, k, g);
    Proj {
        qw: Tensor::from_vec(qw, (n, k / 8), dev).unwrap(),
        sc: Tensor::from_vec(sc, (n, k / g), dev)
            .unwrap()
            .to_dtype(dtype)
            .unwrap(),
        bi: Tensor::from_vec(bi, (n, k / g), dev)
            .unwrap()
            .to_dtype(dtype)
            .unwrap(),
    }
}

fn bench_3x_oneway(
    x: &Tensor,
    gamma: &Tensor,
    eps: f32,
    pq: &Proj,
    pk: &Proj,
    pv: &Proj,
    g: usize,
    iters: usize,
) -> f64 {
    for _ in 0..5 {
        let yq = fused_rmsnorm_qmv_fast_g64(x, gamma, eps, &pq.qw, &pq.sc, &pq.bi, g).unwrap();
        let yk = fused_rmsnorm_qmv_fast_g64(x, gamma, eps, &pk.qw, &pk.sc, &pk.bi, g).unwrap();
        let yv = fused_rmsnorm_qmv_fast_g64(x, gamma, eps, &pv.qw, &pv.sc, &pv.bi, g).unwrap();
        let _ = yq.to_device(&Device::Cpu).unwrap();
        let _ = yk.to_device(&Device::Cpu).unwrap();
        let _ = yv.to_device(&Device::Cpu).unwrap();
    }
    let start = Instant::now();
    for _ in 0..iters {
        let yq = fused_rmsnorm_qmv_fast_g64(x, gamma, eps, &pq.qw, &pq.sc, &pq.bi, g).unwrap();
        let yk = fused_rmsnorm_qmv_fast_g64(x, gamma, eps, &pk.qw, &pk.sc, &pk.bi, g).unwrap();
        let yv = fused_rmsnorm_qmv_fast_g64(x, gamma, eps, &pv.qw, &pv.sc, &pv.bi, g).unwrap();
        let _ = yq.to_device(&Device::Cpu).unwrap();
        let _ = yk.to_device(&Device::Cpu).unwrap();
        let _ = yv.to_device(&Device::Cpu).unwrap();
    }
    start.elapsed().as_secs_f64() * 1_000_000.0 / iters as f64
}

fn bench_3way_fused(
    x: &Tensor,
    gamma: &Tensor,
    eps: f32,
    pq: &Proj,
    pk: &Proj,
    pv: &Proj,
    g: usize,
    iters: usize,
) -> f64 {
    for _ in 0..5 {
        let (yq, yk, yv) = fused_rmsnorm_qkv_fast_g64(
            x, gamma, eps, &pq.qw, &pq.sc, &pq.bi, &pk.qw, &pk.sc, &pk.bi, &pv.qw, &pv.sc, &pv.bi,
            g,
        )
        .unwrap();
        let _ = yq.to_device(&Device::Cpu).unwrap();
        let _ = yk.to_device(&Device::Cpu).unwrap();
        let _ = yv.to_device(&Device::Cpu).unwrap();
    }
    let start = Instant::now();
    for _ in 0..iters {
        let (yq, yk, yv) = fused_rmsnorm_qkv_fast_g64(
            x, gamma, eps, &pq.qw, &pq.sc, &pq.bi, &pk.qw, &pk.sc, &pk.bi, &pv.qw, &pv.sc, &pv.bi,
            g,
        )
        .unwrap();
        let _ = yq.to_device(&Device::Cpu).unwrap();
        let _ = yk.to_device(&Device::Cpu).unwrap();
        let _ = yv.to_device(&Device::Cpu).unwrap();
    }
    start.elapsed().as_secs_f64() * 1_000_000.0 / iters as f64
}

#[test]
fn bench_fused_qkv_decode_shapes() {
    let dev = Device::new_metal(0).unwrap();
    let g = 64;
    let dtype = DType::BF16;
    let iters = 300;
    let eps = 1e-6f32;

    // (label, n_q, n_k, n_v, k)
    let cases: &[(&str, usize, usize, usize, usize)] = &[
        ("Q3-0.6B  GQA(16/8)", 2048, 1024, 1024, 1024),
        ("Q3-4B    GQA(32/8)", 2048, 512, 512, 2048),
        ("L8       GQA(32/8)", 4096, 1024, 1024, 4096),
        ("Phi3     MHA(32)  ", 3072, 3072, 3072, 3072),
    ];

    println!(
        "\n3-way fused QKV vs 3x 1-way fused (rms+qmv) — bf16, group_size=64\n\
         (lower is better; speedup = chained / 3-way)\n"
    );
    let mut tot_chained = 0.0f64;
    let mut tot_fused = 0.0f64;

    for &(name, n_q, n_k, n_v, k) in cases {
        let x = Tensor::from_vec(rand_vec(k, 1), (1, k), &dev)
            .unwrap()
            .to_dtype(dtype)
            .unwrap();
        let gamma = Tensor::from_vec(
            rand_vec(k, 7).into_iter().map(|v| 1.0 + 0.1 * v).collect(),
            k,
            &dev,
        )
        .unwrap()
        .to_dtype(dtype)
        .unwrap();
        let pq = make_proj(&dev, n_q, k, g, dtype, 11);
        let pk = make_proj(&dev, n_k, k, g, dtype, 22);
        let pv = make_proj(&dev, n_v, k, g, dtype, 33);

        let chained = bench_3x_oneway(&x, &gamma, eps, &pq, &pk, &pv, g, iters);
        let fused = bench_3way_fused(&x, &gamma, eps, &pq, &pk, &pv, g, iters);
        let speedup = chained / fused;
        println!(
            "  {name}  k={k:<5} (n_q={n_q},n_k={n_k},n_v={n_v})  3x1way={chained:>7.1} µs   3way={fused:>7.1} µs   speedup = {speedup:.2}x"
        );
        tot_chained += chained;
        tot_fused += fused;
    }
    println!(
        "\n  TOTAL across {} cases: 3x1way={:.1} µs   3way={:.1} µs   geomean ≈ {:.2}x\n",
        cases.len(),
        tot_chained,
        tot_fused,
        tot_chained / tot_fused
    );
}
