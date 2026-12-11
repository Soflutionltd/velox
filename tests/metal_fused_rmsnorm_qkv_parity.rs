//! Parity tests for the 3-way fused RMSNorm + Q/K/V projection kernel.
//!
//! Reference: chained CPU `rmsnorm(x; gamma, eps)` then 3 independent
//! `qmm_4bit_cpu` for Wq, Wk, Wv. The fused GPU kernel must agree
//! on all three outputs within the same tolerances we use for the
//! 1-way fused kernel.

#![cfg(all(target_os = "macos", feature = "candle-metal"))]

use candle_core::{DType, Device, Tensor};
use velox::paged::metal_kernels::{fused_rmsnorm_qkv_fast_g64, qmm_4bit_cpu};

fn metal_device() -> Device {
    Device::new_metal(0).unwrap()
}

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

fn quantize_mlx_4bit(w: &[f32], n: usize, k: usize, g: usize) -> (Vec<u32>, Vec<f32>, Vec<f32>) {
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

fn rmsnorm_then_qmm_cpu(
    x: &[f32],
    gamma: &[f32],
    eps: f32,
    qw: &[u32],
    sc: &[f32],
    bi: &[f32],
    n: usize,
    k: usize,
    g: usize,
) -> Vec<f32> {
    let mean_sq = x.iter().map(|&v| v * v).sum::<f32>() / k as f32;
    let scale = (mean_sq + eps).sqrt().recip();
    let h: Vec<f32> = x
        .iter()
        .zip(gamma.iter())
        .map(|(&v, &g)| v * scale * g)
        .collect();
    qmm_4bit_cpu(&h, qw, sc, bi, None, 1, n, k, g)
}

fn assert_close(label: &str, gpu: &[f32], cpu: &[f32], dtype: DType, n: usize, k: usize) {
    let (atol, rtol): (f32, f32) = match dtype {
        DType::F32 => (1e-3, 1e-4),
        DType::F16 => (5e-2, 5e-3),
        DType::BF16 => (5e-1, 1e-2),
        _ => (1e-2, 1e-3),
    };
    let mut max_err = 0f32;
    let mut argmax = 0usize;
    for (i, (a, b)) in gpu.iter().zip(cpu.iter()).enumerate() {
        let d = (a - b).abs();
        if d > max_err {
            max_err = d;
            argmax = i;
        }
    }
    let tol = atol + rtol * cpu[argmax].abs();
    assert!(
        max_err <= tol,
        "fused_rmsnorm_qkv parity FAIL [{label}] dtype={dtype:?} N={n} K={k}: max_err={max_err:.6e} at idx={argmax} (gpu={:.6e}, cpu={:.6e}, tol={tol:.6e})",
        gpu[argmax],
        cpu[argmax]
    );
}

#[allow(clippy::too_many_arguments)]
fn run_parity(dtype: DType, n_q: usize, n_k: usize, n_v: usize, k: usize, seed: u64) {
    let dev = metal_device();
    let g = 64;

    let x_f32 = rand_vec(k, seed);
    let gamma_f32: Vec<f32> = rand_vec(k, seed.wrapping_add(1))
        .into_iter()
        .map(|v| 1.0 + 0.1 * v)
        .collect();
    let eps: f32 = 1e-6;
    let wq_f32 = rand_vec(n_q * k, seed.wrapping_add(2));
    let wk_f32 = rand_vec(n_k * k, seed.wrapping_add(3));
    let wv_f32 = rand_vec(n_v * k, seed.wrapping_add(4));
    let (qwq, scq, biq) = quantize_mlx_4bit(&wq_f32, n_q, k, g);
    let (qwk, sck, bik) = quantize_mlx_4bit(&wk_f32, n_k, k, g);
    let (qwv, scv, biv) = quantize_mlx_4bit(&wv_f32, n_v, k, g);

    let cpu_yq = rmsnorm_then_qmm_cpu(&x_f32, &gamma_f32, eps, &qwq, &scq, &biq, n_q, k, g);
    let cpu_yk = rmsnorm_then_qmm_cpu(&x_f32, &gamma_f32, eps, &qwk, &sck, &bik, n_k, k, g);
    let cpu_yv = rmsnorm_then_qmm_cpu(&x_f32, &gamma_f32, eps, &qwv, &scv, &biv, n_v, k, g);

    let to_dev = |v: Vec<f32>, shape: (usize, usize)| {
        Tensor::from_vec(v, shape, &dev)
            .unwrap()
            .to_dtype(dtype)
            .unwrap()
    };
    let to_dev1 = |v: Vec<f32>, n: usize| {
        Tensor::from_vec(v, n, &dev)
            .unwrap()
            .to_dtype(dtype)
            .unwrap()
    };

    let x_dev = to_dev(x_f32, (1, k));
    let gamma_dev = to_dev1(gamma_f32, k);
    let qwq_dev = Tensor::from_vec(qwq, (n_q, k / 8), &dev).unwrap();
    let scq_dev = to_dev(scq, (n_q, k / g));
    let biq_dev = to_dev(biq, (n_q, k / g));
    let qwk_dev = Tensor::from_vec(qwk, (n_k, k / 8), &dev).unwrap();
    let sck_dev = to_dev(sck, (n_k, k / g));
    let bik_dev = to_dev(bik, (n_k, k / g));
    let qwv_dev = Tensor::from_vec(qwv, (n_v, k / 8), &dev).unwrap();
    let scv_dev = to_dev(scv, (n_v, k / g));
    let biv_dev = to_dev(biv, (n_v, k / g));

    let (yq, yk, yv) = fused_rmsnorm_qkv_fast_g64(
        &x_dev, &gamma_dev, eps, &qwq_dev, &scq_dev, &biq_dev, &qwk_dev, &sck_dev, &bik_dev,
        &qwv_dev, &scv_dev, &biv_dev, g,
    )
    .unwrap();

    let yq_f32: Vec<f32> = yq
        .to_dtype(DType::F32)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1()
        .unwrap();
    let yk_f32: Vec<f32> = yk
        .to_dtype(DType::F32)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1()
        .unwrap();
    let yv_f32: Vec<f32> = yv
        .to_dtype(DType::F32)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1()
        .unwrap();

    assert_close("Q", &yq_f32, &cpu_yq, dtype, n_q, k);
    assert_close("K", &yk_f32, &cpu_yk, dtype, n_k, k);
    assert_close("V", &yv_f32, &cpu_yv, dtype, n_v, k);
}

// ---- Qwen3-0.6B real shapes ----------------------------------------------
// hidden=1024, num_heads=16, head_dim=128 -> n_q = 2048
// num_kv_heads=8, head_dim=128            -> n_k = n_v = 1024

#[test]
fn fused_rmsnorm_qkv_parity_bf16_qwen3_0_6b() {
    run_parity(DType::BF16, 2048, 1024, 1024, 1024, 0x1234);
}

#[test]
fn fused_rmsnorm_qkv_parity_f16_qwen3_0_6b() {
    run_parity(DType::F16, 2048, 1024, 1024, 1024, 0x5678);
}

#[test]
fn fused_rmsnorm_qkv_parity_f32_qwen3_0_6b() {
    run_parity(DType::F32, 2048, 1024, 1024, 1024, 0xabcd);
}

// ---- Llama 3.1 8B (MQA-style: n_q != n_k = n_v) --------------------------

#[test]
fn fused_rmsnorm_qkv_parity_bf16_llama_8b() {
    run_parity(DType::BF16, 4096, 1024, 1024, 4096, 0xface);
}

// ---- Edge case: smallest eligible shape ----------------------------------

#[test]
fn fused_rmsnorm_qkv_parity_f32_smallest() {
    run_parity(DType::F32, 8, 8, 8, 512, 0x1357);
}
