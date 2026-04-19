//! Parity tests for the fused RMSNorm + qmv_fast kernel.
//!
//! Reference: chained CPU implementation of `rmsnorm(x; gamma, eps)`
//! followed by `qmm_4bit_cpu`. The fused GPU kernel must agree
//! within the same tolerances we use for `qmv_fast` (the matmul
//! dominates the error budget; RMSNorm itself is numerically benign).
//!
//! We exercise the eligibility surface: dtypes f32/f16/bf16, K ∈
//! {512, 1024, 2048, 4096} and N covering Qwen3-style projections.

#![cfg(all(target_os = "macos", feature = "candle-metal"))]

use candle_core::{DType, Device, Tensor};
use velox::paged::metal_kernels::{fused_rmsnorm_qmv_fast_g64, qmm_4bit_cpu};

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

/// MLX-compatible 4-bit affine quantization (= Qwen3 weights on disk).
fn quantize_mlx_4bit(
    w: &[f32],
    n: usize,
    k: usize,
    group_size: usize,
) -> (Vec<u32>, Vec<f32>, Vec<f32>) {
    let k_groups = k / group_size;
    let k_packed = k / 8;
    let mut qweight = vec![0u32; n * k_packed];
    let mut scales = vec![0f32; n * k_groups];
    let mut biases = vec![0f32; n * k_groups];
    for ni in 0..n {
        for kg in 0..k_groups {
            let off = ni * k + kg * group_size;
            let group = &w[off..off + group_size];
            let (mut wmin, mut wmax) = (f32::INFINITY, f32::NEG_INFINITY);
            for &v in group {
                wmin = wmin.min(v);
                wmax = wmax.max(v);
            }
            let scale = ((wmax - wmin) / 15.0).max(1e-12);
            let bias = wmin;
            scales[ni * k_groups + kg] = scale;
            biases[ni * k_groups + kg] = bias;
            for (i, &v) in group.iter().enumerate() {
                let q_int = (((v - bias) / scale).round() as i32).clamp(0, 15) as u32;
                let pkg_idx = ni * k_packed + (kg * group_size + i) / 8;
                let shift = ((kg * group_size + i) % 8) * 4;
                qweight[pkg_idx] |= q_int << shift;
            }
        }
    }
    (qweight, scales, biases)
}

/// Reference: RMSNorm in f32, then qmm_4bit_cpu.
///
/// Mirrors the chained Candle path that the kernel replaces:
///   `let h = rmsnorm.forward(x)?; let y = qmm_4bit(h, ...)?;`
fn rmsnorm_then_qmm_cpu(
    x: &[f32],
    gamma: &[f32],
    eps: f32,
    qweight: &[u32],
    scales: &[f32],
    biases: &[f32],
    n: usize,
    k: usize,
    group_size: usize,
) -> Vec<f32> {
    assert_eq!(x.len(), k);
    assert_eq!(gamma.len(), k);
    let mean_sq = x.iter().map(|&v| v * v).sum::<f32>() / k as f32;
    let scale = (mean_sq + eps).sqrt().recip();
    let h: Vec<f32> = x
        .iter()
        .zip(gamma.iter())
        .map(|(&v, &g)| v * scale * g)
        .collect();
    qmm_4bit_cpu(&h, qweight, scales, biases, None, 1, n, k, group_size)
}

fn run_parity(dtype: DType, n: usize, k: usize, seed: u64) {
    let dev = metal_device();
    let group_size = 64;

    let x_f32 = rand_vec(k, seed);
    let w_f32 = rand_vec(n * k, seed.wrapping_add(1));
    // Gamma centred on 1.0 with mild jitter — matches real RMSNorm
    // gains after training (close to 1, not far).
    let gamma_f32: Vec<f32> = rand_vec(k, seed.wrapping_add(2))
        .into_iter()
        .map(|v| 1.0 + 0.1 * v)
        .collect();
    let eps: f32 = 1e-6;
    let (qw, sc, bi) = quantize_mlx_4bit(&w_f32, n, k, group_size);

    let cpu_y = rmsnorm_then_qmm_cpu(&x_f32, &gamma_f32, eps, &qw, &sc, &bi, n, k, group_size);

    let x_dev = Tensor::from_vec(x_f32.clone(), (1, k), &dev)
        .unwrap()
        .to_dtype(dtype)
        .unwrap();
    let gamma_dev = Tensor::from_vec(gamma_f32.clone(), k, &dev)
        .unwrap()
        .to_dtype(dtype)
        .unwrap();
    let qw_dev = Tensor::from_vec(qw.clone(), (n, k / 8), &dev).unwrap();
    let sc_dev = Tensor::from_vec(sc.clone(), (n, k / group_size), &dev)
        .unwrap()
        .to_dtype(dtype)
        .unwrap();
    let bi_dev = Tensor::from_vec(bi.clone(), (n, k / group_size), &dev)
        .unwrap()
        .to_dtype(dtype)
        .unwrap();

    let y =
        fused_rmsnorm_qmv_fast_g64(&x_dev, &gamma_dev, eps, &qw_dev, &sc_dev, &bi_dev, group_size)
            .unwrap();
    let y_f32: Vec<f32> = y
        .to_dtype(DType::F32)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1()
        .unwrap();

    // Same tolerance schedule as `metal_qmv_mlx_parity`: matmul rounding
    // dominates; RMSNorm contributes a single multiplicative factor that
    // is well-conditioned.
    let (atol, rtol): (f32, f32) = match dtype {
        DType::F32 => (1e-3, 1e-4),
        DType::F16 => (5e-2, 5e-3),
        DType::BF16 => (5e-1, 1e-2),
        _ => (1e-2, 1e-3),
    };

    let mut max_err = 0f32;
    let mut argmax = 0usize;
    for (i, (a, b)) in y_f32.iter().zip(cpu_y.iter()).enumerate() {
        let d = (a - b).abs();
        if d > max_err {
            max_err = d;
            argmax = i;
        }
    }
    let tol = atol + rtol * cpu_y[argmax].abs();
    assert!(
        max_err <= tol,
        "fused_rmsnorm_qmv_fast_g64 parity failed for dtype={dtype:?} N={n} K={k}: \
         max_err={max_err:.6e} at idx={argmax} (gpu={:.6e}, cpu={:.6e}, tol={tol:.6e})",
        y_f32[argmax],
        cpu_y[argmax]
    );
}

// ---- Qwen3-0.6B shapes (the model we benchmark today) ----------------

#[test]
fn fused_rmsnorm_qmv_parity_f32_qwen3_q_proj() {
    // Qwen3-0.6B: hidden=1024, num_heads=16, head_dim=128 -> Q out = 2048.
    run_parity(DType::F32, 2048, 1024, 0x1234);
}

#[test]
fn fused_rmsnorm_qmv_parity_bf16_qwen3_q_proj() {
    run_parity(DType::BF16, 2048, 1024, 0x5678);
}

#[test]
fn fused_rmsnorm_qmv_parity_f16_qwen3_q_proj() {
    run_parity(DType::F16, 2048, 1024, 0xabcd);
}

#[test]
fn fused_rmsnorm_qmv_parity_bf16_qwen3_kv_proj() {
    // Qwen3-0.6B: num_kv_heads=8, head_dim=128 -> K/V out = 1024.
    run_parity(DType::BF16, 1024, 1024, 0xdead);
}

#[test]
fn fused_rmsnorm_qmv_parity_bf16_qwen3_mlp_gate() {
    // Qwen3-0.6B: intermediate=3072 -> gate_proj/up_proj N=3072, K=1024.
    run_parity(DType::BF16, 3072, 1024, 0xbeef);
}

// ---- Larger shapes (Llama 3.1 8B / Qwen3 4B class) -------------------

#[test]
fn fused_rmsnorm_qmv_parity_f16_llama_q_proj() {
    // Llama 3.1 8B: hidden=4096, q_proj N=4096, K=4096.
    run_parity(DType::F16, 4096, 4096, 0xc0de);
}

#[test]
fn fused_rmsnorm_qmv_parity_bf16_llama_mlp_up() {
    // Llama 3.1 8B: intermediate=14336, up_proj N=14336, K=4096.
    run_parity(DType::BF16, 14336, 4096, 0xface);
}

// ---- Edge case: smallest eligible shape ------------------------------

#[test]
fn fused_rmsnorm_qmv_parity_f32_smallest_eligible() {
    // Minimum eligible: N=8 (1 TG), K=512 (1 K-block).
    run_parity(DType::F32, 8, 512, 0x1357);
}
