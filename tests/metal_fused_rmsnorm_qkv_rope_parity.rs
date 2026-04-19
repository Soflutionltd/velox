//! Sprint 1 / Fusion A — parity tests for `fused_rmsnorm_qkv_rope_decode_g64`.
//!
//! Reference path = the **3 chained kernels we are replacing**:
//!     fused_rmsnorm_qkv_fast_g64(x, gamma_in, ...)   -> (Yq, Yk, Yv)
//!     fused_rmsnorm_rope_decode(Yq.view([1, hq, d]), gamma_q, cos, sin, pos, eps_qk)
//!     fused_rmsnorm_rope_decode(Yk.view([1, hkv, d]), gamma_k, cos, sin, pos, eps_qk)
//!
//! The new fused kernel must produce numerically equivalent outputs to
//! within tight tolerances (we compare both paths against each other,
//! not against a CPU reference, because the GPU 4-bit matmul order
//! differs slightly from the CPU one and we want to validate the
//! *fusion* correctness, not the matmul).

#![cfg(all(target_os = "macos", feature = "candle-metal"))]

use candle_core::{DType, Device, Tensor};
use velox::paged::metal_kernels::{
    fused_rmsnorm_qkv_fast_g64, fused_rmsnorm_qkv_rope_decode_g64, fused_rmsnorm_rope_decode,
};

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

fn quantize_mlx_4bit(
    w: &[f32],
    n: usize,
    k: usize,
    g: usize,
) -> (Vec<u32>, Vec<f32>, Vec<f32>) {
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

fn assert_close(label: &str, a: &[f32], b: &[f32], dtype: DType) {
    let (atol, rtol): (f32, f32) = match dtype {
        DType::F32 => (5e-3, 5e-4),
        DType::F16 => (8e-2, 8e-3),
        DType::BF16 => (8e-1, 2e-2),
        _ => (1e-2, 1e-3),
    };
    assert_eq!(a.len(), b.len(), "{label}: length mismatch");
    let mut max_err = 0f32;
    let mut argmax = 0usize;
    for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
        let d = (x - y).abs();
        if d > max_err {
            max_err = d;
            argmax = i;
        }
    }
    let tol = atol + rtol * b[argmax].abs();
    assert!(
        max_err <= tol,
        "qkv_rope parity FAIL [{label}] dtype={dtype:?}: max_err={max_err:.6e} at idx={argmax} (new={:.6e}, ref={:.6e}, tol={tol:.6e})",
        a[argmax],
        b[argmax]
    );
}

#[allow(clippy::too_many_arguments)]
fn run_parity(
    dtype: DType,
    hidden: usize,
    head_dim: usize,
    num_heads_q: usize,
    num_heads_kv: usize,
    seed: u64,
    pos: u32,
) {
    let dev = metal_device();
    let g = 64;
    let k = hidden;
    let n_q = num_heads_q * head_dim;
    let n_k = num_heads_kv * head_dim;
    let n_v = num_heads_kv * head_dim;
    let half_d = head_dim / 2;
    let lmax = (pos as usize + 1).max(64);

    // Inputs.
    let x_f32 = rand_vec(k, seed);
    let gamma_in_f32: Vec<f32> = rand_vec(k, seed.wrapping_add(1))
        .into_iter()
        .map(|v| 1.0 + 0.1 * v)
        .collect();
    let gamma_q_f32: Vec<f32> = rand_vec(head_dim, seed.wrapping_add(2))
        .into_iter()
        .map(|v| 1.0 + 0.1 * v)
        .collect();
    let gamma_k_f32: Vec<f32> = rand_vec(head_dim, seed.wrapping_add(3))
        .into_iter()
        .map(|v| 1.0 + 0.1 * v)
        .collect();
    let eps_in: f32 = 1e-6;
    let eps_qk: f32 = 1e-6;

    // RoPE tables (random "rotations" — only correctness vs the reference matters).
    let cos_f32: Vec<f32> = rand_vec(lmax * half_d, seed.wrapping_add(4));
    let sin_f32: Vec<f32> = rand_vec(lmax * half_d, seed.wrapping_add(5));

    // 4-bit quantized weights.
    let wq_f32 = rand_vec(n_q * k, seed.wrapping_add(6));
    let wk_f32 = rand_vec(n_k * k, seed.wrapping_add(7));
    let wv_f32 = rand_vec(n_v * k, seed.wrapping_add(8));
    let (qwq, scq, biq) = quantize_mlx_4bit(&wq_f32, n_q, k, g);
    let (qwk, sck, bik) = quantize_mlx_4bit(&wk_f32, n_k, k, g);
    let (qwv, scv, biv) = quantize_mlx_4bit(&wv_f32, n_v, k, g);

    // Move to device with the requested dtype.
    let to_dev2 = |v: Vec<f32>, shape: (usize, usize)| {
        Tensor::from_vec(v, shape, &dev).unwrap().to_dtype(dtype).unwrap()
    };
    let to_dev1 = |v: Vec<f32>, n: usize| {
        Tensor::from_vec(v, n, &dev).unwrap().to_dtype(dtype).unwrap()
    };

    let x_dev = to_dev2(x_f32.clone(), (1, k));
    let gamma_in_dev = to_dev1(gamma_in_f32.clone(), k);
    let gamma_q_dev = to_dev1(gamma_q_f32.clone(), head_dim);
    let gamma_k_dev = to_dev1(gamma_k_f32.clone(), head_dim);
    let cos_dev = to_dev2(cos_f32.clone(), (lmax, half_d));
    let sin_dev = to_dev2(sin_f32.clone(), (lmax, half_d));
    let positions_dev = Tensor::from_vec(vec![pos], 1, &dev).unwrap();

    let qwq_dev = Tensor::from_vec(qwq.clone(), (n_q, k / 8), &dev).unwrap();
    let scq_dev = to_dev2(scq.clone(), (n_q, k / g));
    let biq_dev = to_dev2(biq.clone(), (n_q, k / g));
    let qwk_dev = Tensor::from_vec(qwk.clone(), (n_k, k / 8), &dev).unwrap();
    let sck_dev = to_dev2(sck.clone(), (n_k, k / g));
    let bik_dev = to_dev2(bik.clone(), (n_k, k / g));
    let qwv_dev = Tensor::from_vec(qwv.clone(), (n_v, k / 8), &dev).unwrap();
    let scv_dev = to_dev2(scv.clone(), (n_v, k / g));
    let biv_dev = to_dev2(biv.clone(), (n_v, k / g));

    // -------- Reference path: chained kernels -----------------------------
    let (yq_ref, yk_ref, yv_ref) = fused_rmsnorm_qkv_fast_g64(
        &x_dev, &gamma_in_dev, eps_in, &qwq_dev, &scq_dev, &biq_dev, &qwk_dev, &sck_dev, &bik_dev,
        &qwv_dev, &scv_dev, &biv_dev, g,
    )
    .unwrap();

    // RoPE expects shape [N, H, D] — reshape Yq, Yk in place.
    let yq_ref_3d = yq_ref.reshape((1, num_heads_q, head_dim)).unwrap();
    let yk_ref_3d = yk_ref.reshape((1, num_heads_kv, head_dim)).unwrap();
    fused_rmsnorm_rope_decode(
        &yq_ref_3d,
        &gamma_q_dev,
        &cos_dev,
        &sin_dev,
        &positions_dev,
        eps_qk,
    )
    .unwrap();
    fused_rmsnorm_rope_decode(
        &yk_ref_3d,
        &gamma_k_dev,
        &cos_dev,
        &sin_dev,
        &positions_dev,
        eps_qk,
    )
    .unwrap();

    let yq_ref_v: Vec<f32> = yq_ref_3d
        .to_dtype(DType::F32).unwrap()
        .flatten_all().unwrap()
        .to_vec1().unwrap();
    let yk_ref_v: Vec<f32> = yk_ref_3d
        .to_dtype(DType::F32).unwrap()
        .flatten_all().unwrap()
        .to_vec1().unwrap();
    let yv_ref_v: Vec<f32> = yv_ref
        .to_dtype(DType::F32).unwrap()
        .flatten_all().unwrap()
        .to_vec1().unwrap();

    // -------- Candidate path: new fused kernel ----------------------------
    let (yq_new, yk_new, yv_new) = fused_rmsnorm_qkv_rope_decode_g64(
        &x_dev,
        &gamma_in_dev,
        eps_in,
        &qwq_dev,
        &scq_dev,
        &biq_dev,
        &qwk_dev,
        &sck_dev,
        &bik_dev,
        &qwv_dev,
        &scv_dev,
        &biv_dev,
        &gamma_q_dev,
        &gamma_k_dev,
        eps_qk,
        &cos_dev,
        &sin_dev,
        &positions_dev,
        head_dim,
        num_heads_q,
        num_heads_kv,
        g,
    )
    .unwrap();

    let yq_new_v: Vec<f32> = yq_new
        .to_dtype(DType::F32).unwrap()
        .flatten_all().unwrap()
        .to_vec1().unwrap();
    let yk_new_v: Vec<f32> = yk_new
        .to_dtype(DType::F32).unwrap()
        .flatten_all().unwrap()
        .to_vec1().unwrap();
    let yv_new_v: Vec<f32> = yv_new
        .to_dtype(DType::F32).unwrap()
        .flatten_all().unwrap()
        .to_vec1().unwrap();

    assert_close("Q", &yq_new_v, &yq_ref_v, dtype);
    assert_close("K", &yk_new_v, &yk_ref_v, dtype);
    assert_close("V", &yv_new_v, &yv_ref_v, dtype);
}

// ---- Qwen3-0.6B real shapes ----------------------------------------------
// hidden=1024, num_heads_q=16, num_heads_kv=8, head_dim=128

#[test]
fn qkv_rope_parity_f32_qwen3_0_6b() {
    run_parity(DType::F32, 1024, 128, 16, 8, 0x1357, 42);
}

#[test]
fn qkv_rope_parity_f16_qwen3_0_6b() {
    run_parity(DType::F16, 1024, 128, 16, 8, 0x2468, 42);
}

#[test]
fn qkv_rope_parity_bf16_qwen3_0_6b() {
    run_parity(DType::BF16, 1024, 128, 16, 8, 0xabcd, 42);
}

#[test]
fn qkv_rope_parity_bf16_qwen3_0_6b_pos0() {
    // Position 0 (first decoded token) — make sure cos[0]/sin[0] indexing works.
    run_parity(DType::BF16, 1024, 128, 16, 8, 0xdead, 0);
}

#[test]
fn qkv_rope_parity_bf16_qwen3_0_6b_late_pos() {
    // Long-context position (still within Lmax we allocate).
    run_parity(DType::BF16, 1024, 128, 16, 8, 0xbeef, 1023);
}

// ---- Smaller smoke test (head_dim=64) -----------------------------------

#[test]
fn qkv_rope_parity_f32_small() {
    // hidden=512, head_dim=64, 4 Q heads, 2 KV heads
    run_parity(DType::F32, 512, 64, 4, 2, 0x9999, 7);
}
