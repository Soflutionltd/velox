//! Parity tests for `fused_rmsnorm_rope_decode` against the chained reference
//! `(rmsnorm per head + batched_rope_decode)`.

#![cfg(all(target_os = "macos", feature = "candle-metal"))]

use candle_core::{DType, Device, Tensor};
use candle_nn::ops::rms_norm;
use velox::paged::metal_kernels::{batched_rope_decode, fused_rmsnorm_rope_decode};

fn metal() -> Device {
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

/// Reference: per-head RMSNorm followed by batched RoPE.
fn reference(
    x: &Tensor,
    gamma: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    offsets: &Tensor,
    eps: f32,
) -> Tensor {
    let (n, h, d) = x.dims3().unwrap();
    let xr = x.reshape((n * h, d)).unwrap();
    let xn = rms_norm(&xr, gamma, eps).unwrap();
    let xn = xn.reshape((n, h, d)).unwrap().contiguous().unwrap();
    batched_rope_decode(&xn, cos, sin, offsets).unwrap();
    xn
}

fn run(dtype: DType, n: usize, h: usize, d: usize, seed: u64) {
    let dev = metal();
    let half_d = d / 2;
    let lmax = 256;

    let x_f32 = rand_vec(n * h * d, seed);
    let g_f32 = rand_vec(d, seed.wrapping_add(7));
    let c_f32 = rand_vec(lmax * half_d, seed.wrapping_add(11));
    let s_f32 = rand_vec(lmax * half_d, seed.wrapping_add(13));

    let x = Tensor::from_vec(x_f32.clone(), (n, h, d), &dev).unwrap().to_dtype(dtype).unwrap().contiguous().unwrap();
    let gamma = Tensor::from_vec(g_f32, d, &dev).unwrap().to_dtype(dtype).unwrap();
    let cos = Tensor::from_vec(c_f32, (lmax, half_d), &dev).unwrap().to_dtype(dtype).unwrap();
    let sin = Tensor::from_vec(s_f32, (lmax, half_d), &dev).unwrap().to_dtype(dtype).unwrap();
    let offs: Vec<u32> = (0..n).map(|i| (i as u32) * 3 + 5).collect();
    let offsets = Tensor::from_vec(offs, n, &dev).unwrap();

    // Independent reference (clones x so the in-place rope doesn't pollute).
    let x_ref_in = Tensor::from_vec(x_f32, (n, h, d), &dev).unwrap().to_dtype(dtype).unwrap().contiguous().unwrap();
    let ref_out = reference(&x_ref_in, &gamma, &cos, &sin, &offsets, 1e-6);

    fused_rmsnorm_rope_decode(&x, &gamma, &cos, &sin, &offsets, 1e-6).unwrap();

    let r: Vec<f32> = ref_out.to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1().unwrap();
    let f: Vec<f32> = x.to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1().unwrap();

    let (atol, rtol): (f32, f32) = match dtype {
        DType::F32 => (1e-5, 1e-5),
        DType::F16 => (5e-3, 5e-3),
        DType::BF16 => (3e-2, 3e-2),
        _ => (1e-3, 1e-3),
    };
    let mut max_err = 0f32;
    let mut at = 0;
    for (i, (a, b)) in f.iter().zip(r.iter()).enumerate() {
        let dd = (a - b).abs();
        if dd > max_err {
            max_err = dd;
            at = i;
        }
    }
    let tol = atol + rtol * r[at].abs();
    assert!(
        max_err <= tol,
        "fused_rmsnorm_rope_decode parity FAIL dtype={dtype:?} (n={n},h={h},d={d}): max_err={max_err:.3e} at idx={at} (fused={:.6e}, ref={:.6e}, tol={tol:.3e})",
        f[at], r[at]
    );
}

#[test]
fn fused_rmsnorm_rope_decode_parity_f32_qwen3_q() {
    run(DType::F32, 1, 16, 128, 0x1);
}

#[test]
fn fused_rmsnorm_rope_decode_parity_f32_qwen3_k() {
    run(DType::F32, 1, 8, 128, 0x2);
}

#[test]
fn fused_rmsnorm_rope_decode_parity_f16_qwen3_q() {
    run(DType::F16, 1, 16, 128, 0x3);
}

#[test]
fn fused_rmsnorm_rope_decode_parity_bf16_qwen3_q() {
    run(DType::BF16, 1, 16, 128, 0x4);
}

#[test]
fn fused_rmsnorm_rope_decode_parity_bf16_qwen3_k() {
    run(DType::BF16, 1, 8, 128, 0x5);
}

#[test]
fn fused_rmsnorm_rope_decode_parity_bf16_batch4_q() {
    run(DType::BF16, 4, 16, 128, 0x6);
}
