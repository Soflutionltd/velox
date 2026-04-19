//! Parity tests for `fused_rmsnorm_gate_up_fast_g64` against the chained
//! `(fused_rmsnorm_qmv_fast_g64 × 2)` reference (matches what Velox used
//! to do per MLP layer).

#![cfg(all(target_os = "macos", feature = "candle-metal"))]

use candle_core::{DType, Device, Tensor};
use velox::paged::metal_kernels::{
    fused_rmsnorm_gate_up_fast_g64, fused_rmsnorm_qmv_fast_g64,
};

fn metal() -> Device {
    Device::new_metal(0).unwrap()
}

/// Quantize an `[N, K]` weight matrix into MLX-quant format
/// (qweight: [N, K/8] u32 packing 8 nibbles, scales/biases: [N, K/64] T).
fn fake_quantize(
    w_f32: &[f32],
    n: usize,
    k: usize,
    group_size: usize,
    dtype: DType,
    dev: &Device,
) -> (Tensor, Tensor, Tensor) {
    assert_eq!(w_f32.len(), n * k);
    assert!(k % 8 == 0);
    assert!(k % group_size == 0);
    let groups_per_row = k / group_size;
    let mut qweight = vec![0u32; n * (k / 8)];
    let mut scales = vec![0f32; n * groups_per_row];
    let mut biases = vec![0f32; n * groups_per_row];

    for row in 0..n {
        for g in 0..groups_per_row {
            let base = row * k + g * group_size;
            let slice = &w_f32[base..base + group_size];
            let w_min = slice.iter().cloned().fold(f32::INFINITY, f32::min);
            let w_max = slice.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let scale = ((w_max - w_min) / 15.0).max(1e-12);
            scales[row * groups_per_row + g] = scale;
            biases[row * groups_per_row + g] = w_min;
            for i in 0..group_size {
                let q = ((slice[i] - w_min) / scale).round().clamp(0.0, 15.0) as u32;
                let pack_idx = (g * group_size + i) / 8;
                let nibble = (g * group_size + i) % 8;
                qweight[row * (k / 8) + pack_idx] |= (q & 0xF) << (nibble * 4);
            }
        }
    }

    let qw = Tensor::from_vec(qweight, (n, k / 8), dev).unwrap();
    let sc = Tensor::from_vec(scales, (n, groups_per_row), dev)
        .unwrap()
        .to_dtype(dtype)
        .unwrap();
    let bi = Tensor::from_vec(biases, (n, groups_per_row), dev)
        .unwrap()
        .to_dtype(dtype)
        .unwrap();
    (qw, sc, bi)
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

fn run(dtype: DType, k: usize, n_gate: usize, n_up: usize, seed: u64) {
    let dev = metal();
    let group = 64;
    let eps = 1e-6f32;

    let x_f32 = rand_vec(k, seed);
    let g_f32 = rand_vec(k, seed.wrapping_add(1));
    let wg_f32 = rand_vec(n_gate * k, seed.wrapping_add(2));
    let wu_f32 = rand_vec(n_up * k, seed.wrapping_add(3));

    let x = Tensor::from_vec(x_f32, (1, k), &dev).unwrap().to_dtype(dtype).unwrap();
    let gamma = Tensor::from_vec(g_f32, k, &dev).unwrap().to_dtype(dtype).unwrap();
    let (qwg, scg, big) = fake_quantize(&wg_f32, n_gate, k, group, dtype, &dev);
    let (qwu, scu, biu) = fake_quantize(&wu_f32, n_up, k, group, dtype, &dev);

    let ref_gate = fused_rmsnorm_qmv_fast_g64(&x, &gamma, eps, &qwg, &scg, &big, group).unwrap();
    let ref_up = fused_rmsnorm_qmv_fast_g64(&x, &gamma, eps, &qwu, &scu, &biu, group).unwrap();

    let (fused_gate, fused_up) = fused_rmsnorm_gate_up_fast_g64(
        &x, &gamma, eps, &qwg, &scg, &big, &qwu, &scu, &biu, group,
    )
    .unwrap();

    for (label, r, f) in [
        ("gate", &ref_gate, &fused_gate),
        ("up", &ref_up, &fused_up),
    ] {
        let r_v: Vec<f32> = r.to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1().unwrap();
        let f_v: Vec<f32> = f.to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1().unwrap();
        let mut max_err = 0f32;
        let mut at = 0;
        for (i, (a, b)) in f_v.iter().zip(r_v.iter()).enumerate() {
            let d = (a - b).abs();
            if d > max_err {
                max_err = d;
                at = i;
            }
        }
        let (atol, rtol): (f32, f32) = match dtype {
            DType::F32 => (1e-4, 1e-4),
            DType::F16 => (1e-2, 1e-2),
            DType::BF16 => (5e-2, 5e-2),
            _ => (1e-3, 1e-3),
        };
        let tol = atol + rtol * r_v[at].abs();
        assert!(
            max_err <= tol,
            "fused_rmsnorm_gate_up parity FAIL [{label}] dtype={dtype:?} k={k} n={}: max_err={max_err:.3e} at idx={at} (fused={:.6e}, ref={:.6e}, tol={tol:.3e})",
            if label == "gate" { n_gate } else { n_up }, f_v[at], r_v[at]
        );
    }
}

#[test]
fn fused_rmsnorm_gate_up_parity_bf16_qwen3_0_6b() {
    // Qwen3-0.6B: hidden=1024, intermediate=3072
    run(DType::BF16, 1024, 3072, 3072, 0x1);
}

#[test]
fn fused_rmsnorm_gate_up_parity_f16_qwen3_0_6b() {
    run(DType::F16, 1024, 3072, 3072, 0x2);
}

#[test]
fn fused_rmsnorm_gate_up_parity_bf16_llama_8b_mlp() {
    // Llama-3-8B-style: hidden=4096, intermediate=14336
    run(DType::BF16, 4096, 14336, 14336, 0x3);
}
