//! Parity tests for `fused_swiglu` against Candle's
//! `(a.apply(&Activation::Silu)? * b)?` reference path.

#![cfg(all(target_os = "macos", feature = "candle-metal"))]

use candle_core::{DType, Device, Tensor};
use candle_nn::Activation;
use velox::paged::metal_kernels::fused_swiglu;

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

fn run(dtype: DType, shape: &[usize], seed: u64) {
    let dev = metal();
    let n: usize = shape.iter().product();
    let a_f32 = rand_vec(n, seed);
    let b_f32 = rand_vec(n, seed.wrapping_add(1));

    let a = Tensor::from_vec(a_f32, shape, &dev).unwrap().to_dtype(dtype).unwrap();
    let b = Tensor::from_vec(b_f32, shape, &dev).unwrap().to_dtype(dtype).unwrap();

    let ref_out = (a.apply(&Activation::Silu).unwrap() * &b).unwrap();
    let fused = fused_swiglu(&a, &b).unwrap();

    let r: Vec<f32> = ref_out
        .to_dtype(DType::F32)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1()
        .unwrap();
    let f: Vec<f32> = fused
        .to_dtype(DType::F32)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1()
        .unwrap();

    let (atol, rtol): (f32, f32) = match dtype {
        DType::F32 => (1e-6, 1e-6),
        DType::F16 => (1e-3, 1e-3),
        DType::BF16 => (1e-2, 1e-2),
        _ => (1e-3, 1e-3),
    };
    let mut max_err = 0f32;
    let mut at = 0;
    for (i, (a, b)) in f.iter().zip(r.iter()).enumerate() {
        let d = (a - b).abs();
        if d > max_err {
            max_err = d;
            at = i;
        }
    }
    let tol = atol + rtol * r[at].abs();
    assert!(
        max_err <= tol,
        "fused_swiglu parity FAIL dtype={dtype:?} shape={shape:?}: max_err={max_err:.3e} at idx={at} (fused={:.6e}, ref={:.6e}, tol={tol:.3e})",
        f[at],
        r[at]
    );
}

#[test]
fn fused_swiglu_parity_f32_qwen3_mlp() {
    run(DType::F32, &[1, 3072], 0x1);
}

#[test]
fn fused_swiglu_parity_f16_qwen3_mlp() {
    run(DType::F16, &[1, 3072], 0x2);
}

#[test]
fn fused_swiglu_parity_bf16_qwen3_mlp() {
    run(DType::BF16, &[1, 3072], 0x3);
}

#[test]
fn fused_swiglu_parity_bf16_llama_mlp() {
    run(DType::BF16, &[1, 14336], 0x4);
}

#[test]
fn fused_swiglu_parity_bf16_batch4() {
    run(DType::BF16, &[4, 8192], 0x5);
}

#[test]
fn fused_swiglu_parity_bf16_extreme_values() {
    let dev = metal();
    let n = 4096;
    let a_f32: Vec<f32> = (0..n)
        .map(|i| -10.0 + (i as f32) * 20.0 / (n as f32))
        .collect();
    let b_f32: Vec<f32> = vec![1.0; n];
    let a = Tensor::from_vec(a_f32, n, &dev).unwrap().to_dtype(DType::BF16).unwrap();
    let b = Tensor::from_vec(b_f32, n, &dev).unwrap().to_dtype(DType::BF16).unwrap();

    let ref_out: Vec<f32> = (a.apply(&Activation::Silu).unwrap() * &b)
        .unwrap()
        .to_dtype(DType::F32)
        .unwrap()
        .to_vec1()
        .unwrap();
    let fused: Vec<f32> = fused_swiglu(&a, &b)
        .unwrap()
        .to_dtype(DType::F32)
        .unwrap()
        .to_vec1()
        .unwrap();

    for (i, (a, b)) in fused.iter().zip(ref_out.iter()).enumerate() {
        let d = (a - b).abs();
        let tol = 1e-2 + 1e-2 * b.abs();
        assert!(
            d <= tol,
            "extreme values FAIL idx={i}: fused={a:.6e} ref={b:.6e} diff={d:.3e}"
        );
    }
}
