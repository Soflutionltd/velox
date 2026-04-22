//! Parity tests for the M-extended `qmm_n_mlx_g64` kernel (bits=4, group_size=64).
//!
//! Same quantization scheme as `metal_qmv_mlx_parity` (the M=1 sibling),
//! generalised over M ∈ [2, 8] — the Eagle3 verify pass uses M=3 (D=2),
//! a 2-stream batched decode would use M=2, and a tree-attention scheduler
//! would land in M=4..8.

#![cfg(all(target_os = "macos", feature = "candle-metal"))]

use candle_core::{DType, Device, Tensor};
use velox::paged::metal_kernels::{qmm_4bit_cpu, qmm_n_mlx_g64};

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

fn run_parity(dtype: DType, m: usize, n: usize, k: usize, seed: u64) {
    let dev = metal_device();
    let group_size = 64;

    let x_f32 = rand_vec(m * k, seed);
    let w_f32 = rand_vec(n * k, seed.wrapping_add(1));
    let (qw, sc, bi) = quantize_mlx_4bit(&w_f32, n, k, group_size);

    let cpu_y = qmm_4bit_cpu(&x_f32, &qw, &sc, &bi, None, m, n, k, group_size);

    let x_dev = Tensor::from_vec(x_f32.clone(), (m, k), &dev)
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

    let y = qmm_n_mlx_g64(&x_dev, &qw_dev, &sc_dev, &bi_dev, group_size).unwrap();
    assert_eq!(y.dims(), &[m, n], "output shape mismatch");
    let y_f32: Vec<f32> = y
        .to_dtype(DType::F32)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1()
        .unwrap();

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
        "qmm_n_mlx_g64 parity failed for dtype={dtype:?} M={m} N={n} K={k}: max_err={max_err:.6e} at idx={argmax} (gpu={:.6e}, cpu={:.6e}, tol={tol:.6e})",
        y_f32[argmax],
        cpu_y[argmax]
    );
}

#[test]
fn qmm_n_mlx_parity_bf16_m2_qwen3() {
    run_parity(DType::BF16, 2, 1024, 1024, 0x2222);
}

#[test]
fn qmm_n_mlx_parity_bf16_m3_eagle3_verify() {
    // Eagle3 D=2 verify shape: M=D+1=3.
    run_parity(DType::BF16, 3, 1024, 1024, 0x3333);
}

#[test]
fn qmm_n_mlx_parity_bf16_m4_qwen3_o_proj() {
    run_parity(DType::BF16, 4, 1024, 1024, 0x4444);
}

#[test]
fn qmm_n_mlx_parity_bf16_m8_max() {
    run_parity(DType::BF16, 8, 1024, 1024, 0x8888);
}

#[test]
fn qmm_n_mlx_parity_bf16_m12_concurrent() {
    // 12 concurrent decode users — typical mid-load multi-stream batch.
    run_parity(DType::BF16, 12, 1024, 1024, 0xcccc);
}

#[test]
fn qmm_n_mlx_parity_bf16_m16_max_concurrent() {
    // 16 concurrent decode users — saturates the kernel's M cap.
    run_parity(DType::BF16, 16, 1024, 1024, 0x1010);
}

#[test]
fn qmm_n_mlx_parity_f16_m16_qwen3_o_proj() {
    // Qwen3-0.6B o_proj shape under 16-stream load.
    run_parity(DType::F16, 16, 1024, 1024, 0xface);
}

#[test]
fn qmm_n_mlx_parity_f16_m3_llama_up() {
    // Llama-3.2-3B intermediate=8192, hidden=3072.
    run_parity(DType::F16, 3, 8192, 3072, 0xfade);
}

#[test]
fn qmm_n_mlx_parity_f32_m5_smallest_eligible() {
    // Minimum eligible: N=8 (1 TG), K=512 (1 K-block).
    run_parity(DType::F32, 5, 8, 512, 0x1357);
}
