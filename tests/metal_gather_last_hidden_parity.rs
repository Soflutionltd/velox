#![cfg(all(target_os = "macos", feature = "candle-metal"))]

use candle_core::{DType, Device, IndexOp, Tensor};
use velox::paged::metal_kernels::gather_last_hidden;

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

fn assert_close(label: &str, a: &[f32], b: &[f32], dtype: DType) {
    let atol = match dtype {
        DType::F32 => 1e-6,
        DType::F16 => 2e-3,
        DType::BF16 => 2e-2,
        _ => 1e-4,
    };
    assert_eq!(a.len(), b.len(), "{label}: len mismatch");
    let mut max_err = 0f32;
    let mut max_i = 0usize;
    for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
        let d = (x - y).abs();
        if d > max_err {
            max_err = d;
            max_i = i;
        }
    }
    assert!(
        max_err <= atol,
        "{label}: max_err={max_err:.6e} at {max_i}, got={} ref={} tol={atol}",
        a[max_i],
        b[max_i]
    );
}

fn run_parity(dtype: DType, total: usize, hidden: usize, indices: Vec<u32>, seed: u64) {
    let dev = Device::new_metal(0).unwrap();
    let hidden_f32 = rand_vec(total * hidden, seed);
    let hidden_t = Tensor::from_vec(hidden_f32, (total, hidden), &dev)
        .unwrap()
        .to_dtype(dtype)
        .unwrap();
    let idx_t = Tensor::from_vec(indices.clone(), indices.len(), &dev).unwrap();

    let mut rows = Vec::with_capacity(indices.len());
    for &idx in &indices {
        rows.push(hidden_t.i(idx as usize).unwrap().unsqueeze(0).unwrap());
    }
    let refs: Vec<&Tensor> = rows.iter().collect();
    let ref_t = Tensor::cat(&refs, 0).unwrap();
    let got_t = gather_last_hidden(&hidden_t, &idx_t).unwrap();

    let ref_v: Vec<f32> = ref_t
        .to_dtype(DType::F32)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1()
        .unwrap();
    let got_v: Vec<f32> = got_t
        .to_dtype(DType::F32)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1()
        .unwrap();

    assert_close("gather_last_hidden", &got_v, &ref_v, dtype);
}

#[test]
fn gather_last_hidden_f32_basic() {
    run_parity(DType::F32, 12, 1024, vec![0, 3, 5, 11], 0x1234);
}

#[test]
fn gather_last_hidden_f16_repeated_indices() {
    run_parity(DType::F16, 9, 768, vec![8, 0, 8, 4, 1], 0x5678);
}

#[test]
fn gather_last_hidden_bf16_qwen_shape() {
    run_parity(DType::BF16, 32, 1024, vec![0, 7, 8, 15, 16, 23, 31], 0x9999);
}
