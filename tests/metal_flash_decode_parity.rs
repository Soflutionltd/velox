//! Sprint 1 / Flash-Decoding — parity tests.
//!
//! Reference path : `paged_decode_attention` (sequential, single TG per
//! (seq, h_q), legacy kernel that's been bit-correct since v0).
//! Candidate path : `paged_decode_attention_flash` with various n_split.
//!
//! Coverage:
//!   - dtypes  : f32, f16, bf16
//!   - kv_len  : 1, 16, 64, 256, 1024
//!   - n_split : 2, 4, 8, 16
//!   - GQA     : (h_q=16, h_kv=8)
//!   - sliding window : on (W=128) and off
//!
//! Bit-exact equality is impossible (online softmax accumulation order
//! differs); we use loose tolerances per dtype, like all attention tests.

#![cfg(all(target_os = "macos", feature = "candle-metal"))]

use candle_core::{DType, Device, Tensor};
use velox::paged::metal_kernels::{paged_decode_attention, paged_decode_attention_flash};

fn metal_device() -> Device {
    Device::new_metal(0).unwrap()
}

fn rand_vec(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 33) as u32 as f32) / (u32::MAX as f32) - 0.5
        })
        .collect()
}

fn assert_close(label: &str, a: &[f32], b: &[f32], dtype: DType) {
    let (atol, rtol): (f32, f32) = match dtype {
        DType::F32 => (5e-4, 5e-5),
        DType::F16 => (5e-2, 5e-3),
        DType::BF16 => (5e-1, 1e-2),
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
        "flash_decode parity FAIL [{label}] dtype={dtype:?}: max_err={max_err:.6e} at idx={argmax} (flash={:.6e}, ref={:.6e}, tol={tol:.6e})",
        a[argmax],
        b[argmax]
    );
}

#[allow(clippy::too_many_arguments)]
fn run_parity(
    dtype: DType,
    h_q: usize,
    h_kv: usize,
    head_dim: usize,
    page_size: usize,
    kv_len: usize,
    n_split: u32,
    sliding_window: u32,
    seed: u64,
) {
    let dev = metal_device();
    let n_seqs = 1;
    let n_pages = kv_len.div_ceil(page_size).max(1);
    let max_blocks = n_pages;

    // Build random Q.
    let q_f32 = rand_vec(n_seqs * h_q * head_dim, seed);
    // Build a populated KV pool — fill positions [0, kv_len).
    let pool_size = n_pages * h_kv * page_size * head_dim;
    let mut k_pool_f32 = vec![0f32; pool_size];
    let mut v_pool_f32 = vec![0f32; pool_size];
    let block_table: Vec<u32> = (0..max_blocks as u32).collect();

    let hist_kv = rand_vec(kv_len * h_kv * head_dim, seed.wrapping_add(1));
    let hist_v = rand_vec(kv_len * h_kv * head_dim, seed.wrapping_add(2));
    for pos in 0..kv_len {
        let pidx = pos / page_size;
        let slot = pos % page_size;
        let page_id = block_table[pidx] as usize;
        let pool_base = page_id * (h_kv * page_size * head_dim);
        for h in 0..h_kv {
            let pool_off = pool_base + h * (page_size * head_dim) + slot * head_dim;
            let hist_off = (pos * h_kv + h) * head_dim;
            k_pool_f32[pool_off..pool_off + head_dim]
                .copy_from_slice(&hist_kv[hist_off..hist_off + head_dim]);
            v_pool_f32[pool_off..pool_off + head_dim]
                .copy_from_slice(&hist_v[hist_off..hist_off + head_dim]);
        }
    }

    let to_dev = |v: Vec<f32>, shape: Vec<usize>| {
        Tensor::from_vec(v, shape, &dev).unwrap().to_dtype(dtype).unwrap()
    };
    let q_dev = to_dev(q_f32, vec![n_seqs, h_q, head_dim]);
    let k_pool_dev = to_dev(k_pool_f32, vec![n_pages, h_kv, page_size, head_dim]);
    let v_pool_dev = to_dev(v_pool_f32, vec![n_pages, h_kv, page_size, head_dim]);
    let bt_dev = Tensor::from_vec(block_table, (n_seqs, max_blocks), &dev).unwrap();
    let kvl_dev = Tensor::from_vec(vec![kv_len as u32], n_seqs, &dev).unwrap();

    let scale = 1.0 / (head_dim as f32).sqrt();

    let out_ref = paged_decode_attention(
        &q_dev, &k_pool_dev, &v_pool_dev, &bt_dev, &kvl_dev, scale, sliding_window,
    ).unwrap();
    let out_flash = paged_decode_attention_flash(
        &q_dev, &k_pool_dev, &v_pool_dev, &bt_dev, &kvl_dev, scale, sliding_window, n_split,
    ).unwrap();

    let ref_v: Vec<f32> = out_ref.to_dtype(DType::F32).unwrap().flatten_all().unwrap()
        .to_vec1().unwrap();
    let flash_v: Vec<f32> = out_flash.to_dtype(DType::F32).unwrap().flatten_all().unwrap()
        .to_vec1().unwrap();

    let label = format!(
        "kv_len={kv_len} n_split={n_split} sw={sliding_window} h_q={h_q} h_kv={h_kv} D={head_dim}"
    );
    assert_close(&label, &flash_v, &ref_v, dtype);
}

// ===== F32 (loosest dtype, easiest target) =================================

#[test] fn parity_f32_kv16_split2()    { run_parity(DType::F32, 16, 8, 128, 16, 16,    2, 0, 1); }
#[test] fn parity_f32_kv16_split4()    { run_parity(DType::F32, 16, 8, 128, 16, 16,    4, 0, 2); }
#[test] fn parity_f32_kv64_split2()    { run_parity(DType::F32, 16, 8, 128, 16, 64,    2, 0, 3); }
#[test] fn parity_f32_kv64_split4()    { run_parity(DType::F32, 16, 8, 128, 16, 64,    4, 0, 4); }
#[test] fn parity_f32_kv64_split8()    { run_parity(DType::F32, 16, 8, 128, 16, 64,    8, 0, 5); }
#[test] fn parity_f32_kv256_split4()   { run_parity(DType::F32, 16, 8, 128, 16, 256,   4, 0, 6); }
#[test] fn parity_f32_kv256_split8()   { run_parity(DType::F32, 16, 8, 128, 16, 256,   8, 0, 7); }
#[test] fn parity_f32_kv1024_split8()  { run_parity(DType::F32, 16, 8, 128, 16, 1024,  8, 0, 8); }
#[test] fn parity_f32_kv1024_split16() { run_parity(DType::F32, 16, 8, 128, 16, 1024, 16, 0, 9); }

// ===== BF16 (model dtype, target precision) ================================

#[test] fn parity_bf16_kv16_split4()   { run_parity(DType::BF16, 16, 8, 128, 16, 16,   4, 0, 10); }
#[test] fn parity_bf16_kv64_split4()   { run_parity(DType::BF16, 16, 8, 128, 16, 64,   4, 0, 11); }
#[test] fn parity_bf16_kv256_split8()  { run_parity(DType::BF16, 16, 8, 128, 16, 256,  8, 0, 12); }
#[test] fn parity_bf16_kv1024_split16(){ run_parity(DType::BF16, 16, 8, 128, 16, 1024,16, 0, 13); }

// ===== F16 ==================================================================

#[test] fn parity_f16_kv64_split4()    { run_parity(DType::F16,  16, 8, 128, 16, 64,   4, 0, 20); }
#[test] fn parity_f16_kv256_split8()   { run_parity(DType::F16,  16, 8, 128, 16, 256,  8, 0, 21); }

// ===== Sliding window ======================================================

#[test] fn parity_f32_kv256_split4_sw128()  { run_parity(DType::F32,  16, 8, 128, 16, 256, 4, 128, 30); }
#[test] fn parity_bf16_kv1024_split8_sw256(){ run_parity(DType::BF16, 16, 8, 128, 16, 1024, 8, 256, 31); }

// ===== Edge: split larger than range ======================================

#[test] fn parity_f32_kv16_split8_overflow() { run_parity(DType::F32, 16, 8, 128, 16, 16, 8, 0, 40); }
#[test] fn parity_f32_kv1_split4_overflow()  { run_parity(DType::F32, 16, 8, 128, 16, 1, 4, 0, 41); }
