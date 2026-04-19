//! Sprint 1 / Fusion B — parity tests for `paged_decode_attention_scatter`.
//!
//! Reference path = the **3 chained kernels we are replacing**:
//!     batched_scatter(K_pool, K_input, page_ids, slots);
//!     batched_scatter(V_pool, V_input, page_ids, slots);
//!     paged_decode_attention(Q, K_pool, V_pool, block_table, kv_lens, ...)
//!
//! The new fused kernel must produce numerically equivalent output AND
//! the same final state of (K_pool, V_pool).  We compare both against
//! a fresh K_pool / V_pool initialized identically before each path.

#![cfg(all(target_os = "macos", feature = "candle-metal"))]

use candle_core::{DType, Device, Tensor};
use velox::paged::metal_kernels::{
    batched_scatter, paged_decode_attention, paged_decode_attention_scatter,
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
        "decode_attention_scatter parity FAIL [{label}] dtype={dtype:?}: max_err={max_err:.6e} at idx={argmax} (new={:.6e}, ref={:.6e}, tol={tol:.6e})",
        a[argmax],
        b[argmax]
    );
}

#[allow(clippy::too_many_arguments)]
fn run_parity(
    dtype: DType,
    n_seqs: usize,
    h_q: usize,
    h_kv: usize,
    head_dim: usize,
    page_size: usize,
    n_pages: usize,
    kv_len_per_seq: &[usize],
    seed: u64,
) {
    assert_eq!(kv_len_per_seq.len(), n_seqs);
    let dev = metal_device();
    let max_blocks = kv_len_per_seq
        .iter()
        .map(|&l| l.div_ceil(page_size))
        .max()
        .unwrap();

    // Build random Q, K_input, V_input (this token's projections).
    let q_f32 = rand_vec(n_seqs * h_q * head_dim, seed);
    let k_in_f32 = rand_vec(n_seqs * h_kv * head_dim, seed.wrapping_add(1));
    let v_in_f32 = rand_vec(n_seqs * h_kv * head_dim, seed.wrapping_add(2));

    // Build the historical KV pool (everything EXCEPT the new token).
    // We pre-fill the slots [0, kv_len_per_seq[s] - 1) for each seq.
    let pool_size = n_pages * h_kv * page_size * head_dim;
    let mut k_pool_f32 = vec![0f32; pool_size];
    let mut v_pool_f32 = vec![0f32; pool_size];

    // Build per-seq block_table (which page holds which seq's slots).
    // For simplicity assign page p = s * max_blocks + p_in_seq to seq s.
    let mut block_table = vec![0u32; n_seqs * max_blocks];
    let mut page_id_per_seq = vec![0u32; n_seqs];
    let mut slot_per_seq = vec![0u32; n_seqs];

    let mut next_free_page: u32 = 0;
    for (s, &kvlen) in kv_len_per_seq.iter().enumerate() {
        let n_pages_for_seq = kvlen.div_ceil(page_size);
        let mut seq_pages = vec![0u32; n_pages_for_seq];
        for p in 0..n_pages_for_seq {
            seq_pages[p] = next_free_page;
            next_free_page += 1;
        }
        for p in 0..n_pages_for_seq {
            block_table[s * max_blocks + p] = seq_pages[p];
        }
        // The NEW token is at position kvlen-1.
        let new_pos = kvlen - 1;
        let pidx = new_pos / page_size;
        let slot = (new_pos % page_size) as u32;
        page_id_per_seq[s] = seq_pages[pidx];
        slot_per_seq[s] = slot;

        // Populate historical KV [0, kvlen-1) with random values.
        let hist_kv = rand_vec((kvlen - 1) * h_kv * head_dim, seed.wrapping_add(100 + s as u64));
        for pos in 0..(kvlen - 1) {
            let pidx = pos / page_size;
            let slot = pos % page_size;
            let page_id = seq_pages[pidx] as usize;
            let pool_base = page_id * (h_kv * page_size * head_dim);
            for h in 0..h_kv {
                let pool_off = pool_base + h * (page_size * head_dim) + slot * head_dim;
                let hist_off = (pos * h_kv + h) * head_dim;
                k_pool_f32[pool_off..pool_off + head_dim]
                    .copy_from_slice(&hist_kv[hist_off..hist_off + head_dim]);
                let hist_off_v = hist_off; // reuse same random buffer; fine for parity
                v_pool_f32[pool_off..pool_off + head_dim]
                    .copy_from_slice(&hist_kv[hist_off_v..hist_off_v + head_dim]);
            }
        }
    }

    let kv_lens_v: Vec<u32> = kv_len_per_seq.iter().map(|&l| l as u32).collect();

    // -------- helpers ----------------------------------------------------
    let to_dev = |v: Vec<f32>, shape: Vec<usize>| {
        Tensor::from_vec(v, shape, &dev).unwrap().to_dtype(dtype).unwrap()
    };

    let q_dev = to_dev(q_f32, vec![n_seqs, h_q, head_dim]);
    let k_in_dev = to_dev(k_in_f32, vec![n_seqs, h_kv, head_dim]);
    let v_in_dev = to_dev(v_in_f32, vec![n_seqs, h_kv, head_dim]);
    let bt_dev = Tensor::from_vec(block_table, (n_seqs, max_blocks), &dev).unwrap();
    let kvl_dev = Tensor::from_vec(kv_lens_v, n_seqs, &dev).unwrap();
    let pid_dev = Tensor::from_vec(page_id_per_seq, n_seqs, &dev).unwrap();
    let slot_dev = Tensor::from_vec(slot_per_seq, n_seqs, &dev).unwrap();

    // Scale = 1 / sqrt(D)
    let scale = 1.0 / (head_dim as f32).sqrt();

    // -------- Reference path ---------------------------------------------
    let k_pool_ref = to_dev(k_pool_f32.clone(), vec![n_pages, h_kv, page_size, head_dim]);
    let v_pool_ref = to_dev(v_pool_f32.clone(), vec![n_pages, h_kv, page_size, head_dim]);

    batched_scatter(&k_pool_ref, &k_in_dev, &pid_dev, &slot_dev).unwrap();
    batched_scatter(&v_pool_ref, &v_in_dev, &pid_dev, &slot_dev).unwrap();

    let out_ref = paged_decode_attention(
        &q_dev,
        &k_pool_ref,
        &v_pool_ref,
        &bt_dev,
        &kvl_dev,
        scale,
        0,
    )
    .unwrap();

    let out_ref_v: Vec<f32> = out_ref
        .to_dtype(DType::F32)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1()
        .unwrap();
    let k_pool_ref_v: Vec<f32> = k_pool_ref
        .to_dtype(DType::F32)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1()
        .unwrap();
    let v_pool_ref_v: Vec<f32> = v_pool_ref
        .to_dtype(DType::F32)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1()
        .unwrap();

    // -------- Candidate path: fused scatter + decode_attention ----------
    let k_pool_new = to_dev(k_pool_f32, vec![n_pages, h_kv, page_size, head_dim]);
    let v_pool_new = to_dev(v_pool_f32, vec![n_pages, h_kv, page_size, head_dim]);
    let out_new = paged_decode_attention_scatter(
        &q_dev,
        &k_pool_new,
        &v_pool_new,
        &k_in_dev,
        &v_in_dev,
        &pid_dev,
        &slot_dev,
        &bt_dev,
        &kvl_dev,
        scale,
        0,
    )
    .unwrap();

    let out_new_v: Vec<f32> = out_new
        .to_dtype(DType::F32)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1()
        .unwrap();
    let k_pool_new_v: Vec<f32> = k_pool_new
        .to_dtype(DType::F32)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1()
        .unwrap();
    let v_pool_new_v: Vec<f32> = v_pool_new
        .to_dtype(DType::F32)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1()
        .unwrap();

    assert_close("Out", &out_new_v, &out_ref_v, dtype);
    assert_close("K_pool", &k_pool_new_v, &k_pool_ref_v, dtype);
    assert_close("V_pool", &v_pool_new_v, &v_pool_ref_v, dtype);
}

// ---- Qwen3-0.6B real shapes (single seq) --------------------------------
// num_heads=16, num_kv_heads=8, head_dim=128

#[test]
fn fusion_b_parity_bf16_qwen3_single_short() {
    run_parity(DType::BF16, 1, 16, 8, 128, 16, 4, &[5], 0xC0DE);
}

#[test]
fn fusion_b_parity_bf16_qwen3_single_long() {
    run_parity(DType::BF16, 1, 16, 8, 128, 16, 16, &[200], 0xBEEF);
}

#[test]
fn fusion_b_parity_f16_qwen3_single() {
    run_parity(DType::F16, 1, 16, 8, 128, 16, 4, &[20], 0x1234);
}

#[test]
fn fusion_b_parity_f32_qwen3_single() {
    run_parity(DType::F32, 1, 16, 8, 128, 16, 4, &[42], 0x9876);
}

// ---- multi-seq -----------------------------------------------------------

#[test]
fn fusion_b_parity_bf16_qwen3_multi_seq() {
    run_parity(DType::BF16, 4, 16, 8, 128, 16, 16, &[10, 20, 30, 5], 0xACE1);
}

// ---- edge cases ---------------------------------------------------------

#[test]
fn fusion_b_parity_bf16_kvlen_1() {
    // Only the new token, no historical context.
    run_parity(DType::BF16, 1, 16, 8, 128, 16, 4, &[1], 0xDEAD);
}

#[test]
fn fusion_b_parity_bf16_crosses_page() {
    // kv_len = page_size + 1: the new token is the first slot of the 2nd page.
    run_parity(DType::BF16, 1, 16, 8, 128, 16, 4, &[17], 0xFACE);
}

#[test]
fn fusion_b_parity_f32_small() {
    // 2 q-heads, 1 kv-head (kv_groups=2 stress test for the writer logic).
    run_parity(DType::F32, 1, 2, 1, 64, 8, 4, &[16], 0xAAAA);
}
