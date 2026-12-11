//! Custom Metal kernels for the paged KV cache.
//!
//! v1 ships ONE kernel: `scatter_slot`, an in-place per-page write that
//! replaces a single `[H_kv, D]` slot in a `[H_kv, page_size, D]` page
//! tensor. This is the hottest write path of the paged backend (one call
//! per layer × per new token × 2 for K and V), and going from a Candle
//! `cat(pre, mid, post)` (which allocates and rebuilds the whole page) to
//! a direct GPU memcpy of `H_kv * D` elements is the single biggest win
//! for decode throughput on Apple Silicon.
//!
//! The `ScatterSlot` op implements `InplaceOp2`, so it integrates cleanly
//! with Candle's `Tensor::inplace_op2` and we keep the rest of the model
//! plain Candle.

use anyhow::{anyhow, bail, Result as AnyResult};
use candle_core::backend::BackendStorage;
use candle_core::{
    CpuStorage, DType, Device, InplaceOp2, Layout, MetalStorage, Result as CandleResult, Storage,
    Tensor, WithDType,
};
use candle_metal_kernels::metal::{ComputePipeline, Library};
use objc2_metal::MTLSize;
use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::OnceLock;

/// Metal Shading Language source for the paged-cache kernels.
///
/// We compile one library per device, then ask for one pipeline per
/// (kernel name = dtype) on first use. Both are cached forever — the
/// library is ~a few hundred bytes of MSL and the pipeline is the
/// JIT-compiled version of one function.
const MSL_SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

// scatter_slot_TYPE
//
// pool   : device pointer to a [P, H, S, D] contiguous tensor (full
//          per-layer KV pool).
// value  : device pointer to a [H, D] contiguous tensor.
// page_id: which page in the pool to write.
// slot   : write position along the S dim (0..S-1).
// h_dim, s_dim, d_dim: per-page shape.
//
// dst[page_id, h, slot, d] = value[h, d] for all h in [0,H), d in [0,D)
//
// Grid: (D, H). One thread = one element copy.

#define SCATTER_SLOT(NAME, T)                                                  \
kernel void NAME(                                                              \
    device T *pool              [[buffer(0)]],                                 \
    device const T *value       [[buffer(1)]],                                 \
    constant uint &page_id      [[buffer(2)]],                                 \
    constant uint &slot         [[buffer(3)]],                                 \
    constant uint &h_dim        [[buffer(4)]],                                 \
    constant uint &s_dim        [[buffer(5)]],                                 \
    constant uint &d_dim        [[buffer(6)]],                                 \
    uint2 tid                   [[thread_position_in_grid]]                    \
) {                                                                            \
    uint d = tid.x;                                                            \
    uint h = tid.y;                                                            \
    if (d >= d_dim || h >= h_dim) { return; }                                  \
    uint dst = page_id * (h_dim * s_dim * d_dim)                               \
             + h * (s_dim * d_dim)                                             \
             + slot * d_dim                                                    \
             + d;                                                              \
    uint src = h * d_dim + d;                                                  \
    pool[dst] = value[src];                                                    \
}

SCATTER_SLOT(scatter_slot_f32,  float)
SCATTER_SLOT(scatter_slot_f16,  half)
SCATTER_SLOT(scatter_slot_bf16, bfloat)

// ----- gather_last_hidden ------------------------------------------------
//
// Gather selected rows from a contiguous [TOTAL, HIDDEN] hidden-state tensor
// into [N, HIDDEN]. Used at the end of decode to replace a Candle loop of
// h.i(last_idx).unsqueeze(0) + Tensor::cat.

#define GATHER_LAST_HIDDEN(NAME, T)                                            \
kernel void NAME(                                                              \
    device const T    *hidden      [[buffer(0)]],                              \
    device const uint *indices     [[buffer(1)]],                              \
    device       T    *out         [[buffer(2)]],                              \
    constant uint &hidden_dim      [[buffer(3)]],                              \
    uint2 tid                     [[thread_position_in_grid]]                  \
) {                                                                            \
    uint d = tid.x;                                                            \
    uint row = tid.y;                                                          \
    if (d >= hidden_dim) { return; }                                           \
    uint src_row = indices[row];                                               \
    out[row * hidden_dim + d] = hidden[src_row * hidden_dim + d];              \
}

GATHER_LAST_HIDDEN(gather_last_hidden_f32,  float)
GATHER_LAST_HIDDEN(gather_last_hidden_f16,  half)
GATHER_LAST_HIDDEN(gather_last_hidden_bf16, bfloat)

// ----- paged_decode_attention -----------------------------------------
//
// One fused kernel that does, for a batch of N decoding sequences, the
// full per-token attention against the layer's paged KV pool:
//
//   Out[seq, h_q, :] =
//       softmax( scale * Q[seq, h_q, :] @ gather_K(seq, h_kv, :, :)^T )
//       @ gather_V(seq, h_kv, :, :)
//
// where `gather_K(seq, h_kv, :, :)` walks the seq's block_table,
// concatenating the live KV positions across pages.
//
// Tensor layouts (all contiguous, all same dtype T except the integer
// tables which are u32):
//   Q             : [N, H_q, D]
//   K, V          : [P, H_kv, S, D]
//   block_tables  : [N, MB]            uint
//   kv_lens       : [N]                uint        (number of valid KV positions per seq)
//   Out           : [N, H_q, D]
//
// Threadgroup grid = (N, H_q, 1). Threads per group = D (we currently
// require D <= 256 and D divisible by 32 — fits Qwen3, Llama, Mistral,
// Phi, Gemma, Qwen2). Each thread owns one element of the output along
// the head dim.
//
// The softmax is computed online (Flash-style): we maintain a running
// max `m`, exp-sum `l`, and accumulator `out_acc[d]` per kv position,
// updating them with `alpha = exp(m_old - m_new)` and
// `beta = exp(s - m_new)`. This avoids materialising the full kv_len-
// long score vector in threadgroup memory.

#define D_MAX 256

#define PAGED_DECODE_ATTN(NAME, T)                                             \
kernel void NAME(                                                              \
    device const T    *Q              [[buffer(0)]],                           \
    device const T    *K              [[buffer(1)]],                           \
    device const T    *V              [[buffer(2)]],                           \
    device const uint *block_tables   [[buffer(3)]],                           \
    device const uint *kv_lens        [[buffer(4)]],                           \
    device       T    *Out            [[buffer(5)]],                           \
    constant float &scale             [[buffer(6)]],                           \
    constant uint  &num_q_heads       [[buffer(7)]],                           \
    constant uint  &num_kv_heads      [[buffer(8)]],                           \
    constant uint  &head_dim          [[buffer(9)]],                           \
    constant uint  &page_size         [[buffer(10)]],                          \
    constant uint  &max_blocks        [[buffer(11)]],                          \
    constant uint  &sliding_window    [[buffer(12)]],                          \
    uint3 tg_id                       [[threadgroup_position_in_grid]],        \
    uint3 tid_v                       [[thread_position_in_threadgroup]]       \
) {                                                                            \
    uint seq_id = tg_id.x;                                                     \
    uint h_q    = tg_id.y;                                                     \
    uint tid    = tid_v.x;                                                     \
    uint kv_groups = num_q_heads / num_kv_heads;                               \
    uint h_kv   = h_q / kv_groups;                                             \
    uint kv_len = kv_lens[seq_id];                                             \
    /* Sliding window: only the most recent W keys are visible (Mistral      \
     * v0.1/v0.2, Gemma 2/3 local layers). 0 = global attention. */          \
    uint start  = (sliding_window > 0u && kv_len > sliding_window)             \
                  ? (kv_len - sliding_window)                                  \
                  : 0u;                                                        \
                                                                               \
    threadgroup float q_shared[D_MAX];                                         \
    threadgroup float scratch[D_MAX];                                          \
                                                                               \
    if (tid < head_dim) {                                                      \
        q_shared[tid] = (float)Q[(seq_id * num_q_heads + h_q) * head_dim       \
                                 + tid];                                       \
    }                                                                          \
    threadgroup_barrier(mem_flags::mem_threadgroup);                           \
                                                                               \
    float out_acc = 0.0;                                                       \
    float m = -INFINITY;                                                       \
    float l = 0.0;                                                             \
                                                                               \
    for (uint pos = start; pos < kv_len; pos++) {                              \
        uint page_idx = pos / page_size;                                       \
        uint slot     = pos - page_idx * page_size;                            \
        uint page_id  = block_tables[seq_id * max_blocks + page_idx];          \
        uint base = page_id * (num_kv_heads * page_size * head_dim)            \
                  + h_kv    * (page_size * head_dim)                           \
                  + slot    * head_dim;                                        \
                                                                               \
        scratch[tid] = (tid < head_dim)                                        \
            ? q_shared[tid] * (float)K[base + tid]                             \
            : 0.0;                                                             \
        threadgroup_barrier(mem_flags::mem_threadgroup);                       \
                                                                               \
        for (uint stride = head_dim / 2; stride > 0; stride /= 2) {            \
            if (tid < stride) {                                                \
                scratch[tid] += scratch[tid + stride];                         \
            }                                                                  \
            threadgroup_barrier(mem_flags::mem_threadgroup);                   \
        }                                                                      \
        float s = scratch[0] * scale;                                          \
                                                                               \
        float new_m = max(m, s);                                               \
        float alpha = exp(m - new_m);                                          \
        float beta  = exp(s - new_m);                                          \
        if (tid < head_dim) {                                                  \
            float v_val = (float)V[base + tid];                                \
            out_acc = out_acc * alpha + beta * v_val;                          \
        }                                                                      \
        l = l * alpha + beta;                                                  \
        m = new_m;                                                             \
    }                                                                          \
                                                                               \
    if (tid < head_dim) {                                                      \
        Out[(seq_id * num_q_heads + h_q) * head_dim + tid] = (T)(out_acc / l); \
    }                                                                          \
}

PAGED_DECODE_ATTN(paged_decode_attention_f32,  float)
PAGED_DECODE_ATTN(paged_decode_attention_f16,  half)
PAGED_DECODE_ATTN(paged_decode_attention_bf16, bfloat)

// =====================================================================
//  paged_decode_attention_scatter — Sprint 1 / Fusion B
//
// Same as `paged_decode_attention` but with the per-token K/V scatter
// **fused** into the same dispatch.
//
// Pipeline per token (per (seq, h_q) threadgroup):
//   1. Q is loaded into shared mem (as before).
//   2. The attention loop walks positions [start, kv_len-1).  Each
//      thread reads K/V from the pool exactly like the unfused kernel.
//   3. The NEW position kv_len-1 reads K/V directly from the input
//      tensors `K_input` / `V_input`  (NOT from the pool).  This
//      sidesteps the inter-threadgroup race that would otherwise
//      occur if multiple Q heads sharing one KV head tried to read a
//      pool slot before its `writer` tg had finished scattering it.
//   4. After the attention loop, the "writer" tg for each h_kv
//      (= the tg whose h_q == h_kv * kv_groups) writes the new K/V
//      values into the pool at (page_id, h_kv, slot, *) so that
//      *future* decode tokens can find them.
//
// Eliminates the two `batched_scatter` dispatches per layer
// (-56 dispatches/token over a 28-layer Qwen3-0.6B forward).
//
// Tensor layouts (all contiguous, all same dtype T except integer tables):
//   Q             : [N, H_q, D]
//   K_input       : [N, H_kv, D]      (this token's K, before scatter)
//   V_input       : [N, H_kv, D]      (this token's V, before scatter)
//   K_pool, V_pool: [P, H_kv, S, D]
//   block_tables  : [N, MB]           uint
//   kv_lens       : [N]               uint   (number of valid KV positions per seq, INCLUDING this new one)
//   page_ids      : [N]               uint   (page where the new slot lives)
//   slots         : [N]               uint   (slot index within that page)
//   Out           : [N, H_q, D]
//
// Grid: (N, H_q, 1).  Threads/group: D (D ≤ 256, D % 32 == 0).
// =====================================================================
#define PAGED_DECODE_ATTN_SCATTER(NAME, T)                                     \
kernel void NAME(                                                              \
    device const T    *Q              [[buffer(0)]],                           \
    device const T    *K_pool         [[buffer(1)]],                           \
    device const T    *V_pool         [[buffer(2)]],                           \
    device const uint *block_tables   [[buffer(3)]],                           \
    device const uint *kv_lens        [[buffer(4)]],                           \
    device       T    *Out            [[buffer(5)]],                           \
    device const T    *K_input        [[buffer(6)]],                           \
    device const T    *V_input        [[buffer(7)]],                           \
    device const uint *page_ids       [[buffer(8)]],                           \
    device const uint *slots          [[buffer(9)]],                           \
    device       T    *K_pool_w       [[buffer(10)]],                          \
    device       T    *V_pool_w       [[buffer(11)]],                          \
    constant float &scale             [[buffer(12)]],                          \
    constant uint  &num_q_heads       [[buffer(13)]],                          \
    constant uint  &num_kv_heads      [[buffer(14)]],                          \
    constant uint  &head_dim          [[buffer(15)]],                          \
    constant uint  &page_size         [[buffer(16)]],                          \
    constant uint  &max_blocks        [[buffer(17)]],                          \
    constant uint  &sliding_window    [[buffer(18)]],                          \
    uint3 tg_id                       [[threadgroup_position_in_grid]],        \
    uint3 tid_v                       [[thread_position_in_threadgroup]]       \
) {                                                                            \
    uint seq_id = tg_id.x;                                                     \
    uint h_q    = tg_id.y;                                                     \
    uint tid    = tid_v.x;                                                     \
    uint kv_groups = num_q_heads / num_kv_heads;                               \
    uint h_kv   = h_q / kv_groups;                                             \
    uint kv_len = kv_lens[seq_id];                                             \
    /* Sliding window. */                                                      \
    uint start  = (sliding_window > 0u && kv_len > sliding_window)             \
                  ? (kv_len - sliding_window)                                  \
                  : 0u;                                                        \
    uint last_pos = kv_len - 1u;                                               \
                                                                               \
    threadgroup float q_shared[D_MAX];                                         \
    threadgroup float scratch[D_MAX];                                          \
                                                                               \
    if (tid < head_dim) {                                                      \
        q_shared[tid] = (float)Q[(seq_id * num_q_heads + h_q) * head_dim       \
                                 + tid];                                       \
    }                                                                          \
    threadgroup_barrier(mem_flags::mem_threadgroup);                           \
                                                                               \
    float out_acc = 0.0;                                                       \
    float m = -INFINITY;                                                       \
    float l = 0.0;                                                             \
                                                                               \
    /* MAIN LOOP — pool reads only, no per-iter branch.                      */\
    for (uint pos = start; pos < last_pos; pos++) {                            \
        uint page_idx = pos / page_size;                                       \
        uint slot     = pos - page_idx * page_size;                            \
        uint page_id  = block_tables[seq_id * max_blocks + page_idx];          \
        uint base = page_id * (num_kv_heads * page_size * head_dim)            \
                  + h_kv    * (page_size * head_dim)                           \
                  + slot    * head_dim;                                        \
                                                                               \
        scratch[tid] = (tid < head_dim)                                        \
            ? q_shared[tid] * (float)K_pool[base + tid]                        \
            : 0.0;                                                             \
        threadgroup_barrier(mem_flags::mem_threadgroup);                       \
        for (uint stride = head_dim / 2; stride > 0; stride /= 2) {            \
            if (tid < stride) {                                                \
                scratch[tid] += scratch[tid + stride];                         \
            }                                                                  \
            threadgroup_barrier(mem_flags::mem_threadgroup);                   \
        }                                                                      \
        float s = scratch[0] * scale;                                          \
                                                                               \
        float new_m = max(m, s);                                               \
        float alpha = exp(m - new_m);                                          \
        float beta  = exp(s - new_m);                                          \
        if (tid < head_dim) {                                                  \
            float v_val = (float)V_pool[base + tid];                           \
            out_acc = out_acc * alpha + beta * v_val;                          \
        }                                                                      \
        l = l * alpha + beta;                                                  \
        m = new_m;                                                             \
    }                                                                          \
                                                                               \
    /* LAST POSITION — read NEW K/V from input tensors (race-free).         */ \
    {                                                                          \
        uint base_in = (seq_id * num_kv_heads + h_kv) * head_dim;              \
        float k_val = (tid < head_dim) ? (float)K_input[base_in + tid] : 0.0;  \
        float v_val = (tid < head_dim) ? (float)V_input[base_in + tid] : 0.0;  \
        scratch[tid] = (tid < head_dim) ? q_shared[tid] * k_val : 0.0;         \
        threadgroup_barrier(mem_flags::mem_threadgroup);                       \
        for (uint stride = head_dim / 2; stride > 0; stride /= 2) {            \
            if (tid < stride) {                                                \
                scratch[tid] += scratch[tid + stride];                         \
            }                                                                  \
            threadgroup_barrier(mem_flags::mem_threadgroup);                   \
        }                                                                      \
        float s = scratch[0] * scale;                                          \
        float new_m = max(m, s);                                               \
        float alpha = exp(m - new_m);                                          \
        float beta  = exp(s - new_m);                                          \
        if (tid < head_dim) {                                                  \
            out_acc = out_acc * alpha + beta * v_val;                          \
        }                                                                      \
        l = l * alpha + beta;                                                  \
        m = new_m;                                                             \
                                                                               \
        /* Scatter the NEW K/V into the pool while we still have it loaded   */\
        /* in registers. Only the lead q-head per kv-head writes (race-free).*/\
        if (h_q == h_kv * kv_groups && tid < head_dim) {                       \
            uint page_id = page_ids[seq_id];                                   \
            uint slot    = slots[seq_id];                                      \
            uint pool_base = page_id * (num_kv_heads * page_size * head_dim)   \
                           + h_kv    * (page_size * head_dim)                  \
                           + slot    * head_dim;                               \
            K_pool_w[pool_base + tid] = (T)k_val;                              \
            V_pool_w[pool_base + tid] = (T)v_val;                              \
        }                                                                      \
    }                                                                          \
                                                                               \
    if (tid < head_dim) {                                                      \
        Out[(seq_id * num_q_heads + h_q) * head_dim + tid] = (T)(out_acc / l); \
    }                                                                          \
}

PAGED_DECODE_ATTN_SCATTER(paged_decode_attention_scatter_f32,  float)
PAGED_DECODE_ATTN_SCATTER(paged_decode_attention_scatter_f16,  half)
PAGED_DECODE_ATTN_SCATTER(paged_decode_attention_scatter_bf16, bfloat)

// ----- batched_rope_decode --------------------------------------------
//
// Apply RoPE in-place on a packed [N, H, D] tensor where each row n has
// its own absolute position offsets[n]. Replaces the per-seq RoPE loop
// in the decode fast path with a single dispatch.
//
// Convention matches `candle_nn::rotary_emb::rope`:
//   y[..,..,d]       = x[..,..,d]       * cos[off,d] - x[..,..,d+D/2] * sin[off,d]
//   y[..,..,d+D/2]   = x[..,..,d]       * sin[off,d] + x[..,..,d+D/2] * cos[off,d]
// for d in [0, D/2).
//
// Each thread handles ONE (n, h, d_pair) triple. It reads both x1 and x2
// before writing either, which makes the in-place rewrite safe.
//
// Grid: (D/2, H, N). Threads per group: tuned by Metal via dispatch_threads.

#define BATCHED_ROPE_DECODE(NAME, T)                                           \
kernel void NAME(                                                              \
    device       T    *X              [[buffer(0)]],                           \
    device const T    *cos_tab        [[buffer(1)]],                           \
    device const T    *sin_tab        [[buffer(2)]],                           \
    device const uint *offsets        [[buffer(3)]],                           \
    constant uint &h_dim              [[buffer(4)]],                           \
    constant uint &half_d             [[buffer(5)]],                           \
    constant uint &cos_stride         [[buffer(6)]],                           \
    uint3 tid                         [[thread_position_in_grid]]              \
) {                                                                            \
    uint d_pair = tid.x;                                                       \
    uint h      = tid.y;                                                       \
    uint n      = tid.z;                                                       \
    if (d_pair >= half_d || h >= h_dim) { return; }                            \
                                                                               \
    uint off = offsets[n];                                                     \
    uint base = (n * h_dim + h) * (2u * half_d);                               \
    uint i1 = base + d_pair;                                                   \
    uint i2 = base + d_pair + half_d;                                          \
                                                                               \
    float x1 = (float)X[i1];                                                   \
    float x2 = (float)X[i2];                                                   \
    float c  = (float)cos_tab[off * cos_stride + d_pair];                      \
    float s  = (float)sin_tab[off * cos_stride + d_pair];                      \
                                                                               \
    X[i1] = (T)(x1 * c - x2 * s);                                              \
    X[i2] = (T)(x1 * s + x2 * c);                                              \
}

BATCHED_ROPE_DECODE(batched_rope_decode_f32,  float)
BATCHED_ROPE_DECODE(batched_rope_decode_f16,  half)
BATCHED_ROPE_DECODE(batched_rope_decode_bf16, bfloat)

// ----- fused_rmsnorm_rope_decode --------------------------------------
//
// In-place per-head RMSNorm immediately followed by batched RoPE on a
// packed `[N, H, D]` tensor.  Replaces the Qwen3-only sequence
//   q_norm.forward(q) ; rope_decode(q)        // 2 dispatches
// with a single Metal kernel.  For Qwen3-0.6B that's a 2-dispatch saving
// per (Q, K) per layer = 56 dispatches per decode token across 28 layers.
//
// Layout assumptions:
//   * X is contiguous `[N, H, D]`, in-place modified.
//   * gamma is `[D]` — per-head RMSNorm weight (Qwen3 stores one set
//     per head, so the *same* gamma is broadcast across all H heads).
//   * eps and the RMSNorm convention match `candle_nn::RmsNorm`:
//       y = x * rsqrt(mean(x^2) + eps) * gamma
//   * RoPE convention matches `BATCHED_ROPE_DECODE` above (split-half).
//
// Each threadgroup handles one (n, h) tuple:
//   * Threads cooperatively reduce sum-of-squares across D in shared mem.
//   * Each thread then writes (D/2) RoPE pairs (rmsnorm * gamma applied
//     just before the rotation).
//
// Grid: (1, H, N).  Threads per group: TG_SIZE_FUSED_RMSNORM_ROPE (64).
// =====================================================================
#define TG_FUSED_RMSNORM_ROPE 64u

#define FUSED_RMSNORM_ROPE_DECODE(NAME, T)                                         \
kernel void NAME(                                                                  \
    device       T    *X            [[buffer(0)]],                                 \
    device const T    *gamma        [[buffer(1)]],                                 \
    device const T    *cos_tab      [[buffer(2)]],                                 \
    device const T    *sin_tab      [[buffer(3)]],                                 \
    device const uint *offsets      [[buffer(4)]],                                 \
    constant uint     &h_dim        [[buffer(5)]],                                 \
    constant uint     &half_d       [[buffer(6)]],                                 \
    constant uint     &cos_stride   [[buffer(7)]],                                 \
    constant float    &eps          [[buffer(8)]],                                 \
    uint3 tgid                      [[threadgroup_position_in_grid]],              \
    uint3 tid_in_tg_v               [[thread_position_in_threadgroup]],            \
    uint3 tg_size_v                 [[threads_per_threadgroup]]                    \
) {                                                                                \
    uint h = tgid.y;                                                               \
    uint n = tgid.z;                                                               \
    uint tid_in_tg = tid_in_tg_v.x;                                                \
    uint tg_size   = tg_size_v.x;                                                  \
    uint d_full = 2u * half_d;                                                     \
    uint base = (n * h_dim + h) * d_full;                                          \
                                                                                   \
    threadgroup float partial[TG_FUSED_RMSNORM_ROPE];                              \
    float local_sum = 0.f;                                                         \
    for (uint i = tid_in_tg; i < d_full; i += tg_size) {                           \
        float v = (float)X[base + i];                                              \
        local_sum += v * v;                                                        \
    }                                                                              \
    partial[tid_in_tg] = local_sum;                                                \
    threadgroup_barrier(mem_flags::mem_threadgroup);                               \
    for (uint stride = tg_size >> 1u; stride > 0u; stride >>= 1u) {                \
        if (tid_in_tg < stride) {                                                  \
            partial[tid_in_tg] += partial[tid_in_tg + stride];                     \
        }                                                                          \
        threadgroup_barrier(mem_flags::mem_threadgroup);                           \
    }                                                                              \
    float inv_rms = rsqrt(partial[0] / (float)d_full + eps);                       \
                                                                                   \
    uint off = offsets[n];                                                         \
    for (uint d_pair = tid_in_tg; d_pair < half_d; d_pair += tg_size) {            \
        uint i1 = base + d_pair;                                                   \
        uint i2 = base + d_pair + half_d;                                          \
        float x1 = (float)X[i1] * inv_rms * (float)gamma[d_pair];                  \
        float x2 = (float)X[i2] * inv_rms * (float)gamma[d_pair + half_d];         \
        float c  = (float)cos_tab[off * cos_stride + d_pair];                      \
        float s  = (float)sin_tab[off * cos_stride + d_pair];                      \
        X[i1] = (T)(x1 * c - x2 * s);                                              \
        X[i2] = (T)(x1 * s + x2 * c);                                              \
    }                                                                              \
}

FUSED_RMSNORM_ROPE_DECODE(fused_rmsnorm_rope_decode_f32,  float)
FUSED_RMSNORM_ROPE_DECODE(fused_rmsnorm_rope_decode_f16,  half)
FUSED_RMSNORM_ROPE_DECODE(fused_rmsnorm_rope_decode_bf16, bfloat)

// Same math as two FUSED_RMSNORM_ROPE_DECODE dispatches, but Q and K are
// processed in one grid: height = Hq + Hkv. This keeps the correct per-head
// RMSNorm geometry while saving one dispatch per layer.
#define FUSED_QK_RMSNORM_ROPE_DECODE(NAME, T)                                      \
kernel void NAME(                                                                  \
    device       T    *Q            [[buffer(0)]],                                  \
    device       T    *K            [[buffer(1)]],                                  \
    device const T    *gamma_q      [[buffer(2)]],                                  \
    device const T    *gamma_k      [[buffer(3)]],                                  \
    device const T    *cos_tab      [[buffer(4)]],                                  \
    device const T    *sin_tab      [[buffer(5)]],                                  \
    device const uint *offsets      [[buffer(6)]],                                  \
    constant uint     &num_q_heads  [[buffer(7)]],                                  \
    constant uint     &num_kv_heads [[buffer(8)]],                                  \
    constant uint     &half_d       [[buffer(9)]],                                  \
    constant uint     &cos_stride   [[buffer(10)]],                                 \
    constant float    &eps_q        [[buffer(11)]],                                 \
    constant float    &eps_k        [[buffer(12)]],                                 \
    uint3 tgid                      [[threadgroup_position_in_grid]],               \
    uint3 tid_in_tg_v               [[thread_position_in_threadgroup]],             \
    uint3 tg_size_v                 [[threads_per_threadgroup]]                     \
) {                                                                                \
    uint h_all = tgid.y;                                                           \
    uint n = tgid.z;                                                               \
    uint tid_in_tg = tid_in_tg_v.x;                                                \
    uint tg_size = tg_size_v.x;                                                    \
    uint d_full = 2u * half_d;                                                     \
    bool is_q = h_all < num_q_heads;                                               \
    uint h = is_q ? h_all : (h_all - num_q_heads);                                 \
    uint h_dim = is_q ? num_q_heads : num_kv_heads;                                \
    uint base = (n * h_dim + h) * d_full;                                          \
                                                                                   \
    threadgroup float partial[TG_FUSED_RMSNORM_ROPE];                              \
    float local_sum = 0.f;                                                         \
    for (uint i = tid_in_tg; i < d_full; i += tg_size) {                           \
        float v = is_q ? (float)Q[base + i] : (float)K[base + i];                  \
        local_sum += v * v;                                                        \
    }                                                                              \
    partial[tid_in_tg] = local_sum;                                                \
    threadgroup_barrier(mem_flags::mem_threadgroup);                               \
    for (uint stride = tg_size >> 1u; stride > 0u; stride >>= 1u) {                \
        if (tid_in_tg < stride) {                                                  \
            partial[tid_in_tg] += partial[tid_in_tg + stride];                     \
        }                                                                          \
        threadgroup_barrier(mem_flags::mem_threadgroup);                           \
    }                                                                              \
    float eps = is_q ? eps_q : eps_k;                                              \
    float inv_rms = rsqrt(partial[0] / (float)d_full + eps);                       \
    uint off = offsets[n];                                                         \
    for (uint d_pair = tid_in_tg; d_pair < half_d; d_pair += tg_size) {            \
        uint i1 = base + d_pair;                                                   \
        uint i2 = base + d_pair + half_d;                                          \
        float g1 = is_q ? (float)gamma_q[d_pair] : (float)gamma_k[d_pair];         \
        float g2 = is_q ? (float)gamma_q[d_pair + half_d]                          \
                        : (float)gamma_k[d_pair + half_d];                         \
        float raw1 = is_q ? (float)Q[i1] : (float)K[i1];                           \
        float raw2 = is_q ? (float)Q[i2] : (float)K[i2];                           \
        float x1 = raw1 * inv_rms * g1;                                            \
        float x2 = raw2 * inv_rms * g2;                                            \
        float c = (float)cos_tab[off * cos_stride + d_pair];                       \
        float s = (float)sin_tab[off * cos_stride + d_pair];                       \
        T y1 = (T)(x1 * c - x2 * s);                                               \
        T y2 = (T)(x1 * s + x2 * c);                                               \
        if (is_q) {                                                                \
            Q[i1] = y1;                                                            \
            Q[i2] = y2;                                                            \
        } else {                                                                   \
            K[i1] = y1;                                                            \
            K[i2] = y2;                                                            \
        }                                                                          \
    }                                                                              \
}

FUSED_QK_RMSNORM_ROPE_DECODE(fused_qk_rmsnorm_rope_decode_f32,  float)
FUSED_QK_RMSNORM_ROPE_DECODE(fused_qk_rmsnorm_rope_decode_f16,  half)
FUSED_QK_RMSNORM_ROPE_DECODE(fused_qk_rmsnorm_rope_decode_bf16, bfloat)

// ----- batched_scatter -------------------------------------------------
//
// Scatter N (H, D)-shaped values into the layer KV pool [P, H, S, D] at
// per-row (page_id, slot) destinations. Replaces N inplace_op2 calls
// per layer (in the decode fast path) with a single dispatch.
//
// Each thread copies one element. Grid: (D, H, N).

#define BATCHED_SCATTER(NAME, T)                                               \
kernel void NAME(                                                              \
    device       T    *pool           [[buffer(0)]],                           \
    device const T    *values         [[buffer(1)]],                           \
    device const uint *page_ids       [[buffer(2)]],                           \
    device const uint *slots          [[buffer(3)]],                           \
    constant uint &h_dim              [[buffer(4)]],                           \
    constant uint &s_dim              [[buffer(5)]],                           \
    constant uint &d_dim              [[buffer(6)]],                           \
    uint3 tid                         [[thread_position_in_grid]]              \
) {                                                                            \
    uint d = tid.x;                                                            \
    uint h = tid.y;                                                            \
    uint n = tid.z;                                                            \
    if (d >= d_dim || h >= h_dim) { return; }                                  \
                                                                               \
    uint page_id = page_ids[n];                                                \
    uint slot    = slots[n];                                                   \
    uint dst = page_id * (h_dim * s_dim * d_dim)                               \
             + h * (s_dim * d_dim)                                             \
             + slot * d_dim                                                    \
             + d;                                                              \
    uint src = (n * h_dim + h) * d_dim + d;                                    \
    pool[dst] = values[src];                                                   \
}

BATCHED_SCATTER(batched_scatter_f32,  float)
BATCHED_SCATTER(batched_scatter_f16,  half)
BATCHED_SCATTER(batched_scatter_bf16, bfloat)

// ----- paged_prefill_attention -----------------------------------------
//
// Attention for chunked-prefill batches where each seq has a variable
// number of new query tokens (n_new ≥ 1). Queries are packed into a
// single [total_q, H_q, D] tensor and we use a CSR-like layout to know
// which seq each row belongs to.
//
//   Q              : [total_q, H_q, D]
//   K, V           : [P, H_kv, S, D]
//   block_tables   : [N, MB]          uint
//   cu_seqlens     : [N + 1]          uint   cumulative new_lens
//                                            (cu_seqlens[N] == total_q)
//   seq_id_per_q   : [total_q]        uint
//   kv_offsets     : [N]              uint   absolute position of seq i's
//                                            FIRST new query
//   Out            : [total_q, H_q, D]
//
// For each (q_row, h_q) pair:
//   seq      = seq_id_per_q[q_row]
//   q_pos    = q_row - cu_seqlens[seq]                   (0-indexed in seq)
//   abs_pos  = kv_offsets[seq] + q_pos
//   kv_len   = abs_pos + 1                               (causal)
//   walk block_tables[seq, :], same online softmax loop as decode kernel.
//
// Threadgroup grid: (total_q, H_q, 1). Threads per group: head_dim.

#define PAGED_PREFILL_ATTN(NAME, T)                                            \
kernel void NAME(                                                              \
    device const T    *Q              [[buffer(0)]],                           \
    device const T    *K              [[buffer(1)]],                           \
    device const T    *V              [[buffer(2)]],                           \
    device const uint *block_tables   [[buffer(3)]],                           \
    device const uint *cu_seqlens     [[buffer(4)]],                           \
    device const uint *seq_id_per_q   [[buffer(5)]],                           \
    device const uint *kv_offsets     [[buffer(6)]],                           \
    device       T    *Out            [[buffer(7)]],                           \
    constant float &scale             [[buffer(8)]],                           \
    constant uint  &num_q_heads       [[buffer(9)]],                           \
    constant uint  &num_kv_heads      [[buffer(10)]],                          \
    constant uint  &head_dim          [[buffer(11)]],                          \
    constant uint  &page_size         [[buffer(12)]],                          \
    constant uint  &max_blocks        [[buffer(13)]],                          \
    constant uint  &sliding_window    [[buffer(14)]],                          \
    uint3 tg_id                       [[threadgroup_position_in_grid]],        \
    uint3 tid_v                       [[thread_position_in_threadgroup]]       \
) {                                                                            \
    uint q_row  = tg_id.x;                                                     \
    uint h_q    = tg_id.y;                                                     \
    uint tid    = tid_v.x;                                                     \
    uint kv_groups = num_q_heads / num_kv_heads;                               \
    uint h_kv   = h_q / kv_groups;                                             \
                                                                               \
    uint seq    = seq_id_per_q[q_row];                                         \
    uint q_pos  = q_row - cu_seqlens[seq];                                     \
    uint abs_pos = kv_offsets[seq] + q_pos;                                    \
    uint kv_len = abs_pos + 1u;                                                \
    /* Causal + sliding window: visible window is                             \
     * [max(0, kv_len - W), kv_len). 0 = global attention. */                 \
    uint start  = (sliding_window > 0u && kv_len > sliding_window)             \
                  ? (kv_len - sliding_window)                                  \
                  : 0u;                                                        \
                                                                               \
    threadgroup float q_shared[D_MAX];                                         \
    threadgroup float scratch[D_MAX];                                          \
                                                                               \
    if (tid < head_dim) {                                                      \
        q_shared[tid] = (float)Q[(q_row * num_q_heads + h_q) * head_dim        \
                                 + tid];                                       \
    }                                                                          \
    threadgroup_barrier(mem_flags::mem_threadgroup);                           \
                                                                               \
    float out_acc = 0.0;                                                       \
    float m = -INFINITY;                                                       \
    float l = 0.0;                                                             \
                                                                               \
    for (uint pos = start; pos < kv_len; pos++) {                              \
        uint page_idx = pos / page_size;                                       \
        uint slot     = pos - page_idx * page_size;                            \
        uint page_id  = block_tables[seq * max_blocks + page_idx];             \
        uint base = page_id * (num_kv_heads * page_size * head_dim)            \
                  + h_kv    * (page_size * head_dim)                           \
                  + slot    * head_dim;                                        \
                                                                               \
        scratch[tid] = (tid < head_dim)                                        \
            ? q_shared[tid] * (float)K[base + tid]                             \
            : 0.0;                                                             \
        threadgroup_barrier(mem_flags::mem_threadgroup);                       \
                                                                               \
        for (uint stride = head_dim / 2; stride > 0; stride /= 2) {            \
            if (tid < stride) {                                                \
                scratch[tid] += scratch[tid + stride];                         \
            }                                                                  \
            threadgroup_barrier(mem_flags::mem_threadgroup);                   \
        }                                                                      \
        float s = scratch[0] * scale;                                          \
                                                                               \
        float new_m = max(m, s);                                               \
        float alpha = exp(m - new_m);                                          \
        float beta  = exp(s - new_m);                                          \
        if (tid < head_dim) {                                                  \
            float v_val = (float)V[base + tid];                                \
            out_acc = out_acc * alpha + beta * v_val;                          \
        }                                                                      \
        l = l * alpha + beta;                                                  \
        m = new_m;                                                             \
    }                                                                          \
                                                                               \
    if (tid < head_dim) {                                                      \
        Out[(q_row * num_q_heads + h_q) * head_dim + tid] = (T)(out_acc / l);  \
    }                                                                          \
}

PAGED_PREFILL_ATTN(paged_prefill_attention_f32,  float)
PAGED_PREFILL_ATTN(paged_prefill_attention_f16,  half)
PAGED_PREFILL_ATTN(paged_prefill_attention_bf16, bfloat)

// =====================================================================
//   qmm_4bit  —  Int4 weight × FP activation matmul (MLX-quant format)
// =====================================================================
//
// Computes  Y[M, N] = X[M, K] @ W^T   where W is 4-bit MLX-quantized.
//
//   X        : [M, K]                    activations, dtype T
//   qweight  : [N, K/8]                  uint32, 8 packed Int4 per u32,
//                                        little-endian within each u32
//   scales   : [N, K/group_size]         dtype T
//   biases   : [N, K/group_size]         dtype T  (== original w_min)
//   bias     : [N] or null               optional add-bias, dtype T
//   Y        : [M, N]                    output, dtype T
//
// MLX dequant formula (matches mlx.core.quantize):
//   w_real(n, k) = float(q_int) * scales[n, k/g] + biases[n, k/g]
//
// Grid: (M, N). Each thread accumulates one output cell.
// We unroll the inner loop in chunks of 8 (one u32 unpack each).
// `group_size` MUST be a multiple of 8 (it is in MLX, default 64).

#define QMM_4BIT(NAME, T)                                                      \
kernel void NAME(                                                              \
    device const T    *X              [[buffer(0)]],                           \
    device const uint *qweight        [[buffer(1)]],                           \
    device const T    *scales         [[buffer(2)]],                           \
    device const T    *biases         [[buffer(3)]],                           \
    device const T    *bias_vec       [[buffer(4)]],                           \
    device       T    *Y              [[buffer(5)]],                           \
    constant uint &m_dim              [[buffer(6)]],                           \
    constant uint &n_dim              [[buffer(7)]],                           \
    constant uint &k_dim              [[buffer(8)]],                           \
    constant uint &group_size         [[buffer(9)]],                           \
    constant uint &has_bias           [[buffer(10)]],                          \
    uint2 tid                         [[thread_position_in_grid]]              \
) {                                                                            \
    uint m = tid.x;                                                            \
    uint n = tid.y;                                                            \
    if (m >= m_dim || n >= n_dim) { return; }                                  \
                                                                               \
    uint k_packed = k_dim / 8u;                                                \
    uint k_groups = k_dim / group_size;                                        \
    uint groups_per_packed = group_size / 8u;                                  \
    float acc = 0.0;                                                           \
                                                                               \
    for (uint kg = 0; kg < k_groups; kg++) {                                   \
        float scale = (float)scales[n * k_groups + kg];                        \
        float bias  = (float)biases[n * k_groups + kg];                        \
        uint kp_start = kg * groups_per_packed;                                \
        uint k_base   = kg * group_size;                                       \
                                                                               \
        for (uint kp = 0; kp < groups_per_packed; kp++) {                      \
            uint pkg = qweight[n * k_packed + kp_start + kp];                  \
            uint k0  = k_base + kp * 8u;                                       \
            float w0 = (float)((pkg      ) & 0xFu) * scale + bias;             \
            float w1 = (float)((pkg >>  4) & 0xFu) * scale + bias;             \
            float w2 = (float)((pkg >>  8) & 0xFu) * scale + bias;             \
            float w3 = (float)((pkg >> 12) & 0xFu) * scale + bias;             \
            float w4 = (float)((pkg >> 16) & 0xFu) * scale + bias;             \
            float w5 = (float)((pkg >> 20) & 0xFu) * scale + bias;             \
            float w6 = (float)((pkg >> 24) & 0xFu) * scale + bias;             \
            float w7 = (float)((pkg >> 28) & 0xFu) * scale + bias;             \
                                                                               \
            float x0 = (float)X[m * k_dim + k0     ];                          \
            float x1 = (float)X[m * k_dim + k0 + 1u];                          \
            float x2 = (float)X[m * k_dim + k0 + 2u];                          \
            float x3 = (float)X[m * k_dim + k0 + 3u];                          \
            float x4 = (float)X[m * k_dim + k0 + 4u];                          \
            float x5 = (float)X[m * k_dim + k0 + 5u];                          \
            float x6 = (float)X[m * k_dim + k0 + 6u];                          \
            float x7 = (float)X[m * k_dim + k0 + 7u];                          \
                                                                               \
            acc += x0*w0 + x1*w1 + x2*w2 + x3*w3                               \
                 + x4*w4 + x5*w5 + x6*w6 + x7*w7;                              \
        }                                                                      \
    }                                                                          \
    if (has_bias != 0u) { acc += (float)bias_vec[n]; }                         \
    Y[m * n_dim + n] = (T)acc;                                                 \
}

QMM_4BIT(qmm_4bit_f32,  float)
QMM_4BIT(qmm_4bit_f16,  half)
QMM_4BIT(qmm_4bit_bf16, bfloat)

// =====================================================================
//   qmm_4bit_simdcoop — Sprint 2
// =====================================================================
// Same math/format as qmm_4bit, but each output cell (m, n) is computed
// by a full 32-thread SIMD group cooperating on the K dimension. The
// reduction across threads uses `simd_sum()` (1 hw instruction, no
// barrier).
//
// Why this is much faster than the naive 1-thread-per-cell kernel:
//   1. Coalesced W reads. Adjacent threads in a SIMD now read adjacent
//      `qweight[n * k_packed + kp..kp+1]` u32 values → 32×4=128 bytes
//      coalesced → matches the GPU memory bus width. The naive kernel
//      had each thread read a different N row → strided access pattern,
//      cache thrashing → 17 GB/s effective (4% of peak) measured for
//      down_proj.
//   2. K-dim split. Each thread does K/32 multiplies instead of K. The
//      32-way reduction is then a single simd_sum.
//
// Constraint: k_packed (= K/8) must be divisible by 32, i.e. K % 256 == 0.
// Holds for every projection in Qwen3 / Llama / Mistral / Phi / Gemma
// (hidden_size and intermediate_size are always multiples of 256).
//
// Grid           : (M, N)        threadgroups
// Threads / TG   : 32            (= 1 SIMD group)
//
// Falls back to the naive kernel from `qmm_4bit_dispatch_pick_kernel`
// when K % 256 != 0.
#define QMM_4BIT_SIMDCOOP(NAME, T)                                             \
kernel void NAME(                                                              \
    device const T    *X              [[buffer(0)]],                           \
    device const uint *qweight        [[buffer(1)]],                           \
    device const T    *scales         [[buffer(2)]],                           \
    device const T    *biases         [[buffer(3)]],                           \
    device const T    *bias_vec       [[buffer(4)]],                           \
    device       T    *Y              [[buffer(5)]],                           \
    constant uint &m_dim              [[buffer(6)]],                           \
    constant uint &n_dim              [[buffer(7)]],                           \
    constant uint &k_dim              [[buffer(8)]],                           \
    constant uint &group_size         [[buffer(9)]],                           \
    constant uint &has_bias           [[buffer(10)]],                          \
    uint3 tg_id                       [[threadgroup_position_in_grid]],        \
    uint  simd_lid                    [[thread_index_in_simdgroup]]            \
) {                                                                            \
    uint m = tg_id.x;                                                          \
    uint n = tg_id.y;                                                          \
    if (m >= m_dim || n >= n_dim) { return; }                                  \
                                                                               \
    uint k_packed          = k_dim / 8u;                                       \
    uint k_groups          = k_dim / group_size;                               \
    uint groups_per_packed = group_size / 8u;                                  \
    uint pkgs_per_thread   = k_packed / 32u;       /* k_packed % 32 == 0    */ \
    uint pkg_start         = simd_lid * pkgs_per_thread;                       \
    uint pkg_end           = pkg_start + pkgs_per_thread;                      \
                                                                               \
    float acc = 0.0;                                                           \
    for (uint kp = pkg_start; kp < pkg_end; kp++) {                            \
        uint pkg = qweight[n * k_packed + kp];                                 \
        uint kg  = kp / groups_per_packed;                                     \
        float scale = (float)scales[n * k_groups + kg];                        \
        float bias  = (float)biases[n * k_groups + kg];                        \
        uint k0 = kp * 8u;                                                     \
                                                                               \
        float w0 = (float)((pkg      ) & 0xFu) * scale + bias;                 \
        float w1 = (float)((pkg >>  4) & 0xFu) * scale + bias;                 \
        float w2 = (float)((pkg >>  8) & 0xFu) * scale + bias;                 \
        float w3 = (float)((pkg >> 12) & 0xFu) * scale + bias;                 \
        float w4 = (float)((pkg >> 16) & 0xFu) * scale + bias;                 \
        float w5 = (float)((pkg >> 20) & 0xFu) * scale + bias;                 \
        float w6 = (float)((pkg >> 24) & 0xFu) * scale + bias;                 \
        float w7 = (float)((pkg >> 28) & 0xFu) * scale + bias;                 \
                                                                               \
        float x0 = (float)X[m * k_dim + k0     ];                              \
        float x1 = (float)X[m * k_dim + k0 + 1u];                              \
        float x2 = (float)X[m * k_dim + k0 + 2u];                              \
        float x3 = (float)X[m * k_dim + k0 + 3u];                              \
        float x4 = (float)X[m * k_dim + k0 + 4u];                              \
        float x5 = (float)X[m * k_dim + k0 + 5u];                              \
        float x6 = (float)X[m * k_dim + k0 + 6u];                              \
        float x7 = (float)X[m * k_dim + k0 + 7u];                              \
                                                                               \
        acc += x0*w0 + x1*w1 + x2*w2 + x3*w3                                   \
             + x4*w4 + x5*w5 + x6*w6 + x7*w7;                                  \
    }                                                                          \
    float total = simd_sum(acc);                                               \
    if (simd_lid == 0u) {                                                      \
        if (has_bias != 0u) { total += (float)bias_vec[n]; }                   \
        Y[m * n_dim + n] = (T)total;                                           \
    }                                                                          \
}

QMM_4BIT_SIMDCOOP(qmm_4bit_simdcoop_f32,  float)
QMM_4BIT_SIMDCOOP(qmm_4bit_simdcoop_f16,  half)
QMM_4BIT_SIMDCOOP(qmm_4bit_simdcoop_bf16, bfloat)

// =====================================================================
//   qmm_4bit_tiled  —  batched-friendly variant of qmm_4bit
// =====================================================================
//
// Same math/format as qmm_4bit, but optimised for the case where M (the
// batch dim) is small (1..M_MAX) and N is large. One threadgroup handles
// one (1, n) output column for all M rows. Weights are read once per K
// element by the whole threadgroup; the M-fold reuse falls out of having
// each thread accumulate against all M activations.
//
// Threadgroup grid : (1, N).
// Threads per group: TK = 32 (one SIMD group on Apple GPUs).
// We use `simd_sum` to reduce partial accumulators across the 32 threads
// → one read per K element of the dequant weight, M reads per K element
// of activations (cache-friendly: contiguous in K within a row).
//
// Constraint: m_dim ≤ M_MAX. The Rust wrapper falls back to the naive
// kernel when this is exceeded.

#define M_MAX 32
#define TK 32

#define QMM_4BIT_TILED(NAME, T)                                                \
kernel void NAME(                                                              \
    device const T    *X              [[buffer(0)]],                           \
    device const uint *qweight        [[buffer(1)]],                           \
    device const T    *scales         [[buffer(2)]],                           \
    device const T    *biases         [[buffer(3)]],                           \
    device const T    *bias_vec       [[buffer(4)]],                           \
    device       T    *Y              [[buffer(5)]],                           \
    constant uint &m_dim              [[buffer(6)]],                           \
    constant uint &n_dim              [[buffer(7)]],                           \
    constant uint &k_dim              [[buffer(8)]],                           \
    constant uint &group_size         [[buffer(9)]],                           \
    constant uint &has_bias           [[buffer(10)]],                          \
    uint3 tg_id                       [[threadgroup_position_in_grid]],        \
    uint3 tid_v                       [[thread_position_in_threadgroup]]       \
) {                                                                            \
    uint tid = tid_v.x;                                                        \
    uint n = tg_id.y;                                                          \
    if (n >= n_dim) { return; }                                                \
                                                                               \
    uint k_packed = k_dim / 8u;                                                \
    uint k_groups = k_dim / group_size;                                        \
                                                                               \
    float acc[M_MAX];                                                          \
    for (uint m = 0; m < M_MAX; m++) { acc[m] = 0.0; }                         \
                                                                               \
    /* Each thread strides through K in steps of TK. */                        \
    for (uint k = tid; k < k_dim; k += TK) {                                   \
        uint kg = k / group_size;                                              \
        float scale = (float)scales[n * k_groups + kg];                        \
        float bias  = (float)biases[n * k_groups + kg];                        \
        uint  pkg   = qweight[n * k_packed + k / 8u];                          \
        uint  shift = (k & 7u) * 4u;                                           \
        uint  q     = (pkg >> shift) & 0xFu;                                   \
        float w     = (float)q * scale + bias;                                 \
                                                                               \
        /* M-fold reuse of the same w. */                                      \
        for (uint m = 0; m < m_dim; m++) {                                     \
            acc[m] += (float)X[m * k_dim + k] * w;                             \
        }                                                                      \
    }                                                                          \
                                                                               \
    /* SIMD reduction: 32 threads → one final value per m. */                  \
    for (uint m = 0; m < m_dim; m++) {                                         \
        float v = simd_sum(acc[m]);                                            \
        if (tid == 0) {                                                        \
            if (has_bias != 0u) { v += (float)bias_vec[n]; }                   \
            Y[m * n_dim + n] = (T)v;                                           \
        }                                                                      \
    }                                                                          \
}

QMM_4BIT_TILED(qmm_4bit_tiled_f32,  float)
QMM_4BIT_TILED(qmm_4bit_tiled_f16,  half)
QMM_4BIT_TILED(qmm_4bit_tiled_bf16, bfloat)

// =====================================================================
//   qmm_4bit_tg  —  TM-amortized 4-bit GEMM (no shared mem, no barriers)
// =====================================================================
//
// Each thread owns ONE column n and TM consecutive rows of M. It reads
// 8 packed weights, dequantizes them ONCE, then applies them to ALL TM
// X-rows. That amortizes the (qweight load + dequant) cost over TM
// output cells, while keeping the same SIMD dispatch density as the
// naive kernel (M*N output cells / TM threads = M*N/TM dispatched
// threads, distributed across many SIMDs of TN threads each).
//
// Why this beats the naive M=1-per-thread layout when M is large:
//   * naive : per (m, n) cell, full K dequant + K X reads
//   * tg    : per (m_block, n) tile, full K dequant + TM*K X reads (with
//             X reads broadcast across the SIMD because all TN threads
//             read the SAME (m, kk) on each iteration)
//
// And it doesn't hurt at M=1: TM-1 rows are guarded out by `if m >=
// m_dim break;`, leaving the same work as naive plus a small register
// cost.
//
// Constraints:
//   * N % TN == 0                       (Qwen3 N ∈ {1024, 2048, 3072})
//   * K % BK == 0                       (always true for MLX-quant K)

#define TM 2
#define TN 32
#define BK 64

#define QMM_4BIT_TG(NAME, T)                                                   \
kernel void NAME(                                                              \
    device const T    *X              [[buffer(0)]],                           \
    device const uint *qweight        [[buffer(1)]],                           \
    device const T    *scales         [[buffer(2)]],                           \
    device const T    *biases         [[buffer(3)]],                           \
    device const T    *bias_vec       [[buffer(4)]],                           \
    device       T    *Y              [[buffer(5)]],                           \
    constant uint &m_dim              [[buffer(6)]],                           \
    constant uint &n_dim              [[buffer(7)]],                           \
    constant uint &k_dim              [[buffer(8)]],                           \
    constant uint &group_size         [[buffer(9)]],                           \
    constant uint &has_bias           [[buffer(10)]],                          \
    uint3 tg_id                       [[threadgroup_position_in_grid]],        \
    uint3 tid_v                       [[thread_position_in_threadgroup]]       \
) {                                                                            \
    uint tid     = tid_v.x;                                                    \
    uint m_start = tg_id.x * TM;                                               \
    uint n_start = tg_id.y * TN;                                               \
    uint n       = n_start + tid;                                              \
    if (n >= n_dim) { return; }                                                \
                                                                               \
    uint k_packed         = k_dim / 8u;                                        \
    uint k_groups         = k_dim / group_size;                                \
    uint groups_per_pkg   = group_size / 8u;                                   \
                                                                               \
    float acc[TM];                                                             \
    for (uint i = 0; i < TM; i++) { acc[i] = 0.0; }                            \
                                                                               \
    for (uint kg = 0; kg < k_groups; kg++) {                                   \
        float scale = (float)scales[n * k_groups + kg];                        \
        float bias  = (float)biases[n * k_groups + kg];                        \
        uint kp_start = kg * groups_per_pkg;                                   \
        uint k_base   = kg * group_size;                                       \
                                                                               \
        for (uint kp = 0; kp < groups_per_pkg; kp++) {                         \
            uint pkg = qweight[n * k_packed + kp_start + kp];                  \
            uint k0  = k_base + kp * 8u;                                       \
                                                                               \
            float w0 = (float)((pkg      ) & 0xFu) * scale + bias;             \
            float w1 = (float)((pkg >>  4) & 0xFu) * scale + bias;             \
            float w2 = (float)((pkg >>  8) & 0xFu) * scale + bias;             \
            float w3 = (float)((pkg >> 12) & 0xFu) * scale + bias;             \
            float w4 = (float)((pkg >> 16) & 0xFu) * scale + bias;             \
            float w5 = (float)((pkg >> 20) & 0xFu) * scale + bias;             \
            float w6 = (float)((pkg >> 24) & 0xFu) * scale + bias;             \
            float w7 = (float)((pkg >> 28) & 0xFu) * scale + bias;             \
                                                                               \
            for (uint mi = 0; mi < TM; mi++) {                                 \
                uint m = m_start + mi;                                         \
                if (m >= m_dim) { break; }                                     \
                /* All TN threads in the SIMD read the SAME (m, k0+i) from X.*/\
                /* That's a single device load broadcast across the SIMD.    */\
                acc[mi] += (float)X[m * k_dim + k0     ] * w0                  \
                         + (float)X[m * k_dim + k0 + 1u] * w1                  \
                         + (float)X[m * k_dim + k0 + 2u] * w2                  \
                         + (float)X[m * k_dim + k0 + 3u] * w3                  \
                         + (float)X[m * k_dim + k0 + 4u] * w4                  \
                         + (float)X[m * k_dim + k0 + 5u] * w5                  \
                         + (float)X[m * k_dim + k0 + 6u] * w6                  \
                         + (float)X[m * k_dim + k0 + 7u] * w7;                 \
            }                                                                  \
        }                                                                      \
    }                                                                          \
                                                                               \
    float bv = (has_bias != 0u) ? (float)bias_vec[n] : 0.0;                    \
    for (uint mi = 0; mi < TM; mi++) {                                         \
        uint m = m_start + mi;                                                 \
        if (m >= m_dim) { break; }                                             \
        Y[m * n_dim + n] = (T)(acc[mi] + bv);                                  \
    }                                                                          \
}

QMM_4BIT_TG(qmm_4bit_tg_f32,  float)
QMM_4BIT_TG(qmm_4bit_tg_f16,  half)
QMM_4BIT_TG(qmm_4bit_tg_bf16, bfloat)

// =====================================================================
//   qmm_4bit_v2  —  Multi-SIMD per TG with shared X tile
// =====================================================================
//
// Real-GEMM-style 4-bit kernel. Each threadgroup outputs a (BM, BN)
// tile. X is staged into threadgroup memory once per BK block, then
// reused across all BN columns of the tile (BN-fold X-read amortization).
// Each thread owns ONE output column n of the tile and accumulates BM
// partial sums in registers.
//
// Layout:
//   BM = 32 rows / TG    (covers a typical decode batch in one tile)
//   BN = 64 cols / TG    (2 SIMDs × 32 threads each)
//   BK = 64              (one MLX 4-bit group at group_size=64)
//   2 SIMDs per TG       (64 threads total)
//   X_shared : float[BM*BK]
//
// Why this beats the naive kernel at M ≥ 8:
//   * naive : every (m,n) thread reads X[m,k] from device memory,
//             so X is loaded N times.
//   * v2    : X is loaded once into TG mem and reused across BN=64
//             columns. For Qwen3 N ∈ {1024,2048,3072}, that's a
//             16–48× reduction in X bandwidth.
//   * Weight dequant happens once per (n, k) pair, same as naive.
//   * Output writes are coalesced (per-row contiguous).
//
// Constraints (else fall back to naive on the host side):
//   * group_size divides BK = 64       (true for MLX qmm 32/64)
//   * K % BK == 0                      (true for all MLX shapes)
//   * Bounds-checked on M & N: a partial tile is fine, no padding.

#define BM_V2 32
#define BN_V2 64
#define BK_V2 64
#define THREADS_V2 64

#define QMM_4BIT_V2(NAME, T)                                                   \
kernel void NAME(                                                              \
    device const T    *X              [[buffer(0)]],                           \
    device const uint *qweight        [[buffer(1)]],                           \
    device const T    *scales         [[buffer(2)]],                           \
    device const T    *biases         [[buffer(3)]],                           \
    device const T    *bias_vec       [[buffer(4)]],                           \
    device       T    *Y              [[buffer(5)]],                           \
    constant uint &m_dim              [[buffer(6)]],                           \
    constant uint &n_dim              [[buffer(7)]],                           \
    constant uint &k_dim              [[buffer(8)]],                           \
    constant uint &group_size         [[buffer(9)]],                           \
    constant uint &has_bias           [[buffer(10)]],                          \
    uint3 tg_id                       [[threadgroup_position_in_grid]],        \
    uint3 tid_v                       [[thread_position_in_threadgroup]]       \
) {                                                                            \
    uint tid     = tid_v.x;                                                    \
    uint m_start = tg_id.x * BM_V2;                                            \
    uint n_start = tg_id.y * BN_V2;                                            \
    uint n       = n_start + tid;   /* tid in [0..64), maps to col offset */   \
                                                                               \
    /* PRECONDITIONS (enforced by host dispatch):                              \
        * m_dim % BM_V2 == 0  → every tile is full, no per-row guards needed  \
        * n_start + tid < n_dim is checked; partial N tiles ARE supported    \
        * k_dim % BK_V2 == 0  → exactly num_k_blocks K blocks                 \
        * group_size divides BK_V2 */                                         \
                                                                               \
    threadgroup float X_shared[BM_V2 * BK_V2];                                 \
                                                                               \
    uint k_packed         = k_dim / 8u;                                        \
    uint k_groups         = k_dim / group_size;                                \
    uint num_k_blocks     = k_dim / BK_V2;                                     \
    uint groups_per_block = BK_V2 / group_size;                                \
    uint pkgs_per_group   = group_size / 8u;                                   \
                                                                               \
    float acc[BM_V2];                                                          \
    for (uint mi = 0; mi < BM_V2; mi++) { acc[mi] = 0.0; }                     \
                                                                               \
    for (uint kb = 0; kb < num_k_blocks; kb++) {                               \
        uint k_block_start = kb * BK_V2;                                       \
                                                                               \
        /* Cooperative load X[m_start..+BM, k_block_start..+BK] into          \
           threadgroup memory. 64 threads × 32 elements = BM*BK. Full tile   \
           by precondition, no bounds check inside the load. */               \
        for (uint i = tid; i < BM_V2 * BK_V2; i += THREADS_V2) {               \
            uint mi = i / BK_V2;                                               \
            uint ki = i % BK_V2;                                               \
            X_shared[i] = (float)X[(m_start + mi) * k_dim + k_block_start + ki];\
        }                                                                      \
        threadgroup_barrier(mem_flags::mem_threadgroup);                       \
                                                                               \
        if (n < n_dim) {                                                       \
            for (uint gb = 0; gb < groups_per_block; gb++) {                   \
                uint kg = (k_block_start + gb * group_size) / group_size;      \
                float scale = (float)scales[n * k_groups + kg];                \
                float bias  = (float)biases[n * k_groups + kg];                \
                uint kp_base = (k_block_start + gb * group_size) / 8u;         \
                                                                               \
                for (uint kp = 0; kp < pkgs_per_group; kp++) {                 \
                    uint pkg = qweight[n * k_packed + kp_base + kp];           \
                    uint k_in = gb * group_size + kp * 8u;                     \
                    float w0 = (float)((pkg      ) & 0xFu) * scale + bias;     \
                    float w1 = (float)((pkg >>  4) & 0xFu) * scale + bias;     \
                    float w2 = (float)((pkg >>  8) & 0xFu) * scale + bias;     \
                    float w3 = (float)((pkg >> 12) & 0xFu) * scale + bias;     \
                    float w4 = (float)((pkg >> 16) & 0xFu) * scale + bias;     \
                    float w5 = (float)((pkg >> 20) & 0xFu) * scale + bias;     \
                    float w6 = (float)((pkg >> 24) & 0xFu) * scale + bias;     \
                    float w7 = (float)((pkg >> 28) & 0xFu) * scale + bias;     \
                                                                               \
                    /* Compile-time-bounded inner loop → fully unrolled */    \
                    for (uint mi = 0; mi < BM_V2; mi++) {                      \
                        uint base = mi * BK_V2 + k_in;                         \
                        acc[mi] += X_shared[base     ] * w0                    \
                                 + X_shared[base + 1u] * w1                    \
                                 + X_shared[base + 2u] * w2                    \
                                 + X_shared[base + 3u] * w3                    \
                                 + X_shared[base + 4u] * w4                    \
                                 + X_shared[base + 5u] * w5                    \
                                 + X_shared[base + 6u] * w6                    \
                                 + X_shared[base + 7u] * w7;                   \
                    }                                                          \
                }                                                              \
            }                                                                  \
        }                                                                      \
        threadgroup_barrier(mem_flags::mem_threadgroup);                       \
    }                                                                          \
                                                                               \
    if (n < n_dim) {                                                           \
        float bv = (has_bias != 0u) ? (float)bias_vec[n] : 0.0;                \
        for (uint mi = 0; mi < BM_V2; mi++) {                                  \
            Y[(m_start + mi) * n_dim + n] = (T)(acc[mi] + bv);                 \
        }                                                                      \
    }                                                                          \
}

QMM_4BIT_V2(qmm_4bit_v2_f32,  float)
QMM_4BIT_V2(qmm_4bit_v2_f16,  half)
QMM_4BIT_V2(qmm_4bit_v2_bf16, bfloat)

// =====================================================================
//   qmv_fast — MLX-ported, specialised for bits=4, group_size=64
//
// Direct port of `qmv_fast_impl` from Apple MLX
// (vendor/mlx-quantized/kernels/quantized.h, MIT). The MLX template
// version is unrolled here for the single (bits=4, gs=64) configuration
// that covers every model in the velox-pull catalogue (Qwen3, Llama 3.x,
// Mistral 7B v0.2/v0.3, Phi-3 mini).
//
// Why this is faster than `qmm_4bit` (naive) for the M=1 hot path:
//   * 1 thread accumulates 4 output rows, not 1 — 4× fewer launches.
//   * load_vector pre-divides activations by 1/16/256/4096 so the qdot
//     inner loop reads each nibble *without shift*: `x*(w & 0x00f0)` is
//     mathematically equal to `x*(nibble*16)`, and we already pre-divided
//     x by 16. Saves 4 SHIFT instructions per uint16 of weights.
//   * simd_sum() reduces 32 lanes in 5 cycles vs. our threadgroup-mem
//     reductions.
//
// Layout requirements:
//   * M = 1            (single token decode; for M > 1 fall back to qmm_4bit)
//   * group_size = 64  (constant)
//   * K % 512 == 0     (block_size = 16 values × 32 lanes = 512)
//   * N % 8   == 0     (1 TG produces 8 output rows = 2 simdgroups × 4)
//
// Grid:   (1, N / 8, 1)
// Threads/TG: 64       (2 simdgroups of 32)
// =====================================================================
#define MLX_QMV_FAST_4BIT_G64(NAME, T)                                            \
kernel void NAME(                                                                  \
    device const uint   *qweight        [[buffer(0)]],                             \
    device const T      *scales         [[buffer(1)]],                             \
    device const T      *biases         [[buffer(2)]],                             \
    device const T      *x              [[buffer(3)]],                             \
    device       T      *y              [[buffer(4)]],                             \
    constant uint &in_vec_size          [[buffer(5)]],                             \
    constant uint &out_vec_size         [[buffer(6)]],                             \
    uint3 tid                           [[threadgroup_position_in_grid]],          \
    uint  simd_gid                      [[simdgroup_index_in_threadgroup]],        \
    uint  simd_lid                      [[thread_index_in_simdgroup]]              \
) {                                                                                \
    constexpr uint pack_factor          = 8u;                                      \
    constexpr uint bytes_per_pack       = 4u;                                      \
    constexpr uint packs_per_thread     = 2u;                                      \
    constexpr uint num_simdgroups       = 2u;                                      \
    constexpr uint results_per_simdgroup= 4u;                                      \
    constexpr uint values_per_thread    = pack_factor * packs_per_thread; /* 16 */ \
    constexpr uint block_size           = values_per_thread * 32u;       /* 512 */ \
    constexpr uint scale_step           = 64u / values_per_thread;       /* 4   */ \
                                                                                   \
    const uint in_vec_size_w = in_vec_size * bytes_per_pack / pack_factor; /* K/2 */\
    const uint in_vec_size_g = in_vec_size / 64u;                                  \
    const uint out_row = tid.y * (num_simdgroups * results_per_simdgroup)          \
                       + simd_gid * results_per_simdgroup;                         \
    if (out_row + results_per_simdgroup > out_vec_size) { return; }                \
                                                                                   \
    device const uint8_t *ws = (device const uint8_t*)qweight                      \
                             + out_row * in_vec_size_w                             \
                             + simd_lid * packs_per_thread * bytes_per_pack;       \
    device const T *sl = scales + out_row * in_vec_size_g + simd_lid / scale_step; \
    device const T *bl = biases + out_row * in_vec_size_g + simd_lid / scale_step; \
    device const T *xp = x + tid.x * in_vec_size + simd_lid * values_per_thread;   \
    device       T *yp = y + tid.x * out_vec_size + out_row;                       \
                                                                                   \
    float x_thread[values_per_thread];                                             \
    float result[results_per_simdgroup] = {0.f, 0.f, 0.f, 0.f};                    \
                                                                                   \
    for (uint k = 0u; k < in_vec_size; k += block_size) {                          \
        /* load_vector<bits=4>: pre-scale activations so qdot can read         */  \
        /* nibbles unshifted (see kernel header comment).                      */  \
        float sum = 0.f;                                                           \
        for (uint i = 0u; i < values_per_thread; i += 4u) {                        \
            float v0 = (float)xp[i+0];                                             \
            float v1 = (float)xp[i+1];                                             \
            float v2 = (float)xp[i+2];                                             \
            float v3 = (float)xp[i+3];                                             \
            sum += v0 + v1 + v2 + v3;                                              \
            x_thread[i+0] = v0;                                                    \
            x_thread[i+1] = v1 * (1.f / 16.f);                                     \
            x_thread[i+2] = v2 * (1.f / 256.f);                                    \
            x_thread[i+3] = v3 * (1.f / 4096.f);                                   \
        }                                                                          \
        /* qdot per output row. ws stride between rows = in_vec_size_w bytes   */  \
        /* = K/2.  cast to uint16* to harvest 4 nibbles per read.              */  \
        for (uint row = 0u; row < results_per_simdgroup; row++) {                  \
            device const ushort *wrow =                                            \
                (device const ushort*)(ws + row * in_vec_size_w);                  \
            float s = (float)sl[row * in_vec_size_g];                              \
            float b = (float)bl[row * in_vec_size_g];                              \
            float accum = 0.f;                                                     \
            for (uint i = 0u; i < (values_per_thread / 4u); i++) {                 \
                ushort w = wrow[i];                                                \
                accum += x_thread[4u*i + 0u] * (float)(w & 0x000fu)                \
                       + x_thread[4u*i + 1u] * (float)(w & 0x00f0u)                \
                       + x_thread[4u*i + 2u] * (float)(w & 0x0f00u)                \
                       + x_thread[4u*i + 3u] * (float)(w & 0xf000u);               \
            }                                                                      \
            result[row] += s * accum + b * sum;                                    \
        }                                                                          \
        ws += block_size * bytes_per_pack / pack_factor; /* +256 bytes */          \
        sl += block_size / 64u;                          /* +8 groups  */          \
        bl += block_size / 64u;                                                    \
        xp += block_size;                                                          \
    }                                                                              \
    for (uint row = 0u; row < results_per_simdgroup; row++) {                      \
        float r = simd_sum(result[row]);                                           \
        if (simd_lid == 0u) {                                                      \
            yp[row] = (T)r;                                                        \
        }                                                                          \
    }                                                                              \
}

MLX_QMV_FAST_4BIT_G64(qmv_fast_mlx_g64_f32,  float)
MLX_QMV_FAST_4BIT_G64(qmv_fast_mlx_g64_f16,  half)
MLX_QMV_FAST_4BIT_G64(qmv_fast_mlx_g64_bf16, bfloat)

// =====================================================================
//   qmm_n_fast — MLX-style M-extended qmv for small M (2..8)
//
// Direct extension of `qmv_fast_mlx_g64` to the M>1 case.  Instead of
// dispatching M separate qmv kernels (M× weight reads), one threadgroup
// keeps M*4 accumulators per thread and amortises the W loads across
// all M rows.
//
// Why this beats `qmm_4bit_v2` for M ∈ [2, 8]:
//   * V2 tiles BN=64 outputs but loads X through threadgroup memory,
//     which adds a barrier per K block.  Here X stays in registers,
//     no barrier, no shared-memory traffic.
//   * V2 runs 1 thread per output cell.  We run 1 thread per
//     (output_tile=4 rows, all M).  W is shared across M, scales/biases
//     too.  Net: ~M× less W bandwidth than running M qmv_fast in series.
//
// Layout & eligibility (= same as `qmv_fast_mlx_g64`):
//   * group_size = 64
//   * K % 512 == 0
//   * N % 8   == 0
//   * 2 ≤ M ≤ 8 (M passed as constant uint at dispatch time)
//   * dtype ∈ {f32, f16, bf16}
//
// Grid:   (1, N / 8, 1)
// Threads/TG: 64       (2 simdgroups of 32, same as qmv_fast)
// =====================================================================
#define MLX_QMM_N_FAST_4BIT_G64(NAME, T)                                          \
kernel void NAME(                                                                  \
    device const uint   *qweight        [[buffer(0)]],                             \
    device const T      *scales         [[buffer(1)]],                             \
    device const T      *biases         [[buffer(2)]],                             \
    device const T      *x              [[buffer(3)]],                             \
    device       T      *y              [[buffer(4)]],                             \
    constant uint &in_vec_size          [[buffer(5)]],                             \
    constant uint &out_vec_size         [[buffer(6)]],                             \
    constant uint &m_rows               [[buffer(7)]],                             \
    uint3 tid                           [[threadgroup_position_in_grid]],          \
    uint  simd_gid                      [[simdgroup_index_in_threadgroup]],        \
    uint  simd_lid                      [[thread_index_in_simdgroup]]              \
) {                                                                                \
    constexpr uint pack_factor          = 8u;                                      \
    constexpr uint bytes_per_pack       = 4u;                                      \
    constexpr uint packs_per_thread     = 2u;                                      \
    constexpr uint num_simdgroups       = 2u;                                      \
    constexpr uint results_per_simdgroup= 4u;                                      \
    constexpr uint values_per_thread    = 16u;                                     \
    constexpr uint block_size           = 512u;                                    \
    constexpr uint scale_step           = 4u;                                      \
    constexpr uint QMMN_M_MAX           = 16u;                                     \
                                                                                   \
    const uint in_vec_size_w = in_vec_size * bytes_per_pack / pack_factor;         \
    const uint in_vec_size_g = in_vec_size / 64u;                                  \
    const uint out_row = tid.y * (num_simdgroups * results_per_simdgroup)          \
                       + simd_gid * results_per_simdgroup;                         \
    if (out_row + results_per_simdgroup > out_vec_size) { return; }                \
                                                                                   \
    device const uint8_t *ws_base = (device const uint8_t*)qweight                 \
                                  + out_row * in_vec_size_w                        \
                                  + simd_lid * packs_per_thread * bytes_per_pack;  \
    device const T *sl_base = scales + out_row * in_vec_size_g                     \
                                     + simd_lid / scale_step;                      \
    device const T *bl_base = biases + out_row * in_vec_size_g                     \
                                     + simd_lid / scale_step;                      \
    device const T *xp_base = x + simd_lid * values_per_thread;                    \
    device       T *yp_base = y + out_row;                                         \
                                                                                   \
    /* Persistent accumulators: result[m][row].  QMMN_M_MAX=16 → 64 floats/thread.\
       At 64 threads/TG that's 16 KiB of register pressure; Apple GPUs have a    \
       64 KiB register file shared per execution unit so we still get occupancy=2,\
       which keeps the K-loop latency hidden. */                                  \
    float result[QMMN_M_MAX][results_per_simdgroup];                               \
    for (uint m = 0u; m < QMMN_M_MAX; m++) {                                       \
        for (uint r = 0u; r < results_per_simdgroup; r++) {                        \
            result[m][r] = 0.f;                                                    \
        }                                                                          \
    }                                                                              \
                                                                                   \
    device const uint8_t *ws = ws_base;                                            \
    device const T *sl = sl_base;                                                  \
    device const T *bl = bl_base;                                                  \
                                                                                   \
    for (uint k = 0u; k < in_vec_size; k += block_size) {                          \
        /* Load W for all 4 rows in this tile + s/b once per K block. */           \
        ushort w_cache[results_per_simdgroup][values_per_thread / 4u];             \
        float  s_cache[results_per_simdgroup];                                     \
        float  b_cache[results_per_simdgroup];                                     \
        for (uint row = 0u; row < results_per_simdgroup; row++) {                  \
            device const ushort *wrow =                                            \
                (device const ushort*)(ws + row * in_vec_size_w);                  \
            for (uint i = 0u; i < (values_per_thread / 4u); i++) {                 \
                w_cache[row][i] = wrow[i];                                         \
            }                                                                      \
            s_cache[row] = (float)sl[row * in_vec_size_g];                         \
            b_cache[row] = (float)bl[row * in_vec_size_g];                         \
        }                                                                          \
        /* Stream M rows of X through the cached W. */                             \
        for (uint m = 0u; m < m_rows; m++) {                                       \
            device const T *xp = xp_base + m * in_vec_size + k;                    \
            float x_thread[values_per_thread];                                     \
            float xs = 0.f;                                                        \
            for (uint i = 0u; i < values_per_thread; i += 4u) {                    \
                float v0 = (float)xp[i+0];                                         \
                float v1 = (float)xp[i+1];                                         \
                float v2 = (float)xp[i+2];                                         \
                float v3 = (float)xp[i+3];                                         \
                xs += v0 + v1 + v2 + v3;                                           \
                x_thread[i+0] = v0;                                                \
                x_thread[i+1] = v1 * (1.f/16.f);                                   \
                x_thread[i+2] = v2 * (1.f/256.f);                                  \
                x_thread[i+3] = v3 * (1.f/4096.f);                                 \
            }                                                                      \
            for (uint row = 0u; row < results_per_simdgroup; row++) {              \
                float accum = 0.f;                                                 \
                for (uint i = 0u; i < (values_per_thread / 4u); i++) {             \
                    ushort w = w_cache[row][i];                                    \
                    accum += x_thread[4u*i + 0u] * (float)(w & 0x000fu)            \
                           + x_thread[4u*i + 1u] * (float)(w & 0x00f0u)            \
                           + x_thread[4u*i + 2u] * (float)(w & 0x0f00u)            \
                           + x_thread[4u*i + 3u] * (float)(w & 0xf000u);           \
                }                                                                  \
                result[m][row] += s_cache[row] * accum + b_cache[row] * xs;        \
            }                                                                      \
        }                                                                          \
        ws += block_size * bytes_per_pack / pack_factor;                           \
        sl += block_size / 64u;                                                    \
        bl += block_size / 64u;                                                    \
    }                                                                              \
                                                                                   \
    for (uint m = 0u; m < m_rows; m++) {                                           \
        for (uint row = 0u; row < results_per_simdgroup; row++) {                  \
            float r = simd_sum(result[m][row]);                                    \
            if (simd_lid == 0u) {                                                  \
                yp_base[m * out_vec_size + row] = (T)r;                            \
            }                                                                      \
        }                                                                          \
    }                                                                              \
}

MLX_QMM_N_FAST_4BIT_G64(qmm_n_mlx_g64_f32,  float)
MLX_QMM_N_FAST_4BIT_G64(qmm_n_mlx_g64_f16,  half)
MLX_QMM_N_FAST_4BIT_G64(qmm_n_mlx_g64_bf16, bfloat)

// =====================================================================
//   fused_rmsnorm_qmv_fast — RMSNorm + qmv fused in a single dispatch
//
// Building block kernel for the fused-decode roadmap.  Replaces the
// pair `(rmsnorm.forward(x) -> h ; qmv_fast(h, qweight, scales, biases))`
// with one Metal dispatch that:
//
//   1. Computes  rms_scale = rsqrt( mean(x*x) + eps )  in a single pass
//      over X (every thread participates, simd_sum + threadgroup reduce).
//   2. Streams X again through qmv_fast, applying  x_norm[i] = x[i] *
//      rms_scale * gamma[i]  inline as it loads each value.
//
// Why we save vs the chained version on M1=1 decode:
//   * One fewer kernel dispatch per (rmsnorm, qmv) pair.
//   * The intermediate normalised hidden vector is never materialised
//     in DRAM — it lives in registers.
//   * X loads from DRAM once (per TG) for the sum-of-squares pass and
//     once for the qmv pass.  The L2 cache typically holds it across
//     the two passes, so the actual DRAM traffic only grows marginally
//     vs the standalone qmv.
//   * For Qwen3-style stacks the same X feeds Q/K/V (3 projections);
//     the next-step kernel `fused_rmsnorm_qkv_fast` will fuse all
//     three at once.  This 1-way version lets us validate the pattern
//     and ship a working pipeline today.
//
// Layout requirements (= same as `qmv_fast_mlx_g64`):
//   * M = 1            (single-token decode)
//   * group_size = 64  (constant, hard-coded)
//   * K % 512 == 0     (block_size = 16 values × 32 lanes = 512)
//   * N % 8   == 0     (1 TG produces 8 output rows = 2 simdgroups × 4)
//   * gamma  : [K]     RMSNorm per-channel gain, dtype T
//   * eps    : float   RMSNorm epsilon (e.g. 1e-6 for Qwen3)
//
// Threadgroup memory: 2 floats (one partial sum per simdgroup +
// broadcast slot for the final scale).
//
// Grid:   (1, N / 8, 1)
// Threads/TG: 64       (2 simdgroups of 32)
// =====================================================================
#define MLX_FUSED_RMSNORM_QMV_FAST_4BIT_G64(NAME, T)                              \
kernel void NAME(                                                                  \
    device const uint   *qweight        [[buffer(0)]],                             \
    device const T      *scales         [[buffer(1)]],                             \
    device const T      *biases         [[buffer(2)]],                             \
    device const T      *x              [[buffer(3)]],                             \
    device       T      *y              [[buffer(4)]],                             \
    device const T      *gamma          [[buffer(5)]],                             \
    constant uint &in_vec_size          [[buffer(6)]],                             \
    constant uint &out_vec_size         [[buffer(7)]],                             \
    constant float &eps                 [[buffer(8)]],                             \
    threadgroup float *tg_scratch       [[threadgroup(0)]],                        \
    uint3 tid                           [[threadgroup_position_in_grid]],          \
    uint  simd_gid                      [[simdgroup_index_in_threadgroup]],        \
    uint  simd_lid                      [[thread_index_in_simdgroup]]              \
) {                                                                                \
    constexpr uint pack_factor          = 8u;                                      \
    constexpr uint bytes_per_pack       = 4u;                                      \
    constexpr uint packs_per_thread     = 2u;                                      \
    constexpr uint num_simdgroups       = 2u;                                      \
    constexpr uint results_per_simdgroup= 4u;                                      \
    constexpr uint values_per_thread    = pack_factor * packs_per_thread; /* 16 */ \
    constexpr uint block_size           = values_per_thread * 32u;       /* 512 */ \
    constexpr uint scale_step           = 64u / values_per_thread;       /* 4   */ \
                                                                                   \
    const uint in_vec_size_w = in_vec_size * bytes_per_pack / pack_factor;         \
    const uint in_vec_size_g = in_vec_size / 64u;                                  \
    const uint out_row = tid.y * (num_simdgroups * results_per_simdgroup)          \
                       + simd_gid * results_per_simdgroup;                         \
    if (out_row + results_per_simdgroup > out_vec_size) { return; }                \
                                                                                   \
    /* === Phase 1: compute RMS scale.  All 64 threads in the TG share the    */  \
    /* sum-of-squares pass. To avoid double-counting (the qmv inner loop has  */  \
    /* the two simdgroups read the *same* X slice; here we need disjoint      */  \
    /* slices), each thread covers a UNIQUE chunk of values_per_thread        */  \
    /* values indexed by (simd_gid * 32 + simd_lid). Stride between iters is  */  \
    /* 64 * values_per_thread = 1024 values.                                  */  \
    device const T *x_base = x + tid.x * in_vec_size;                              \
    const uint tg_thread_idx = simd_gid * 32u + simd_lid; /* 0..63 */              \
    const uint phase1_stride = 64u * values_per_thread;   /* 1024  */              \
    float sum_sq = 0.f;                                                            \
    for (uint k = 0u; k < in_vec_size; k += phase1_stride) {                       \
        uint base = k + tg_thread_idx * values_per_thread;                         \
        if (base + values_per_thread <= in_vec_size) {                             \
            device const T *xp_phase1 = x_base + base;                             \
            for (uint i = 0u; i < values_per_thread; i++) {                        \
                float v = (float)xp_phase1[i];                                     \
                sum_sq = fma(v, v, sum_sq);                                        \
            }                                                                      \
        }                                                                          \
    }                                                                              \
    sum_sq = simd_sum(sum_sq);                                                     \
    if (simd_lid == 0u) {                                                          \
        tg_scratch[simd_gid] = sum_sq;                                             \
    }                                                                              \
    threadgroup_barrier(mem_flags::mem_threadgroup);                               \
    if (simd_gid == 0u && simd_lid == 0u) {                                        \
        float total = tg_scratch[0] + tg_scratch[1];                               \
        float mean_sq = total / (float)in_vec_size;                                \
        tg_scratch[0] = rsqrt(mean_sq + eps);                                      \
    }                                                                              \
    threadgroup_barrier(mem_flags::mem_threadgroup);                               \
    float rms_scale = tg_scratch[0];                                               \
                                                                                   \
    /* === Phase 2: standard qmv_fast inner loop, but normalise X on the fly. */   \
    device const uint8_t *ws = (device const uint8_t*)qweight                      \
                             + out_row * in_vec_size_w                             \
                             + simd_lid * packs_per_thread * bytes_per_pack;       \
    device const T *sl = scales + out_row * in_vec_size_g + simd_lid / scale_step; \
    device const T *bl = biases + out_row * in_vec_size_g + simd_lid / scale_step; \
    device const T *xp = x_base + simd_lid * values_per_thread;                    \
    device const T *gp = gamma + simd_lid * values_per_thread;                     \
    device       T *yp = y + tid.x * out_vec_size + out_row;                       \
                                                                                   \
    float x_thread[values_per_thread];                                             \
    float result[results_per_simdgroup] = {0.f, 0.f, 0.f, 0.f};                    \
                                                                                   \
    for (uint k = 0u; k < in_vec_size; k += block_size) {                          \
        float sum = 0.f;                                                           \
        for (uint i = 0u; i < values_per_thread; i += 4u) {                        \
            /* Inline RMSNorm + per-channel gain, then load_vector pre-scale. */   \
            float v0 = (float)xp[i+0] * rms_scale * (float)gp[i+0];                \
            float v1 = (float)xp[i+1] * rms_scale * (float)gp[i+1];                \
            float v2 = (float)xp[i+2] * rms_scale * (float)gp[i+2];                \
            float v3 = (float)xp[i+3] * rms_scale * (float)gp[i+3];                \
            sum += v0 + v1 + v2 + v3;                                              \
            x_thread[i+0] = v0;                                                    \
            x_thread[i+1] = v1 * (1.f / 16.f);                                     \
            x_thread[i+2] = v2 * (1.f / 256.f);                                    \
            x_thread[i+3] = v3 * (1.f / 4096.f);                                   \
        }                                                                          \
        for (uint row = 0u; row < results_per_simdgroup; row++) {                  \
            device const ushort *wrow =                                            \
                (device const ushort*)(ws + row * in_vec_size_w);                  \
            float s = (float)sl[row * in_vec_size_g];                              \
            float b = (float)bl[row * in_vec_size_g];                              \
            float accum = 0.f;                                                     \
            for (uint i = 0u; i < (values_per_thread / 4u); i++) {                 \
                ushort w = wrow[i];                                                \
                accum += x_thread[4u*i + 0u] * (float)(w & 0x000fu)                \
                       + x_thread[4u*i + 1u] * (float)(w & 0x00f0u)                \
                       + x_thread[4u*i + 2u] * (float)(w & 0x0f00u)                \
                       + x_thread[4u*i + 3u] * (float)(w & 0xf000u);               \
            }                                                                      \
            result[row] += s * accum + b * sum;                                    \
        }                                                                          \
        ws += block_size * bytes_per_pack / pack_factor; /* +256 bytes */          \
        sl += block_size / 64u;                          /* +8 groups  */          \
        bl += block_size / 64u;                                                    \
        xp += block_size;                                                          \
        gp += block_size;                                                          \
    }                                                                              \
    for (uint row = 0u; row < results_per_simdgroup; row++) {                      \
        float r = simd_sum(result[row]);                                           \
        if (simd_lid == 0u) {                                                      \
            yp[row] = (T)r;                                                        \
        }                                                                          \
    }                                                                              \
}

MLX_FUSED_RMSNORM_QMV_FAST_4BIT_G64(fused_rmsnorm_qmv_fast_g64_f32,  float)
MLX_FUSED_RMSNORM_QMV_FAST_4BIT_G64(fused_rmsnorm_qmv_fast_g64_f16,  half)
MLX_FUSED_RMSNORM_QMV_FAST_4BIT_G64(fused_rmsnorm_qmv_fast_g64_bf16, bfloat)

// =====================================================================
//   fused_rmsnorm_qkv_fast — RMSNorm + Q/K/V projections in ONE dispatch
//
// Three-way variant of fused_rmsnorm_qmv_fast_g64. Replaces the trio
//   `(rms_norm(x); qmv_fast(h, Wq); qmv_fast(h, Wk); qmv_fast(h, Wv))`
// with a single Metal dispatch.
//
// Why this is faster than calling fused_rmsnorm_qmv_fast 3 times:
//   * One Metal command-encoder dispatch instead of three (~10 µs saved
//     per layer per token on Apple Silicon).
//   * The RMS scale is computed once per TG and reused across whichever
//     of {Q, K, V} that TG owns.  Each TG processes only one projection,
//     so for the dispatch as a whole rms_scale is computed exactly once
//     per (X, output_row_block) — same as the 1-way kernel.
//   * X reads benefit from L2 reuse across the three projections.
//
// Grid layout (1D over output rows):
//   total_tg_y = (n_q + n_k + n_v) / 8
//   tid.y < n_q/8                           -> writes to Yq, uses Wq
//   n_q/8 <= tid.y < (n_q + n_k)/8          -> writes to Yk, uses Wk
//   (n_q + n_k)/8 <= tid.y                  -> writes to Yv, uses Wv
//
// Eligibility (each of n_q, n_k, n_v must satisfy the qmv_fast constraints):
//   * M = 1                              (single-token decode)
//   * group_size = 64                    (constant)
//   * K % 512 == 0
//   * n_q % 8 == 0, n_k % 8 == 0, n_v % 8 == 0
//   * gamma : [K], dtype T
// =====================================================================
#define MLX_FUSED_RMSNORM_QKV_FAST_4BIT_G64(NAME, T)                              \
kernel void NAME(                                                                  \
    device const uint   *qweight_q      [[buffer(0)]],                             \
    device const T      *scales_q       [[buffer(1)]],                             \
    device const T      *biases_q       [[buffer(2)]],                             \
    device const uint   *qweight_k      [[buffer(3)]],                             \
    device const T      *scales_k       [[buffer(4)]],                             \
    device const T      *biases_k       [[buffer(5)]],                             \
    device const uint   *qweight_v      [[buffer(6)]],                             \
    device const T      *scales_v       [[buffer(7)]],                             \
    device const T      *biases_v       [[buffer(8)]],                             \
    device const T      *x              [[buffer(9)]],                             \
    device       T      *y_q            [[buffer(10)]],                            \
    device       T      *y_k            [[buffer(11)]],                            \
    device       T      *y_v            [[buffer(12)]],                            \
    device const T      *gamma          [[buffer(13)]],                            \
    constant uint &in_vec_size          [[buffer(14)]],                            \
    constant uint &n_q                  [[buffer(15)]],                            \
    constant uint &n_k                  [[buffer(16)]],                            \
    constant uint &n_v                  [[buffer(17)]],                            \
    constant float &eps                 [[buffer(18)]],                            \
    threadgroup float *tg_scratch       [[threadgroup(0)]],                        \
    uint3 tid                           [[threadgroup_position_in_grid]],          \
    uint  simd_gid                      [[simdgroup_index_in_threadgroup]],        \
    uint  simd_lid                      [[thread_index_in_simdgroup]]              \
) {                                                                                \
    constexpr uint pack_factor          = 8u;                                      \
    constexpr uint bytes_per_pack       = 4u;                                      \
    constexpr uint packs_per_thread     = 2u;                                      \
    constexpr uint num_simdgroups       = 2u;                                      \
    constexpr uint results_per_simdgroup= 4u;                                      \
    constexpr uint values_per_thread    = pack_factor * packs_per_thread; /* 16 */ \
    constexpr uint block_size           = values_per_thread * 32u;       /* 512 */ \
    constexpr uint scale_step           = 64u / values_per_thread;       /* 4   */ \
    constexpr uint rows_per_tg          = num_simdgroups * results_per_simdgroup; \
                                                                                   \
    const uint in_vec_size_w = in_vec_size * bytes_per_pack / pack_factor;         \
    const uint in_vec_size_g = in_vec_size / 64u;                                  \
                                                                                   \
    /* === Phase 1: compute RMS scale (identical to 1-way kernel). === */          \
    device const T *x_base = x + tid.x * in_vec_size;                              \
    const uint tg_thread_idx = simd_gid * 32u + simd_lid;                          \
    const uint phase1_stride = 64u * values_per_thread;                            \
    float sum_sq = 0.f;                                                            \
    for (uint k = 0u; k < in_vec_size; k += phase1_stride) {                       \
        uint base = k + tg_thread_idx * values_per_thread;                         \
        if (base + values_per_thread <= in_vec_size) {                             \
            device const T *xp_phase1 = x_base + base;                             \
            for (uint i = 0u; i < values_per_thread; i++) {                        \
                float v = (float)xp_phase1[i];                                     \
                sum_sq = fma(v, v, sum_sq);                                        \
            }                                                                      \
        }                                                                          \
    }                                                                              \
    sum_sq = simd_sum(sum_sq);                                                     \
    if (simd_lid == 0u) {                                                          \
        tg_scratch[simd_gid] = sum_sq;                                             \
    }                                                                              \
    threadgroup_barrier(mem_flags::mem_threadgroup);                               \
    if (simd_gid == 0u && simd_lid == 0u) {                                        \
        float total = tg_scratch[0] + tg_scratch[1];                               \
        float mean_sq = total / (float)in_vec_size;                                \
        tg_scratch[0] = rsqrt(mean_sq + eps);                                      \
    }                                                                              \
    threadgroup_barrier(mem_flags::mem_threadgroup);                               \
    float rms_scale = tg_scratch[0];                                               \
                                                                                   \
    /* === Pick which projection (Q/K/V) this TG owns based on tid.y. === */       \
    const uint q_tgs = n_q / rows_per_tg;                                          \
    const uint k_tgs = n_k / rows_per_tg;                                          \
    const uint v_tgs = n_v / rows_per_tg;                                          \
    if (tid.y >= q_tgs + k_tgs + v_tgs) { return; }                                \
                                                                                   \
    device const uint *qweight_sel;                                                \
    device const T    *scales_sel;                                                 \
    device const T    *biases_sel;                                                 \
    device       T    *y_sel;                                                      \
    uint out_vec_size_sel;                                                         \
    uint local_tg_y;                                                               \
    if (tid.y < q_tgs) {                                                           \
        qweight_sel = qweight_q;                                                   \
        scales_sel  = scales_q;                                                    \
        biases_sel  = biases_q;                                                    \
        y_sel       = y_q;                                                         \
        out_vec_size_sel = n_q;                                                    \
        local_tg_y  = tid.y;                                                       \
    } else if (tid.y < q_tgs + k_tgs) {                                            \
        qweight_sel = qweight_k;                                                   \
        scales_sel  = scales_k;                                                    \
        biases_sel  = biases_k;                                                    \
        y_sel       = y_k;                                                         \
        out_vec_size_sel = n_k;                                                    \
        local_tg_y  = tid.y - q_tgs;                                               \
    } else {                                                                       \
        qweight_sel = qweight_v;                                                   \
        scales_sel  = scales_v;                                                    \
        biases_sel  = biases_v;                                                    \
        y_sel       = y_v;                                                         \
        out_vec_size_sel = n_v;                                                    \
        local_tg_y  = tid.y - q_tgs - k_tgs;                                       \
    }                                                                              \
                                                                                   \
    const uint out_row = local_tg_y * rows_per_tg + simd_gid * results_per_simdgroup; \
                                                                                   \
    /* === Phase 2: standard qmv_fast inner loop with X normalised inline. === */  \
    device const uint8_t *ws = (device const uint8_t*)qweight_sel                  \
                             + out_row * in_vec_size_w                             \
                             + simd_lid * packs_per_thread * bytes_per_pack;       \
    device const T *sl = scales_sel + out_row * in_vec_size_g + simd_lid / scale_step; \
    device const T *bl = biases_sel + out_row * in_vec_size_g + simd_lid / scale_step; \
    device const T *xp = x_base + simd_lid * values_per_thread;                    \
    device const T *gp = gamma + simd_lid * values_per_thread;                     \
    device       T *yp = y_sel + tid.x * out_vec_size_sel + out_row;               \
                                                                                   \
    float x_thread[values_per_thread];                                             \
    float result[results_per_simdgroup] = {0.f, 0.f, 0.f, 0.f};                    \
                                                                                   \
    for (uint k = 0u; k < in_vec_size; k += block_size) {                          \
        float sum = 0.f;                                                           \
        for (uint i = 0u; i < values_per_thread; i += 4u) {                        \
            float v0 = (float)xp[i+0] * rms_scale * (float)gp[i+0];                \
            float v1 = (float)xp[i+1] * rms_scale * (float)gp[i+1];                \
            float v2 = (float)xp[i+2] * rms_scale * (float)gp[i+2];                \
            float v3 = (float)xp[i+3] * rms_scale * (float)gp[i+3];                \
            sum += v0 + v1 + v2 + v3;                                              \
            x_thread[i+0] = v0;                                                    \
            x_thread[i+1] = v1 * (1.f / 16.f);                                     \
            x_thread[i+2] = v2 * (1.f / 256.f);                                    \
            x_thread[i+3] = v3 * (1.f / 4096.f);                                   \
        }                                                                          \
        for (uint row = 0u; row < results_per_simdgroup; row++) {                  \
            device const ushort *wrow =                                            \
                (device const ushort*)(ws + row * in_vec_size_w);                  \
            float s = (float)sl[row * in_vec_size_g];                              \
            float b = (float)bl[row * in_vec_size_g];                              \
            float accum = 0.f;                                                     \
            for (uint i = 0u; i < (values_per_thread / 4u); i++) {                 \
                ushort w = wrow[i];                                                \
                accum += x_thread[4u*i + 0u] * (float)(w & 0x000fu)                \
                       + x_thread[4u*i + 1u] * (float)(w & 0x00f0u)                \
                       + x_thread[4u*i + 2u] * (float)(w & 0x0f00u)                \
                       + x_thread[4u*i + 3u] * (float)(w & 0xf000u);               \
            }                                                                      \
            result[row] += s * accum + b * sum;                                    \
        }                                                                          \
        ws += block_size * bytes_per_pack / pack_factor;                           \
        sl += block_size / 64u;                                                    \
        bl += block_size / 64u;                                                    \
        xp += block_size;                                                          \
        gp += block_size;                                                          \
    }                                                                              \
    for (uint row = 0u; row < results_per_simdgroup; row++) {                      \
        float r = simd_sum(result[row]);                                           \
        if (simd_lid == 0u) {                                                      \
            yp[row] = (T)r;                                                        \
        }                                                                          \
    }                                                                              \
}

MLX_FUSED_RMSNORM_QKV_FAST_4BIT_G64(fused_rmsnorm_qkv_fast_g64_f32,  float)
MLX_FUSED_RMSNORM_QKV_FAST_4BIT_G64(fused_rmsnorm_qkv_fast_g64_f16,  half)
MLX_FUSED_RMSNORM_QKV_FAST_4BIT_G64(fused_rmsnorm_qkv_fast_g64_bf16, bfloat)

// =====================================================================
//   fused_rmsnorm_qkv_rope_decode_g64 — Sprint 1 / Fusion A
//
// Single-token decode kernel that combines, in ONE Metal dispatch:
//   1. Input RMSNorm:        h = RMSNorm(x; gamma_in, eps_in)
//   2. Q/K/V projections:    Yq=h@Wq^T, Yk=h@Wk^T, Yv=h@Wv^T  (4-bit, g=64)
//   3. Per-head RMSNorm Q:   for h in heads_q: Yq[h] = RMSNorm(Yq[h]; gamma_q, eps_qk)
//   4. Per-head RMSNorm K:   for h in heads_kv: Yk[h] = RMSNorm(Yk[h]; gamma_k, eps_qk)
//   5. RoPE on Q and K:      pair-wise rotation using cos_tab/sin_tab + positions
//
// Replaces 3 dispatches (fused_rmsnorm_qkv_fast_g64 + 2× fused_rmsnorm_rope_decode
// for Q and K) with a single dispatch.
//
// === Geometry ===
// Grid:           (M, n_heads_q + 2*n_heads_kv, 1)
// Threads/TG:     head_dim (= 128 for Qwen3, must equal head_dim and be multiple of 32)
// Threadgroup mem: ((K * 4) + (head_dim * 4) + 32) bytes
//                  = K floats for x_norm  + head_dim floats for head_buf + small_scratch[8]
//
// One TG = one output head:
//   tid.y < n_heads_q                      → Q head, local_id = tid.y
//   tid.y < n_heads_q + n_heads_kv         → K head, local_id = tid.y - n_heads_q
//   else                                   → V head, local_id = tid.y - n_heads_q - n_heads_kv
//
// Each thread within a TG owns exactly ONE output channel (1 thread per
// channel, no simdgroup reduction in the matvec — every thread does its
// own dot product directly).  This is the price we pay for being able to
// share `head_buf` across all channels of the head.  For head_dim=128 and
// hidden_size=1024 it works out to ~1024 ops/thread/channel → fits in a
// few microseconds even on M2 Max.
//
// === Eligibility ===
//   * M = 1                                (single-token decode)
//   * group_size = 64                       (constant in macro)
//   * head_dim multiple of 32 (=> ≥1 simdgroup, multiple of warp size)
//   * head_dim divides n_q, n_k, n_v
//   * gamma_in : [K], gamma_q : [head_dim], gamma_k : [head_dim]
// =====================================================================
#define MLX_FUSED_RMSNORM_QKV_ROPE_DECODE_4BIT_G64(NAME, T)                       \
kernel void NAME(                                                                  \
    device const uint   *qweight_q      [[buffer(0)]],                             \
    device const T      *scales_q       [[buffer(1)]],                             \
    device const T      *biases_q       [[buffer(2)]],                             \
    device const uint   *qweight_k      [[buffer(3)]],                             \
    device const T      *scales_k       [[buffer(4)]],                             \
    device const T      *biases_k       [[buffer(5)]],                             \
    device const uint   *qweight_v      [[buffer(6)]],                             \
    device const T      *scales_v       [[buffer(7)]],                             \
    device const T      *biases_v       [[buffer(8)]],                             \
    device const T      *x              [[buffer(9)]],                             \
    device       T      *y_q            [[buffer(10)]],                            \
    device       T      *y_k            [[buffer(11)]],                            \
    device       T      *y_v            [[buffer(12)]],                            \
    device const T      *gamma_in       [[buffer(13)]],                            \
    device const T      *gamma_q        [[buffer(14)]],                            \
    device const T      *gamma_k        [[buffer(15)]],                            \
    device const T      *cos_tab        [[buffer(16)]],                            \
    device const T      *sin_tab        [[buffer(17)]],                            \
    device const uint   *positions      [[buffer(18)]],                            \
    constant uint       &in_vec_size    [[buffer(19)]],                            \
    constant uint       &n_heads_q      [[buffer(20)]],                            \
    constant uint       &n_heads_kv     [[buffer(21)]],                            \
    constant uint       &head_dim       [[buffer(22)]],                            \
    constant uint       &cos_stride     [[buffer(23)]],                            \
    constant float      &eps_in         [[buffer(24)]],                            \
    constant float      &eps_qk         [[buffer(25)]],                            \
    threadgroup float   *tg_scratch     [[threadgroup(0)]],                        \
    uint3 tid                           [[threadgroup_position_in_grid]],          \
    uint  simd_gid                      [[simdgroup_index_in_threadgroup]],        \
    uint  simd_lid                      [[thread_index_in_simdgroup]],             \
    uint3 tg_size_v                     [[threads_per_threadgroup]]                \
) {                                                                                \
    constexpr uint group_size  = 64u;                                              \
    constexpr uint pack_factor = 8u;                  /* 8 * 4-bit = 1 uint32 */   \
    const uint tg_size = tg_size_v.x;                                              \
    const uint tid_in_tg = simd_gid * 32u + simd_lid;                              \
    const uint num_simdgroups = tg_size / 32u;                                     \
    const uint head_idx = tid.y;                                                   \
    const uint m = tid.x;                                                          \
                                                                                   \
    /* Decide which projection (Q, K or V) and per-projection head index. */       \
    uint kind;          /* 0=Q, 1=K, 2=V */                                        \
    uint local_head;                                                               \
    if (head_idx < n_heads_q) {                                                    \
        kind = 0u;                                                                 \
        local_head = head_idx;                                                     \
    } else if (head_idx < n_heads_q + n_heads_kv) {                                \
        kind = 1u;                                                                 \
        local_head = head_idx - n_heads_q;                                         \
    } else {                                                                       \
        kind = 2u;                                                                 \
        local_head = head_idx - n_heads_q - n_heads_kv;                            \
    }                                                                              \
                                                                                   \
    /* Threadgroup memory layout: */                                               \
    /*   [0,   K)            -> x_norm[k]      (float)        */                   \
    /*   [K,   K+head_dim)   -> head_buf[c]    (float, Q/K)   */                   \
    /*   [K+head_dim, +8)    -> small_scratch  (reductions)   */                   \
    threadgroup float *x_norm_buf   = tg_scratch;                                  \
    threadgroup float *head_buf     = tg_scratch + in_vec_size;                    \
    threadgroup float *small_scratch= head_buf   + head_dim;                       \
                                                                                   \
    /* === Phase 1: RMSNorm of input X (recomputed per-tg, ~2KB read). === */      \
    device const T *x_base = x + m * in_vec_size;                                  \
    float sum_sq = 0.f;                                                            \
    for (uint k = tid_in_tg; k < in_vec_size; k += tg_size) {                      \
        float v = (float)x_base[k];                                                \
        sum_sq = fma(v, v, sum_sq);                                                \
    }                                                                              \
    sum_sq = simd_sum(sum_sq);                                                     \
    if (simd_lid == 0u) {                                                          \
        small_scratch[simd_gid] = sum_sq;                                          \
    }                                                                              \
    threadgroup_barrier(mem_flags::mem_threadgroup);                               \
    if (tid_in_tg == 0u) {                                                         \
        float total = 0.f;                                                         \
        for (uint i = 0u; i < num_simdgroups; i++) {                               \
            total += small_scratch[i];                                             \
        }                                                                          \
        small_scratch[0] = rsqrt(total / (float)in_vec_size + eps_in);             \
    }                                                                              \
    threadgroup_barrier(mem_flags::mem_threadgroup);                               \
    float rms_scale = small_scratch[0];                                            \
                                                                                   \
    for (uint k = tid_in_tg; k < in_vec_size; k += tg_size) {                      \
        x_norm_buf[k] = (float)x_base[k] * rms_scale * (float)gamma_in[k];         \
    }                                                                              \
    threadgroup_barrier(mem_flags::mem_threadgroup);                               \
                                                                                   \
    /* === Phase 2: Quantized matvec — one channel per thread. === */              \
    /* out_row_global = local_head * head_dim + tid_in_tg                  */      \
    uint out_row = local_head * head_dim + tid_in_tg;                              \
                                                                                   \
    device const uint *qw;                                                         \
    device const T    *sc;                                                         \
    device const T    *bi;                                                         \
    if (kind == 0u) {                                                              \
        qw = qweight_q;  sc = scales_q;  bi = biases_q;                            \
    } else if (kind == 1u) {                                                       \
        qw = qweight_k;  sc = scales_k;  bi = biases_k;                            \
    } else {                                                                       \
        qw = qweight_v;  sc = scales_v;  bi = biases_v;                            \
    }                                                                              \
    const uint groups_per_row = in_vec_size / group_size;                          \
    const uint packs_per_row  = in_vec_size / pack_factor;                         \
                                                                                   \
    device const uint *qw_row = qw + out_row * packs_per_row;                      \
    device const T    *sc_row = sc + out_row * groups_per_row;                     \
    device const T    *bi_row = bi + out_row * groups_per_row;                     \
                                                                                   \
    float acc = 0.f;                                                               \
    /* Each group covers 64 input elements = 8 packed uint32 (8x4=32-bit each).*/  \
    for (uint g = 0u; g < groups_per_row; g++) {                                   \
        float scale = (float)sc_row[g];                                            \
        float bias  = (float)bi_row[g];                                            \
        device const uint *gw = qw_row + g * (group_size / pack_factor);           \
        const uint k_base = g * group_size;                                        \
        float dot_g = 0.f;                                                         \
        float xsum  = 0.f;                                                         \
        for (uint p = 0u; p < (group_size / pack_factor); p++) {                   \
            uint packed = gw[p];                                                   \
            uint koff = k_base + p * pack_factor;                                  \
            float w0 = (float)((packed >>  0u) & 0xfu);                            \
            float w1 = (float)((packed >>  4u) & 0xfu);                            \
            float w2 = (float)((packed >>  8u) & 0xfu);                            \
            float w3 = (float)((packed >> 12u) & 0xfu);                            \
            float w4 = (float)((packed >> 16u) & 0xfu);                            \
            float w5 = (float)((packed >> 20u) & 0xfu);                            \
            float w6 = (float)((packed >> 24u) & 0xfu);                            \
            float w7 = (float)((packed >> 28u) & 0xfu);                            \
            float x0 = x_norm_buf[koff + 0u];                                      \
            float x1 = x_norm_buf[koff + 1u];                                      \
            float x2 = x_norm_buf[koff + 2u];                                      \
            float x3 = x_norm_buf[koff + 3u];                                      \
            float x4 = x_norm_buf[koff + 4u];                                      \
            float x5 = x_norm_buf[koff + 5u];                                      \
            float x6 = x_norm_buf[koff + 6u];                                      \
            float x7 = x_norm_buf[koff + 7u];                                      \
            dot_g  += x0*w0 + x1*w1 + x2*w2 + x3*w3                                \
                    + x4*w4 + x5*w5 + x6*w6 + x7*w7;                               \
            xsum   += x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7;                       \
        }                                                                          \
        acc += scale * dot_g + bias * xsum;                                        \
    }                                                                              \
                                                                                   \
    /* === V branch: write straight to global, no qknorm/RoPE. === */              \
    if (kind == 2u) {                                                              \
        device T *yp = y_v + m * (n_heads_kv * head_dim)                           \
                            + local_head * head_dim                                \
                            + tid_in_tg;                                           \
        *yp = (T)acc;                                                              \
        return;                                                                    \
    }                                                                              \
                                                                                   \
    /* === Phase 3: per-head RMSNorm (Q or K). === */                              \
    head_buf[tid_in_tg] = acc;                                                     \
    threadgroup_barrier(mem_flags::mem_threadgroup);                               \
                                                                                   \
    float local_qk = acc * acc;                                                    \
    local_qk = simd_sum(local_qk);                                                 \
    if (simd_lid == 0u) {                                                          \
        small_scratch[simd_gid] = local_qk;                                        \
    }                                                                              \
    threadgroup_barrier(mem_flags::mem_threadgroup);                               \
    if (tid_in_tg == 0u) {                                                         \
        float total_qk = 0.f;                                                      \
        for (uint i = 0u; i < num_simdgroups; i++) {                               \
            total_qk += small_scratch[i];                                          \
        }                                                                          \
        small_scratch[0] = rsqrt(total_qk / (float)head_dim + eps_qk);             \
    }                                                                              \
    threadgroup_barrier(mem_flags::mem_threadgroup);                               \
    float qk_rms = small_scratch[0];                                               \
                                                                                   \
    device const T *gamma_qk = (kind == 0u) ? gamma_q : gamma_k;                   \
    float normed = head_buf[tid_in_tg] * qk_rms * (float)gamma_qk[tid_in_tg];      \
    head_buf[tid_in_tg] = normed;                                                  \
    threadgroup_barrier(mem_flags::mem_threadgroup);                               \
                                                                                   \
    /* === Phase 4: RoPE rotation (channels paired (i, i+half_d)). === */          \
    uint half_d = head_dim >> 1u;                                                  \
    if (tid_in_tg < half_d) {                                                      \
        uint pos = positions[m];                                                   \
        float lo = head_buf[tid_in_tg];                                            \
        float hi = head_buf[tid_in_tg + half_d];                                   \
        float c  = (float)cos_tab[pos * cos_stride + tid_in_tg];                   \
        float s  = (float)sin_tab[pos * cos_stride + tid_in_tg];                   \
        float lo_new = lo * c - hi * s;                                            \
        float hi_new = lo * s + hi * c;                                            \
        if (kind == 0u) {                                                          \
            device T *yp = y_q + m * (n_heads_q * head_dim)                        \
                                + local_head * head_dim                            \
                                + tid_in_tg;                                       \
            yp[0]      = (T)lo_new;                                                \
            yp[half_d] = (T)hi_new;                                                \
        } else {                                                                   \
            device T *yp = y_k + m * (n_heads_kv * head_dim)                       \
                                + local_head * head_dim                            \
                                + tid_in_tg;                                       \
            yp[0]      = (T)lo_new;                                                \
            yp[half_d] = (T)hi_new;                                                \
        }                                                                          \
    }                                                                              \
}

MLX_FUSED_RMSNORM_QKV_ROPE_DECODE_4BIT_G64(fused_rmsnorm_qkv_rope_decode_g64_f32,  float)
MLX_FUSED_RMSNORM_QKV_ROPE_DECODE_4BIT_G64(fused_rmsnorm_qkv_rope_decode_g64_f16,  half)
MLX_FUSED_RMSNORM_QKV_ROPE_DECODE_4BIT_G64(fused_rmsnorm_qkv_rope_decode_g64_bf16, bfloat)

// =====================================================================
//   fused_swiglu — y[i] = silu(a[i]) * b[i] in one dispatch.
//
// Replaces the canonical SwiGLU pair `(silu(gate) * up)` (= 2 elementwise
// dispatches in Candle) with a single Metal pass.  Saves ~1 dispatch per
// MLP layer; for Qwen3-0.6B that's 28 dispatches per decode token.
//
// Numerically: silu(x) = x * sigmoid(x), computed in fp32 then cast back
// to T to match Candle's `Activation::Silu` precision.
// =====================================================================
#define FUSED_SWIGLU(NAME, T)                                                      \
kernel void NAME(                                                                  \
    device const T  *a [[buffer(0)]],                                              \
    device const T  *b [[buffer(1)]],                                              \
    device       T  *y [[buffer(2)]],                                              \
    constant uint   &n [[buffer(3)]],                                              \
    uint gid           [[thread_position_in_grid]]                                 \
) {                                                                                \
    if (gid >= n) return;                                                          \
    float av = (float)a[gid];                                                      \
    float bv = (float)b[gid];                                                      \
    float silu = av / (1.f + exp(-av));                                            \
    y[gid] = (T)(silu * bv);                                                       \
}

FUSED_SWIGLU(fused_swiglu_f32,  float)
FUSED_SWIGLU(fused_swiglu_f16,  half)
FUSED_SWIGLU(fused_swiglu_bf16, bfloat)

// =====================================================================
//   Flash-Decoding split-KV — Sprint 1
//
// Replaces `paged_decode_attention` for kv_len ≥ ~64. Splits the KV
// range into N_SPLIT chunks processed by N_SPLIT independent
// threadgroups in parallel, then a tiny reduce kernel combines the
// partials via online softmax.
//
// Why this is faster than the sequential kernel:
//   1. Parallelism on the KV dim. The old kernel was 1 TG per (seq, h_q)
//      walking [0..kv_len) sequentially; for Qwen3-0.6B (1×16=16 TGs)
//      and a 30-core M-series GPU this leaves 90% of the GPU idle. With
//      N_SPLIT=4 we get 64 TGs, with N_SPLIT=8 we get 128 → full
//      occupancy.
//   2. SIMD-coop Q·K reduction. The old kernel used a tree reduction
//      with log2(D) threadgroup barriers per position. We replace it
//      with `simd_sum()` (1 instruction, no barrier) + 1 cross-SIMD
//      reduce. For D=128, 7 barriers per position → 1.
//
// Math (Flash / online-softmax):
//   - Each split i computes:
//        m_i      = max_{p ∈ split_i}( s_p )
//        out_i[d] = sum_{p ∈ split_i} exp(s_p − m_i) · V[p,d]
//        l_i      = sum_{p ∈ split_i} exp(s_p − m_i)
//   - The reduce kernel combines, with m = max_i(m_i):
//        out[d] = sum_i exp(m_i − m) · out_i[d]
//        l      = sum_i exp(m_i − m) · l_i
//        Out[d] = out[d] / l
//
// Workspace tensors (allocated in Rust per call, pooled later):
//   M_partial   : [N, H_q, N_SPLIT]      f32
//   L_partial   : [N, H_q, N_SPLIT]      f32
//   OUT_partial : [N, H_q, N_SPLIT, D]   f32  (kept in f32 for accuracy)
//
// Grid (part1):  (N, H_q, N_SPLIT)   threads/TG: D
// Grid (part2):  (N, H_q, 1)         threads/TG: D
// =====================================================================

#define FLASH_DECODE_PART1(NAME, T)                                            \
kernel void NAME(                                                              \
    device const T     *Q              [[buffer(0)]],                          \
    device const T     *K              [[buffer(1)]],                          \
    device const T     *V              [[buffer(2)]],                          \
    device const uint  *block_tables   [[buffer(3)]],                          \
    device const uint  *kv_lens        [[buffer(4)]],                          \
    device       float *M_partial      [[buffer(5)]],                          \
    device       float *L_partial      [[buffer(6)]],                          \
    device       float *OUT_partial    [[buffer(7)]],                          \
    constant float &scale              [[buffer(8)]],                          \
    constant uint  &num_q_heads        [[buffer(9)]],                          \
    constant uint  &num_kv_heads       [[buffer(10)]],                         \
    constant uint  &head_dim           [[buffer(11)]],                         \
    constant uint  &page_size          [[buffer(12)]],                         \
    constant uint  &max_blocks         [[buffer(13)]],                         \
    constant uint  &sliding_window     [[buffer(14)]],                         \
    constant uint  &n_split            [[buffer(15)]],                         \
    uint3 tg_id                        [[threadgroup_position_in_grid]],       \
    uint3 tid_v                        [[thread_position_in_threadgroup]],     \
    uint  simd_lid                     [[thread_index_in_simdgroup]],          \
    uint  simd_gid                     [[simdgroup_index_in_threadgroup]]      \
) {                                                                            \
    uint seq_id    = tg_id.x;                                                  \
    uint h_q       = tg_id.y;                                                  \
    uint split     = tg_id.z;                                                  \
    uint tid       = tid_v.x;                                                  \
    uint kv_groups = num_q_heads / num_kv_heads;                               \
    uint h_kv      = h_q / kv_groups;                                          \
    uint kv_len    = kv_lens[seq_id];                                          \
    uint start     = (sliding_window > 0u && kv_len > sliding_window)          \
                     ? (kv_len - sliding_window)                               \
                     : 0u;                                                     \
    uint range     = (kv_len > start) ? (kv_len - start) : 0u;                 \
    uint chunk     = (range + n_split - 1u) / n_split;                         \
    uint pos_lo    = start + split * chunk;                                    \
    uint pos_hi    = min(start + (split + 1u) * chunk, kv_len);                \
                                                                               \
    uint partial_base = (seq_id * num_q_heads + h_q) * n_split + split;        \
                                                                               \
    /* Empty split — emit identity neutral (m=-inf, l=0, out=0). Both        */\
    /* contributions to the global softmax will be zero (exp(-inf - m)=0).   */\
    if (pos_lo >= pos_hi) {                                                    \
        if (tid == 0) {                                                        \
            M_partial[partial_base] = -INFINITY;                               \
            L_partial[partial_base] = 0.0;                                     \
        }                                                                      \
        if (tid < head_dim) {                                                  \
            OUT_partial[partial_base * head_dim + tid] = 0.0;                  \
        }                                                                      \
        return;                                                                \
    }                                                                          \
                                                                               \
    threadgroup float q_shared[D_MAX];                                         \
    threadgroup float simd_scratch[8];   /* up to 8 SIMD groups (D≤256)     */ \
                                                                               \
    if (tid < head_dim) {                                                      \
        q_shared[tid] = (float)Q[(seq_id * num_q_heads + h_q) * head_dim       \
                                 + tid];                                       \
    }                                                                          \
    threadgroup_barrier(mem_flags::mem_threadgroup);                           \
                                                                               \
    float out_acc  = 0.0;                                                      \
    float m_local  = -INFINITY;                                                \
    float l_local  = 0.0;                                                      \
    uint  nsimds   = (head_dim + 31u) / 32u;                                   \
                                                                               \
    for (uint pos = pos_lo; pos < pos_hi; pos++) {                             \
        uint page_idx = pos / page_size;                                       \
        uint slot     = pos - page_idx * page_size;                            \
        uint page_id  = block_tables[seq_id * max_blocks + page_idx];          \
        uint base = page_id * (num_kv_heads * page_size * head_dim)            \
                  + h_kv    * (page_size * head_dim)                           \
                  + slot    * head_dim;                                        \
                                                                               \
        /* SIMD-coop Q·K. Each thread loads 1 element pair and contributes  */\
        /* its product to a SIMD-wide sum (1 hw instruction, no barriers).  */\
        float qk_thread = (tid < head_dim)                                     \
            ? q_shared[tid] * (float)K[base + tid]                             \
            : 0.0;                                                             \
        float qk_simd = simd_sum(qk_thread);                                   \
        if (simd_lid == 0) {                                                   \
            simd_scratch[simd_gid] = qk_simd;                                  \
        }                                                                      \
        threadgroup_barrier(mem_flags::mem_threadgroup);                       \
                                                                               \
        /* Cross-SIMD reduce in SIMD 0. */                                     \
        float s;                                                               \
        if (simd_gid == 0) {                                                   \
            float v = (simd_lid < nsimds) ? simd_scratch[simd_lid] : 0.0;      \
            float total = simd_sum(v);                                         \
            if (simd_lid == 0) {                                               \
                simd_scratch[0] = total * scale;                               \
            }                                                                  \
        }                                                                      \
        threadgroup_barrier(mem_flags::mem_threadgroup);                       \
        s = simd_scratch[0];                                                   \
                                                                               \
        /* Online softmax update (Flash-style). */                             \
        float new_m = max(m_local, s);                                         \
        float alpha = exp(m_local - new_m);                                    \
        float beta  = exp(s - new_m);                                          \
        if (tid < head_dim) {                                                  \
            float v_val = (float)V[base + tid];                                \
            out_acc = out_acc * alpha + beta * v_val;                          \
        }                                                                      \
        l_local = l_local * alpha + beta;                                      \
        m_local = new_m;                                                       \
    }                                                                          \
                                                                               \
    if (tid == 0) {                                                            \
        M_partial[partial_base] = m_local;                                     \
        L_partial[partial_base] = l_local;                                     \
    }                                                                          \
    if (tid < head_dim) {                                                      \
        OUT_partial[partial_base * head_dim + tid] = out_acc;                  \
    }                                                                          \
}

FLASH_DECODE_PART1(flash_decode_part1_f32,  float)
FLASH_DECODE_PART1(flash_decode_part1_f16,  half)
FLASH_DECODE_PART1(flash_decode_part1_bf16, bfloat)

// ---------------------------------------------------------------------
// flash_decode_part1_scatter — split-KV part1 with fused K/V scatter.
//
// Same outputs as:
//   batched_scatter(K_pool, K_input, page_ids, slots)
//   batched_scatter(V_pool, V_input, page_ids, slots)
//   flash_decode_part1(...)
//
// The current token's K/V are read directly from K_input/V_input for the
// last visible KV position, then written into the pool by exactly one
// threadgroup per (seq, kv_head). This avoids the cross-threadgroup race
// that would happen if attention read the pool slot before a separate
// writer TG completed.
// ---------------------------------------------------------------------
#define FLASH_DECODE_PART1_SCATTER(NAME, T)                                    \
kernel void NAME(                                                              \
    device const T     *Q              [[buffer(0)]],                          \
    device const T     *K_pool         [[buffer(1)]],                          \
    device const T     *V_pool         [[buffer(2)]],                          \
    device const uint  *block_tables   [[buffer(3)]],                          \
    device const uint  *kv_lens        [[buffer(4)]],                          \
    device       float *M_partial      [[buffer(5)]],                          \
    device       float *L_partial      [[buffer(6)]],                          \
    device       float *OUT_partial    [[buffer(7)]],                          \
    device const T     *K_input        [[buffer(8)]],                          \
    device const T     *V_input        [[buffer(9)]],                          \
    device const uint  *page_ids       [[buffer(10)]],                         \
    device const uint  *slots          [[buffer(11)]],                         \
    device       T     *K_pool_w       [[buffer(12)]],                         \
    device       T     *V_pool_w       [[buffer(13)]],                         \
    constant float &scale              [[buffer(14)]],                         \
    constant uint  &num_q_heads        [[buffer(15)]],                         \
    constant uint  &num_kv_heads       [[buffer(16)]],                         \
    constant uint  &head_dim           [[buffer(17)]],                         \
    constant uint  &page_size          [[buffer(18)]],                         \
    constant uint  &max_blocks         [[buffer(19)]],                         \
    constant uint  &sliding_window     [[buffer(20)]],                         \
    constant uint  &n_split            [[buffer(21)]],                         \
    uint3 tg_id                        [[threadgroup_position_in_grid]],       \
    uint3 tid_v                        [[thread_position_in_threadgroup]],     \
    uint  simd_lid                     [[thread_index_in_simdgroup]],          \
    uint  simd_gid                     [[simdgroup_index_in_threadgroup]]      \
) {                                                                            \
    uint seq_id    = tg_id.x;                                                  \
    uint h_q       = tg_id.y;                                                  \
    uint split     = tg_id.z;                                                  \
    uint tid       = tid_v.x;                                                  \
    uint kv_groups = num_q_heads / num_kv_heads;                               \
    uint h_kv      = h_q / kv_groups;                                          \
    uint kv_len    = kv_lens[seq_id];                                          \
    uint start     = (sliding_window > 0u && kv_len > sliding_window)          \
                     ? (kv_len - sliding_window)                               \
                     : 0u;                                                     \
    uint range     = (kv_len > start) ? (kv_len - start) : 0u;                 \
    uint chunk     = (range + n_split - 1u) / n_split;                         \
    uint pos_lo    = start + split * chunk;                                    \
    uint pos_hi    = min(start + (split + 1u) * chunk, kv_len);                \
    uint last_pos  = kv_len - 1u;                                              \
    uint last_split = (range > 0u) ? ((range - 1u) / chunk) : 0u;              \
                                                                               \
    uint partial_base = (seq_id * num_q_heads + h_q) * n_split + split;        \
                                                                               \
    if (pos_lo >= pos_hi) {                                                    \
        if (tid == 0) {                                                        \
            M_partial[partial_base] = -INFINITY;                               \
            L_partial[partial_base] = 0.0;                                     \
        }                                                                      \
        if (tid < head_dim) {                                                  \
            OUT_partial[partial_base * head_dim + tid] = 0.0;                  \
        }                                                                      \
        return;                                                                \
    }                                                                          \
                                                                               \
    threadgroup float q_shared[D_MAX];                                         \
    threadgroup float simd_scratch[8];                                         \
                                                                               \
    if (tid < head_dim) {                                                      \
        q_shared[tid] = (float)Q[(seq_id * num_q_heads + h_q) * head_dim       \
                                 + tid];                                       \
    }                                                                          \
    threadgroup_barrier(mem_flags::mem_threadgroup);                           \
                                                                               \
    float out_acc  = 0.0;                                                      \
    float m_local  = -INFINITY;                                                \
    float l_local  = 0.0;                                                      \
    uint  nsimds   = (head_dim + 31u) / 32u;                                   \
                                                                               \
    for (uint pos = pos_lo; pos < pos_hi; pos++) {                             \
        uint page_idx = pos / page_size;                                       \
        uint slot     = pos - page_idx * page_size;                            \
        uint page_id  = block_tables[seq_id * max_blocks + page_idx];          \
        uint pool_base = page_id * (num_kv_heads * page_size * head_dim)       \
                       + h_kv    * (page_size * head_dim)                      \
                       + slot    * head_dim;                                   \
        uint input_base = (seq_id * num_kv_heads + h_kv) * head_dim;           \
        bool is_last = (pos == last_pos);                                      \
                                                                               \
        float k_val = (tid < head_dim)                                         \
            ? (is_last ? (float)K_input[input_base + tid]                      \
                       : (float)K_pool[pool_base + tid])                       \
            : 0.0;                                                             \
        float v_val = (tid < head_dim)                                         \
            ? (is_last ? (float)V_input[input_base + tid]                      \
                       : (float)V_pool[pool_base + tid])                       \
            : 0.0;                                                             \
                                                                               \
        float qk_simd = simd_sum((tid < head_dim) ? q_shared[tid] * k_val      \
                                                  : 0.0);                      \
        if (simd_lid == 0) {                                                   \
            simd_scratch[simd_gid] = qk_simd;                                  \
        }                                                                      \
        threadgroup_barrier(mem_flags::mem_threadgroup);                       \
        if (simd_gid == 0) {                                                   \
            float v = (simd_lid < nsimds) ? simd_scratch[simd_lid] : 0.0;      \
            float total = simd_sum(v);                                         \
            if (simd_lid == 0) {                                               \
                simd_scratch[0] = total * scale;                               \
            }                                                                  \
        }                                                                      \
        threadgroup_barrier(mem_flags::mem_threadgroup);                       \
        float s = simd_scratch[0];                                             \
                                                                               \
        float new_m = max(m_local, s);                                         \
        float alpha = exp(m_local - new_m);                                    \
        float beta  = exp(s - new_m);                                          \
        if (tid < head_dim) {                                                  \
            out_acc = out_acc * alpha + beta * v_val;                          \
        }                                                                      \
        l_local = l_local * alpha + beta;                                      \
        m_local = new_m;                                                       \
    }                                                                          \
                                                                               \
    if (split == last_split && h_q == h_kv * kv_groups && tid < head_dim) {    \
        uint page_id = page_ids[seq_id];                                       \
        uint slot    = slots[seq_id];                                          \
        uint pool_base = page_id * (num_kv_heads * page_size * head_dim)       \
                       + h_kv    * (page_size * head_dim)                      \
                       + slot    * head_dim;                                   \
        uint input_base = (seq_id * num_kv_heads + h_kv) * head_dim;           \
        K_pool_w[pool_base + tid] = K_input[input_base + tid];                 \
        V_pool_w[pool_base + tid] = V_input[input_base + tid];                 \
    }                                                                          \
                                                                               \
    if (tid == 0) {                                                            \
        M_partial[partial_base] = m_local;                                     \
        L_partial[partial_base] = l_local;                                     \
    }                                                                          \
    if (tid < head_dim) {                                                      \
        OUT_partial[partial_base * head_dim + tid] = out_acc;                  \
    }                                                                          \
}

FLASH_DECODE_PART1_SCATTER(flash_decode_part1_scatter_f32,  float)
FLASH_DECODE_PART1_SCATTER(flash_decode_part1_scatter_f16,  half)
FLASH_DECODE_PART1_SCATTER(flash_decode_part1_scatter_bf16, bfloat)

// ---------------------------------------------------------------------
// flash_decode_part2 — combine N_SPLIT partials into final output.
//
// One TG per (seq, h_q). Iterates the N_SPLIT partials of this (seq,
// h_q), finds the global max, then accumulates rescaled out / l.
// N_SPLIT is small (≤32 in practice) so the iteration is cheap.
// ---------------------------------------------------------------------
#define FLASH_DECODE_PART2(NAME, T)                                            \
kernel void NAME(                                                              \
    device const float *M_partial      [[buffer(0)]],                          \
    device const float *L_partial      [[buffer(1)]],                          \
    device const float *OUT_partial    [[buffer(2)]],                          \
    device       T     *Out            [[buffer(3)]],                          \
    constant uint  &num_q_heads        [[buffer(4)]],                          \
    constant uint  &head_dim           [[buffer(5)]],                          \
    constant uint  &n_split            [[buffer(6)]],                          \
    uint3 tg_id                        [[threadgroup_position_in_grid]],       \
    uint3 tid_v                        [[thread_position_in_threadgroup]]      \
) {                                                                            \
    uint seq_id = tg_id.x;                                                     \
    uint h_q    = tg_id.y;                                                     \
    uint tid    = tid_v.x;                                                     \
    uint base   = (seq_id * num_q_heads + h_q) * n_split;                      \
                                                                               \
    /* Find global max across splits. */                                       \
    float m_global = -INFINITY;                                                \
    for (uint s = 0u; s < n_split; s++) {                                      \
        m_global = max(m_global, M_partial[base + s]);                         \
    }                                                                          \
                                                                               \
    /* Combine. */                                                             \
    float l_combined  = 0.0;                                                   \
    float out_combined = 0.0;                                                  \
    for (uint s = 0u; s < n_split; s++) {                                      \
        float m_s = M_partial[base + s];                                       \
        float l_s = L_partial[base + s];                                       \
        float w   = exp(m_s - m_global);                                       \
        l_combined += l_s * w;                                                 \
        if (tid < head_dim) {                                                  \
            float o_s = OUT_partial[(base + s) * head_dim + tid];              \
            out_combined += o_s * w;                                           \
        }                                                                      \
    }                                                                          \
                                                                               \
    if (tid < head_dim) {                                                      \
        float result = (l_combined > 0.0) ? (out_combined / l_combined) : 0.0; \
        Out[(seq_id * num_q_heads + h_q) * head_dim + tid] = (T)result;        \
    }                                                                          \
}

FLASH_DECODE_PART2(flash_decode_part2_f32,  float)
FLASH_DECODE_PART2(flash_decode_part2_f16,  half)
FLASH_DECODE_PART2(flash_decode_part2_bf16, bfloat)
"#;

/// Per-process cache of compiled MSL libraries / pipelines, keyed by the
/// raw Metal `DeviceId` (since Candle wraps the device but we can fish out
/// the registry id).
///
/// Cache is `OnceLock<Mutex<HashMap<...>>>`: lazily initialised, then
/// guarded by a fast lock for inserts. Reads after the first compile per
/// (device, dtype) are O(1) hash lookups.
struct PipelineCache {
    libs: HashMap<u64, Library>,
    pipelines: HashMap<(u64, &'static str), ComputePipeline>,
}

static CACHE: OnceLock<Mutex<PipelineCache>> = OnceLock::new();

fn cache() -> &'static Mutex<PipelineCache> {
    CACHE.get_or_init(|| {
        Mutex::new(PipelineCache {
            libs: HashMap::new(),
            pipelines: HashMap::new(),
        })
    })
}

fn ensure_pipeline(
    dev: &candle_core::MetalDevice,
    fn_name: &'static str,
) -> AnyResult<ComputePipeline> {
    let registry = dev.metal_device().registry_id();
    let mut guard = cache().lock();

    if let Some(pl) = guard.pipelines.get(&(registry, fn_name)) {
        return Ok(pl.clone());
    }

    let lib = if let Some(lib) = guard.libs.get(&registry) {
        lib.clone()
    } else {
        let lib = dev
            .metal_device()
            .new_library_with_source(MSL_SOURCE, None)
            .map_err(|e| anyhow!("compile paged MSL: {e:?}"))?;
        guard.libs.insert(registry, lib.clone());
        lib
    };

    let func = lib
        .get_function(fn_name, None)
        .map_err(|e| anyhow!("get function {fn_name}: {e:?}"))?;
    let pipeline = dev
        .metal_device()
        .new_compute_pipeline_state_with_function(&func)
        .map_err(|e| anyhow!("compile pipeline {fn_name}: {e:?}"))?;
    guard
        .pipelines
        .insert((registry, fn_name), pipeline.clone());
    Ok(pipeline)
}

fn dtype_kernel_name(dtype: DType) -> CandleResult<&'static str> {
    match dtype {
        DType::F32 => Ok("scatter_slot_f32"),
        DType::F16 => Ok("scatter_slot_f16"),
        DType::BF16 => Ok("scatter_slot_bf16"),
        other => Err(candle_core::Error::Msg(format!(
            "paged scatter_slot: unsupported dtype {other:?}"
        ))),
    }
}

#[cfg(all(target_os = "macos", feature = "candle-metal"))]
fn gather_last_hidden_kernel_name(dtype: DType) -> AnyResult<&'static str> {
    Ok(match dtype {
        DType::F32 => "gather_last_hidden_f32",
        DType::F16 => "gather_last_hidden_f16",
        DType::BF16 => "gather_last_hidden_bf16",
        other => bail!("gather_last_hidden: unsupported dtype {other:?}"),
    })
}

/// Gather rows from a contiguous `[total, hidden]` tensor using u32 indices.
///
/// Returns `[indices.len(), hidden]`. This is intentionally tiny: it replaces
/// per-row Candle indexing + `Tensor::cat` at the end of decode batches.
#[cfg(all(target_os = "macos", feature = "candle-metal"))]
pub fn gather_last_hidden(hidden: &Tensor, indices: &Tensor) -> AnyResult<Tensor> {
    let device = hidden.device().clone();
    let metal_dev = match &device {
        Device::Metal(d) => d.clone(),
        _ => bail!("gather_last_hidden requires Metal device"),
    };
    let (total, hidden_dim) = hidden.dims2()?;
    let (n_indices,) = indices.dims1().map(|x| (x,))?;
    if n_indices == 0 {
        bail!("gather_last_hidden: indices must be non-empty");
    }
    if indices.dtype() != DType::U32 {
        bail!("gather_last_hidden: indices must be U32");
    }
    if !hidden.is_contiguous() || !indices.is_contiguous() {
        bail!("gather_last_hidden: hidden and indices must be contiguous");
    }

    let dtype = hidden.dtype();
    let out = unsafe { Tensor::empty((n_indices, hidden_dim), dtype, &device)? };
    let fn_name = gather_last_hidden_kernel_name(dtype)?;
    let pipeline = ensure_pipeline(&metal_dev, fn_name)?;
    let elem_bytes = dtype.size_in_bytes();
    let hidden_dim_u = hidden_dim as u32;
    let _ = total;

    {
        let (h_st, h_l) = hidden.storage_and_layout();
        let h_st = match &*h_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("hidden not metal"),
        };
        let (idx_st, idx_l) = indices.storage_and_layout();
        let idx_st = match &*idx_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("indices not metal"),
        };
        let (out_st, out_l) = out.storage_and_layout();
        let out_st = match &*out_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("out not metal"),
        };

        let h_off = h_l.start_offset() * elem_bytes;
        let idx_off = idx_l.start_offset() * 4;
        let out_off = out_l.start_offset() * elem_bytes;

        let encoder = metal_dev
            .command_encoder()
            .map_err(|e| anyhow!("gather_last_hidden encoder: {e}"))?;
        let _t = super::profiler::DispatchTimer::new("gather_last_hidden");
        encoder.set_label("velox.paged.gather_last_hidden");
        encoder.set_compute_pipeline_state(&pipeline);
        encoder.set_buffer(0, Some(h_st.buffer()), h_off);
        encoder.set_buffer(1, Some(idx_st.buffer()), idx_off);
        encoder.set_buffer(2, Some(out_st.buffer()), out_off);
        encoder.set_bytes(3, &hidden_dim_u);

        let grid = MTLSize {
            width: hidden_dim,
            height: n_indices,
            depth: 1,
        };
        let tg = MTLSize {
            width: std::cmp::min(hidden_dim, 256),
            height: 1,
            depth: 1,
        };
        encoder.dispatch_threads(grid, tg);
        drop(encoder);
    }

    Ok(out)
}

#[cfg(not(all(target_os = "macos", feature = "candle-metal")))]
pub fn gather_last_hidden(_hidden: &Tensor, _indices: &Tensor) -> AnyResult<Tensor> {
    bail!("gather_last_hidden is only available on macOS with the candle-metal feature")
}

/// In-place scatter of a single `[H, D]` slot into a `[P, H, S, D]` pool
/// at `(page_id, slot)`.
///
/// `self` is the pool and `rhs` is the value when used via
/// `Tensor::inplace_op2(value, &ScatterSlot { page_id, slot })`.
///
/// Both tensors MUST be contiguous on Metal. The cpu fallback uses the
/// layouts directly (no contiguity assumption) so it's safe to call from
/// tests with sliced views.
pub struct ScatterSlot {
    pub page_id: u32,
    pub slot: u32,
}

impl InplaceOp2 for ScatterSlot {
    fn name(&self) -> &'static str {
        "paged_scatter_slot"
    }

    fn cpu_fwd(
        &self,
        pool: &mut CpuStorage,
        pool_l: &Layout,
        value: &CpuStorage,
        value_l: &Layout,
    ) -> CandleResult<()> {
        let (p, h, s, d) = four_dims(pool_l, "pool")?;
        let (vh, vd) = two_dims(value_l, "value")?;
        if h != vh || d != vd {
            return Err(candle_core::Error::Msg(format!(
                "paged scatter: pool=[{p},{h},{s},{d}] value=[{vh},{vd}] mismatch"
            )));
        }
        let slot = self.slot as usize;
        let page_id = self.page_id as usize;
        if slot >= s {
            return Err(candle_core::Error::Msg(format!(
                "paged scatter: slot {slot} >= s_dim {s}"
            )));
        }
        if page_id >= p {
            return Err(candle_core::Error::Msg(format!(
                "paged scatter: page_id {page_id} >= num_pages {p}"
            )));
        }

        match (pool, value) {
            (CpuStorage::F32(b), CpuStorage::F32(v)) => {
                scatter_cpu(b, pool_l, v, value_l, page_id, slot, h, s, d)
            }
            (CpuStorage::F16(b), CpuStorage::F16(v)) => {
                scatter_cpu(b, pool_l, v, value_l, page_id, slot, h, s, d)
            }
            (CpuStorage::BF16(b), CpuStorage::BF16(v)) => {
                scatter_cpu(b, pool_l, v, value_l, page_id, slot, h, s, d)
            }
            (b, v) => Err(candle_core::Error::Msg(format!(
                "paged scatter: dtype mismatch pool={:?} value={:?}",
                b.dtype(),
                v.dtype()
            ))),
        }
    }

    fn metal_fwd(
        &self,
        pool: &mut MetalStorage,
        pool_l: &Layout,
        value: &MetalStorage,
        value_l: &Layout,
    ) -> CandleResult<()> {
        let (p, h, s, d) = four_dims(pool_l, "pool")?;
        let (vh, vd) = two_dims(value_l, "value")?;
        if h != vh || d != vd {
            return Err(candle_core::Error::Msg(format!(
                "paged scatter (metal): pool=[{p},{h},{s},{d}] value=[{vh},{vd}] mismatch"
            )));
        }
        if !pool_l.is_contiguous() {
            return Err(candle_core::Error::Msg(
                "paged scatter (metal): pool must be contiguous".into(),
            ));
        }
        if !value_l.is_contiguous() {
            return Err(candle_core::Error::Msg(
                "paged scatter (metal): value must be contiguous".into(),
            ));
        }
        let slot = self.slot;
        let page_id = self.page_id;
        if (slot as usize) >= s {
            return Err(candle_core::Error::Msg(format!(
                "paged scatter (metal): slot {slot} >= s_dim {s}"
            )));
        }
        if (page_id as usize) >= p {
            return Err(candle_core::Error::Msg(format!(
                "paged scatter (metal): page_id {page_id} >= num_pages {p}"
            )));
        }
        if pool.dtype() != value.dtype() {
            return Err(candle_core::Error::Msg(format!(
                "paged scatter (metal): dtype mismatch pool={:?} value={:?}",
                pool.dtype(),
                value.dtype()
            )));
        }

        let dtype = pool.dtype();
        let fn_name = dtype_kernel_name(dtype)?;
        let elem_bytes = dtype.size_in_bytes();

        let device = pool.device().clone();
        let pipeline = ensure_pipeline(&device, fn_name)
            .map_err(|e| candle_core::Error::Msg(format!("paged scatter pipeline: {e}")))?;

        let pool_offset = pool_l.start_offset() * elem_bytes;
        let value_offset = value_l.start_offset() * elem_bytes;

        let h_dim = h as u32;
        let s_dim = s as u32;
        let d_dim = d as u32;

        let encoder = device
            .command_encoder()
            .map_err(|e| candle_core::Error::Msg(format!("paged scatter encoder: {e}")))?;
        let _t = super::profiler::DispatchTimer::new("scatter_slot");
        encoder.set_label("velox.paged.scatter_slot");
        encoder.set_compute_pipeline_state(&pipeline);
        encoder.set_buffer(0, Some(pool.buffer()), pool_offset);
        encoder.set_buffer(1, Some(value.buffer()), value_offset);
        encoder.set_bytes(2, &page_id);
        encoder.set_bytes(3, &slot);
        encoder.set_bytes(4, &h_dim);
        encoder.set_bytes(5, &s_dim);
        encoder.set_bytes(6, &d_dim);

        let grid = MTLSize {
            width: d,
            height: h,
            depth: 1,
        };
        let tg_w = std::cmp::min(d, 32);
        let tg_h = std::cmp::min(h, 8);
        let threadgroup = MTLSize {
            width: tg_w.max(1),
            height: tg_h.max(1),
            depth: 1,
        };
        encoder.dispatch_threads(grid, threadgroup);
        // Encoder Drop calls end_encoding for us; calling it twice asserts.
        drop(encoder);
        Ok(())
    }
}

fn four_dims(l: &Layout, label: &'static str) -> CandleResult<(usize, usize, usize, usize)> {
    let dims = l.dims();
    if dims.len() != 4 {
        return Err(candle_core::Error::Msg(format!(
            "paged scatter: {label} must be 4-D, got {dims:?}"
        )));
    }
    Ok((dims[0], dims[1], dims[2], dims[3]))
}

fn two_dims(l: &Layout, label: &'static str) -> CandleResult<(usize, usize)> {
    let dims = l.dims();
    if dims.len() != 2 {
        return Err(candle_core::Error::Msg(format!(
            "paged scatter: {label} must be 2-D, got {dims:?}"
        )));
    }
    Ok((dims[0], dims[1]))
}

fn scatter_cpu<T: WithDType + Copy>(
    pool: &mut [T],
    pool_l: &Layout,
    value: &[T],
    value_l: &Layout,
    page_id: usize,
    slot: usize,
    h: usize,
    s: usize,
    d: usize,
) -> CandleResult<()> {
    let p_strides = pool_l.stride();
    let v_strides = value_l.stride();
    let p_off = pool_l.start_offset();
    let v_off = value_l.start_offset();
    for hh in 0..h {
        for dd in 0..d {
            let dst = p_off
                + page_id * p_strides[0]
                + hh * p_strides[1]
                + slot * p_strides[2]
                + dd * p_strides[3];
            let src = v_off + hh * v_strides[0] + dd * v_strides[1];
            pool[dst] = value[src];
        }
    }
    let _ = s;
    Ok(())
}

// =====================================================================
//   paged_decode_attention — fused decode kernel + CPU reference
// =====================================================================

fn decode_kernel_name(dtype: DType) -> AnyResult<&'static str> {
    Ok(match dtype {
        DType::F32 => "paged_decode_attention_f32",
        DType::F16 => "paged_decode_attention_f16",
        DType::BF16 => "paged_decode_attention_bf16",
        other => bail!("paged_decode_attention: unsupported dtype {other:?}"),
    })
}

const D_MAX: usize = 256;

/// Fused per-decode-token attention against a paged KV pool.
///
/// All inputs must live on the same Metal device; the output is allocated
/// on that device. `q`, `k_pool`, `v_pool`, `out` share dtype (BF16/F16/F32);
/// `block_table` and `kv_lens` are `u32`.
///
/// Shapes:
///   q            : [N, H_q, D]
///   k_pool       : [P, H_kv, S, D]
///   v_pool       : [P, H_kv, S, D]
///   block_table  : [N, MB]   u32
///   kv_lens      : [N]       u32
///
/// Constraints (current v1):
///   * D divisible by 32 and D <= D_MAX (256)
///   * H_q % H_kv == 0 (GQA)
///   * All tensors contiguous
///
/// Returns the attention output tensor of shape `[N, H_q, D]`.
#[cfg(all(target_os = "macos", feature = "candle-metal"))]
pub fn paged_decode_attention(
    q: &Tensor,
    k_pool: &Tensor,
    v_pool: &Tensor,
    block_table: &Tensor,
    kv_lens: &Tensor,
    scale: f32,
    sliding_window: u32,
) -> AnyResult<Tensor> {
    let device = q.device().clone();
    let metal_dev = match &device {
        Device::Metal(d) => d.clone(),
        _ => bail!("paged_decode_attention requires a Metal device"),
    };

    let (n, h_q, head_dim) = q.dims3()?;
    let (_p, h_kv, page_size, kd) = k_pool.dims4()?;
    let (_pv, h_kv_v, ps_v, kd_v) = v_pool.dims4()?;
    if h_kv != h_kv_v || page_size != ps_v || head_dim != kd || head_dim != kd_v {
        bail!("paged_decode_attention: K/V pool shapes must match Q head_dim");
    }
    if h_q % h_kv != 0 {
        bail!("paged_decode_attention: H_q={h_q} must be divisible by H_kv={h_kv}");
    }
    if head_dim > D_MAX {
        bail!("paged_decode_attention: head_dim {head_dim} > D_MAX {D_MAX}");
    }
    if head_dim % 32 != 0 {
        bail!(
            "paged_decode_attention: head_dim {head_dim} not divisible by 32 (kernel requires power-of-2 head dims)"
        );
    }

    let (n_bt, max_blocks) = block_table.dims2()?;
    if n_bt != n {
        bail!("paged_decode_attention: block_table N={n_bt} mismatches Q N={n}");
    }
    let (n_kv,) = kv_lens.dims1().map(|x| (x,))?;
    if n_kv != n {
        bail!("paged_decode_attention: kv_lens N={n_kv} mismatches Q N={n}");
    }

    let dtype = q.dtype();
    if k_pool.dtype() != dtype || v_pool.dtype() != dtype {
        bail!("paged_decode_attention: Q/K/V dtype mismatch");
    }
    if block_table.dtype() != DType::U32 || kv_lens.dtype() != DType::U32 {
        bail!("paged_decode_attention: block_table and kv_lens must be U32");
    }
    for (label, t) in [
        ("q", q),
        ("k_pool", k_pool),
        ("v_pool", v_pool),
        ("block_table", block_table),
        ("kv_lens", kv_lens),
    ] {
        if !t.is_contiguous() {
            bail!("paged_decode_attention: {label} must be contiguous");
        }
    }

    // SAFETY: kernel writes every (n, h_q, head_dim) output cell; no read of uninit.
    let out = unsafe { Tensor::empty((n, h_q, head_dim), dtype, &device)? };

    let fn_name = decode_kernel_name(dtype)?;
    let pipeline = ensure_pipeline(&metal_dev, fn_name)?;

    let elem_bytes = dtype.size_in_bytes();

    let h_q_u = h_q as u32;
    let h_kv_u = h_kv as u32;
    let head_dim_u = head_dim as u32;
    let page_size_u = page_size as u32;
    let max_blocks_u = max_blocks as u32;

    {
        // Scope all the storage read locks so they are released before we
        // return `out` to the caller.
        let (q_st, q_l) = q.storage_and_layout();
        let q_st = match &*q_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("Q not on metal"),
        };
        let (k_st, k_l) = k_pool.storage_and_layout();
        let k_st = match &*k_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("K not on metal"),
        };
        let (v_st, v_l) = v_pool.storage_and_layout();
        let v_st = match &*v_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("V not on metal"),
        };
        let (bt_st, bt_l) = block_table.storage_and_layout();
        let bt_st = match &*bt_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("block_table not on metal"),
        };
        let (kvl_st, kvl_l) = kv_lens.storage_and_layout();
        let kvl_st = match &*kvl_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("kv_lens not on metal"),
        };
        let (out_st, out_l) = out.storage_and_layout();
        let out_st = match &*out_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("out not on metal"),
        };

        let q_off = q_l.start_offset() * elem_bytes;
        let k_off = k_l.start_offset() * elem_bytes;
        let v_off = v_l.start_offset() * elem_bytes;
        let bt_off = bt_l.start_offset() * 4; // u32
        let kvl_off = kvl_l.start_offset() * 4;
        let out_off = out_l.start_offset() * elem_bytes;

        let encoder = metal_dev
            .command_encoder()
            .map_err(|e| anyhow!("paged_decode_attention encoder: {e}"))?;
        let _t = super::profiler::DispatchTimer::new("decode_attention");
        encoder.set_label("velox.paged.decode_attention");
        encoder.set_compute_pipeline_state(&pipeline);
        encoder.set_buffer(0, Some(q_st.buffer()), q_off);
        encoder.set_buffer(1, Some(k_st.buffer()), k_off);
        encoder.set_buffer(2, Some(v_st.buffer()), v_off);
        encoder.set_buffer(3, Some(bt_st.buffer()), bt_off);
        encoder.set_buffer(4, Some(kvl_st.buffer()), kvl_off);
        encoder.set_buffer(5, Some(out_st.buffer()), out_off);
        encoder.set_bytes(6, &scale);
        encoder.set_bytes(7, &h_q_u);
        encoder.set_bytes(8, &h_kv_u);
        encoder.set_bytes(9, &head_dim_u);
        encoder.set_bytes(10, &page_size_u);
        encoder.set_bytes(11, &max_blocks_u);
        encoder.set_bytes(12, &sliding_window);

        let groups = MTLSize {
            width: n,
            height: h_q,
            depth: 1,
        };
        let tg = MTLSize {
            width: head_dim,
            height: 1,
            depth: 1,
        };
        encoder.dispatch_thread_groups(groups, tg);
        drop(encoder);
    }

    Ok(out)
}

#[cfg(not(all(target_os = "macos", feature = "candle-metal")))]
pub fn paged_decode_attention(
    _q: &Tensor,
    _k_pool: &Tensor,
    _v_pool: &Tensor,
    _block_table: &Tensor,
    _kv_lens: &Tensor,
    _scale: f32,
    _sliding_window: u32,
) -> AnyResult<Tensor> {
    bail!("paged_decode_attention is only available on macOS with the candle-metal feature")
}

// ---------------------------------------------------------------------
// Flash-Decoding (split-KV) — Sprint 1
// ---------------------------------------------------------------------

#[cfg(all(target_os = "macos", feature = "candle-metal"))]
fn flash_decode_part1_kernel_name(dtype: DType) -> AnyResult<&'static str> {
    Ok(match dtype {
        DType::F32 => "flash_decode_part1_f32",
        DType::F16 => "flash_decode_part1_f16",
        DType::BF16 => "flash_decode_part1_bf16",
        other => bail!("flash_decode_part1: unsupported dtype {other:?}"),
    })
}

#[cfg(all(target_os = "macos", feature = "candle-metal"))]
fn flash_decode_part1_scatter_kernel_name(dtype: DType) -> AnyResult<&'static str> {
    Ok(match dtype {
        DType::F32 => "flash_decode_part1_scatter_f32",
        DType::F16 => "flash_decode_part1_scatter_f16",
        DType::BF16 => "flash_decode_part1_scatter_bf16",
        other => bail!("flash_decode_part1_scatter: unsupported dtype {other:?}"),
    })
}

#[cfg(all(target_os = "macos", feature = "candle-metal"))]
fn flash_decode_part2_kernel_name(dtype: DType) -> AnyResult<&'static str> {
    Ok(match dtype {
        DType::F32 => "flash_decode_part2_f32",
        DType::F16 => "flash_decode_part2_f16",
        DType::BF16 => "flash_decode_part2_bf16",
        other => bail!("flash_decode_part2: unsupported dtype {other:?}"),
    })
}

/// Pick a sensible `n_split` for the given KV length.
///
/// Heuristic tuned empirically on M-series (see
/// `tests/metal_flash_decode_bench.rs` — chained micro-bench shows the
/// sweet spot is consistently 2× higher than the conservative
/// "kv_len/N_SPLIT ≥ 32" rule). Override at runtime with
/// `VELOX_FLASH_N_SPLIT=<u32>` for ablations.
///
///   * kv_len <  32          → 1   (fall back to legacy kernel — sequential wins)
///   * 32   ≤ kv_len <  64   → 4
///   * 64   ≤ kv_len < 256   → 8
///   * 256  ≤ kv_len < 1024  → 16
///   * kv_len ≥ 1024          → 32
#[cfg(all(target_os = "macos", feature = "candle-metal"))]
pub fn flash_decode_pick_n_split(kv_len: u32) -> u32 {
    if let Ok(s) = std::env::var("VELOX_FLASH_N_SPLIT") {
        if let Ok(n) = s.parse::<u32>() {
            if n >= 1 {
                return n;
            }
        }
    }
    if kv_len < 32 {
        1
    } else if kv_len < 64 {
        4
    } else if kv_len < 256 {
        8
    } else if kv_len < 1024 {
        16
    } else {
        32
    }
}

/// Flash-Decoding split-KV attention. See MSL block at the top of this
/// file for the math.
///
/// Falls through to `paged_decode_attention` when `n_split == 1` (the
/// legacy kernel is faster for very short contexts).
///
/// `n_split`: number of KV chunks processed in parallel per (seq, h_q).
/// Pick via `flash_decode_pick_n_split(max_kv_len_in_batch)`.
#[cfg(all(target_os = "macos", feature = "candle-metal"))]
pub fn paged_decode_attention_flash(
    q: &Tensor,
    k_pool: &Tensor,
    v_pool: &Tensor,
    block_table: &Tensor,
    kv_lens: &Tensor,
    scale: f32,
    sliding_window: u32,
    n_split: u32,
) -> AnyResult<Tensor> {
    if n_split <= 1 {
        return paged_decode_attention(
            q,
            k_pool,
            v_pool,
            block_table,
            kv_lens,
            scale,
            sliding_window,
        );
    }

    let device = q.device().clone();
    let metal_dev = match &device {
        Device::Metal(d) => d.clone(),
        _ => bail!("paged_decode_attention_flash requires a Metal device"),
    };

    let (n, h_q, head_dim) = q.dims3()?;
    let (_p, h_kv, page_size, kd) = k_pool.dims4()?;
    let (_pv, h_kv_v, ps_v, kd_v) = v_pool.dims4()?;
    if h_kv != h_kv_v || page_size != ps_v || head_dim != kd || head_dim != kd_v {
        bail!("paged_decode_attention_flash: K/V pool shapes must match Q head_dim");
    }
    if h_q % h_kv != 0 {
        bail!("paged_decode_attention_flash: H_q={h_q} must be divisible by H_kv={h_kv}");
    }
    if head_dim > D_MAX {
        bail!("paged_decode_attention_flash: head_dim {head_dim} > D_MAX {D_MAX}");
    }
    if head_dim % 32 != 0 {
        bail!("paged_decode_attention_flash: head_dim {head_dim} not divisible by 32");
    }

    let (n_bt, max_blocks) = block_table.dims2()?;
    if n_bt != n {
        bail!("paged_decode_attention_flash: block_table N={n_bt} mismatches Q N={n}");
    }
    let (n_kv,) = kv_lens.dims1().map(|x| (x,))?;
    if n_kv != n {
        bail!("paged_decode_attention_flash: kv_lens N={n_kv} mismatches Q N={n}");
    }

    let dtype = q.dtype();
    if k_pool.dtype() != dtype || v_pool.dtype() != dtype {
        bail!("paged_decode_attention_flash: Q/K/V dtype mismatch");
    }
    if block_table.dtype() != DType::U32 || kv_lens.dtype() != DType::U32 {
        bail!("paged_decode_attention_flash: block_table and kv_lens must be U32");
    }
    for (label, t) in [
        ("q", q),
        ("k_pool", k_pool),
        ("v_pool", v_pool),
        ("block_table", block_table),
        ("kv_lens", kv_lens),
    ] {
        if !t.is_contiguous() {
            bail!("paged_decode_attention_flash: {label} must be contiguous");
        }
    }

    // Workspace: M_partial[N,H_q,N_SPLIT], L_partial[N,H_q,N_SPLIT],
    //            OUT_partial[N,H_q,N_SPLIT,D]   all f32
    // SAFETY: every cell is written by part1; consumed by part2.
    let n_split_usize = n_split as usize;
    let m_partial = unsafe { Tensor::empty((n, h_q, n_split_usize), DType::F32, &device)? };
    let l_partial = unsafe { Tensor::empty((n, h_q, n_split_usize), DType::F32, &device)? };
    let out_partial =
        unsafe { Tensor::empty((n, h_q, n_split_usize, head_dim), DType::F32, &device)? };
    // SAFETY: every (n, h_q, head_dim) cell written by part2.
    let out = unsafe { Tensor::empty((n, h_q, head_dim), dtype, &device)? };

    let part1_name = flash_decode_part1_kernel_name(dtype)?;
    let part2_name = flash_decode_part2_kernel_name(dtype)?;
    let pipeline1 = ensure_pipeline(&metal_dev, part1_name)?;
    let pipeline2 = ensure_pipeline(&metal_dev, part2_name)?;

    let elem_bytes = dtype.size_in_bytes();
    let h_q_u = h_q as u32;
    let h_kv_u = h_kv as u32;
    let head_dim_u = head_dim as u32;
    let page_size_u = page_size as u32;
    let max_blocks_u = max_blocks as u32;

    {
        let (q_st, q_l) = q.storage_and_layout();
        let q_st = match &*q_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("Q not on metal"),
        };
        let (k_st, k_l) = k_pool.storage_and_layout();
        let k_st = match &*k_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("K not on metal"),
        };
        let (v_st, v_l) = v_pool.storage_and_layout();
        let v_st = match &*v_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("V not on metal"),
        };
        let (bt_st, bt_l) = block_table.storage_and_layout();
        let bt_st = match &*bt_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("block_table not on metal"),
        };
        let (kvl_st, kvl_l) = kv_lens.storage_and_layout();
        let kvl_st = match &*kvl_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("kv_lens not on metal"),
        };
        let (mp_st, mp_l) = m_partial.storage_and_layout();
        let mp_st = match &*mp_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("M_partial not on metal"),
        };
        let (lp_st, lp_l) = l_partial.storage_and_layout();
        let lp_st = match &*lp_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("L_partial not on metal"),
        };
        let (op_st, op_l) = out_partial.storage_and_layout();
        let op_st = match &*op_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("OUT_partial not on metal"),
        };
        let (out_st, out_l) = out.storage_and_layout();
        let out_st = match &*out_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("out not on metal"),
        };

        let q_off = q_l.start_offset() * elem_bytes;
        let k_off = k_l.start_offset() * elem_bytes;
        let v_off = v_l.start_offset() * elem_bytes;
        let bt_off = bt_l.start_offset() * 4;
        let kvl_off = kvl_l.start_offset() * 4;
        let mp_off = mp_l.start_offset() * 4;
        let lp_off = lp_l.start_offset() * 4;
        let op_off = op_l.start_offset() * 4;
        let out_off = out_l.start_offset() * elem_bytes;

        let encoder = metal_dev
            .command_encoder()
            .map_err(|e| anyhow!("flash_decode encoder: {e}"))?;

        // ---- part1: split-KV ---------------------------------------
        {
            let _t = super::profiler::DispatchTimer::new("flash_decode_part1");
            encoder.set_label("velox.paged.flash_decode_part1");
            encoder.set_compute_pipeline_state(&pipeline1);
            encoder.set_buffer(0, Some(q_st.buffer()), q_off);
            encoder.set_buffer(1, Some(k_st.buffer()), k_off);
            encoder.set_buffer(2, Some(v_st.buffer()), v_off);
            encoder.set_buffer(3, Some(bt_st.buffer()), bt_off);
            encoder.set_buffer(4, Some(kvl_st.buffer()), kvl_off);
            encoder.set_buffer(5, Some(mp_st.buffer()), mp_off);
            encoder.set_buffer(6, Some(lp_st.buffer()), lp_off);
            encoder.set_buffer(7, Some(op_st.buffer()), op_off);
            encoder.set_bytes(8, &scale);
            encoder.set_bytes(9, &h_q_u);
            encoder.set_bytes(10, &h_kv_u);
            encoder.set_bytes(11, &head_dim_u);
            encoder.set_bytes(12, &page_size_u);
            encoder.set_bytes(13, &max_blocks_u);
            encoder.set_bytes(14, &sliding_window);
            encoder.set_bytes(15, &n_split);

            let groups = MTLSize {
                width: n,
                height: h_q,
                depth: n_split_usize,
            };
            let tg = MTLSize {
                width: head_dim,
                height: 1,
                depth: 1,
            };
            encoder.dispatch_thread_groups(groups, tg);
        }

        // ---- part2: reduce -----------------------------------------
        {
            let _t = super::profiler::DispatchTimer::new("flash_decode_part2");
            encoder.set_label("velox.paged.flash_decode_part2");
            encoder.set_compute_pipeline_state(&pipeline2);
            encoder.set_buffer(0, Some(mp_st.buffer()), mp_off);
            encoder.set_buffer(1, Some(lp_st.buffer()), lp_off);
            encoder.set_buffer(2, Some(op_st.buffer()), op_off);
            encoder.set_buffer(3, Some(out_st.buffer()), out_off);
            encoder.set_bytes(4, &h_q_u);
            encoder.set_bytes(5, &head_dim_u);
            encoder.set_bytes(6, &n_split);

            let groups = MTLSize {
                width: n,
                height: h_q,
                depth: 1,
            };
            let tg = MTLSize {
                width: head_dim,
                height: 1,
                depth: 1,
            };
            encoder.dispatch_thread_groups(groups, tg);
        }

        drop(encoder);
    }

    Ok(out)
}

/// Flash-Decoding split-KV with the K/V scatter fused into part1.
///
/// Semantically equivalent to:
/// ```text
/// batched_scatter(k_pool, k_input, page_ids, slots)
/// batched_scatter(v_pool, v_input, page_ids, slots)
/// paged_decode_attention_flash(q, k_pool, v_pool, block_table, kv_lens, ...)
/// ```
/// but avoids the two standalone scatter dispatches per layer.
#[cfg(all(target_os = "macos", feature = "candle-metal"))]
#[allow(clippy::too_many_arguments)]
pub fn paged_decode_attention_flash_scatter(
    q: &Tensor,
    k_pool: &Tensor,
    v_pool: &Tensor,
    k_input: &Tensor,
    v_input: &Tensor,
    page_ids: &Tensor,
    slots: &Tensor,
    block_table: &Tensor,
    kv_lens: &Tensor,
    scale: f32,
    sliding_window: u32,
    n_split: u32,
) -> AnyResult<Tensor> {
    if n_split <= 1 {
        return paged_decode_attention_scatter(
            q,
            k_pool,
            v_pool,
            k_input,
            v_input,
            page_ids,
            slots,
            block_table,
            kv_lens,
            scale,
            sliding_window,
        );
    }

    let device = q.device().clone();
    let metal_dev = match &device {
        Device::Metal(d) => d.clone(),
        _ => bail!("paged_decode_attention_flash_scatter requires a Metal device"),
    };

    let (n, h_q, head_dim) = q.dims3()?;
    let (_p, h_kv, page_size, kd) = k_pool.dims4()?;
    let (_pv, h_kv_v, ps_v, kd_v) = v_pool.dims4()?;
    if h_kv != h_kv_v || page_size != ps_v || head_dim != kd || head_dim != kd_v {
        bail!("paged_decode_attention_flash_scatter: K/V pool shapes must match Q head_dim");
    }
    if h_q % h_kv != 0 {
        bail!("paged_decode_attention_flash_scatter: H_q={h_q} must be divisible by H_kv={h_kv}");
    }
    if head_dim > D_MAX {
        bail!("paged_decode_attention_flash_scatter: head_dim {head_dim} > D_MAX {D_MAX}");
    }
    if head_dim % 32 != 0 {
        bail!("paged_decode_attention_flash_scatter: head_dim {head_dim} not divisible by 32");
    }

    let (n_bt, max_blocks) = block_table.dims2()?;
    if n_bt != n {
        bail!("paged_decode_attention_flash_scatter: block_table N={n_bt} mismatches Q N={n}");
    }
    let (n_kv,) = kv_lens.dims1().map(|x| (x,))?;
    if n_kv != n {
        bail!("paged_decode_attention_flash_scatter: kv_lens N={n_kv} mismatches Q N={n}");
    }
    if k_input.dims3()? != (n, h_kv, head_dim) || v_input.dims3()? != (n, h_kv, head_dim) {
        bail!(
            "paged_decode_attention_flash_scatter: K_input/V_input must be [N={n}, H_kv={h_kv}, D={head_dim}]"
        );
    }
    if page_ids.dims() != [n] || slots.dims() != [n] {
        bail!("paged_decode_attention_flash_scatter: page_ids/slots must be [N={n}]");
    }

    let dtype = q.dtype();
    if k_pool.dtype() != dtype
        || v_pool.dtype() != dtype
        || k_input.dtype() != dtype
        || v_input.dtype() != dtype
    {
        bail!("paged_decode_attention_flash_scatter: Q/K/V dtype mismatch");
    }
    if block_table.dtype() != DType::U32
        || kv_lens.dtype() != DType::U32
        || page_ids.dtype() != DType::U32
        || slots.dtype() != DType::U32
    {
        bail!("paged_decode_attention_flash_scatter: integer metadata tensors must be U32");
    }
    for (label, t) in [
        ("q", q),
        ("k_pool", k_pool),
        ("v_pool", v_pool),
        ("k_input", k_input),
        ("v_input", v_input),
        ("page_ids", page_ids),
        ("slots", slots),
        ("block_table", block_table),
        ("kv_lens", kv_lens),
    ] {
        if !t.is_contiguous() {
            bail!("paged_decode_attention_flash_scatter: {label} must be contiguous");
        }
    }

    let n_split_usize = n_split as usize;
    let m_partial = unsafe { Tensor::empty((n, h_q, n_split_usize), DType::F32, &device)? };
    let l_partial = unsafe { Tensor::empty((n, h_q, n_split_usize), DType::F32, &device)? };
    let out_partial =
        unsafe { Tensor::empty((n, h_q, n_split_usize, head_dim), DType::F32, &device)? };
    let out = unsafe { Tensor::empty((n, h_q, head_dim), dtype, &device)? };

    let part1_name = flash_decode_part1_scatter_kernel_name(dtype)?;
    let part2_name = flash_decode_part2_kernel_name(dtype)?;
    let pipeline1 = ensure_pipeline(&metal_dev, part1_name)?;
    let pipeline2 = ensure_pipeline(&metal_dev, part2_name)?;

    let elem_bytes = dtype.size_in_bytes();
    let h_q_u = h_q as u32;
    let h_kv_u = h_kv as u32;
    let head_dim_u = head_dim as u32;
    let page_size_u = page_size as u32;
    let max_blocks_u = max_blocks as u32;

    {
        let (q_st, q_l) = q.storage_and_layout();
        let q_st = match &*q_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("Q not on metal"),
        };
        let (k_st, k_l) = k_pool.storage_and_layout();
        let k_st = match &*k_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("K not on metal"),
        };
        let (v_st, v_l) = v_pool.storage_and_layout();
        let v_st = match &*v_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("V not on metal"),
        };
        let (kin_st, kin_l) = k_input.storage_and_layout();
        let kin_st = match &*kin_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("K_input not on metal"),
        };
        let (vin_st, vin_l) = v_input.storage_and_layout();
        let vin_st = match &*vin_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("V_input not on metal"),
        };
        let (pid_st, pid_l) = page_ids.storage_and_layout();
        let pid_st = match &*pid_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("page_ids not on metal"),
        };
        let (slot_st, slot_l) = slots.storage_and_layout();
        let slot_st = match &*slot_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("slots not on metal"),
        };
        let (bt_st, bt_l) = block_table.storage_and_layout();
        let bt_st = match &*bt_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("block_table not on metal"),
        };
        let (kvl_st, kvl_l) = kv_lens.storage_and_layout();
        let kvl_st = match &*kvl_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("kv_lens not on metal"),
        };
        let (mp_st, mp_l) = m_partial.storage_and_layout();
        let mp_st = match &*mp_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("M_partial not on metal"),
        };
        let (lp_st, lp_l) = l_partial.storage_and_layout();
        let lp_st = match &*lp_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("L_partial not on metal"),
        };
        let (op_st, op_l) = out_partial.storage_and_layout();
        let op_st = match &*op_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("OUT_partial not on metal"),
        };
        let (out_st, out_l) = out.storage_and_layout();
        let out_st = match &*out_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("out not on metal"),
        };

        let q_off = q_l.start_offset() * elem_bytes;
        let k_off = k_l.start_offset() * elem_bytes;
        let v_off = v_l.start_offset() * elem_bytes;
        let kin_off = kin_l.start_offset() * elem_bytes;
        let vin_off = vin_l.start_offset() * elem_bytes;
        let pid_off = pid_l.start_offset() * 4;
        let slot_off = slot_l.start_offset() * 4;
        let bt_off = bt_l.start_offset() * 4;
        let kvl_off = kvl_l.start_offset() * 4;
        let mp_off = mp_l.start_offset() * 4;
        let lp_off = lp_l.start_offset() * 4;
        let op_off = op_l.start_offset() * 4;
        let out_off = out_l.start_offset() * elem_bytes;

        let encoder = metal_dev
            .command_encoder()
            .map_err(|e| anyhow!("flash_decode_scatter encoder: {e}"))?;

        {
            let _t = super::profiler::DispatchTimer::new("flash_decode_part1_scatter");
            encoder.set_label("velox.paged.flash_decode_part1_scatter");
            encoder.set_compute_pipeline_state(&pipeline1);
            encoder.set_buffer(0, Some(q_st.buffer()), q_off);
            encoder.set_buffer(1, Some(k_st.buffer()), k_off);
            encoder.set_buffer(2, Some(v_st.buffer()), v_off);
            encoder.set_buffer(3, Some(bt_st.buffer()), bt_off);
            encoder.set_buffer(4, Some(kvl_st.buffer()), kvl_off);
            encoder.set_buffer(5, Some(mp_st.buffer()), mp_off);
            encoder.set_buffer(6, Some(lp_st.buffer()), lp_off);
            encoder.set_buffer(7, Some(op_st.buffer()), op_off);
            encoder.set_buffer(8, Some(kin_st.buffer()), kin_off);
            encoder.set_buffer(9, Some(vin_st.buffer()), vin_off);
            encoder.set_buffer(10, Some(pid_st.buffer()), pid_off);
            encoder.set_buffer(11, Some(slot_st.buffer()), slot_off);
            encoder.set_buffer(12, Some(k_st.buffer()), k_off);
            encoder.set_buffer(13, Some(v_st.buffer()), v_off);
            encoder.set_bytes(14, &scale);
            encoder.set_bytes(15, &h_q_u);
            encoder.set_bytes(16, &h_kv_u);
            encoder.set_bytes(17, &head_dim_u);
            encoder.set_bytes(18, &page_size_u);
            encoder.set_bytes(19, &max_blocks_u);
            encoder.set_bytes(20, &sliding_window);
            encoder.set_bytes(21, &n_split);

            let groups = MTLSize {
                width: n,
                height: h_q,
                depth: n_split_usize,
            };
            let tg = MTLSize {
                width: head_dim,
                height: 1,
                depth: 1,
            };
            encoder.dispatch_thread_groups(groups, tg);
        }

        {
            let _t = super::profiler::DispatchTimer::new("flash_decode_part2_scatter");
            encoder.set_label("velox.paged.flash_decode_part2_scatter");
            encoder.set_compute_pipeline_state(&pipeline2);
            encoder.set_buffer(0, Some(mp_st.buffer()), mp_off);
            encoder.set_buffer(1, Some(lp_st.buffer()), lp_off);
            encoder.set_buffer(2, Some(op_st.buffer()), op_off);
            encoder.set_buffer(3, Some(out_st.buffer()), out_off);
            encoder.set_bytes(4, &h_q_u);
            encoder.set_bytes(5, &head_dim_u);
            encoder.set_bytes(6, &n_split);

            let groups = MTLSize {
                width: n,
                height: h_q,
                depth: 1,
            };
            let tg = MTLSize {
                width: head_dim,
                height: 1,
                depth: 1,
            };
            encoder.dispatch_thread_groups(groups, tg);
        }

        drop(encoder);
    }

    Ok(out)
}

#[cfg(not(all(target_os = "macos", feature = "candle-metal")))]
pub fn paged_decode_attention_flash(
    _q: &Tensor,
    _k_pool: &Tensor,
    _v_pool: &Tensor,
    _block_table: &Tensor,
    _kv_lens: &Tensor,
    _scale: f32,
    _sliding_window: u32,
    _n_split: u32,
) -> AnyResult<Tensor> {
    bail!("paged_decode_attention_flash is only available on macOS with the candle-metal feature")
}

#[cfg(not(all(target_os = "macos", feature = "candle-metal")))]
#[allow(clippy::too_many_arguments)]
pub fn paged_decode_attention_flash_scatter(
    _q: &Tensor,
    _k_pool: &Tensor,
    _v_pool: &Tensor,
    _k_input: &Tensor,
    _v_input: &Tensor,
    _page_ids: &Tensor,
    _slots: &Tensor,
    _block_table: &Tensor,
    _kv_lens: &Tensor,
    _scale: f32,
    _sliding_window: u32,
    _n_split: u32,
) -> AnyResult<Tensor> {
    bail!("paged_decode_attention_flash_scatter is only available on macOS with the candle-metal feature")
}

#[cfg(not(all(target_os = "macos", feature = "candle-metal")))]
pub fn flash_decode_pick_n_split(_kv_len: u32) -> u32 {
    1
}

// =====================================================================
//   paged_decode_attention_scatter — Sprint 1 / Fusion B
//
//   Single-dispatch fusion of `batched_scatter(K) + batched_scatter(V) +
//   paged_decode_attention`.  Saves 2 dispatches per layer.
// =====================================================================

#[cfg(all(target_os = "macos", feature = "candle-metal"))]
fn decode_scatter_kernel_name(dtype: DType) -> AnyResult<&'static str> {
    Ok(match dtype {
        DType::F32 => "paged_decode_attention_scatter_f32",
        DType::F16 => "paged_decode_attention_scatter_f16",
        DType::BF16 => "paged_decode_attention_scatter_bf16",
        other => bail!("paged_decode_attention_scatter: unsupported dtype {other:?}"),
    })
}

/// Same semantics as the chained sequence
/// ```text
///   batched_scatter(K_pool, K_input, page_ids, slots);
///   batched_scatter(V_pool, V_input, page_ids, slots);
///   paged_decode_attention(Q, K_pool, V_pool, block_table, kv_lens, ...)
/// ```
/// in **one** Metal dispatch.  The new K/V are read directly from
/// `K_input`/`V_input` for the last KV position (race-free across q-heads
/// sharing one kv-head); they are scattered into the pool at the end of
/// the kernel for *future* decode tokens.
///
/// `kv_lens` MUST already include the new token (i.e. `kv_lens[n] = old_len + 1`).
/// `page_ids[n]` and `slots[n]` give the destination of the new K/V row in
/// the layer's KV pool (= `block_tables[n][(kv_lens[n]-1)/page_size]` and
/// `(kv_lens[n]-1) % page_size` respectively).
#[cfg(all(target_os = "macos", feature = "candle-metal"))]
#[allow(clippy::too_many_arguments)]
pub fn paged_decode_attention_scatter(
    q: &Tensor,
    k_pool: &Tensor,
    v_pool: &Tensor,
    k_input: &Tensor,
    v_input: &Tensor,
    page_ids: &Tensor,
    slots: &Tensor,
    block_table: &Tensor,
    kv_lens: &Tensor,
    scale: f32,
    sliding_window: u32,
) -> AnyResult<Tensor> {
    let device = q.device().clone();
    let metal_dev = match &device {
        Device::Metal(d) => d.clone(),
        _ => bail!("paged_decode_attention_scatter requires a Metal device"),
    };

    let (n, h_q, head_dim) = q.dims3()?;
    let (_p, h_kv, page_size, kd) = k_pool.dims4()?;
    let (_pv, h_kv_v, ps_v, kd_v) = v_pool.dims4()?;
    if h_kv != h_kv_v || page_size != ps_v || head_dim != kd || head_dim != kd_v {
        bail!("paged_decode_attention_scatter: K/V pool shapes must match Q head_dim");
    }
    if h_q % h_kv != 0 {
        bail!("paged_decode_attention_scatter: H_q={h_q} must be divisible by H_kv={h_kv}");
    }
    if head_dim > D_MAX {
        bail!("paged_decode_attention_scatter: head_dim {head_dim} > D_MAX {D_MAX}");
    }
    if head_dim % 32 != 0 {
        bail!("paged_decode_attention_scatter: head_dim {head_dim} not divisible by 32");
    }

    let (n_bt, max_blocks) = block_table.dims2()?;
    if n_bt != n {
        bail!("paged_decode_attention_scatter: block_table N={n_bt} mismatches Q N={n}");
    }
    let (n_kv,) = kv_lens.dims1().map(|x| (x,))?;
    if n_kv != n {
        bail!("paged_decode_attention_scatter: kv_lens N={n_kv} mismatches Q N={n}");
    }

    let k_in_dims = k_input.dims3()?;
    let v_in_dims = v_input.dims3()?;
    if k_in_dims != (n, h_kv, head_dim) || v_in_dims != (n, h_kv, head_dim) {
        bail!(
            "paged_decode_attention_scatter: K_input/V_input must be [N={n}, H_kv={h_kv}, D={head_dim}]"
        );
    }
    if page_ids.dims() != [n] || slots.dims() != [n] {
        bail!("paged_decode_attention_scatter: page_ids/slots must be [N={n}]");
    }

    let dtype = q.dtype();
    if k_pool.dtype() != dtype
        || v_pool.dtype() != dtype
        || k_input.dtype() != dtype
        || v_input.dtype() != dtype
    {
        bail!("paged_decode_attention_scatter: Q/K/V dtype mismatch");
    }
    if block_table.dtype() != DType::U32
        || kv_lens.dtype() != DType::U32
        || page_ids.dtype() != DType::U32
        || slots.dtype() != DType::U32
    {
        bail!("paged_decode_attention_scatter: block_table/kv_lens/page_ids/slots must be U32");
    }
    for (label, t) in [
        ("q", q),
        ("k_pool", k_pool),
        ("v_pool", v_pool),
        ("k_input", k_input),
        ("v_input", v_input),
        ("block_table", block_table),
        ("kv_lens", kv_lens),
        ("page_ids", page_ids),
        ("slots", slots),
    ] {
        if !t.is_contiguous() {
            bail!("paged_decode_attention_scatter: {label} must be contiguous");
        }
    }

    // SAFETY: kernel writes every output cell.
    let out = unsafe { Tensor::empty((n, h_q, head_dim), dtype, &device)? };

    let fn_name = decode_scatter_kernel_name(dtype)?;
    let pipeline = ensure_pipeline(&metal_dev, fn_name)?;

    let elem_bytes = dtype.size_in_bytes();

    let h_q_u = h_q as u32;
    let h_kv_u = h_kv as u32;
    let head_dim_u = head_dim as u32;
    let page_size_u = page_size as u32;
    let max_blocks_u = max_blocks as u32;

    {
        let (q_st, q_l) = q.storage_and_layout();
        let q_st = match &*q_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("Q not metal"),
        };
        let (k_st, k_l) = k_pool.storage_and_layout();
        let k_st = match &*k_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("K_pool not metal"),
        };
        let (v_st, v_l) = v_pool.storage_and_layout();
        let v_st = match &*v_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("V_pool not metal"),
        };
        let (bt_st, bt_l) = block_table.storage_and_layout();
        let bt_st = match &*bt_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("block_table not metal"),
        };
        let (kvl_st, kvl_l) = kv_lens.storage_and_layout();
        let kvl_st = match &*kvl_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("kv_lens not metal"),
        };
        let (out_st, out_l) = out.storage_and_layout();
        let out_st = match &*out_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("out not metal"),
        };
        let (kin_st, kin_l) = k_input.storage_and_layout();
        let kin_st = match &*kin_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("K_input not metal"),
        };
        let (vin_st, vin_l) = v_input.storage_and_layout();
        let vin_st = match &*vin_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("V_input not metal"),
        };
        let (pid_st, pid_l) = page_ids.storage_and_layout();
        let pid_st = match &*pid_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("page_ids not metal"),
        };
        let (slot_st, slot_l) = slots.storage_and_layout();
        let slot_st = match &*slot_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("slots not metal"),
        };

        let q_off = q_l.start_offset() * elem_bytes;
        let k_off = k_l.start_offset() * elem_bytes;
        let v_off = v_l.start_offset() * elem_bytes;
        let bt_off = bt_l.start_offset() * 4;
        let kvl_off = kvl_l.start_offset() * 4;
        let out_off = out_l.start_offset() * elem_bytes;
        let kin_off = kin_l.start_offset() * elem_bytes;
        let vin_off = vin_l.start_offset() * elem_bytes;
        let pid_off = pid_l.start_offset() * 4;
        let slot_off = slot_l.start_offset() * 4;

        let encoder = metal_dev
            .command_encoder()
            .map_err(|e| anyhow!("paged_decode_attention_scatter encoder: {e}"))?;
        let _t = super::profiler::DispatchTimer::new("decode_attention_scatter");
        encoder.set_label("velox.paged.decode_attention_scatter");
        encoder.set_compute_pipeline_state(&pipeline);
        encoder.set_buffer(0, Some(q_st.buffer()), q_off);
        encoder.set_buffer(1, Some(k_st.buffer()), k_off);
        encoder.set_buffer(2, Some(v_st.buffer()), v_off);
        encoder.set_buffer(3, Some(bt_st.buffer()), bt_off);
        encoder.set_buffer(4, Some(kvl_st.buffer()), kvl_off);
        encoder.set_buffer(5, Some(out_st.buffer()), out_off);
        encoder.set_buffer(6, Some(kin_st.buffer()), kin_off);
        encoder.set_buffer(7, Some(vin_st.buffer()), vin_off);
        encoder.set_buffer(8, Some(pid_st.buffer()), pid_off);
        encoder.set_buffer(9, Some(slot_st.buffer()), slot_off);
        encoder.set_buffer(10, Some(k_st.buffer()), k_off);
        encoder.set_buffer(11, Some(v_st.buffer()), v_off);
        encoder.set_bytes(12, &scale);
        encoder.set_bytes(13, &h_q_u);
        encoder.set_bytes(14, &h_kv_u);
        encoder.set_bytes(15, &head_dim_u);
        encoder.set_bytes(16, &page_size_u);
        encoder.set_bytes(17, &max_blocks_u);
        encoder.set_bytes(18, &sliding_window);

        let groups = MTLSize {
            width: n,
            height: h_q,
            depth: 1,
        };
        let tg = MTLSize {
            width: head_dim,
            height: 1,
            depth: 1,
        };
        encoder.dispatch_thread_groups(groups, tg);
        drop(encoder);
    }

    Ok(out)
}

#[cfg(not(all(target_os = "macos", feature = "candle-metal")))]
#[allow(clippy::too_many_arguments)]
pub fn paged_decode_attention_scatter(
    _q: &Tensor,
    _k_pool: &Tensor,
    _v_pool: &Tensor,
    _k_input: &Tensor,
    _v_input: &Tensor,
    _page_ids: &Tensor,
    _slots: &Tensor,
    _block_table: &Tensor,
    _kv_lens: &Tensor,
    _scale: f32,
    _sliding_window: u32,
) -> AnyResult<Tensor> {
    bail!("paged_decode_attention_scatter is only available on macOS with the candle-metal feature")
}

// =====================================================================
//   batched_rope_decode (in-place)
// =====================================================================

fn rope_kernel_name(dtype: DType) -> AnyResult<&'static str> {
    Ok(match dtype {
        DType::F32 => "batched_rope_decode_f32",
        DType::F16 => "batched_rope_decode_f16",
        DType::BF16 => "batched_rope_decode_bf16",
        other => bail!("batched_rope_decode: unsupported dtype {other:?}"),
    })
}

/// Apply RoPE in-place on `x` of shape `[N, H, D]` using per-row
/// `offsets[N]`. `cos`/`sin` are `[Lmax, D/2]`, same dtype as `x`.
#[cfg(all(target_os = "macos", feature = "candle-metal"))]
pub fn batched_rope_decode(
    x: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    offsets: &Tensor,
) -> AnyResult<()> {
    let device = x.device().clone();
    let metal_dev = match &device {
        Device::Metal(d) => d.clone(),
        _ => bail!("batched_rope_decode requires Metal device"),
    };

    let (n, h, d) = x.dims3()?;
    let (_lmax, half_d) = cos.dims2()?;
    let (_lmax2, half_d2) = sin.dims2()?;
    if half_d != half_d2 || half_d * 2 != d {
        bail!("batched_rope_decode: cos/sin shape [Lmax, {half_d}] mismatches D={d}");
    }
    let (n_off,) = offsets.dims1().map(|x| (x,))?;
    if n_off != n {
        bail!("batched_rope_decode: offsets N={n_off} mismatches X N={n}");
    }
    let dtype = x.dtype();
    if cos.dtype() != dtype || sin.dtype() != dtype {
        bail!("batched_rope_decode: cos/sin dtype must match X");
    }
    if offsets.dtype() != DType::U32 {
        bail!("batched_rope_decode: offsets must be U32");
    }
    for (label, t) in [("x", x), ("cos", cos), ("sin", sin), ("offsets", offsets)] {
        if !t.is_contiguous() {
            bail!("batched_rope_decode: {label} must be contiguous");
        }
    }

    let fn_name = rope_kernel_name(dtype)?;
    let pipeline = ensure_pipeline(&metal_dev, fn_name)?;
    let elem_bytes = dtype.size_in_bytes();

    let h_dim_u = h as u32;
    let half_d_u = half_d as u32;
    let cos_stride_u = half_d as u32; // [Lmax, D/2] row-major

    {
        let (x_st, x_l) = x.storage_and_layout();
        let x_st = match &*x_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("X not metal"),
        };
        let (c_st, c_l) = cos.storage_and_layout();
        let c_st = match &*c_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("cos not metal"),
        };
        let (s_st, s_l) = sin.storage_and_layout();
        let s_st = match &*s_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("sin not metal"),
        };
        let (o_st, o_l) = offsets.storage_and_layout();
        let o_st = match &*o_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("offsets not metal"),
        };

        let x_off = x_l.start_offset() * elem_bytes;
        let c_off = c_l.start_offset() * elem_bytes;
        let s_off = s_l.start_offset() * elem_bytes;
        let o_off = o_l.start_offset() * 4;

        let encoder = metal_dev
            .command_encoder()
            .map_err(|e| anyhow!("batched_rope_decode encoder: {e}"))?;
        let _t = super::profiler::DispatchTimer::new("batched_rope_decode");
        encoder.set_label("velox.paged.batched_rope_decode");
        encoder.set_compute_pipeline_state(&pipeline);
        encoder.set_buffer(0, Some(x_st.buffer()), x_off);
        encoder.set_buffer(1, Some(c_st.buffer()), c_off);
        encoder.set_buffer(2, Some(s_st.buffer()), s_off);
        encoder.set_buffer(3, Some(o_st.buffer()), o_off);
        encoder.set_bytes(4, &h_dim_u);
        encoder.set_bytes(5, &half_d_u);
        encoder.set_bytes(6, &cos_stride_u);

        let grid = MTLSize {
            width: half_d,
            height: h,
            depth: n,
        };
        let tg_w = std::cmp::min(half_d, 32);
        let tg_h = std::cmp::min(h, 8);
        let tg = MTLSize {
            width: tg_w.max(1),
            height: tg_h.max(1),
            depth: 1,
        };
        encoder.dispatch_threads(grid, tg);
        drop(encoder);
    }
    Ok(())
}

#[cfg(not(all(target_os = "macos", feature = "candle-metal")))]
pub fn batched_rope_decode(
    _x: &Tensor,
    _cos: &Tensor,
    _sin: &Tensor,
    _offsets: &Tensor,
) -> AnyResult<()> {
    bail!("batched_rope_decode is only available on macOS with candle-metal")
}

// =====================================================================
//   fused_rmsnorm_rope_decode (in-place)
// =====================================================================

fn fused_rmsnorm_rope_decode_kernel_name(dtype: DType) -> AnyResult<&'static str> {
    Ok(match dtype {
        DType::F32 => "fused_rmsnorm_rope_decode_f32",
        DType::F16 => "fused_rmsnorm_rope_decode_f16",
        DType::BF16 => "fused_rmsnorm_rope_decode_bf16",
        other => bail!("fused_rmsnorm_rope_decode: unsupported dtype {other:?}"),
    })
}

fn fused_qk_rmsnorm_rope_decode_kernel_name(dtype: DType) -> AnyResult<&'static str> {
    Ok(match dtype {
        DType::F32 => "fused_qk_rmsnorm_rope_decode_f32",
        DType::F16 => "fused_qk_rmsnorm_rope_decode_f16",
        DType::BF16 => "fused_qk_rmsnorm_rope_decode_bf16",
        other => bail!("fused_qk_rmsnorm_rope_decode: unsupported dtype {other:?}"),
    })
}

/// Threadgroup width for `fused_rmsnorm_rope_decode` (must match the
/// `TG_FUSED_RMSNORM_ROPE` constant in the MSL source).
const TG_FUSED_RMSNORM_ROPE: usize = 64;

/// Apply per-head RMSNorm (`y = x * rsqrt(mean(x²) + eps) * gamma`)
/// followed by RoPE in-place on `x` of shape `[N, H, D]`.
///
/// `gamma` is `[D]` and is broadcast across all H heads (Qwen3 stores a
/// single per-head weight set).  `cos` / `sin` are `[Lmax, D/2]` with
/// matching dtype; `offsets[N]` are u32 absolute positions.
///
/// Replaces the canonical decode-time pair
///   `q_norm.forward(q) ; batched_rope_decode(q, ...)`
/// with a single Metal dispatch (saves one dispatch per (Q, K) per layer).
#[cfg(all(target_os = "macos", feature = "candle-metal"))]
pub fn fused_rmsnorm_rope_decode(
    x: &Tensor,
    gamma: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    offsets: &Tensor,
    eps: f32,
) -> AnyResult<()> {
    let device = x.device().clone();
    let metal_dev = match &device {
        Device::Metal(d) => d.clone(),
        _ => bail!("fused_rmsnorm_rope_decode requires Metal device"),
    };
    let (n, h, d) = x.dims3()?;
    let (gamma_d,) = gamma.dims1().map(|x| (x,))?;
    if gamma_d != d {
        bail!("fused_rmsnorm_rope_decode: gamma D={gamma_d} mismatches X D={d}");
    }
    let (_lmax, half_d) = cos.dims2()?;
    let (_lmax2, half_d2) = sin.dims2()?;
    if half_d != half_d2 || half_d * 2 != d {
        bail!("fused_rmsnorm_rope_decode: cos/sin shape [Lmax, {half_d}] mismatches D={d}");
    }
    let (n_off,) = offsets.dims1().map(|x| (x,))?;
    if n_off != n {
        bail!("fused_rmsnorm_rope_decode: offsets N={n_off} mismatches X N={n}");
    }
    let dtype = x.dtype();
    if gamma.dtype() != dtype || cos.dtype() != dtype || sin.dtype() != dtype {
        bail!("fused_rmsnorm_rope_decode: gamma/cos/sin dtype must match X");
    }
    if offsets.dtype() != DType::U32 {
        bail!("fused_rmsnorm_rope_decode: offsets must be U32");
    }
    for (label, t) in [
        ("x", x),
        ("gamma", gamma),
        ("cos", cos),
        ("sin", sin),
        ("offsets", offsets),
    ] {
        if !t.is_contiguous() {
            bail!("fused_rmsnorm_rope_decode: {label} must be contiguous");
        }
    }

    let fn_name = fused_rmsnorm_rope_decode_kernel_name(dtype)?;
    let pipeline = ensure_pipeline(&metal_dev, fn_name)?;
    let elem_bytes = dtype.size_in_bytes();

    let h_dim_u = h as u32;
    let half_d_u = half_d as u32;
    let cos_stride_u = half_d as u32;

    {
        let (x_st, x_l) = x.storage_and_layout();
        let x_st = match &*x_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("fused_rmsnorm_rope_decode: X not metal"),
        };
        let (g_st, g_l) = gamma.storage_and_layout();
        let g_st = match &*g_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("fused_rmsnorm_rope_decode: gamma not metal"),
        };
        let (c_st, c_l) = cos.storage_and_layout();
        let c_st = match &*c_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("fused_rmsnorm_rope_decode: cos not metal"),
        };
        let (s_st, s_l) = sin.storage_and_layout();
        let s_st = match &*s_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("fused_rmsnorm_rope_decode: sin not metal"),
        };
        let (o_st, o_l) = offsets.storage_and_layout();
        let o_st = match &*o_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("fused_rmsnorm_rope_decode: offsets not metal"),
        };

        let x_off = x_l.start_offset() * elem_bytes;
        let g_off = g_l.start_offset() * elem_bytes;
        let c_off = c_l.start_offset() * elem_bytes;
        let s_off = s_l.start_offset() * elem_bytes;
        let o_off = o_l.start_offset() * 4;

        let encoder = metal_dev
            .command_encoder()
            .map_err(|e| anyhow!("fused_rmsnorm_rope_decode encoder: {e}"))?;
        let _t = super::profiler::DispatchTimer::new("fused_rmsnorm_rope_decode");
        encoder.set_label("velox.paged.fused_rmsnorm_rope_decode");
        encoder.set_compute_pipeline_state(&pipeline);
        encoder.set_buffer(0, Some(x_st.buffer()), x_off);
        encoder.set_buffer(1, Some(g_st.buffer()), g_off);
        encoder.set_buffer(2, Some(c_st.buffer()), c_off);
        encoder.set_buffer(3, Some(s_st.buffer()), s_off);
        encoder.set_buffer(4, Some(o_st.buffer()), o_off);
        encoder.set_bytes(5, &h_dim_u);
        encoder.set_bytes(6, &half_d_u);
        encoder.set_bytes(7, &cos_stride_u);
        encoder.set_bytes(8, &eps);

        let tg_count = MTLSize {
            width: 1,
            height: h,
            depth: n,
        };
        let tg = MTLSize {
            width: TG_FUSED_RMSNORM_ROPE,
            height: 1,
            depth: 1,
        };
        encoder.dispatch_thread_groups(tg_count, tg);
        drop(encoder);
    }
    Ok(())
}

#[cfg(all(target_os = "macos", feature = "candle-metal"))]
#[allow(clippy::too_many_arguments)]
pub fn fused_qk_rmsnorm_rope_decode(
    q: &Tensor,
    k: &Tensor,
    gamma_q: &Tensor,
    gamma_k: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    offsets: &Tensor,
    eps_q: f32,
    eps_k: f32,
) -> AnyResult<()> {
    let device = q.device().clone();
    let metal_dev = match &device {
        Device::Metal(d) => d.clone(),
        _ => bail!("fused_qk_rmsnorm_rope_decode requires Metal device"),
    };
    let (n, hq, d) = q.dims3()?;
    let (nk, hkv, dk) = k.dims3()?;
    if nk != n || dk != d {
        bail!("fused_qk_rmsnorm_rope_decode: Q/K shape mismatch");
    }
    if gamma_q.dims() != [d] || gamma_k.dims() != [d] {
        bail!("fused_qk_rmsnorm_rope_decode: gamma_q/k must be [{d}]");
    }
    let (_lmax, half_d) = cos.dims2()?;
    let (_lmax2, half_d2) = sin.dims2()?;
    if half_d != half_d2 || half_d * 2 != d {
        bail!("fused_qk_rmsnorm_rope_decode: cos/sin shape mismatches D={d}");
    }
    let (n_off,) = offsets.dims1().map(|x| (x,))?;
    if n_off != n {
        bail!("fused_qk_rmsnorm_rope_decode: offsets N={n_off} mismatches Q N={n}");
    }
    let dtype = q.dtype();
    if k.dtype() != dtype
        || gamma_q.dtype() != dtype
        || gamma_k.dtype() != dtype
        || cos.dtype() != dtype
        || sin.dtype() != dtype
    {
        bail!("fused_qk_rmsnorm_rope_decode: dtype mismatch");
    }
    if offsets.dtype() != DType::U32 {
        bail!("fused_qk_rmsnorm_rope_decode: offsets must be U32");
    }
    for (label, t) in [
        ("q", q),
        ("k", k),
        ("gamma_q", gamma_q),
        ("gamma_k", gamma_k),
        ("cos", cos),
        ("sin", sin),
        ("offsets", offsets),
    ] {
        if !t.is_contiguous() {
            bail!("fused_qk_rmsnorm_rope_decode: {label} must be contiguous");
        }
    }

    let fn_name = fused_qk_rmsnorm_rope_decode_kernel_name(dtype)?;
    let pipeline = ensure_pipeline(&metal_dev, fn_name)?;
    let elem_bytes = dtype.size_in_bytes();
    let hq_u = hq as u32;
    let hkv_u = hkv as u32;
    let half_d_u = half_d as u32;
    let cos_stride_u = half_d as u32;

    {
        let (q_st, q_l) = q.storage_and_layout();
        let q_st = match &*q_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("Q not metal"),
        };
        let (k_st, k_l) = k.storage_and_layout();
        let k_st = match &*k_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("K not metal"),
        };
        let (gq_st, gq_l) = gamma_q.storage_and_layout();
        let gq_st = match &*gq_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("gamma_q not metal"),
        };
        let (gk_st, gk_l) = gamma_k.storage_and_layout();
        let gk_st = match &*gk_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("gamma_k not metal"),
        };
        let (c_st, c_l) = cos.storage_and_layout();
        let c_st = match &*c_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("cos not metal"),
        };
        let (s_st, s_l) = sin.storage_and_layout();
        let s_st = match &*s_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("sin not metal"),
        };
        let (o_st, o_l) = offsets.storage_and_layout();
        let o_st = match &*o_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("offsets not metal"),
        };

        let q_off = q_l.start_offset() * elem_bytes;
        let k_off = k_l.start_offset() * elem_bytes;
        let gq_off = gq_l.start_offset() * elem_bytes;
        let gk_off = gk_l.start_offset() * elem_bytes;
        let c_off = c_l.start_offset() * elem_bytes;
        let s_off = s_l.start_offset() * elem_bytes;
        let o_off = o_l.start_offset() * 4;

        let encoder = metal_dev
            .command_encoder()
            .map_err(|e| anyhow!("fused_qk_rmsnorm_rope_decode encoder: {e}"))?;
        let _t = super::profiler::DispatchTimer::new("fused_qk_rmsnorm_rope_decode");
        encoder.set_label("velox.paged.fused_qk_rmsnorm_rope_decode");
        encoder.set_compute_pipeline_state(&pipeline);
        encoder.set_buffer(0, Some(q_st.buffer()), q_off);
        encoder.set_buffer(1, Some(k_st.buffer()), k_off);
        encoder.set_buffer(2, Some(gq_st.buffer()), gq_off);
        encoder.set_buffer(3, Some(gk_st.buffer()), gk_off);
        encoder.set_buffer(4, Some(c_st.buffer()), c_off);
        encoder.set_buffer(5, Some(s_st.buffer()), s_off);
        encoder.set_buffer(6, Some(o_st.buffer()), o_off);
        encoder.set_bytes(7, &hq_u);
        encoder.set_bytes(8, &hkv_u);
        encoder.set_bytes(9, &half_d_u);
        encoder.set_bytes(10, &cos_stride_u);
        encoder.set_bytes(11, &eps_q);
        encoder.set_bytes(12, &eps_k);

        let groups = MTLSize {
            width: 1,
            height: hq + hkv,
            depth: n,
        };
        let tg = MTLSize {
            width: TG_FUSED_RMSNORM_ROPE,
            height: 1,
            depth: 1,
        };
        encoder.dispatch_thread_groups(groups, tg);
        drop(encoder);
    }
    Ok(())
}

#[cfg(not(all(target_os = "macos", feature = "candle-metal")))]
pub fn fused_rmsnorm_rope_decode(
    _x: &Tensor,
    _gamma: &Tensor,
    _cos: &Tensor,
    _sin: &Tensor,
    _offsets: &Tensor,
    _eps: f32,
) -> AnyResult<()> {
    bail!("fused_rmsnorm_rope_decode is only available on macOS with candle-metal")
}

#[cfg(not(all(target_os = "macos", feature = "candle-metal")))]
#[allow(clippy::too_many_arguments)]
pub fn fused_qk_rmsnorm_rope_decode(
    _q: &Tensor,
    _k: &Tensor,
    _gamma_q: &Tensor,
    _gamma_k: &Tensor,
    _cos: &Tensor,
    _sin: &Tensor,
    _offsets: &Tensor,
    _eps_q: f32,
    _eps_k: f32,
) -> AnyResult<()> {
    bail!("fused_qk_rmsnorm_rope_decode is only available on macOS with candle-metal")
}

// =====================================================================
//   batched_scatter (one dispatch per layer × {K|V})
// =====================================================================

fn batched_scatter_kernel_name(dtype: DType) -> AnyResult<&'static str> {
    Ok(match dtype {
        DType::F32 => "batched_scatter_f32",
        DType::F16 => "batched_scatter_f16",
        DType::BF16 => "batched_scatter_bf16",
        other => bail!("batched_scatter: unsupported dtype {other:?}"),
    })
}

/// Scatter N rows of shape [H, D] from `values` [N, H, D] into `pool`
/// [P, H, S, D] at per-row (page_ids[n], slots[n]) destinations.
#[cfg(all(target_os = "macos", feature = "candle-metal"))]
pub fn batched_scatter(
    pool: &Tensor,
    values: &Tensor,
    page_ids: &Tensor,
    slots: &Tensor,
) -> AnyResult<()> {
    let device = pool.device().clone();
    let metal_dev = match &device {
        Device::Metal(d) => d.clone(),
        _ => bail!("batched_scatter requires Metal"),
    };

    let (_p, h, s, d) = pool.dims4()?;
    let (n, vh, vd) = values.dims3()?;
    if vh != h || vd != d {
        bail!("batched_scatter: values [{n},{vh},{vd}] mismatches pool [_,{h},_,{d}]");
    }
    let (n_pg,) = page_ids.dims1().map(|x| (x,))?;
    let (n_sl,) = slots.dims1().map(|x| (x,))?;
    if n_pg != n || n_sl != n {
        bail!("batched_scatter: page_ids/slots N mismatches values N");
    }
    if pool.dtype() != values.dtype() {
        bail!("batched_scatter: pool/values dtype mismatch");
    }
    if page_ids.dtype() != DType::U32 || slots.dtype() != DType::U32 {
        bail!("batched_scatter: page_ids and slots must be U32");
    }
    for (l, t) in [
        ("pool", pool),
        ("values", values),
        ("page_ids", page_ids),
        ("slots", slots),
    ] {
        if !t.is_contiguous() {
            bail!("batched_scatter: {l} must be contiguous");
        }
    }

    let dtype = pool.dtype();
    let fn_name = batched_scatter_kernel_name(dtype)?;
    let pipeline = ensure_pipeline(&metal_dev, fn_name)?;
    let elem_bytes = dtype.size_in_bytes();

    let h_dim_u = h as u32;
    let s_dim_u = s as u32;
    let d_dim_u = d as u32;

    {
        let (po_st, po_l) = pool.storage_and_layout();
        let po_st = match &*po_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("pool not metal"),
        };
        let (va_st, va_l) = values.storage_and_layout();
        let va_st = match &*va_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("values not metal"),
        };
        let (pg_st, pg_l) = page_ids.storage_and_layout();
        let pg_st = match &*pg_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("page_ids not metal"),
        };
        let (sl_st, sl_l) = slots.storage_and_layout();
        let sl_st = match &*sl_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("slots not metal"),
        };

        let po_off = po_l.start_offset() * elem_bytes;
        let va_off = va_l.start_offset() * elem_bytes;
        let pg_off = pg_l.start_offset() * 4;
        let sl_off = sl_l.start_offset() * 4;

        let encoder = metal_dev
            .command_encoder()
            .map_err(|e| anyhow!("batched_scatter encoder: {e}"))?;
        let _t = super::profiler::DispatchTimer::new("batched_scatter");
        encoder.set_label("velox.paged.batched_scatter");
        encoder.set_compute_pipeline_state(&pipeline);
        encoder.set_buffer(0, Some(po_st.buffer()), po_off);
        encoder.set_buffer(1, Some(va_st.buffer()), va_off);
        encoder.set_buffer(2, Some(pg_st.buffer()), pg_off);
        encoder.set_buffer(3, Some(sl_st.buffer()), sl_off);
        encoder.set_bytes(4, &h_dim_u);
        encoder.set_bytes(5, &s_dim_u);
        encoder.set_bytes(6, &d_dim_u);

        let grid = MTLSize {
            width: d,
            height: h,
            depth: n,
        };
        let tg_w = std::cmp::min(d, 32);
        let tg_h = std::cmp::min(h, 8);
        let tg = MTLSize {
            width: tg_w.max(1),
            height: tg_h.max(1),
            depth: 1,
        };
        encoder.dispatch_threads(grid, tg);
        drop(encoder);
    }
    Ok(())
}

#[cfg(not(all(target_os = "macos", feature = "candle-metal")))]
pub fn batched_scatter(
    _pool: &Tensor,
    _values: &Tensor,
    _page_ids: &Tensor,
    _slots: &Tensor,
) -> AnyResult<()> {
    bail!("batched_scatter is only available on macOS with candle-metal")
}

// =====================================================================
//   paged_prefill_attention
// =====================================================================

fn prefill_kernel_name(dtype: DType) -> AnyResult<&'static str> {
    Ok(match dtype {
        DType::F32 => "paged_prefill_attention_f32",
        DType::F16 => "paged_prefill_attention_f16",
        DType::BF16 => "paged_prefill_attention_bf16",
        other => bail!("paged_prefill_attention: unsupported dtype {other:?}"),
    })
}

/// Variable-length prefill attention against a paged KV pool.
///
///   q             : [total_q, H_q, D]
///   k_pool, v_pool: [P, H_kv, S, D]
///   block_table   : [N, MB]            u32
///   cu_seqlens    : [N + 1]            u32   (cumulative new_lens)
///   seq_id_per_q  : [total_q]          u32
///   kv_offsets    : [N]                u32   (abs pos of FIRST new query per seq)
///
/// Returns: [total_q, H_q, D]
#[cfg(all(target_os = "macos", feature = "candle-metal"))]
pub fn paged_prefill_attention(
    q: &Tensor,
    k_pool: &Tensor,
    v_pool: &Tensor,
    block_table: &Tensor,
    cu_seqlens: &Tensor,
    seq_id_per_q: &Tensor,
    kv_offsets: &Tensor,
    scale: f32,
    sliding_window: u32,
) -> AnyResult<Tensor> {
    let device = q.device().clone();
    let metal_dev = match &device {
        Device::Metal(d) => d.clone(),
        _ => bail!("paged_prefill_attention requires Metal"),
    };

    let (total_q, h_q, head_dim) = q.dims3()?;
    let (_p, h_kv, page_size, kd) = k_pool.dims4()?;
    if head_dim != kd {
        bail!("prefill: head_dim mismatch Q vs K pool");
    }
    if h_q % h_kv != 0 {
        bail!("prefill: H_q must be divisible by H_kv");
    }
    if head_dim > D_MAX {
        bail!("prefill: head_dim {head_dim} > D_MAX {D_MAX}");
    }
    if head_dim % 32 != 0 {
        bail!("prefill: head_dim {head_dim} must be a multiple of 32");
    }

    let (n_blk, max_blocks) = block_table.dims2()?;
    let (n_plus_1,) = cu_seqlens.dims1().map(|x| (x,))?;
    let (tq2,) = seq_id_per_q.dims1().map(|x| (x,))?;
    let (n_off,) = kv_offsets.dims1().map(|x| (x,))?;
    if n_plus_1 != n_blk + 1 || tq2 != total_q || n_off != n_blk {
        bail!(
            "prefill: shape mismatch (block_table N={n_blk}, cu_seqlens={n_plus_1}, seq_id_per_q={tq2}, kv_offsets={n_off})"
        );
    }

    let dtype = q.dtype();
    if k_pool.dtype() != dtype || v_pool.dtype() != dtype {
        bail!("prefill: Q/K/V dtype mismatch");
    }
    for (l, t) in [
        ("q", q),
        ("k_pool", k_pool),
        ("v_pool", v_pool),
        ("block_table", block_table),
        ("cu_seqlens", cu_seqlens),
        ("seq_id_per_q", seq_id_per_q),
        ("kv_offsets", kv_offsets),
    ] {
        if !t.is_contiguous() {
            bail!("prefill: {l} must be contiguous");
        }
    }
    if block_table.dtype() != DType::U32
        || cu_seqlens.dtype() != DType::U32
        || seq_id_per_q.dtype() != DType::U32
        || kv_offsets.dtype() != DType::U32
    {
        bail!("prefill: index tensors must be U32");
    }

    // SAFETY: kernel writes every output cell.
    let out = unsafe { Tensor::empty((total_q, h_q, head_dim), dtype, &device)? };
    let fn_name = prefill_kernel_name(dtype)?;
    let pipeline = ensure_pipeline(&metal_dev, fn_name)?;
    let elem_bytes = dtype.size_in_bytes();

    let h_q_u = h_q as u32;
    let h_kv_u = h_kv as u32;
    let head_dim_u = head_dim as u32;
    let page_size_u = page_size as u32;
    let max_blocks_u = max_blocks as u32;

    {
        let (q_st, q_l) = q.storage_and_layout();
        let q_st = match &*q_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("Q not metal"),
        };
        let (k_st, k_l) = k_pool.storage_and_layout();
        let k_st = match &*k_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("K not metal"),
        };
        let (v_st, v_l) = v_pool.storage_and_layout();
        let v_st = match &*v_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("V not metal"),
        };
        let (bt_st, bt_l) = block_table.storage_and_layout();
        let bt_st = match &*bt_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("block_table not metal"),
        };
        let (cu_st, cu_l) = cu_seqlens.storage_and_layout();
        let cu_st = match &*cu_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("cu_seqlens not metal"),
        };
        let (sq_st, sq_l) = seq_id_per_q.storage_and_layout();
        let sq_st = match &*sq_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("seq_id_per_q not metal"),
        };
        let (off_st, off_l) = kv_offsets.storage_and_layout();
        let off_st = match &*off_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("kv_offsets not metal"),
        };
        let (out_st, out_l) = out.storage_and_layout();
        let out_st = match &*out_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("out not metal"),
        };

        let q_off = q_l.start_offset() * elem_bytes;
        let k_off = k_l.start_offset() * elem_bytes;
        let v_off = v_l.start_offset() * elem_bytes;
        let bt_off = bt_l.start_offset() * 4;
        let cu_off = cu_l.start_offset() * 4;
        let sq_off = sq_l.start_offset() * 4;
        let off_off = off_l.start_offset() * 4;
        let out_off = out_l.start_offset() * elem_bytes;

        let encoder = metal_dev
            .command_encoder()
            .map_err(|e| anyhow!("prefill encoder: {e}"))?;
        let _t = super::profiler::DispatchTimer::new("prefill_attention");
        encoder.set_label("velox.paged.prefill_attention");
        encoder.set_compute_pipeline_state(&pipeline);
        encoder.set_buffer(0, Some(q_st.buffer()), q_off);
        encoder.set_buffer(1, Some(k_st.buffer()), k_off);
        encoder.set_buffer(2, Some(v_st.buffer()), v_off);
        encoder.set_buffer(3, Some(bt_st.buffer()), bt_off);
        encoder.set_buffer(4, Some(cu_st.buffer()), cu_off);
        encoder.set_buffer(5, Some(sq_st.buffer()), sq_off);
        encoder.set_buffer(6, Some(off_st.buffer()), off_off);
        encoder.set_buffer(7, Some(out_st.buffer()), out_off);
        encoder.set_bytes(8, &scale);
        encoder.set_bytes(9, &h_q_u);
        encoder.set_bytes(10, &h_kv_u);
        encoder.set_bytes(11, &head_dim_u);
        encoder.set_bytes(12, &page_size_u);
        encoder.set_bytes(13, &max_blocks_u);
        encoder.set_bytes(14, &sliding_window);

        let groups = MTLSize {
            width: total_q,
            height: h_q,
            depth: 1,
        };
        let tg = MTLSize {
            width: head_dim,
            height: 1,
            depth: 1,
        };
        encoder.dispatch_thread_groups(groups, tg);
        drop(encoder);
    }

    Ok(out)
}

#[cfg(not(all(target_os = "macos", feature = "candle-metal")))]
pub fn paged_prefill_attention(
    _q: &Tensor,
    _k_pool: &Tensor,
    _v_pool: &Tensor,
    _block_table: &Tensor,
    _cu_seqlens: &Tensor,
    _seq_id_per_q: &Tensor,
    _kv_offsets: &Tensor,
    _scale: f32,
    _sliding_window: u32,
) -> AnyResult<Tensor> {
    bail!("paged_prefill_attention is only available on macOS with candle-metal")
}

// =====================================================================
//   qmm_4bit  —  Rust wrapper + CPU reference
// =====================================================================

fn qmm_4bit_simdcoop_kernel_name(dtype: DType) -> AnyResult<&'static str> {
    Ok(match dtype {
        DType::F32 => "qmm_4bit_simdcoop_f32",
        DType::F16 => "qmm_4bit_simdcoop_f16",
        DType::BF16 => "qmm_4bit_simdcoop_bf16",
        other => bail!("qmm_4bit_simdcoop: unsupported dtype {other:?}"),
    })
}

fn qmm_4bit_kernel_name(dtype: DType) -> AnyResult<&'static str> {
    Ok(match dtype {
        DType::F32 => "qmm_4bit_f32",
        DType::F16 => "qmm_4bit_f16",
        DType::BF16 => "qmm_4bit_bf16",
        other => bail!("qmm_4bit: unsupported activation dtype {other:?}"),
    })
}

fn qmm_4bit_tiled_kernel_name(dtype: DType) -> AnyResult<&'static str> {
    Ok(match dtype {
        DType::F32 => "qmm_4bit_tiled_f32",
        DType::F16 => "qmm_4bit_tiled_f16",
        DType::BF16 => "qmm_4bit_tiled_bf16",
        other => bail!("qmm_4bit_tiled: unsupported activation dtype {other:?}"),
    })
}

/// M_MAX in the SIMD-reduce tiled kernel — must match MSL `#define M_MAX`.
const QMM_TILED_M_MAX: usize = 32;
/// TK in the SIMD-reduce tiled kernel — must match MSL `#define TK`.
const QMM_TILED_TK: usize = 32;

fn qmm_4bit_tg_kernel_name(dtype: DType) -> AnyResult<&'static str> {
    Ok(match dtype {
        DType::F32 => "qmm_4bit_tg_f32",
        DType::F16 => "qmm_4bit_tg_f16",
        DType::BF16 => "qmm_4bit_tg_bf16",
        other => bail!("qmm_4bit_tg: unsupported activation dtype {other:?}"),
    })
}

/// Output row tile of the threadgroup-tiled kernel — matches MSL `#define TM`.
const QMM_TG_TM: usize = 2;
/// Output col tile of the threadgroup-tiled kernel — matches MSL `#define TN`.
const QMM_TG_TN: usize = 32;
/// K block of the threadgroup-tiled kernel — matches MSL `#define BK` AND
/// the supported MLX-quant `group_size`.
const QMM_TG_BK: usize = 64;

/// Output row tile of the v2 multi-SIMD kernel — matches MSL `#define BM_V2`.
const QMM_V2_BM: usize = 32;
/// Output col tile of the v2 multi-SIMD kernel — matches MSL `#define BN_V2`.
const QMM_V2_BN: usize = 64;
/// K block of the v2 multi-SIMD kernel — matches MSL `#define BK_V2`.
const QMM_V2_BK: usize = 64;
/// Threads per TG for the v2 kernel — matches MSL `#define THREADS_V2`.
const QMM_V2_THREADS: usize = 64;

fn qmm_4bit_v2_kernel_name(dtype: DType) -> AnyResult<&'static str> {
    Ok(match dtype {
        DType::F32 => "qmm_4bit_v2_f32",
        DType::F16 => "qmm_4bit_v2_f16",
        DType::BF16 => "qmm_4bit_v2_bf16",
        other => bail!("qmm_4bit_v2: unsupported activation dtype {other:?}"),
    })
}

/// MLX-ported `qmv_fast` (bits=4, group_size=64) kernel name lookup.
fn qmv_fast_mlx_g64_kernel_name(dtype: DType) -> AnyResult<&'static str> {
    Ok(match dtype {
        DType::F32 => "qmv_fast_mlx_g64_f32",
        DType::F16 => "qmv_fast_mlx_g64_f16",
        DType::BF16 => "qmv_fast_mlx_g64_bf16",
        other => bail!("qmv_fast_mlx_g64: unsupported activation dtype {other:?}"),
    })
}

fn qmm_n_mlx_g64_kernel_name(dtype: DType) -> AnyResult<&'static str> {
    Ok(match dtype {
        DType::F32 => "qmm_n_mlx_g64_f32",
        DType::F16 => "qmm_n_mlx_g64_f16",
        DType::BF16 => "qmm_n_mlx_g64_bf16",
        other => bail!("qmm_n_mlx_g64: unsupported activation dtype {other:?}"),
    })
}

/// Fused RMSNorm + qmv_fast (bits=4, group_size=64) kernel name lookup.
fn fused_rmsnorm_qmv_fast_g64_kernel_name(dtype: DType) -> AnyResult<&'static str> {
    Ok(match dtype {
        DType::F32 => "fused_rmsnorm_qmv_fast_g64_f32",
        DType::F16 => "fused_rmsnorm_qmv_fast_g64_f16",
        DType::BF16 => "fused_rmsnorm_qmv_fast_g64_bf16",
        other => bail!("fused_rmsnorm_qmv_fast_g64: unsupported activation dtype {other:?}"),
    })
}

/// Fused RMSNorm + Q/K/V projections (bits=4, group_size=64) kernel name lookup.
fn fused_rmsnorm_qkv_fast_g64_kernel_name(dtype: DType) -> AnyResult<&'static str> {
    Ok(match dtype {
        DType::F32 => "fused_rmsnorm_qkv_fast_g64_f32",
        DType::F16 => "fused_rmsnorm_qkv_fast_g64_f16",
        DType::BF16 => "fused_rmsnorm_qkv_fast_g64_bf16",
        other => bail!("fused_rmsnorm_qkv_fast_g64: unsupported activation dtype {other:?}"),
    })
}

/// Fused SwiGLU (`silu(a) * b`) kernel name lookup.
fn fused_swiglu_kernel_name(dtype: DType) -> AnyResult<&'static str> {
    Ok(match dtype {
        DType::F32 => "fused_swiglu_f32",
        DType::F16 => "fused_swiglu_f16",
        DType::BF16 => "fused_swiglu_bf16",
        other => bail!("fused_swiglu: unsupported dtype {other:?}"),
    })
}

/// K block size of `qmv_fast_mlx_g64` (= values_per_thread × SIMD_SIZE).
/// K must be a multiple of this for the kernel to be eligible.
pub(crate) const QMV_FAST_MLX_BLOCK_K: usize = 512;
/// Output rows produced per threadgroup (= num_simdgroups × results_per_simdgroup).
/// N must be a multiple of this for the kernel to be eligible.
pub(crate) const QMV_FAST_MLX_ROWS_PER_TG: usize = 8;
/// The single group_size this kernel covers (bits is hard-coded to 4
/// in the MSL macro `MLX_QMV_FAST_4BIT_G64`).
pub(crate) const QMV_FAST_MLX_GROUP: usize = 64;

/// Dispatch the MLX-ported `qmv_fast` (bits=4, group_size=64) kernel.
///
/// Eligibility (caller already verified shapes match `qmm_4bit`):
///   * `m == 1`                       — single token decode
///   * `group_size == 64`
///   * `k % 512 == 0`
///   * `n % 8 == 0`
///   * `bias is None`                 — additive bias not supported by the
///                                      ported kernel; M=1 inference doesn't
///                                      need it for the standard projections
///                                      we target (q/k/v/o, gate/up/down).
///
/// Returns `Ok(Y)` of shape `[1, N]` on success.
#[cfg(all(target_os = "macos", feature = "candle-metal"))]
pub fn qmv_fast_mlx_g64(
    x: &Tensor,
    qweight: &Tensor,
    scales: &Tensor,
    biases: &Tensor,
    group_size: usize,
) -> AnyResult<Tensor> {
    let device = x.device().clone();
    let metal_dev = match &device {
        Device::Metal(d) => d.clone(),
        _ => bail!("qmv_fast_mlx_g64 requires Metal device"),
    };
    let (m, k) = x.dims2()?;
    let (n, _k_packed) = qweight.dims2()?;
    if m != 1 {
        bail!("qmv_fast_mlx_g64 requires M=1, got {m}");
    }
    if group_size != QMV_FAST_MLX_GROUP {
        bail!("qmv_fast_mlx_g64 requires group_size={QMV_FAST_MLX_GROUP}, got {group_size}");
    }
    if k % QMV_FAST_MLX_BLOCK_K != 0 {
        bail!("qmv_fast_mlx_g64 requires K % {QMV_FAST_MLX_BLOCK_K} == 0, got K={k}");
    }
    if n % QMV_FAST_MLX_ROWS_PER_TG != 0 {
        bail!("qmv_fast_mlx_g64 requires N % {QMV_FAST_MLX_ROWS_PER_TG} == 0, got N={n}");
    }

    let dtype = x.dtype();
    // SAFETY: kernel writes every output row.
    let out = unsafe { Tensor::empty((m, n), dtype, &device)? };
    let fn_name = qmv_fast_mlx_g64_kernel_name(dtype)?;
    let pipeline = ensure_pipeline(&metal_dev, fn_name)?;
    let elem_bytes = dtype.size_in_bytes();

    let k_u = k as u32;
    let n_u = n as u32;

    {
        let (x_st, x_l) = x.storage_and_layout();
        let x_st = match &*x_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("X not metal"),
        };
        let (qw_st, qw_l) = qweight.storage_and_layout();
        let qw_st = match &*qw_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("qweight not metal"),
        };
        let (sc_st, sc_l) = scales.storage_and_layout();
        let sc_st = match &*sc_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("scales not metal"),
        };
        let (bi_st, bi_l) = biases.storage_and_layout();
        let bi_st = match &*bi_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("biases not metal"),
        };
        let (out_st, out_l) = out.storage_and_layout();
        let out_st = match &*out_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("out not metal"),
        };

        let x_off = x_l.start_offset() * elem_bytes;
        let qw_off = qw_l.start_offset() * 4; // u32
        let sc_off = sc_l.start_offset() * elem_bytes;
        let bi_off = bi_l.start_offset() * elem_bytes;
        let out_off = out_l.start_offset() * elem_bytes;

        let encoder = metal_dev
            .command_encoder()
            .map_err(|e| anyhow!("qmv_fast_mlx_g64 encoder: {e}"))?;
        let _t = super::profiler::DispatchTimer::new("qmv_fast_mlx_g64");
        encoder.set_label("velox.paged.qmv_fast_mlx_g64");
        encoder.set_compute_pipeline_state(&pipeline);
        encoder.set_buffer(0, Some(qw_st.buffer()), qw_off);
        encoder.set_buffer(1, Some(sc_st.buffer()), sc_off);
        encoder.set_buffer(2, Some(bi_st.buffer()), bi_off);
        encoder.set_buffer(3, Some(x_st.buffer()), x_off);
        encoder.set_buffer(4, Some(out_st.buffer()), out_off);
        encoder.set_bytes(5, &k_u);
        encoder.set_bytes(6, &n_u);

        // Grid: (1, N/8, 1) TGs of 64 threads each (2 simdgroups × 32).
        let tg_count = MTLSize {
            width: 1,
            height: n / QMV_FAST_MLX_ROWS_PER_TG,
            depth: 1,
        };
        let threads_per_tg = MTLSize {
            width: 64,
            height: 1,
            depth: 1,
        };
        encoder.dispatch_thread_groups(tg_count, threads_per_tg);
        drop(encoder);
    }
    Ok(out)
}

/// Maximum M supported by `qmm_n_mlx_g64` (= M_MAX in the MSL kernel).
pub(crate) const QMM_N_MLX_M_MAX: usize = 16;

/// MLX-style M-extended qmv for batched int4 matmul, M ∈ [2, 8].
///
/// Same eligibility as `qmv_fast_mlx_g64` but generalised to small batch
/// dimensions: one threadgroup keeps M*4 register accumulators per
/// thread, so weights are loaded once and reused across all M rows.
/// At M=3 (Eagle3 D=2 verify) this is ~3× less W bandwidth than running
/// three separate `qmv_fast` dispatches.
///
/// Layout requirements:
///   * 2 ≤ M ≤ 8
///   * group_size = 64
///   * K % 512 == 0
///   * N % 8   == 0
///   * dtype ∈ {f32, f16, bf16}; X / scales / biases match
///
/// Buffers:
///   0: qweight  [N, K/8] U32
///   1: scales   [N, K/64]
///   2: biases   [N, K/64]
///   3: x        [M, K]
///   4: y        [M, N]
///   5: K (uint)
///   6: N (uint)
///   7: M (uint)
pub fn qmm_n_mlx_g64(
    x: &Tensor,
    qweight: &Tensor,
    scales: &Tensor,
    biases: &Tensor,
    group_size: usize,
) -> AnyResult<Tensor> {
    let device = x.device().clone();
    let metal_dev = match &device {
        Device::Metal(d) => d.clone(),
        _ => bail!("qmm_n_mlx_g64 requires Metal device"),
    };
    let (m, k) = x.dims2()?;
    let (n, _k_packed) = qweight.dims2()?;
    if !(2..=QMM_N_MLX_M_MAX).contains(&m) {
        bail!("qmm_n_mlx_g64 requires 2 ≤ M ≤ {QMM_N_MLX_M_MAX}, got M={m}");
    }
    if group_size != QMV_FAST_MLX_GROUP {
        bail!("qmm_n_mlx_g64 requires group_size={QMV_FAST_MLX_GROUP}, got {group_size}");
    }
    if k % QMV_FAST_MLX_BLOCK_K != 0 {
        bail!("qmm_n_mlx_g64 requires K % {QMV_FAST_MLX_BLOCK_K} == 0, got K={k}");
    }
    if n % QMV_FAST_MLX_ROWS_PER_TG != 0 {
        bail!("qmm_n_mlx_g64 requires N % {QMV_FAST_MLX_ROWS_PER_TG} == 0, got N={n}");
    }

    let dtype = x.dtype();
    // SAFETY: every (m, n) cell is written by the kernel (the simd_lid==0
    // lane of the simdgroup that owns rows [out_row, out_row+4)).
    let out = unsafe { Tensor::empty((m, n), dtype, &device)? };
    let fn_name = qmm_n_mlx_g64_kernel_name(dtype)?;
    let pipeline = ensure_pipeline(&metal_dev, fn_name)?;
    let elem_bytes = dtype.size_in_bytes();

    let k_u = k as u32;
    let n_u = n as u32;
    let m_u = m as u32;

    {
        let (x_st, x_l) = x.storage_and_layout();
        let x_st = match &*x_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("X not metal"),
        };
        let (qw_st, qw_l) = qweight.storage_and_layout();
        let qw_st = match &*qw_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("qweight not metal"),
        };
        let (sc_st, sc_l) = scales.storage_and_layout();
        let sc_st = match &*sc_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("scales not metal"),
        };
        let (bi_st, bi_l) = biases.storage_and_layout();
        let bi_st = match &*bi_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("biases not metal"),
        };
        let (out_st, out_l) = out.storage_and_layout();
        let out_st = match &*out_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("out not metal"),
        };

        let x_off = x_l.start_offset() * elem_bytes;
        let qw_off = qw_l.start_offset() * 4;
        let sc_off = sc_l.start_offset() * elem_bytes;
        let bi_off = bi_l.start_offset() * elem_bytes;
        let out_off = out_l.start_offset() * elem_bytes;

        let encoder = metal_dev
            .command_encoder()
            .map_err(|e| anyhow!("qmm_n_mlx_g64 encoder: {e}"))?;
        let _t = super::profiler::DispatchTimer::new("qmm_n_mlx_g64");
        encoder.set_label("velox.paged.qmm_n_mlx_g64");
        encoder.set_compute_pipeline_state(&pipeline);
        encoder.set_buffer(0, Some(qw_st.buffer()), qw_off);
        encoder.set_buffer(1, Some(sc_st.buffer()), sc_off);
        encoder.set_buffer(2, Some(bi_st.buffer()), bi_off);
        encoder.set_buffer(3, Some(x_st.buffer()), x_off);
        encoder.set_buffer(4, Some(out_st.buffer()), out_off);
        encoder.set_bytes(5, &k_u);
        encoder.set_bytes(6, &n_u);
        encoder.set_bytes(7, &m_u);

        let tg_count = MTLSize {
            width: 1,
            height: n / QMV_FAST_MLX_ROWS_PER_TG,
            depth: 1,
        };
        let threads_per_tg = MTLSize {
            width: 64,
            height: 1,
            depth: 1,
        };
        encoder.dispatch_thread_groups(tg_count, threads_per_tg);
        drop(encoder);
    }
    Ok(out)
}

/// Dispatch the fused RMSNorm + qmv_fast (bits=4, group_size=64) kernel.
///
/// Computes `Y = (RMSNorm(x; gamma, eps)) @ W^T` in a single Metal
/// dispatch, where W is 4-bit MLX-quantized.
///
///   x        : [1, K]                    activations, dtype T
///   gamma    : [K]                       RMSNorm per-channel gain, dtype T
///   eps      : f32                       RMSNorm epsilon
///   qweight  : [N, K/8]                  uint32 (8 packed Int4 per u32)
///   scales   : [N, K/64]                 dtype T
///   biases   : [N, K/64]                 dtype T  (= original w_min)
///
/// Eligibility (= same as `qmv_fast_mlx_g64`):
///   * `m == 1`                       — single-token decode
///   * `group_size == 64`
///   * `k % 512 == 0`
///   * `n % 8 == 0`
///   * `gamma.dims() == [k]`
///   * `bias is None`                 — additive bias not supported
///
/// Returns `Ok(Y)` of shape `[1, N]` on success.
#[cfg(all(target_os = "macos", feature = "candle-metal"))]
pub fn fused_rmsnorm_qmv_fast_g64(
    x: &Tensor,
    gamma: &Tensor,
    eps: f32,
    qweight: &Tensor,
    scales: &Tensor,
    biases: &Tensor,
    group_size: usize,
) -> AnyResult<Tensor> {
    let device = x.device().clone();
    let metal_dev = match &device {
        Device::Metal(d) => d.clone(),
        _ => bail!("fused_rmsnorm_qmv_fast_g64 requires Metal device"),
    };
    let (m, k) = x.dims2()?;
    let (n, _k_packed) = qweight.dims2()?;
    if m != 1 {
        bail!("fused_rmsnorm_qmv_fast_g64 requires M=1, got {m}");
    }
    if group_size != QMV_FAST_MLX_GROUP {
        bail!(
            "fused_rmsnorm_qmv_fast_g64 requires group_size={QMV_FAST_MLX_GROUP}, got {group_size}"
        );
    }
    if k % QMV_FAST_MLX_BLOCK_K != 0 {
        bail!("fused_rmsnorm_qmv_fast_g64 requires K % {QMV_FAST_MLX_BLOCK_K} == 0, got K={k}");
    }
    if n % QMV_FAST_MLX_ROWS_PER_TG != 0 {
        bail!("fused_rmsnorm_qmv_fast_g64 requires N % {QMV_FAST_MLX_ROWS_PER_TG} == 0, got N={n}");
    }
    let gamma_dims = gamma.dims();
    if gamma_dims != [k] {
        bail!(
            "fused_rmsnorm_qmv_fast_g64: gamma must be 1-D of len {k}, got {:?}",
            gamma_dims
        );
    }
    if x.dtype() != gamma.dtype() {
        bail!(
            "fused_rmsnorm_qmv_fast_g64: x dtype {:?} != gamma dtype {:?}",
            x.dtype(),
            gamma.dtype()
        );
    }

    let dtype = x.dtype();
    // SAFETY: kernel writes every output row.
    let out = unsafe { Tensor::empty((m, n), dtype, &device)? };
    let fn_name = fused_rmsnorm_qmv_fast_g64_kernel_name(dtype)?;
    let pipeline = ensure_pipeline(&metal_dev, fn_name)?;
    let elem_bytes = dtype.size_in_bytes();

    let k_u = k as u32;
    let n_u = n as u32;
    let eps_f = eps;

    {
        let (x_st, x_l) = x.storage_and_layout();
        let x_st = match &*x_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("X not metal"),
        };
        let (gm_st, gm_l) = gamma.storage_and_layout();
        let gm_st = match &*gm_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("gamma not metal"),
        };
        let (qw_st, qw_l) = qweight.storage_and_layout();
        let qw_st = match &*qw_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("qweight not metal"),
        };
        let (sc_st, sc_l) = scales.storage_and_layout();
        let sc_st = match &*sc_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("scales not metal"),
        };
        let (bi_st, bi_l) = biases.storage_and_layout();
        let bi_st = match &*bi_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("biases not metal"),
        };
        let (out_st, out_l) = out.storage_and_layout();
        let out_st = match &*out_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("out not metal"),
        };

        let x_off = x_l.start_offset() * elem_bytes;
        let gm_off = gm_l.start_offset() * elem_bytes;
        let qw_off = qw_l.start_offset() * 4;
        let sc_off = sc_l.start_offset() * elem_bytes;
        let bi_off = bi_l.start_offset() * elem_bytes;
        let out_off = out_l.start_offset() * elem_bytes;

        let encoder = metal_dev
            .command_encoder()
            .map_err(|e| anyhow!("fused_rmsnorm_qmv_fast_g64 encoder: {e}"))?;
        let _t = super::profiler::DispatchTimer::new("fused_rmsnorm_qmv_fast_g64");
        encoder.set_label("velox.paged.fused_rmsnorm_qmv_fast_g64");
        encoder.set_compute_pipeline_state(&pipeline);
        encoder.set_buffer(0, Some(qw_st.buffer()), qw_off);
        encoder.set_buffer(1, Some(sc_st.buffer()), sc_off);
        encoder.set_buffer(2, Some(bi_st.buffer()), bi_off);
        encoder.set_buffer(3, Some(x_st.buffer()), x_off);
        encoder.set_buffer(4, Some(out_st.buffer()), out_off);
        encoder.set_buffer(5, Some(gm_st.buffer()), gm_off);
        encoder.set_bytes(6, &k_u);
        encoder.set_bytes(7, &n_u);
        encoder.set_bytes(8, &eps_f);
        // Threadgroup scratch: 2 floats (one partial sum per simdgroup +
        // scale broadcast slot).  Allocate 16 bytes (4 floats) for safe
        // alignment.
        encoder.set_threadgroup_memory_length(0, 16);

        let tg_count = MTLSize {
            width: 1,
            height: n / QMV_FAST_MLX_ROWS_PER_TG,
            depth: 1,
        };
        let threads_per_tg = MTLSize {
            width: 64,
            height: 1,
            depth: 1,
        };
        encoder.dispatch_thread_groups(tg_count, threads_per_tg);
        drop(encoder);
    }
    Ok(out)
}

/// Dispatch the 3-way fused RMSNorm + Q/K/V projections kernel.
///
/// Computes, in a single Metal dispatch:
///
/// ```text
///   h  = RMSNorm(x; gamma, eps)
///   Yq = h @ Wq^T
///   Yk = h @ Wk^T
///   Yv = h @ Wv^T
/// ```
///
/// where `Wq, Wk, Wv` are independently 4-bit MLX-quantized.
///
/// All three projections share `x`, `gamma`, and `eps`. Each is allowed
/// a different output dimension (typical: `n_q = num_heads*head_dim`,
/// `n_k = n_v = num_kv_heads*head_dim`).
///
/// Eligibility:
///   * `m == 1`                       — single-token decode
///   * `group_size == 64`
///   * `k % 512 == 0`
///   * `n_q % 8 == 0 && n_k % 8 == 0 && n_v % 8 == 0`
///   * `gamma.dims() == [k]`
///
/// Returns `Ok((Yq, Yk, Yv))` of shapes `[1, n_q]`, `[1, n_k]`, `[1, n_v]`.
///
/// End-to-end decode uses this only when `VELOX_FUSED_QKV=1` (see README); the
/// default path calls [`fused_rmsnorm_qmv_fast_g64`] three times for better
/// single-stream throughput on current hardware.
#[cfg(all(target_os = "macos", feature = "candle-metal"))]
#[allow(clippy::too_many_arguments)]
pub fn fused_rmsnorm_qkv_fast_g64(
    x: &Tensor,
    gamma: &Tensor,
    eps: f32,
    qweight_q: &Tensor,
    scales_q: &Tensor,
    biases_q: &Tensor,
    qweight_k: &Tensor,
    scales_k: &Tensor,
    biases_k: &Tensor,
    qweight_v: &Tensor,
    scales_v: &Tensor,
    biases_v: &Tensor,
    group_size: usize,
) -> AnyResult<(Tensor, Tensor, Tensor)> {
    let device = x.device().clone();
    let metal_dev = match &device {
        Device::Metal(d) => d.clone(),
        _ => bail!("fused_rmsnorm_qkv_fast_g64 requires Metal device"),
    };
    let (m, k) = x.dims2()?;
    let (n_q, _) = qweight_q.dims2()?;
    let (n_k, _) = qweight_k.dims2()?;
    let (n_v, _) = qweight_v.dims2()?;
    if m != 1 {
        bail!("fused_rmsnorm_qkv_fast_g64 requires M=1, got {m}");
    }
    if group_size != QMV_FAST_MLX_GROUP {
        bail!(
            "fused_rmsnorm_qkv_fast_g64 requires group_size={QMV_FAST_MLX_GROUP}, got {group_size}"
        );
    }
    if k % QMV_FAST_MLX_BLOCK_K != 0 {
        bail!("fused_rmsnorm_qkv_fast_g64 requires K % {QMV_FAST_MLX_BLOCK_K} == 0, got K={k}");
    }
    for (label, n) in [("n_q", n_q), ("n_k", n_k), ("n_v", n_v)] {
        if n % QMV_FAST_MLX_ROWS_PER_TG != 0 {
            bail!(
                "fused_rmsnorm_qkv_fast_g64 requires {label} % {QMV_FAST_MLX_ROWS_PER_TG} == 0, got {label}={n}"
            );
        }
    }
    let gamma_dims = gamma.dims();
    if gamma_dims != [k] {
        bail!(
            "fused_rmsnorm_qkv_fast_g64: gamma must be 1-D of len {k}, got {:?}",
            gamma_dims
        );
    }
    if x.dtype() != gamma.dtype() {
        bail!(
            "fused_rmsnorm_qkv_fast_g64: x dtype {:?} != gamma dtype {:?}",
            x.dtype(),
            gamma.dtype()
        );
    }

    let dtype = x.dtype();
    // SAFETY: each output tensor is fully written by the kernel below
    // (one `simd_sum` per output row, one row per simdgroup); no read of
    // uninit memory. Skipping the `zeros_impl` blit fill saves 3 dispatches
    // per call (84/token over a 28-layer Qwen3-0.6B forward).
    let out_q = unsafe { Tensor::empty((m, n_q), dtype, &device)? };
    let out_k = unsafe { Tensor::empty((m, n_k), dtype, &device)? };
    let out_v = unsafe { Tensor::empty((m, n_v), dtype, &device)? };
    let fn_name = fused_rmsnorm_qkv_fast_g64_kernel_name(dtype)?;
    let pipeline = ensure_pipeline(&metal_dev, fn_name)?;
    let elem_bytes = dtype.size_in_bytes();

    let k_u = k as u32;
    let n_q_u = n_q as u32;
    let n_k_u = n_k as u32;
    let n_v_u = n_v as u32;
    let eps_f = eps;

    {
        let (x_st, x_l) = x.storage_and_layout();
        let x_st = match &*x_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("X not metal"),
        };
        let (gm_st, gm_l) = gamma.storage_and_layout();
        let gm_st = match &*gm_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("gamma not metal"),
        };
        let (qwq_st, qwq_l) = qweight_q.storage_and_layout();
        let qwq_st = match &*qwq_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("qweight_q not metal"),
        };
        let (scq_st, scq_l) = scales_q.storage_and_layout();
        let scq_st = match &*scq_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("scales_q not metal"),
        };
        let (biq_st, biq_l) = biases_q.storage_and_layout();
        let biq_st = match &*biq_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("biases_q not metal"),
        };
        let (qwk_st, qwk_l) = qweight_k.storage_and_layout();
        let qwk_st = match &*qwk_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("qweight_k not metal"),
        };
        let (sck_st, sck_l) = scales_k.storage_and_layout();
        let sck_st = match &*sck_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("scales_k not metal"),
        };
        let (bik_st, bik_l) = biases_k.storage_and_layout();
        let bik_st = match &*bik_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("biases_k not metal"),
        };
        let (qwv_st, qwv_l) = qweight_v.storage_and_layout();
        let qwv_st = match &*qwv_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("qweight_v not metal"),
        };
        let (scv_st, scv_l) = scales_v.storage_and_layout();
        let scv_st = match &*scv_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("scales_v not metal"),
        };
        let (biv_st, biv_l) = biases_v.storage_and_layout();
        let biv_st = match &*biv_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("biases_v not metal"),
        };
        let (yq_st, yq_l) = out_q.storage_and_layout();
        let yq_st = match &*yq_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("y_q not metal"),
        };
        let (yk_st, yk_l) = out_k.storage_and_layout();
        let yk_st = match &*yk_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("y_k not metal"),
        };
        let (yv_st, yv_l) = out_v.storage_and_layout();
        let yv_st = match &*yv_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("y_v not metal"),
        };

        let x_off = x_l.start_offset() * elem_bytes;
        let gm_off = gm_l.start_offset() * elem_bytes;
        let qwq_off = qwq_l.start_offset() * 4;
        let scq_off = scq_l.start_offset() * elem_bytes;
        let biq_off = biq_l.start_offset() * elem_bytes;
        let qwk_off = qwk_l.start_offset() * 4;
        let sck_off = sck_l.start_offset() * elem_bytes;
        let bik_off = bik_l.start_offset() * elem_bytes;
        let qwv_off = qwv_l.start_offset() * 4;
        let scv_off = scv_l.start_offset() * elem_bytes;
        let biv_off = biv_l.start_offset() * elem_bytes;
        let yq_off = yq_l.start_offset() * elem_bytes;
        let yk_off = yk_l.start_offset() * elem_bytes;
        let yv_off = yv_l.start_offset() * elem_bytes;

        let encoder = metal_dev
            .command_encoder()
            .map_err(|e| anyhow!("fused_rmsnorm_qkv_fast_g64 encoder: {e}"))?;
        let _t = super::profiler::DispatchTimer::new("fused_rmsnorm_qkv_fast_g64");
        encoder.set_label("velox.paged.fused_rmsnorm_qkv_fast_g64");
        encoder.set_compute_pipeline_state(&pipeline);
        encoder.set_buffer(0, Some(qwq_st.buffer()), qwq_off);
        encoder.set_buffer(1, Some(scq_st.buffer()), scq_off);
        encoder.set_buffer(2, Some(biq_st.buffer()), biq_off);
        encoder.set_buffer(3, Some(qwk_st.buffer()), qwk_off);
        encoder.set_buffer(4, Some(sck_st.buffer()), sck_off);
        encoder.set_buffer(5, Some(bik_st.buffer()), bik_off);
        encoder.set_buffer(6, Some(qwv_st.buffer()), qwv_off);
        encoder.set_buffer(7, Some(scv_st.buffer()), scv_off);
        encoder.set_buffer(8, Some(biv_st.buffer()), biv_off);
        encoder.set_buffer(9, Some(x_st.buffer()), x_off);
        encoder.set_buffer(10, Some(yq_st.buffer()), yq_off);
        encoder.set_buffer(11, Some(yk_st.buffer()), yk_off);
        encoder.set_buffer(12, Some(yv_st.buffer()), yv_off);
        encoder.set_buffer(13, Some(gm_st.buffer()), gm_off);
        encoder.set_bytes(14, &k_u);
        encoder.set_bytes(15, &n_q_u);
        encoder.set_bytes(16, &n_k_u);
        encoder.set_bytes(17, &n_v_u);
        encoder.set_bytes(18, &eps_f);
        encoder.set_threadgroup_memory_length(0, 16);

        let total_rows = n_q + n_k + n_v;
        let tg_count = MTLSize {
            width: 1,
            height: total_rows / QMV_FAST_MLX_ROWS_PER_TG,
            depth: 1,
        };
        let threads_per_tg = MTLSize {
            width: 64,
            height: 1,
            depth: 1,
        };
        encoder.dispatch_thread_groups(tg_count, threads_per_tg);
        drop(encoder);
    }
    Ok((out_q, out_k, out_v))
}

// ---------------------------------------------------------------------
//  fused_rmsnorm_qkv_rope_decode_g64 — Sprint 1 / Fusion A
// ---------------------------------------------------------------------

#[cfg(all(target_os = "macos", feature = "candle-metal"))]
fn fused_rmsnorm_qkv_rope_decode_g64_kernel_name(dtype: DType) -> AnyResult<&'static str> {
    Ok(match dtype {
        DType::F32 => "fused_rmsnorm_qkv_rope_decode_g64_f32",
        DType::F16 => "fused_rmsnorm_qkv_rope_decode_g64_f16",
        DType::BF16 => "fused_rmsnorm_qkv_rope_decode_g64_bf16",
        other => bail!("fused_rmsnorm_qkv_rope_decode_g64: unsupported dtype {other:?}"),
    })
}

/// Single-dispatch fusion of (RMSNorm + Q/K/V projection + per-head q_norm
/// + per-head k_norm + RoPE) for **single-token decode**.
///
/// Replaces this 3-dispatch chain on the Qwen3-style hot path:
///
/// ```text
///   (Yq, Yk, Yv) = fused_rmsnorm_qkv_fast_g64(x, gamma_in, ...)
///   fused_rmsnorm_rope_decode(Yq, gamma_q, cos, sin, positions, ...)   // in-place
///   fused_rmsnorm_rope_decode(Yk, gamma_k, cos, sin, positions, ...)   // in-place
/// ```
///
/// with a single Metal dispatch.  At ~40 µs per dispatch on M2 Max this
/// saves -2*28 ≈ -56 dispatches (-2.2 ms) per Qwen3-0.6B forward.
///
/// ### Eligibility (validated by caller)
///   * `m == 1`                         — single-token decode
///   * `group_size == 64`
///   * `head_dim` is a multiple of 32 and divides `n_q`, `n_k`, `n_v`
///   * `gamma_in.dims() == [k]`,  `gamma_q.dims() == gamma_k.dims() == [head_dim]`
///   * `positions.dims() == [m]`        (u32 absolute KV position per token)
///   * `cos_tab.dims() == sin_tab.dims() == [_, head_dim/2]`
///
/// ### Returns
///   `Ok((Yq, Yk, Yv))` of shapes `[1, n_q]`, `[1, n_k]`, `[1, n_v]`,
///   with q/k already RoPE-rotated and per-head normalized.
#[cfg(all(target_os = "macos", feature = "candle-metal"))]
#[allow(clippy::too_many_arguments)]
pub fn fused_rmsnorm_qkv_rope_decode_g64(
    x: &Tensor,
    gamma_in: &Tensor,
    eps_in: f32,
    qweight_q: &Tensor,
    scales_q: &Tensor,
    biases_q: &Tensor,
    qweight_k: &Tensor,
    scales_k: &Tensor,
    biases_k: &Tensor,
    qweight_v: &Tensor,
    scales_v: &Tensor,
    biases_v: &Tensor,
    gamma_q: &Tensor,
    gamma_k: &Tensor,
    eps_qk: f32,
    cos_tab: &Tensor,
    sin_tab: &Tensor,
    positions: &Tensor,
    head_dim: usize,
    num_heads_q: usize,
    num_heads_kv: usize,
    group_size: usize,
) -> AnyResult<(Tensor, Tensor, Tensor)> {
    let device = x.device().clone();
    let metal_dev = match &device {
        Device::Metal(d) => d.clone(),
        _ => bail!("fused_rmsnorm_qkv_rope_decode_g64 requires Metal device"),
    };
    let (m, k) = x.dims2()?;
    let (n_q, _) = qweight_q.dims2()?;
    let (n_k, _) = qweight_k.dims2()?;
    let (n_v, _) = qweight_v.dims2()?;

    if m != 1 {
        bail!("fused_rmsnorm_qkv_rope_decode_g64 requires M=1, got {m}");
    }
    if group_size != QMV_FAST_MLX_GROUP {
        bail!(
            "fused_rmsnorm_qkv_rope_decode_g64 requires group_size={QMV_FAST_MLX_GROUP}, got {group_size}"
        );
    }
    if k % QMV_FAST_MLX_BLOCK_K != 0 {
        bail!(
            "fused_rmsnorm_qkv_rope_decode_g64 requires K % {QMV_FAST_MLX_BLOCK_K} == 0, got K={k}"
        );
    }
    if head_dim % 32 != 0 {
        bail!("fused_rmsnorm_qkv_rope_decode_g64 requires head_dim % 32 == 0, got {head_dim}");
    }
    if n_q != num_heads_q * head_dim {
        bail!(
            "fused_rmsnorm_qkv_rope_decode_g64: n_q={n_q} != num_heads_q*head_dim ({})",
            num_heads_q * head_dim
        );
    }
    if n_k != num_heads_kv * head_dim || n_v != num_heads_kv * head_dim {
        bail!(
            "fused_rmsnorm_qkv_rope_decode_g64: n_k={n_k} or n_v={n_v} != num_heads_kv*head_dim ({})",
            num_heads_kv * head_dim
        );
    }
    let gamma_in_dims = gamma_in.dims();
    if gamma_in_dims != [k] {
        bail!(
            "fused_rmsnorm_qkv_rope_decode_g64: gamma_in must be [{k}], got {:?}",
            gamma_in_dims
        );
    }
    if gamma_q.dims() != [head_dim] || gamma_k.dims() != [head_dim] {
        bail!(
            "fused_rmsnorm_qkv_rope_decode_g64: gamma_q/k must be [{head_dim}], got {:?} and {:?}",
            gamma_q.dims(),
            gamma_k.dims()
        );
    }
    if positions.dims() != [m] {
        bail!(
            "fused_rmsnorm_qkv_rope_decode_g64: positions must be [{m}], got {:?}",
            positions.dims()
        );
    }
    if positions.dtype() != DType::U32 {
        bail!(
            "fused_rmsnorm_qkv_rope_decode_g64: positions must be u32, got {:?}",
            positions.dtype()
        );
    }
    let cos_dims = cos_tab.dims();
    let sin_dims = sin_tab.dims();
    let half_d = head_dim / 2;
    if cos_dims.len() != 2 || cos_dims[1] != half_d {
        bail!(
            "fused_rmsnorm_qkv_rope_decode_g64: cos_tab must be [_, {half_d}], got {:?}",
            cos_dims
        );
    }
    if sin_dims != cos_dims {
        bail!("fused_rmsnorm_qkv_rope_decode_g64: cos and sin must have same shape");
    }
    let dtype = x.dtype();
    if gamma_in.dtype() != dtype
        || gamma_q.dtype() != dtype
        || gamma_k.dtype() != dtype
        || cos_tab.dtype() != dtype
        || sin_tab.dtype() != dtype
    {
        bail!(
            "fused_rmsnorm_qkv_rope_decode_g64: x, gamma_in/q/k, cos, sin must share dtype, got x={:?}",
            dtype
        );
    }

    // SAFETY: kernel writes every output element exactly once (1 thread = 1
    // channel for V; 1 thread writes 2 channels for Q/K via the RoPE pair).
    let out_q = unsafe { Tensor::empty((m, n_q), dtype, &device)? };
    let out_k = unsafe { Tensor::empty((m, n_k), dtype, &device)? };
    let out_v = unsafe { Tensor::empty((m, n_v), dtype, &device)? };

    let fn_name = fused_rmsnorm_qkv_rope_decode_g64_kernel_name(dtype)?;
    let pipeline = ensure_pipeline(&metal_dev, fn_name)?;
    let elem_bytes = dtype.size_in_bytes();

    let cos_stride_u = cos_dims[1] as u32;
    let in_vec_size_u = k as u32;
    let n_heads_q_u = num_heads_q as u32;
    let n_heads_kv_u = num_heads_kv as u32;
    let head_dim_u = head_dim as u32;
    let eps_in_f = eps_in;
    let eps_qk_f = eps_qk;

    {
        let (x_st, x_l) = x.storage_and_layout();
        let x_st = match &*x_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("X not metal"),
        };
        let (gin_st, gin_l) = gamma_in.storage_and_layout();
        let gin_st = match &*gin_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("gamma_in not metal"),
        };
        let (gq_st, gq_l) = gamma_q.storage_and_layout();
        let gq_st = match &*gq_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("gamma_q not metal"),
        };
        let (gk_st, gk_l) = gamma_k.storage_and_layout();
        let gk_st = match &*gk_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("gamma_k not metal"),
        };
        let (cos_st, cos_l) = cos_tab.storage_and_layout();
        let cos_st = match &*cos_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("cos_tab not metal"),
        };
        let (sin_st, sin_l) = sin_tab.storage_and_layout();
        let sin_st = match &*sin_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("sin_tab not metal"),
        };
        let (pos_st, pos_l) = positions.storage_and_layout();
        let pos_st = match &*pos_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("positions not metal"),
        };
        let (qwq_st, qwq_l) = qweight_q.storage_and_layout();
        let qwq_st = match &*qwq_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("qweight_q not metal"),
        };
        let (scq_st, scq_l) = scales_q.storage_and_layout();
        let scq_st = match &*scq_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("scales_q not metal"),
        };
        let (biq_st, biq_l) = biases_q.storage_and_layout();
        let biq_st = match &*biq_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("biases_q not metal"),
        };
        let (qwk_st, qwk_l) = qweight_k.storage_and_layout();
        let qwk_st = match &*qwk_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("qweight_k not metal"),
        };
        let (sck_st, sck_l) = scales_k.storage_and_layout();
        let sck_st = match &*sck_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("scales_k not metal"),
        };
        let (bik_st, bik_l) = biases_k.storage_and_layout();
        let bik_st = match &*bik_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("biases_k not metal"),
        };
        let (qwv_st, qwv_l) = qweight_v.storage_and_layout();
        let qwv_st = match &*qwv_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("qweight_v not metal"),
        };
        let (scv_st, scv_l) = scales_v.storage_and_layout();
        let scv_st = match &*scv_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("scales_v not metal"),
        };
        let (biv_st, biv_l) = biases_v.storage_and_layout();
        let biv_st = match &*biv_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("biases_v not metal"),
        };
        let (yq_st, yq_l) = out_q.storage_and_layout();
        let yq_st = match &*yq_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("y_q not metal"),
        };
        let (yk_st, yk_l) = out_k.storage_and_layout();
        let yk_st = match &*yk_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("y_k not metal"),
        };
        let (yv_st, yv_l) = out_v.storage_and_layout();
        let yv_st = match &*yv_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("y_v not metal"),
        };

        let x_off = x_l.start_offset() * elem_bytes;
        let gin_off = gin_l.start_offset() * elem_bytes;
        let gq_off = gq_l.start_offset() * elem_bytes;
        let gk_off = gk_l.start_offset() * elem_bytes;
        let cos_off = cos_l.start_offset() * elem_bytes;
        let sin_off = sin_l.start_offset() * elem_bytes;
        let pos_off = pos_l.start_offset() * 4;
        let qwq_off = qwq_l.start_offset() * 4;
        let scq_off = scq_l.start_offset() * elem_bytes;
        let biq_off = biq_l.start_offset() * elem_bytes;
        let qwk_off = qwk_l.start_offset() * 4;
        let sck_off = sck_l.start_offset() * elem_bytes;
        let bik_off = bik_l.start_offset() * elem_bytes;
        let qwv_off = qwv_l.start_offset() * 4;
        let scv_off = scv_l.start_offset() * elem_bytes;
        let biv_off = biv_l.start_offset() * elem_bytes;
        let yq_off = yq_l.start_offset() * elem_bytes;
        let yk_off = yk_l.start_offset() * elem_bytes;
        let yv_off = yv_l.start_offset() * elem_bytes;

        let encoder = metal_dev
            .command_encoder()
            .map_err(|e| anyhow!("fused_rmsnorm_qkv_rope_decode_g64 encoder: {e}"))?;
        let _t = super::profiler::DispatchTimer::new("fused_rmsnorm_qkv_rope_decode_g64");
        encoder.set_label("velox.paged.fused_rmsnorm_qkv_rope_decode_g64");
        encoder.set_compute_pipeline_state(&pipeline);
        encoder.set_buffer(0, Some(qwq_st.buffer()), qwq_off);
        encoder.set_buffer(1, Some(scq_st.buffer()), scq_off);
        encoder.set_buffer(2, Some(biq_st.buffer()), biq_off);
        encoder.set_buffer(3, Some(qwk_st.buffer()), qwk_off);
        encoder.set_buffer(4, Some(sck_st.buffer()), sck_off);
        encoder.set_buffer(5, Some(bik_st.buffer()), bik_off);
        encoder.set_buffer(6, Some(qwv_st.buffer()), qwv_off);
        encoder.set_buffer(7, Some(scv_st.buffer()), scv_off);
        encoder.set_buffer(8, Some(biv_st.buffer()), biv_off);
        encoder.set_buffer(9, Some(x_st.buffer()), x_off);
        encoder.set_buffer(10, Some(yq_st.buffer()), yq_off);
        encoder.set_buffer(11, Some(yk_st.buffer()), yk_off);
        encoder.set_buffer(12, Some(yv_st.buffer()), yv_off);
        encoder.set_buffer(13, Some(gin_st.buffer()), gin_off);
        encoder.set_buffer(14, Some(gq_st.buffer()), gq_off);
        encoder.set_buffer(15, Some(gk_st.buffer()), gk_off);
        encoder.set_buffer(16, Some(cos_st.buffer()), cos_off);
        encoder.set_buffer(17, Some(sin_st.buffer()), sin_off);
        encoder.set_buffer(18, Some(pos_st.buffer()), pos_off);
        encoder.set_bytes(19, &in_vec_size_u);
        encoder.set_bytes(20, &n_heads_q_u);
        encoder.set_bytes(21, &n_heads_kv_u);
        encoder.set_bytes(22, &head_dim_u);
        encoder.set_bytes(23, &cos_stride_u);
        encoder.set_bytes(24, &eps_in_f);
        encoder.set_bytes(25, &eps_qk_f);
        // Threadgroup memory: x_norm[K] + head_buf[head_dim] + small_scratch[8] floats.
        let tg_mem_bytes = (k + head_dim + 8) * 4;
        encoder.set_threadgroup_memory_length(0, tg_mem_bytes);

        let tg_count = MTLSize {
            width: m,
            height: num_heads_q + 2 * num_heads_kv,
            depth: 1,
        };
        let threads_per_tg = MTLSize {
            width: head_dim,
            height: 1,
            depth: 1,
        };
        encoder.dispatch_thread_groups(tg_count, threads_per_tg);
        drop(encoder);
    }
    Ok((out_q, out_k, out_v))
}

/// Fused RMSNorm + 2-way (gate, up) projection (bits=4, group_size=64).
///
/// Computes
///   `Y_gate = RMSNorm(x; gamma, eps) @ W_gate^T`
///   `Y_up   = RMSNorm(x; gamma, eps) @ W_up^T`
/// in a **single** Metal dispatch by piggybacking on the same MSL kernel
/// as [`fused_rmsnorm_qkv_fast_g64`] with `n_v = 0` — the "V" branch
/// early-returns and never touches its buffers, so we pass `qweight_q` /
/// `scales_q` / `biases_q` and the `Yq` output as harmless dummies for
/// the V slots.  Saves 1 dispatch per MLP layer vs the previous two
/// `fused_rmsnorm_qmv_fast_g64` calls (the RMS reduction was being
/// computed twice).
///
/// Eligibility: same as [`fused_rmsnorm_qkv_fast_g64`] minus the V check.
///
/// Returns `Ok((Y_gate, Y_up))` of shapes `[1, n_gate]`, `[1, n_up]`.
#[cfg(all(target_os = "macos", feature = "candle-metal"))]
#[allow(clippy::too_many_arguments)]
pub fn fused_rmsnorm_gate_up_fast_g64(
    x: &Tensor,
    gamma: &Tensor,
    eps: f32,
    qweight_gate: &Tensor,
    scales_gate: &Tensor,
    biases_gate: &Tensor,
    qweight_up: &Tensor,
    scales_up: &Tensor,
    biases_up: &Tensor,
    group_size: usize,
) -> AnyResult<(Tensor, Tensor)> {
    let device = x.device().clone();
    let metal_dev = match &device {
        Device::Metal(d) => d.clone(),
        _ => bail!("fused_rmsnorm_gate_up_fast_g64 requires Metal device"),
    };
    let (m, k) = x.dims2()?;
    let (n_gate, _) = qweight_gate.dims2()?;
    let (n_up, _) = qweight_up.dims2()?;
    if m != 1 {
        bail!("fused_rmsnorm_gate_up_fast_g64 requires M=1, got {m}");
    }
    if group_size != QMV_FAST_MLX_GROUP {
        bail!(
            "fused_rmsnorm_gate_up_fast_g64 requires group_size={QMV_FAST_MLX_GROUP}, got {group_size}"
        );
    }
    if k % QMV_FAST_MLX_BLOCK_K != 0 {
        bail!("fused_rmsnorm_gate_up_fast_g64 requires K % {QMV_FAST_MLX_BLOCK_K} == 0, got K={k}");
    }
    for (label, n) in [("n_gate", n_gate), ("n_up", n_up)] {
        if n % QMV_FAST_MLX_ROWS_PER_TG != 0 {
            bail!(
                "fused_rmsnorm_gate_up_fast_g64 requires {label} % {QMV_FAST_MLX_ROWS_PER_TG} == 0, got {label}={n}"
            );
        }
    }
    let gamma_dims = gamma.dims();
    if gamma_dims != [k] {
        bail!(
            "fused_rmsnorm_gate_up_fast_g64: gamma must be 1-D of len {k}, got {:?}",
            gamma_dims
        );
    }
    if x.dtype() != gamma.dtype() {
        bail!(
            "fused_rmsnorm_gate_up_fast_g64: x dtype {:?} != gamma dtype {:?}",
            x.dtype(),
            gamma.dtype()
        );
    }

    let dtype = x.dtype();
    // SAFETY: outputs fully written by the kernel; no read of uninit.
    // Saves 2 blit fills per MLP layer (56/token over a 28-layer Qwen3-0.6B).
    let out_gate = unsafe { Tensor::empty((m, n_gate), dtype, &device)? };
    let out_up = unsafe { Tensor::empty((m, n_up), dtype, &device)? };
    // Reuse the 3-way QKV kernel binary (same MSL).
    let fn_name = fused_rmsnorm_qkv_fast_g64_kernel_name(dtype)?;
    let pipeline = ensure_pipeline(&metal_dev, fn_name)?;
    let elem_bytes = dtype.size_in_bytes();

    let k_u = k as u32;
    let n_gate_u = n_gate as u32;
    let n_up_u = n_up as u32;
    let n_v_u: u32 = 0;
    let eps_f = eps;

    {
        let (x_st, x_l) = x.storage_and_layout();
        let x_st = match &*x_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("X not metal"),
        };
        let (gm_st, gm_l) = gamma.storage_and_layout();
        let gm_st = match &*gm_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("gamma not metal"),
        };
        let (qwg_st, qwg_l) = qweight_gate.storage_and_layout();
        let qwg_st = match &*qwg_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("qweight_gate not metal"),
        };
        let (scg_st, scg_l) = scales_gate.storage_and_layout();
        let scg_st = match &*scg_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("scales_gate not metal"),
        };
        let (big_st, big_l) = biases_gate.storage_and_layout();
        let big_st = match &*big_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("biases_gate not metal"),
        };
        let (qwu_st, qwu_l) = qweight_up.storage_and_layout();
        let qwu_st = match &*qwu_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("qweight_up not metal"),
        };
        let (scu_st, scu_l) = scales_up.storage_and_layout();
        let scu_st = match &*scu_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("scales_up not metal"),
        };
        let (biu_st, biu_l) = biases_up.storage_and_layout();
        let biu_st = match &*biu_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("biases_up not metal"),
        };
        let (yg_st, yg_l) = out_gate.storage_and_layout();
        let yg_st = match &*yg_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("y_gate not metal"),
        };
        let (yu_st, yu_l) = out_up.storage_and_layout();
        let yu_st = match &*yu_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("y_up not metal"),
        };

        let x_off = x_l.start_offset() * elem_bytes;
        let gm_off = gm_l.start_offset() * elem_bytes;
        let qwg_off = qwg_l.start_offset() * 4;
        let scg_off = scg_l.start_offset() * elem_bytes;
        let big_off = big_l.start_offset() * elem_bytes;
        let qwu_off = qwu_l.start_offset() * 4;
        let scu_off = scu_l.start_offset() * elem_bytes;
        let biu_off = biu_l.start_offset() * elem_bytes;
        let yg_off = yg_l.start_offset() * elem_bytes;
        let yu_off = yu_l.start_offset() * elem_bytes;

        let encoder = metal_dev
            .command_encoder()
            .map_err(|e| anyhow!("fused_rmsnorm_gate_up_fast_g64 encoder: {e}"))?;
        let _t = super::profiler::DispatchTimer::new("fused_rmsnorm_gate_up_fast_g64");
        encoder.set_label("velox.paged.fused_rmsnorm_gate_up_fast_g64");
        encoder.set_compute_pipeline_state(&pipeline);
        // Slot Q := gate, slot K := up, slot V := unused (n_v=0 → no dispatch).
        encoder.set_buffer(0, Some(qwg_st.buffer()), qwg_off);
        encoder.set_buffer(1, Some(scg_st.buffer()), scg_off);
        encoder.set_buffer(2, Some(big_st.buffer()), big_off);
        encoder.set_buffer(3, Some(qwu_st.buffer()), qwu_off);
        encoder.set_buffer(4, Some(scu_st.buffer()), scu_off);
        encoder.set_buffer(5, Some(biu_st.buffer()), biu_off);
        // Dummy V buffers — never read (n_v=0 → kernel early-returns
        // before touching them).  Reuse gate's buffers as harmless aliases.
        encoder.set_buffer(6, Some(qwg_st.buffer()), qwg_off);
        encoder.set_buffer(7, Some(scg_st.buffer()), scg_off);
        encoder.set_buffer(8, Some(big_st.buffer()), big_off);
        encoder.set_buffer(9, Some(x_st.buffer()), x_off);
        encoder.set_buffer(10, Some(yg_st.buffer()), yg_off);
        encoder.set_buffer(11, Some(yu_st.buffer()), yu_off);
        // Dummy V output — never written.
        encoder.set_buffer(12, Some(yg_st.buffer()), yg_off);
        encoder.set_buffer(13, Some(gm_st.buffer()), gm_off);
        encoder.set_bytes(14, &k_u);
        encoder.set_bytes(15, &n_gate_u);
        encoder.set_bytes(16, &n_up_u);
        encoder.set_bytes(17, &n_v_u);
        encoder.set_bytes(18, &eps_f);
        encoder.set_threadgroup_memory_length(0, 16);

        let total_rows = n_gate + n_up;
        let tg_count = MTLSize {
            width: 1,
            height: total_rows / QMV_FAST_MLX_ROWS_PER_TG,
            depth: 1,
        };
        let threads_per_tg = MTLSize {
            width: 64,
            height: 1,
            depth: 1,
        };
        encoder.dispatch_thread_groups(tg_count, threads_per_tg);
        drop(encoder);
    }
    Ok((out_gate, out_up))
}

/// Fused SwiGLU: `y = silu(a) * b` in a single Metal dispatch.
///
/// Replaces Candle's two-dispatch sequence
///   `(a.apply(&Activation::Silu)? * b)?`
/// with one elementwise pass.  `a` and `b` must be contiguous tensors of
/// identical shape and dtype; the result has the same shape/dtype.
///
/// Saves one dispatch per MLP layer at decode time (28 dispatches per
/// token for Qwen3-0.6B).
#[cfg(all(target_os = "macos", feature = "candle-metal"))]
pub fn fused_swiglu(a: &Tensor, b: &Tensor) -> AnyResult<Tensor> {
    let device = a.device().clone();
    let metal_dev = match &device {
        Device::Metal(d) => d.clone(),
        _ => bail!("fused_swiglu requires Metal device"),
    };
    if a.dtype() != b.dtype() {
        bail!(
            "fused_swiglu: dtype mismatch a={:?} b={:?}",
            a.dtype(),
            b.dtype()
        );
    }
    if a.shape() != b.shape() {
        bail!(
            "fused_swiglu: shape mismatch a={:?} b={:?}",
            a.shape(),
            b.shape()
        );
    }
    let n: usize = a.elem_count();
    let dtype = a.dtype();
    let elem_bytes = dtype.size_in_bytes();
    // SAFETY: kernel writes every element (1 thread per output index).
    let out = unsafe { Tensor::empty(a.shape(), dtype, &device)? };
    let fn_name = fused_swiglu_kernel_name(dtype)?;
    let pipeline = ensure_pipeline(&metal_dev, fn_name)?;
    let n_u = n as u32;

    {
        let (a_st, a_l) = a.storage_and_layout();
        let a_st = match &*a_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("fused_swiglu: a not metal"),
        };
        let (b_st, b_l) = b.storage_and_layout();
        let b_st = match &*b_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("fused_swiglu: b not metal"),
        };
        let (y_st, y_l) = out.storage_and_layout();
        let y_st = match &*y_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("fused_swiglu: y not metal"),
        };
        let a_off = a_l.start_offset() * elem_bytes;
        let b_off = b_l.start_offset() * elem_bytes;
        let y_off = y_l.start_offset() * elem_bytes;

        let encoder = metal_dev
            .command_encoder()
            .map_err(|e| anyhow!("fused_swiglu encoder: {e}"))?;
        let _t = super::profiler::DispatchTimer::new("fused_swiglu");
        encoder.set_label("velox.paged.fused_swiglu");
        encoder.set_compute_pipeline_state(&pipeline);
        encoder.set_buffer(0, Some(a_st.buffer()), a_off);
        encoder.set_buffer(1, Some(b_st.buffer()), b_off);
        encoder.set_buffer(2, Some(y_st.buffer()), y_off);
        encoder.set_bytes(3, &n_u);

        let grid = MTLSize {
            width: n,
            height: 1,
            depth: 1,
        };
        let tg = MTLSize {
            width: std::cmp::min(n, 256),
            height: 1,
            depth: 1,
        };
        encoder.dispatch_threads(grid, tg);
        drop(encoder);
    }
    Ok(out)
}

/// Int4 weight × FP activation matmul (MLX-quant format).
///
/// Computes `Y = X @ W^T` where W is 4-bit MLX-quantized.
///
///   x        : [M, K]                    activations, dtype T
///   qweight  : [N, K/8]                  uint32 (8 packed Int4 per u32)
///   scales   : [N, K/group_size]         dtype T
///   biases   : [N, K/group_size]         dtype T  (= original w_min)
///   bias     : Option<[N]>               optional add-bias, dtype T
///
/// Returns `Y` of shape `[M, N]` and dtype T.
#[cfg(all(target_os = "macos", feature = "candle-metal"))]
pub fn qmm_4bit(
    x: &Tensor,
    qweight: &Tensor,
    scales: &Tensor,
    biases: &Tensor,
    bias: Option<&Tensor>,
    group_size: usize,
) -> AnyResult<Tensor> {
    let device = x.device().clone();
    let metal_dev = match &device {
        Device::Metal(d) => d.clone(),
        _ => bail!("qmm_4bit requires Metal device"),
    };
    let (m, k) = x.dims2()?;
    let (n, k_packed) = qweight.dims2()?;
    if k % 8 != 0 {
        bail!("qmm_4bit: K={k} must be a multiple of 8");
    }
    if k_packed != k / 8 {
        bail!("qmm_4bit: qweight dim1 {k_packed} != K/8 {} (K={k})", k / 8);
    }
    if group_size == 0 || group_size % 8 != 0 || k % group_size != 0 {
        bail!("qmm_4bit: group_size={group_size} must be a multiple of 8 and divide K={k}");
    }
    let k_groups = k / group_size;
    let (sn, sg) = scales.dims2()?;
    let (bn, bg) = biases.dims2()?;
    if sn != n || sg != k_groups || bn != n || bg != k_groups {
        bail!(
            "qmm_4bit: scales [{sn},{sg}] / biases [{bn},{bg}] mismatch expected [{n},{k_groups}]"
        );
    }
    let dtype = x.dtype();
    if scales.dtype() != dtype || biases.dtype() != dtype {
        bail!("qmm_4bit: scales/biases dtype must match X");
    }
    if qweight.dtype() != DType::U32 {
        bail!("qmm_4bit: qweight must be U32");
    }
    if let Some(b) = bias {
        if b.dims1()? != n || b.dtype() != dtype {
            bail!("qmm_4bit: bias must be [N={n}] of same dtype as X");
        }
        if !b.is_contiguous() {
            bail!("qmm_4bit: bias must be contiguous");
        }
    }
    for (l, t) in [
        ("x", x),
        ("qweight", qweight),
        ("scales", scales),
        ("biases", biases),
    ] {
        if !t.is_contiguous() {
            bail!("qmm_4bit: {l} must be contiguous");
        }
    }

    // MLX backend opt-in. When `VELOX_QMM_BACKEND=mlx`, try the
    // ported Apple kernels first; on `Err` (shape not yet covered),
    // silently fall through to the Velox-native dispatcher below. This
    // keeps the env switch safe to flip in production while we land
    // ported kernels one shape at a time.
    if super::mlx_kernels::Backend::from_env() == super::mlx_kernels::Backend::Mlx {
        if let Ok(t) =
            super::mlx_kernels::qmm_4bit_mlx(x, qweight, scales, biases, bias, group_size)
        {
            return Ok(t);
        }
    }

    // SAFETY: every (m, n) cell is written by either the v2 GEMM tile loop
    // or the naive 1-thread-per-cell kernel; no read of uninit. Saves
    // 1 blit fill per qmm_4bit call (o_proj + down_proj per layer + lm_head
    // = 57/token over a 28-layer Qwen3-0.6B forward).
    let out = unsafe { Tensor::empty((m, n), dtype, &device)? };
    // Dispatch policy:
    //   * v2    — multi-SIMD-per-TG GEMM with shared X tile. Beats naive
    //             at M ≥ QMM_V2_M_MIN by amortizing X-reads across BN=64
    //             columns. Requires K % 64 == 0 and group_size | 64.
    //   * naive — 1 thread per output cell. Best at M=1 (single decode),
    //             where v2's tile overhead doesn't pay off.
    //   * tg / tiled — kept compiled but unused (lost to naive in early
    //             benches; superseded by v2). Touched here so the linker
    //             doesn't strip them and we keep the pipelines warm for
    //             future A/B benchmarking via env override.
    let _ = (
        qmm_4bit_tiled_kernel_name(dtype)?,
        QMM_TILED_M_MAX,
        QMM_TILED_TK,
        qmm_4bit_tg_kernel_name(dtype)?,
        QMM_TG_TM,
        QMM_TG_TN,
        QMM_TG_BK,
    );
    // v2 eligibility — silent fallback to naive when shape doesn't fit.
    // The v2 kernel requires *full* row tiles (no partial-M handling
    // inside the kernel for compile-time loop unrolling), so we only
    // enable it when M is an exact multiple of BM_V2. We also need
    // ≥ 2 row tiles (M ≥ 2 × BM_V2) to give the GPU enough parallelism
    // to amortize the per-TG launch overhead — at exactly 1 row tile,
    // the (m_dim ÷ BM_V2 = 1) outer dim collapses scheduling into a
    // single column sweep and naive wins.
    // For small M (decode), naive wins anyway. Env override
    // `VELOX_QMM_V2=0` forces naive (for benchmarking).
    // Empirical sweet spot from `tests/metal_qmm_v2_bench.rs` on M-series:
    // v2 beats naive by 1.3–1.9× when N ≥ 2048 (MLP up/down, MoE gates),
    // ties or slightly loses on narrow N (≤1024 attn projections). We
    // restrict v2 to wide-N matmuls and let naive handle narrow-N.
    let v2_enabled = std::env::var("VELOX_QMM_V2")
        .map(|v| v != "0")
        .unwrap_or(true);
    let v2_eligible = v2_enabled
        && m >= QMM_V2_BM
        && m % QMM_V2_BM == 0
        && n >= 2048
        && k % QMM_V2_BK == 0
        && QMM_V2_BK % group_size == 0;

    // Sprint 2 — simdcoop kernel for the M=1 (decode) hot path. 1 SIMD
    // group cooperates on each output cell; consecutive threads read
    // consecutive packed weights → coalesced 128-byte loads, ~10× the
    // bandwidth of the naive 1-thread-per-cell layout. Constraint:
    // k_packed (= K/8) must be divisible by 32, i.e. K % 256 == 0.
    // Holds for every projection in mainstream LLMs. Override with
    // `VELOX_QMM_SIMDCOOP=0` for ablation.
    let simdcoop_enabled = std::env::var("VELOX_QMM_SIMDCOOP")
        .map(|v| v != "0")
        .unwrap_or(true);
    let simdcoop_eligible = simdcoop_enabled && !v2_eligible && k % 256 == 0 && (k / 8) % 32 == 0;

    let fn_name = if v2_eligible {
        qmm_4bit_v2_kernel_name(dtype)?
    } else if simdcoop_eligible {
        qmm_4bit_simdcoop_kernel_name(dtype)?
    } else {
        qmm_4bit_kernel_name(dtype)?
    };
    let use_tg = false;
    let pipeline = ensure_pipeline(&metal_dev, fn_name)?;
    let elem_bytes = dtype.size_in_bytes();

    // We always need a buffer at slot 4 even when bias is None — bind a
    // dummy 1-elem zero tensor and signal `has_bias = 0` so the kernel
    // never reads it.
    let zero_one = Tensor::zeros(1, dtype, &device)?;
    let bias_tensor: &Tensor = bias.unwrap_or(&zero_one);
    let has_bias_u: u32 = if bias.is_some() { 1 } else { 0 };

    let m_u = m as u32;
    let n_u = n as u32;
    let k_u = k as u32;
    let g_u = group_size as u32;

    {
        let (x_st, x_l) = x.storage_and_layout();
        let x_st = match &*x_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("X not metal"),
        };
        let (qw_st, qw_l) = qweight.storage_and_layout();
        let qw_st = match &*qw_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("qweight not metal"),
        };
        let (sc_st, sc_l) = scales.storage_and_layout();
        let sc_st = match &*sc_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("scales not metal"),
        };
        let (bi_st, bi_l) = biases.storage_and_layout();
        let bi_st = match &*bi_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("biases not metal"),
        };
        let (bv_st, bv_l) = bias_tensor.storage_and_layout();
        let bv_st = match &*bv_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("bias_vec not metal"),
        };
        let (out_st, out_l) = out.storage_and_layout();
        let out_st = match &*out_st {
            Storage::Metal(s) => s.clone(),
            _ => bail!("out not metal"),
        };

        let x_off = x_l.start_offset() * elem_bytes;
        let qw_off = qw_l.start_offset() * 4;
        let sc_off = sc_l.start_offset() * elem_bytes;
        let bi_off = bi_l.start_offset() * elem_bytes;
        let bv_off = bv_l.start_offset() * elem_bytes;
        let out_off = out_l.start_offset() * elem_bytes;

        let encoder = metal_dev
            .command_encoder()
            .map_err(|e| anyhow!("qmm_4bit encoder: {e}"))?;
        let _t = super::profiler::DispatchTimer::new("qmm_4bit");
        encoder.set_label("velox.paged.qmm_4bit");
        encoder.set_compute_pipeline_state(&pipeline);
        encoder.set_buffer(0, Some(x_st.buffer()), x_off);
        encoder.set_buffer(1, Some(qw_st.buffer()), qw_off);
        encoder.set_buffer(2, Some(sc_st.buffer()), sc_off);
        encoder.set_buffer(3, Some(bi_st.buffer()), bi_off);
        encoder.set_buffer(4, Some(bv_st.buffer()), bv_off);
        encoder.set_buffer(5, Some(out_st.buffer()), out_off);
        encoder.set_bytes(6, &m_u);
        encoder.set_bytes(7, &n_u);
        encoder.set_bytes(8, &k_u);
        encoder.set_bytes(9, &g_u);
        encoder.set_bytes(10, &has_bias_u);

        if v2_eligible {
            // v2: one TG per (BM × BN) output tile, 64 threads per TG.
            // Bounds-checked inside the kernel for partial M/N tiles.
            let tg_count = MTLSize {
                width: m.div_ceil(QMM_V2_BM),
                height: n.div_ceil(QMM_V2_BN),
                depth: 1,
            };
            let threads_per_tg = MTLSize {
                width: QMM_V2_THREADS,
                height: 1,
                depth: 1,
            };
            encoder.dispatch_thread_groups(tg_count, threads_per_tg);
        } else if simdcoop_eligible {
            // simdcoop: one TG per (m, n) output cell, 32 threads = 1 SIMD.
            let tg_count = MTLSize {
                width: m,
                height: n,
                depth: 1,
            };
            let threads_per_tg = MTLSize {
                width: 32,
                height: 1,
                depth: 1,
            };
            encoder.dispatch_thread_groups(tg_count, threads_per_tg);
        } else if use_tg {
            // TG-tiled: one threadgroup per (TM × TN) output tile,
            // 32 threads per group (one SIMD).
            let tg_count = MTLSize {
                width: m.div_ceil(QMM_TG_TM),
                height: n / QMM_TG_TN,
                depth: 1,
            };
            let threads_per_tg = MTLSize {
                width: QMM_TG_TN,
                height: 1,
                depth: 1,
            };
            encoder.dispatch_thread_groups(tg_count, threads_per_tg);
        } else {
            let grid = MTLSize {
                width: m,
                height: n,
                depth: 1,
            };
            let tg_w = std::cmp::min(m, 8).max(1);
            let tg_h = std::cmp::min(n, 32).max(1);
            let tg = MTLSize {
                width: tg_w,
                height: tg_h,
                depth: 1,
            };
            encoder.dispatch_threads(grid, tg);
        }
        drop(encoder);
    }
    Ok(out)
}

#[cfg(not(all(target_os = "macos", feature = "candle-metal")))]
pub fn qmm_4bit(
    _x: &Tensor,
    _qweight: &Tensor,
    _scales: &Tensor,
    _biases: &Tensor,
    _bias: Option<&Tensor>,
    _group_size: usize,
) -> AnyResult<Tensor> {
    bail!("qmm_4bit is only available on macOS with candle-metal")
}

/// CPU reference for `qmm_4bit`. Uses the same MLX dequant formula
/// (`w = q_int * scale + bias`). Inputs are in F32.
pub fn qmm_4bit_cpu(
    x: &[f32],
    qweight: &[u32],
    scales: &[f32],
    biases: &[f32],
    bias_vec: Option<&[f32]>,
    m: usize,
    n: usize,
    k: usize,
    group_size: usize,
) -> Vec<f32> {
    assert_eq!(x.len(), m * k);
    let k_packed = k / 8;
    let k_groups = k / group_size;
    assert_eq!(qweight.len(), n * k_packed);
    assert_eq!(scales.len(), n * k_groups);
    assert_eq!(biases.len(), n * k_groups);

    let mut out = vec![0f32; m * n];
    for ni in 0..n {
        for kg in 0..k_groups {
            let scale = scales[ni * k_groups + kg];
            let bias = biases[ni * k_groups + kg];
            for kp in 0..(group_size / 8) {
                let pkg = qweight[ni * k_packed + kg * (group_size / 8) + kp];
                for b in 0..8 {
                    let q = ((pkg >> (b * 4)) & 0xF) as f32;
                    let w = q * scale + bias;
                    let k_abs = kg * group_size + kp * 8 + b;
                    for mi in 0..m {
                        out[mi * n + ni] += x[mi * k + k_abs] * w;
                    }
                }
            }
        }
        if let Some(bv) = bias_vec {
            for mi in 0..m {
                out[mi * n + ni] += bv[ni];
            }
        }
    }
    out
}

/// Pure-Rust reference implementation of `paged_decode_attention` for
/// parity tests. All buffers laid out as in the Metal kernel.
///
/// `sliding_window`: 0 = global attention. Otherwise, only positions in
/// `[max(0, kv_len - W), kv_len)` are visible to each query.
pub fn paged_decode_attention_cpu(
    q: &[f32],
    k_pool: &[f32],
    v_pool: &[f32],
    block_table: &[u32],
    kv_lens: &[u32],
    n: usize,
    h_q: usize,
    h_kv: usize,
    head_dim: usize,
    page_size: usize,
    max_blocks: usize,
    scale: f32,
    sliding_window: u32,
) -> Vec<f32> {
    let mut out = vec![0f32; n * h_q * head_dim];
    let kv_groups = h_q / h_kv;
    for seq_id in 0..n {
        for hq in 0..h_q {
            let h_kv_idx = hq / kv_groups;
            let kv_len = kv_lens[seq_id] as usize;
            if kv_len == 0 {
                continue;
            }
            let w = sliding_window as usize;
            let start = if w > 0 && kv_len > w { kv_len - w } else { 0 };

            // Online softmax to mirror what the kernel does (so any
            // numerical differences are due to dtype rounding, not the
            // algorithm).
            let mut m = f32::NEG_INFINITY;
            let mut l = 0f32;
            let mut acc = vec![0f32; head_dim];
            let q_off = (seq_id * h_q + hq) * head_dim;

            for pos in start..kv_len {
                let page_id = block_table[seq_id * max_blocks + pos / page_size] as usize;
                let slot = pos % page_size;
                let base = page_id * (h_kv * page_size * head_dim)
                    + h_kv_idx * (page_size * head_dim)
                    + slot * head_dim;

                let mut s = 0f32;
                for d in 0..head_dim {
                    s += q[q_off + d] * k_pool[base + d];
                }
                s *= scale;

                let new_m = m.max(s);
                let alpha = (m - new_m).exp();
                let beta = (s - new_m).exp();
                for d in 0..head_dim {
                    acc[d] = acc[d] * alpha + beta * v_pool[base + d];
                }
                l = l * alpha + beta;
                m = new_m;
            }

            let out_off = (seq_id * h_q + hq) * head_dim;
            for d in 0..head_dim {
                out[out_off + d] = acc[d] / l;
            }
        }
    }
    out
}
