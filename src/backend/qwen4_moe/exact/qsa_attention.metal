// SPDX-License-Identifier: Apache-2.0
// Sparse attention of a prompt chunk, read straight from the key and value caches.
//
// One threadgroup owns one (row, key head). It walks the row's selected four-token blocks in
// key order plus the zero to three trailing tokens, with FP32 scores, online softmax and
// output. No per-row copy of the keys or values is ever materialized.
// Ported from oMLX 0.8.5 `qwen4_qsa_sparse_gqa_attention` (Apache-2.0), tiles BK = DC = 64,
// with the MLX Steel 8x8 fragments written out. The 128-bit staging of K/V comes from
// mlx-serve's `msv_attn_p256` (MIT, Copyright 2026 David Dalcu).
    constexpr int BK = 64, DC = 64, H_PAD = 16, LD = 64 + 8;
    constexpr int TK = BK / 8, TDC = DC / 8, D_CHUNKS = D / DC;

    const int lane = int(simdgroup_index_in_threadgroup * 32 + thread_index_in_simdgroup);
    const int q_pos = int(threadgroup_position_in_grid.x);
    const int kv_head = int(threadgroup_position_in_grid.y);
    const int rows = q_shape[2];
    const int key_len = k_shape[2];

    threadgroup T Qs[H_PAD * LD];
    threadgroup T KVs[BK * LD];
    threadgroup int selected[BK];

    float2 Ktile[TK];
    float2 Stile[TK];
    float2 Otile[D_CHUNKS * TDC];
    for (short i = 0; i < D_CHUNKS * TDC; ++i) {
        Otile[i] = float2(0.0f);
    }

    const short quad = thread_index_in_simdgroup / 4;
    const short sm = (quad & 4) + ((thread_index_in_simdgroup / 2) % 4);
    const short sn = (quad & 2) * 2 + (thread_index_in_simdgroup % 2) * 2;
    const short head = 8 * simdgroup_index_in_threadgroup + sm;

    const float log2_scale = (1.0f / float(SQRT_D)) * M_LOG2E_F;
    float max_score = -metal::numeric_limits<float>::max();
    float sum_score = 0.0f;

    const size_t q_stride = size_t(rows) * D;
    const device T* q_base = q + size_t(kv_head * GQA) * q_stride + size_t(q_pos) * D;
    const device T* k_base = k + size_t(kv_head) * size_t(key_len) * D;
    const device T* v_base = v + size_t(kv_head) * size_t(key_len) * D;
    const device uint* topk = blocks + size_t(q_pos) * TOPK;

    const int q_abs = q_offset + q_pos;
    const int block_tokens = TOPK * 4;
    const int selected_tokens = block_tokens + 3;
    const int complete_blocks = (q_abs + 1) / 4;
    const int valid_blocks = metal::min(int(TOPK), complete_blocks);
    const int n_tiles = (selected_tokens + BK - 1) / BK;

    for (int tile = 0; tile < n_tiles; ++tile) {
        for (int i = lane; i < BK; i += 64) {
            const int slot = tile * BK + i;
            int k_pos = -1;
            if (slot < block_tokens) {
                if (slot / 4 < valid_blocks) {
                    const ulong candidate = ulong(topk[slot / 4]) * 4 + ulong(slot % 4);
                    if (candidate < ulong(key_len) && candidate <= ulong(q_abs)) {
                        k_pos = int(candidate);
                    }
                }
            } else if (slot < selected_tokens) {
                const int candidate = complete_blocks * 4 + slot - block_tokens;
                if (candidate < key_len && candidate <= q_abs) {
                    k_pos = candidate;
                }
            }
            selected[i] = k_pos;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (short n = 0; n < TK; ++n) {
            Stile[n] = float2(0.0f);
        }
        for (short chunk = 0; chunk < D_CHUNKS; ++chunk) {
            const int base = int(chunk) * DC;
            for (int e = lane; e < H_PAD * TDC; e += 64) {
                const int h = e / TDC;
                const int d8 = e - h * TDC;
                uint4 word = uint4(0);
                if (h < GQA) {
                    word = *((const device uint4*)(q_base + size_t(h) * q_stride + base) + d8);
                }
                *((threadgroup uint4*)(Qs + h * LD) + d8) = word;
            }
            for (int e = lane; e < BK * TDC; e += 64) {
                const int i = e / TDC;
                const int d8 = e - i * TDC;
                const int k_pos = selected[i];
                uint4 word = uint4(0);
                if (k_pos >= 0) {
                    word = *((const device uint4*)(k_base + size_t(k_pos) * D + base) + d8);
                }
                thread T* values = (thread T*)&word;
                for (short j = 0; j < 8; ++j) {
                    KVs[i + (d8 * 8 + j) * LD] = values[j];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (short dd = 0; dd < TDC; ++dd) {
                simdgroup_barrier(mem_flags::mem_none);
                const threadgroup T* qs = Qs + head * LD + sn + dd * 8;
                const float2 Qfrag = float2(float(qs[0]), float(qs[1]));
                const threadgroup T* ks = KVs + (sm + dd * 8) * LD + sn;
                for (short n = 0; n < TK; ++n) {
                    Ktile[n] = float2(float(ks[n * 8]), float(ks[n * 8 + 1]));
                }
                simdgroup_barrier(mem_flags::mem_none);
                for (short n = 0; n < TK; ++n) {
                    Stile[n] = qsa_mma(Qfrag, Ktile[n], Stile[n]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        float new_max = max_score;
        for (short n = 0; n < TK; ++n) {
            Stile[n] *= log2_scale;
            for (short e = 0; e < 2; ++e) {
                if (selected[sn + n * 8 + e] < 0) {
                    Stile[n][e] = -INFINITY;
                }
            }
        }
        for (short n = 0; n < TK; ++n) {
            float m = metal::max(Stile[n].x, Stile[n].y);
            m = metal::max(m, simd_shuffle_xor(m, ushort(1)));
            m = metal::max(m, simd_shuffle_xor(m, ushort(8)));
            new_max = metal::max(new_max, m);
        }
        float tile_sum = 0.0f;
        for (short n = 0; n < TK; ++n) {
            Stile[n].x = fast::exp2(Stile[n].x - new_max);
            Stile[n].y = fast::exp2(Stile[n].y - new_max);
        }
        const float factor = fast::exp2(max_score - new_max);
        max_score = new_max;
        for (short n = 0; n < TK; ++n) {
            float s = Stile[n].x + Stile[n].y;
            s = s + simd_shuffle_xor(s, ushort(1));
            s = s + simd_shuffle_xor(s, ushort(8));
            tile_sum = tile_sum + s;
        }
        sum_score = sum_score * factor + tile_sum;
        for (short i = 0; i < D_CHUNKS * TDC; ++i) {
            Otile[i] *= factor;
        }

        for (short chunk = 0; chunk < D_CHUNKS; ++chunk) {
            const int base = int(chunk) * DC;
            for (int e = lane; e < BK * TDC; e += 64) {
                const int i = e / TDC;
                const int d8 = e - i * TDC;
                const int k_pos = selected[i];
                uint4 word = uint4(0);
                if (k_pos >= 0) {
                    word = *((const device uint4*)(v_base + size_t(k_pos) * D + base) + d8);
                }
                *((threadgroup uint4*)(KVs + i * LD) + d8) = word;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (short dd = 0; dd < TDC; ++dd) {
                for (short n = 0; n < TK; ++n) {
                    const threadgroup T* vs = KVs + (sm + n * 8) * LD + sn + dd * 8;
                    const float2 Vfrag = float2(float(vs[0]), float(vs[1]));
                    thread float2& O = Otile[chunk * TDC + dd];
                    O = qsa_mma(Stile[n], Vfrag, O);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (head < GQA) {
        device T* dst = out + size_t(kv_head * GQA + head) * q_stride + size_t(q_pos) * D + sn;
        for (short i = 0; i < D_CHUNKS * TDC; ++i) {
            const float2 o = Otile[i] / sum_score;
            dst[i * 8] = T(o.x);
            dst[i * 8 + 1] = T(o.y);
        }
    }
