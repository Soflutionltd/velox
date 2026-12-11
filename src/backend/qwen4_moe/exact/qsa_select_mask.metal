// SPDX-License-Identifier: Apache-2.0
// Copied from oMLX 0.8.5 `qsa_fast.py` (_DECODE_SELECT_SOURCE and its mask epilogue).
    constexpr uint TG = 1024;
    const uint n = uint(head_scores_shape[head_scores_ndim - 1]);
    const float div = divisor[0];
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    threadgroup atomic_uint hist[256];
    threadgroup uint decided[2];
    threadgroup uint sg_counts[PER][TG / 32];

    // Thread tid holds blocks tid, tid + TG, ... (slots past n are never counted).
    uint keys[PER];
    for (uint j = 0; j < PER; ++j) {
        const uint e = j * TG + tid;
        keys[j] = e < n
            ? qsa_order_key(qsa_decode_block_score(head_scores, n, e, H, div))
            : 0u;
    }

    // Radix-select the K-th largest key, eight bits per pass from the top:
    // `prefix` holds the decided high bits, `remaining` how many of the keys
    // sharing them are still to be selected.
    uint prefix = 0;
    uint remaining = K;
    for (uint pass = 0; pass < 4; ++pass) {
        const uint shift = 24 - 8 * pass;
        if (tid < 256) {
            atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = 0; j < PER; ++j) {
            const uint e = j * TG + tid;
            if (e < n && (pass == 0 || (keys[j] >> (shift + 8)) == prefix)) {
                atomic_fetch_add_explicit(
                    &hist[(keys[j] >> shift) & 255u], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            // Lane l owns digits 8l..8l+7; find the digit where the count of
            // larger keys first reaches `remaining`.
            uint counts[8];
            uint owned = 0;
            for (uint j = 0; j < 8; ++j) {
                counts[j] = atomic_load_explicit(&hist[8 * lane + j], memory_order_relaxed);
                owned += counts[j];
            }
            const uint above = simd_sum(owned) - simd_prefix_inclusive_sum(owned);
            if (above < remaining && remaining <= above + owned) {
                uint acc = above;
                for (int j = 7; j >= 0; --j) {
                    if (acc + counts[j] >= remaining) {
                        decided[0] = (prefix << 8) | (8 * lane + uint(j));
                        decided[1] = remaining - acc;
                        break;
                    }
                    acc += counts[j];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix = decided[0];
        remaining = decided[1];
    }

    // Keys equal to the threshold tie. The stable sort puts the highest-index
    // ties last, so the lowest `skip` of them stay unselected.
    const uint threshold = prefix;
    const uint skip =
        atomic_load_explicit(&hist[threshold & 255u], memory_order_relaxed) - remaining;

    // Bit j of `hits`: block j * TG + tid is selected. Ties rank by block
    // index: chunk j holds blocks [j * TG, (j + 1) * TG), and the simdgroups'
    // tie counts of every chunk meet in threadgroup memory at once.
    uint hits = 0;
    if (skip == 0) {
        for (uint j = 0; j < PER; ++j) {
            hits |= uint(j * TG + tid < n && keys[j] >= threshold) << j;
        }
    } else {
        uint ties = 0;
        for (uint j = 0; j < PER; ++j) {
            const uint tie = uint(j * TG + tid < n && keys[j] == threshold);
            ties |= tie << j;
            const uint simd_ties = simd_sum(tie);
            if (lane == 0) {
                sg_counts[j][sg] = simd_ties;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint carry = 0;
        for (uint j = 0; j < PER; ++j) {
            const uint v = sg_counts[j][lane];
            const uint before = simd_shuffle(simd_prefix_exclusive_sum(v), sg);
            const uint tie = (ties >> j) & 1u;
            const uint rank = carry + before + simd_prefix_exclusive_sum(tie);
            hits |= uint(j * TG + tid < n && (keys[j] > threshold || (tie && rank >= skip))) << j;
            carry += simd_sum(v);
        }
    }
    for (uint j = 0; j < PER; ++j) {
        const uint e = j * TG + tid;
        if (e < n) {
            const bool hit = (hits >> j) & 1u;
            for (uint r = 0; r < R; ++r) {
                mask[e * R + r] = hit;
            }
        }
    }
    // The incomplete tail block is always visible.
    if (tid < TAIL) {
        mask[n * R + tid] = true;
    }
