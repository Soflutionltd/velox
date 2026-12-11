// Fused MoE Router: Softmax(256) + Exact Top-8 + Normalize + GPU Expert Deduplication Pack.
// Replaces 7 separate kernels (softmax, argpartition, slice, take, sum, divide, pack_routes) -> 1 kernel!
// Eliminates 240 kernel launches per 40-layer pass (for 2 <= T <= 4).
// Inputs: logits [1, T, 256] (bf16).
// Outputs: scores [1, T, 8] (bf16), uniq_exp [32] (int32), uniq_slots [32, 4] (int32).
// Grid: (256, 1, 1), Threadgroup: (256, 1, 1).
uint tid = thread_position_in_threadgroup.x; // 0..255
uint sg = tid >> 5;                          // 0..7
uint lane = tid & 31u;                       // 0..31
uint T = logits_shape[1];

threadgroup float tg_p[256];
threadgroup float sg_max_v[8];
threadgroup uint sg_max_i[8];
threadgroup float sg_sum[8];
threadgroup int top_e[4][8];
threadgroup float top_p[4][8];

if (tid < 32u) {
    uniq_exp[tid] = -1;
    uniq_slots[tid * 4u + 0u] = -1;
    uniq_slots[tid * 4u + 1u] = -1;
    uniq_slots[tid * 4u + 2u] = -1;
    uniq_slots[tid * 4u + 3u] = -1;
}

for (uint t = 0u; t < T; ++t) {
    float v = float(logits[ulong(t) * 256ul + tid]);

    // 1. Softmax max
    float smax = simd_max(v);
    if (lane == 0u) sg_max_v[sg] = smax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float x = (lane < 8u) ? sg_max_v[lane] : -INFINITY;
        float gmax = simd_max(x);
        if (lane == 0u) sg_max_v[0] = gmax;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gmax = sg_max_v[0];

    // 2. Softmax exp & sum
    float ev = exp(v - gmax);
    float ssum = simd_sum(ev);
    if (lane == 0u) sg_sum[sg] = ssum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float x = (lane < 8u) ? sg_sum[lane] : 0.0f;
        float gsum = simd_sum(x);
        if (lane == 0u) sg_sum[0] = 1.0f / gsum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float p = ev * sg_sum[0];
    tg_p[tid] = p;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Exact Top-8 via 8 parallel argmax passes
    for (uint r = 0u; r < 8u; ++r) {
        float cur = tg_p[tid];
        float m = simd_max(cur);
        uint cand = (cur == m) ? tid : 0xFFFFFFFFu;
        uint best_i = simd_min(cand);
        if (lane == 0u) {
            sg_max_v[sg] = m;
            sg_max_i[sg] = best_i;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float bv = sg_max_v[0];
            uint bi = sg_max_i[0];
            for (uint s = 1u; s < 8u; ++s) {
                if (sg_max_v[s] > bv || (sg_max_v[s] == bv && sg_max_i[s] < bi)) {
                    bv = sg_max_v[s];
                    bi = sg_max_i[s];
                }
            }
            top_e[t][r] = int(bi);
            top_p[t][r] = bv;
            tg_p[bi] = -1.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 4. Normalize top-8 scores and write output
    if (tid == 0u) {
        float sum8 = 0.0f;
        for (uint r = 0u; r < 8u; ++r) sum8 += top_p[t][r];
        float inv8 = 1.0f / sum8;
        for (uint r = 0u; r < 8u; ++r) {
            scores[ulong(t) * 8ul + r] = bfloat16_t(top_p[t][r] * inv8);
        }
    }
}

// 5. Deduplicate active experts across T tokens into uniq_exp[0..count-1] & uniq_slots
if (tid == 0u) {
    uint count = 0u;
    for (uint t = 0u; t < T; ++t) {
        for (uint r = 0u; r < 8u; ++r) {
            int e = top_e[t][r];
            uint found = count;
            for (uint u = 0u; u < count; ++u) {
                if (uniq_exp[u] == e) {
                    found = u;
                    break;
                }
            }
            if (found == count) {
                uniq_exp[count] = e;
                count += 1u;
            }
            uniq_slots[found * 4u + t] = int(r);
        }
    }
}
