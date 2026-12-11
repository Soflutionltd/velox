// Fused MoE Router for MLX gather_qmm: Softmax(256) + Exact Top-8 + Normalize (1 <= T <= 4).
// Replaces 6 separate kernels (softmax, argpartition, slice, take_along_axis, sum, divide) -> 1 kernel!
// Eliminates 200 kernel launches per 40-layer pass (and accelerates T=1 decode & MTP draft too!).
// Inputs: logits [1, T, 256] (bf16).
// Outputs: indices [1, T, 8] (uint32), scores [1, T, 8] (bf16).
// Grid: (256, T, 1), Threadgroup: (256, 1, 1) -> 1 TG per token!
uint tid = thread_position_in_threadgroup.x; // 0..255
uint t = thread_position_in_grid.y;          // 0..T-1
uint sg = tid >> 5;                          // 0..7
uint lane = tid & 31u;                       // 0..31

threadgroup float tg_p[256];
threadgroup float sg_max_v[8];
threadgroup uint sg_max_i[8];
threadgroup float sg_sum[8];
threadgroup float top_p[8];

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
tg_p[tid] = ev * sg_sum[0];
threadgroup_barrier(mem_flags::mem_threadgroup);

// 3. Exact Top-8 via 8 parallel argmax passes
ulong out_base = ulong(t) * 8ul;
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
        indices[out_base + r] = bi;
        top_p[r] = bv;
        tg_p[bi] = -1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// 4. Normalize top-8 scores
if (tid == 0u) {
    float sum8 = 0.0f;
    for (uint r = 0u; r < 8u; ++r) sum8 += top_p[r];
    float inv8 = 1.0f / sum8;
    for (uint r = 0u; r < 8u; ++r) {
        scores[out_base + r] = bfloat16_t(top_p[r] * inv8);
    }
}
