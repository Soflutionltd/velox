// Fused DeltaNet depthwise conv1d (k=4, C=8192) + SiLU + L2-norm(Q, K) reading DIRECTLY from
// fused `all_proj [1, T, 12352]` (ZERO slice copy kernel!).
// Inputs: conv_state [1, 3, 8192], all_proj [1, T, stride], conv_w [8192, 4, 1].
// Outputs: q_out [T, 16, 128], k_out [T, 16, 128], v_out [T, 32, 128].
// Grid: (128, 64, T), Threadgroup: (128, 1, 1) -> 1 TG per 128-dim head per token.
uint d = thread_position_in_threadgroup.x; // 0..127
uint head = thread_position_in_grid.y;     // 0..15=Q, 16..31=K, 32..63=V
uint t = thread_position_in_grid.z;        // 0..T-1
uint c = head * 128u + d;
ulong stride = ulong(all_proj_shape[2]);   // 12352 when fused, 8192 if separate

const device bfloat16_t* cw = conv_w + ulong(c) * 4ul;
float w0 = float(cw[0]), w1 = float(cw[1]), w2 = float(cw[2]), w3 = float(cw[3]);

float x0 = (t + 0u < 3u) ? float(conv_state[ulong(t + 0u) * 8192ul + c]) : float(all_proj[ulong(t + 0u - 3u) * stride + c]);
float x1 = (t + 1u < 3u) ? float(conv_state[ulong(t + 1u) * 8192ul + c]) : float(all_proj[ulong(t + 1u - 3u) * stride + c]);
float x2 = (t + 2u < 3u) ? float(conv_state[ulong(t + 2u) * 8192ul + c]) : float(all_proj[ulong(t + 2u - 3u) * stride + c]);
float x3 = (t + 3u < 3u) ? float(conv_state[ulong(t + 3u) * 8192ul + c]) : float(all_proj[ulong(t + 3u - 3u) * stride + c]);

float acc = w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3;
float val = acc / (1.0f + exp(-acc)); // SiLU

if (head >= 32u) {
    v_out[(ulong(t) * 32ul + ulong(head - 32u)) * 128ul + d] = bfloat16_t(val);
    return;
}

float sq = simd_sum(val * val);
threadgroup float sg_sums[4];
uint sg = d >> 5;
uint lane = d & 31u;
if (lane == 0u) sg_sums[sg] = sq;
threadgroup_barrier(mem_flags::mem_threadgroup);

if (sg == 0u) {
    float s = (lane < 4u) ? sg_sums[lane] : 0.0f;
    float total = simd_sum(s);
    if (lane == 0u) {
        float inv = rsqrt(total + 1e-6f);
        sg_sums[0] = (head < 16u) ? (inv * 0.08838834764831845f) : inv;
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
float out_v = val * sg_sums[0];

if (head < 16u) {
    q_out[(ulong(t) * 16ul + ulong(head)) * 128ul + d] = bfloat16_t(out_v);
} else {
    k_out[(ulong(t) * 16ul + ulong(head - 16u)) * 128ul + d] = bfloat16_t(out_v);
}
