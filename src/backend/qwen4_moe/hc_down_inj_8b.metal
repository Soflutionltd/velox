// High-occupancy fused HC down+inject 8-bit QMV + silu(down * 0.25) + sigmoid(inj * 0.25) * 2.0
// 260 threadgroups (1 TG of 4 simdgroups per row, splitting K=8192 into 4x2048 -> ONLY 8 steps/sg!).
// Saturates all 38 M2 Max GPU cores (6.8 TGs/core vs 1.7 previously). Works for 1 <= T <= 4.
// Grid: (128, 260, 1), Threadgroup: (128, 1, 1).
uint tid = thread_position_in_threadgroup.x;
uint sg = tid >> 5;       // 0..3
uint lane = tid & 31u;    // 0..31
uint row = thread_position_in_grid.y;
if (row >= 260u) return;

uint T = x_shape[0];
const device uchar4* wp = ((const device uchar4*)w) + ulong(row) * 2048ul;
const device bfloat16_t* sp = scales + ulong(row) * 128ul;
const device bfloat16_t* bp = biases + ulong(row) * 128ul;

float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

uint k_start = sg * 2048u;
uint k_end = k_start + 2048u;

for (uint base = k_start; base < k_end; base += 256u) {
    uint col = base + lane * 8u;
    uint g = col >> 6;
    uint c4 = col >> 2;

    float sc = float(sp[g]);
    float bi = float(bp[g]);
    float4 wa = float4(wp[c4]);
    float4 wb = float4(wp[c4 + 1u]);

    const device bfloat16_t* p0 = x + col;
    float4 x0a = float4(p0[0], p0[1], p0[2], p0[3]);
    float4 x0b = float4(p0[4], p0[5], p0[6], p0[7]);
    float xs0 = (x0a.x + x0a.y + x0a.z + x0a.w) + (x0b.x + x0b.y + x0b.z + x0b.w);
    a0 += sc * (dot(x0a, wa) + dot(x0b, wb)) + bi * xs0;

    if (T > 1u) {
        const device bfloat16_t* p1 = x + 8192ul + col;
        float4 x1a = float4(p1[0], p1[1], p1[2], p1[3]);
        float4 x1b = float4(p1[4], p1[5], p1[6], p1[7]);
        float xs1 = (x1a.x + x1a.y + x1a.z + x1a.w) + (x1b.x + x1b.y + x1b.z + x1b.w);
        a1 += sc * (dot(x1a, wa) + dot(x1b, wb)) + bi * xs1;
    }
    if (T > 2u) {
        const device bfloat16_t* p2 = x + 16384ul + col;
        float4 x2a = float4(p2[0], p2[1], p2[2], p2[3]);
        float4 x2b = float4(p2[4], p2[5], p2[6], p2[7]);
        float xs2 = (x2a.x + x2a.y + x2a.z + x2a.w) + (x2b.x + x2b.y + x2b.z + x2b.w);
        a2 += sc * (dot(x2a, wa) + dot(x2b, wb)) + bi * xs2;
    }
    if (T > 3u) {
        const device bfloat16_t* p3 = x + 24576ul + col;
        float4 x3a = float4(p3[0], p3[1], p3[2], p3[3]);
        float4 x3b = float4(p3[4], p3[5], p3[6], p3[7]);
        float xs3 = (x3a.x + x3a.y + x3a.z + x3a.w) + (x3b.x + x3b.y + x3b.z + x3b.w);
        a3 += sc * (dot(x3a, wa) + dot(x3b, wb)) + bi * xs3;
    }
}

a0 = simd_sum(a0);
if (T > 1u) a1 = simd_sum(a1);
if (T > 2u) a2 = simd_sum(a2);
if (T > 3u) a3 = simd_sum(a3);

threadgroup float tg[4][4];
if (lane == 0u) {
    tg[0][sg] = a0;
    if (T > 1u) tg[1][sg] = a1;
    if (T > 2u) tg[2][sg] = a2;
    if (T > 3u) tg[3][sg] = a3;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (tid == 0u) {
    float s0 = tg[0][0] + tg[0][1] + tg[0][2] + tg[0][3];
    float s1 = (T > 1u) ? (tg[1][0] + tg[1][1] + tg[1][2] + tg[1][3]) : 0.0f;
    float s2 = (T > 2u) ? (tg[2][0] + tg[2][1] + tg[2][2] + tg[2][3]) : 0.0f;
    float s3 = (T > 3u) ? (tg[3][0] + tg[3][1] + tg[3][2] + tg[3][3]) : 0.0f;
    if (row < 256u) {
        float v0 = s0 * 0.25f;
        down_out[row] = bfloat16_t(v0 / (1.0f + exp(-v0)));
        if (T > 1u) { float v1 = s1 * 0.25f; down_out[256ul + row] = bfloat16_t(v1 / (1.0f + exp(-v1))); }
        if (T > 2u) { float v2 = s2 * 0.25f; down_out[512ul + row] = bfloat16_t(v2 / (1.0f + exp(-v2))); }
        if (T > 3u) { float v3 = s3 * 0.25f; down_out[768ul + row] = bfloat16_t(v3 / (1.0f + exp(-v3))); }
    } else {
        uint j = row - 256u;
        inj_out[j] = bfloat16_t(2.0f / (1.0f + exp(-s0 * 0.25f)));
        if (T > 1u) inj_out[4ul + j] = bfloat16_t(2.0f / (1.0f + exp(-s1 * 0.25f)));
        if (T > 2u) inj_out[8ul + j] = bfloat16_t(2.0f / (1.0f + exp(-s2 * 0.25f)));
        if (T > 3u) inj_out[12ul + j] = bfloat16_t(2.0f / (1.0f + exp(-s3 * 0.25f)));
    }
}
