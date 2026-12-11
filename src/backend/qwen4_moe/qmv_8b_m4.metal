// Register-only multi-token 8-bit affine QMV for speculative verify (2 <= M <= 4).
// Uses uchar4 vector loads (ZERO bitshifts!) + 2 output rows per simdgroup.
uint lane = thread_position_in_grid.x;
uint row0 = thread_position_in_grid.y * 2u;
uint N = w_shape[0];
if (row0 >= N) return;
uint row1 = min(row0 + 1u, N - 1u);
uint M = x_shape[0];
uint K = x_shape[1];
uint num_groups = scales_shape[1];
uint gs_shift = ((K / num_groups) == 128u) ? 7u : 6u;

ulong w4_stride = ulong(K) >> 2; // uchar4 per row
const device uchar4* w0p = ((const device uchar4*)w) + ulong(row0) * w4_stride;
const device uchar4* w1p = ((const device uchar4*)w) + ulong(row1) * w4_stride;
const device bfloat16_t* s0p = scales + ulong(row0) * ulong(num_groups);
const device bfloat16_t* s1p = scales + ulong(row1) * ulong(num_groups);
const device bfloat16_t* b0p = biases + ulong(row0) * ulong(num_groups);
const device bfloat16_t* b1p = biases + ulong(row1) * ulong(num_groups);

uint t1 = min(1u, M - 1u);
uint t2 = min(2u, M - 1u);
uint t3 = min(3u, M - 1u);

float r0a0 = 0, r0a1 = 0, r0a2 = 0, r0a3 = 0;
float r1a0 = 0, r1a1 = 0, r1a2 = 0, r1a3 = 0;

for (uint base = 0u; base < K; base += 256u) {
    uint col = base + lane * 8u;
    uint g = col >> gs_shift;
    uint c4 = col >> 2;

    const device bfloat16_t* p0 = x + col;
    float4 x0a = float4(p0[0], p0[1], p0[2], p0[3]);
    float4 x0b = float4(p0[4], p0[5], p0[6], p0[7]);
    float xs0 = (x0a.x + x0a.y + x0a.z + x0a.w) + (x0b.x + x0b.y + x0b.z + x0b.w);

    const device bfloat16_t* p1 = x + ulong(t1) * ulong(K) + col;
    float4 x1a = float4(p1[0], p1[1], p1[2], p1[3]);
    float4 x1b = float4(p1[4], p1[5], p1[6], p1[7]);
    float xs1 = (x1a.x + x1a.y + x1a.z + x1a.w) + (x1b.x + x1b.y + x1b.z + x1b.w);

    const device bfloat16_t* p2 = x + ulong(t2) * ulong(K) + col;
    float4 x2a = float4(p2[0], p2[1], p2[2], p2[3]);
    float4 x2b = float4(p2[4], p2[5], p2[6], p2[7]);
    float xs2 = (x2a.x + x2a.y + x2a.z + x2a.w) + (x2b.x + x2b.y + x2b.z + x2b.w);

    const device bfloat16_t* p3 = x + ulong(t3) * ulong(K) + col;
    float4 x3a = float4(p3[0], p3[1], p3[2], p3[3]);
    float4 x3b = float4(p3[4], p3[5], p3[6], p3[7]);
    float xs3 = (x3a.x + x3a.y + x3a.z + x3a.w) + (x3b.x + x3b.y + x3b.z + x3b.w);

    {
        float sc = float(s0p[g]);
        float bi = float(b0p[g]);
        float4 fa = float4(w0p[c4]);
        float4 fb = float4(w0p[c4 + 1u]);
        r0a0 += sc * (dot(x0a, fa) + dot(x0b, fb)) + bi * xs0;
        r0a1 += sc * (dot(x1a, fa) + dot(x1b, fb)) + bi * xs1;
        r0a2 += sc * (dot(x2a, fa) + dot(x2b, fb)) + bi * xs2;
        r0a3 += sc * (dot(x3a, fa) + dot(x3b, fb)) + bi * xs3;
    }
    {
        float sc = float(s1p[g]);
        float bi = float(b1p[g]);
        float4 fa = float4(w1p[c4]);
        float4 fb = float4(w1p[c4 + 1u]);
        r1a0 += sc * (dot(x0a, fa) + dot(x0b, fb)) + bi * xs0;
        r1a1 += sc * (dot(x1a, fa) + dot(x1b, fb)) + bi * xs1;
        r1a2 += sc * (dot(x2a, fa) + dot(x2b, fb)) + bi * xs2;
        r1a3 += sc * (dot(x3a, fa) + dot(x3b, fb)) + bi * xs3;
    }
}

r0a0 = simd_sum(r0a0); r0a1 = simd_sum(r0a1); r0a2 = simd_sum(r0a2); r0a3 = simd_sum(r0a3);
r1a0 = simd_sum(r1a0); r1a1 = simd_sum(r1a1); r1a2 = simd_sum(r1a2); r1a3 = simd_sum(r1a3);

if (lane == 0u) {
    out[row0] = bfloat16_t(r0a0);
    if (M > 1u) out[ulong(N) + row0] = bfloat16_t(r0a1);
    if (M > 2u) out[2ul * ulong(N) + row0] = bfloat16_t(r0a2);
    if (M > 3u) out[3ul * ulong(N) + row0] = bfloat16_t(r0a3);
    if (row0 + 1u < N) {
        out[row1] = bfloat16_t(r1a0);
        if (M > 1u) out[ulong(N) + row1] = bfloat16_t(r1a1);
        if (M > 2u) out[2ul * ulong(N) + row1] = bfloat16_t(r1a2);
        if (M > 3u) out[3ul * ulong(N) + row1] = bfloat16_t(r1a3);
    }
}
