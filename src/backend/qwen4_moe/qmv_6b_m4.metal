// High-bandwidth multi-token 6-bit affine QMV for lm_head (2 <= M <= 4, K % 256 == 0, gs == 64).
// 4 rows/simdgroup + specialized M=3 (K=2) zero-waste fast path -> cuts x loads in HALF and skips unused tokens!
// Grid: (32, (N + 3) / 4, 1), Threadgroup: (32, 4, 1).
uint lane = thread_position_in_grid.x;
uint row0 = thread_position_in_grid.y * 4u;
uint N = w_shape[0];
if (row0 >= N) return;
uint M = x_shape[0];
uint K = x_shape[1];
uint num_groups = scales_shape[1];

ulong row_u16 = (ulong(K) >> 3) * 3ul; // 3 ushort (6 bytes) per 8 elements
const device ushort* wbase = (const device ushort*)w;

if (M == 3u) {
    float a00=0, a01=0, a02=0;
    float a10=0, a11=0, a12=0;
    float a20=0, a21=0, a22=0;
    float a30=0, a31=0, a32=0;

    for (uint base = 0; base < K; base += 256u) {
        uint col = base + lane * 8u;
        uint g = col >> 6;
        uint uoff = (col >> 3) * 3u;

        const device bfloat16_t* p0 = x + col;
        const device bfloat16_t* p1 = x + ulong(K) + col;
        const device bfloat16_t* p2 = x + 2ul * ulong(K) + col;

        float4 x0a = float4(p0[0], p0[1], p0[2], p0[3]); float4 x0b = float4(p0[4], p0[5], p0[6], p0[7]);
        float xs0 = (x0a.x+x0a.y+x0a.z+x0a.w) + (x0b.x+x0b.y+x0b.z+x0b.w);
        float4 x1a = float4(p1[0], p1[1], p1[2], p1[3]); float4 x1b = float4(p1[4], p1[5], p1[6], p1[7]);
        float xs1 = (x1a.x+x1a.y+x1a.z+x1a.w) + (x1b.x+x1b.y+x1b.z+x1b.w);
        float4 x2a = float4(p2[0], p2[1], p2[2], p2[3]); float4 x2b = float4(p2[4], p2[5], p2[6], p2[7]);
        float xs2 = (x2a.x+x2a.y+x2a.z+x2a.w) + (x2b.x+x2b.y+x2b.z+x2b.w);

        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            uint ri = min(row0 + r, N - 1u);
            const device ushort* wp = wbase + ulong(ri) * row_u16 + uoff;
            float sc = float(scales[ulong(ri) * ulong(num_groups) + g]);
            float bi = float(biases[ulong(ri) * ulong(num_groups) + g]);
            uint h0 = uint(wp[0]), h1 = uint(wp[1]), h2 = uint(wp[2]);
            float4 fa = float4(h0 & 63u, (h0 >> 6) & 63u, (h0 >> 12) | ((h1 & 3u) << 4), (h1 >> 2) & 63u);
            float4 fb = float4((h1 >> 8) & 63u, (h1 >> 14) | ((h2 & 15u) << 2), (h2 >> 4) & 63u, h2 >> 10);
            float d0 = sc * (dot(x0a, fa) + dot(x0b, fb)) + bi * xs0;
            float d1 = sc * (dot(x1a, fa) + dot(x1b, fb)) + bi * xs1;
            float d2 = sc * (dot(x2a, fa) + dot(x2b, fb)) + bi * xs2;
            if (r == 0u) { a00 += d0; a01 += d1; a02 += d2; }
            else if (r == 1u) { a10 += d0; a11 += d1; a12 += d2; }
            else if (r == 2u) { a20 += d0; a21 += d1; a22 += d2; }
            else { a30 += d0; a31 += d1; a32 += d2; }
        }
    }
    a00 = simd_sum(a00); a01 = simd_sum(a01); a02 = simd_sum(a02);
    a10 = simd_sum(a10); a11 = simd_sum(a11); a12 = simd_sum(a12);
    a20 = simd_sum(a20); a21 = simd_sum(a21); a22 = simd_sum(a22);
    a30 = simd_sum(a30); a31 = simd_sum(a31); a32 = simd_sum(a32);
    if (lane == 0u) {
        out[row0] = bfloat16_t(a00); out[ulong(N)+row0] = bfloat16_t(a01); out[2ul*ulong(N)+row0] = bfloat16_t(a02);
        if (row0+1u < N) { out[row0+1u] = bfloat16_t(a10); out[ulong(N)+row0+1u] = bfloat16_t(a11); out[2ul*ulong(N)+row0+1u] = bfloat16_t(a12); }
        if (row0+2u < N) { out[row0+2u] = bfloat16_t(a20); out[ulong(N)+row0+2u] = bfloat16_t(a21); out[2ul*ulong(N)+row0+2u] = bfloat16_t(a22); }
        if (row0+3u < N) { out[row0+3u] = bfloat16_t(a30); out[ulong(N)+row0+3u] = bfloat16_t(a31); out[2ul*ulong(N)+row0+3u] = bfloat16_t(a32); }
    }
    return;
}

uint t1 = min(1u, M - 1u);
uint t2 = min(2u, M - 1u);
uint t3 = min(3u, M - 1u);
float a00=0, a01=0, a02=0, a03=0;
float a10=0, a11=0, a12=0, a13=0;
float a20=0, a21=0, a22=0, a23=0;
float a30=0, a31=0, a32=0, a33=0;

for (uint base = 0; base < K; base += 256u) {
    uint col = base + lane * 8u;
    uint g = col >> 6;
    uint uoff = (col >> 3) * 3u;

    const device bfloat16_t* p0 = x + col;
    const device bfloat16_t* p1 = x + ulong(t1) * ulong(K) + col;
    const device bfloat16_t* p2 = x + ulong(t2) * ulong(K) + col;
    const device bfloat16_t* p3 = x + ulong(t3) * ulong(K) + col;

    float4 x0a = float4(p0[0], p0[1], p0[2], p0[3]); float4 x0b = float4(p0[4], p0[5], p0[6], p0[7]);
    float xs0 = (x0a.x+x0a.y+x0a.z+x0a.w) + (x0b.x+x0b.y+x0b.z+x0b.w);
    float4 x1a = float4(p1[0], p1[1], p1[2], p1[3]); float4 x1b = float4(p1[4], p1[5], p1[6], p1[7]);
    float xs1 = (x1a.x+x1a.y+x1a.z+x1a.w) + (x1b.x+x1b.y+x1b.z+x1b.w);
    float4 x2a = float4(p2[0], p2[1], p2[2], p2[3]); float4 x2b = float4(p2[4], p2[5], p2[6], p2[7]);
    float xs2 = (x2a.x+x2a.y+x2a.z+x2a.w) + (x2b.x+x2b.y+x2b.z+x2b.w);
    float4 x3a = float4(p3[0], p3[1], p3[2], p3[3]); float4 x3b = float4(p3[4], p3[5], p3[6], p3[7]);
    float xs3 = (x3a.x+x3a.y+x3a.z+x3a.w) + (x3b.x+x3b.y+x3b.z+x3b.w);

    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        uint ri = min(row0 + r, N - 1u);
        const device ushort* wp = wbase + ulong(ri) * row_u16 + uoff;
        float sc = float(scales[ulong(ri) * ulong(num_groups) + g]);
        float bi = float(biases[ulong(ri) * ulong(num_groups) + g]);
        uint h0 = uint(wp[0]), h1 = uint(wp[1]), h2 = uint(wp[2]);
        float4 fa = float4(h0 & 63u, (h0 >> 6) & 63u, (h0 >> 12) | ((h1 & 3u) << 4), (h1 >> 2) & 63u);
        float4 fb = float4((h1 >> 8) & 63u, (h1 >> 14) | ((h2 & 15u) << 2), (h2 >> 4) & 63u, h2 >> 10);
        float d0 = sc * (dot(x0a, fa) + dot(x0b, fb)) + bi * xs0;
        float d1 = sc * (dot(x1a, fa) + dot(x1b, fb)) + bi * xs1;
        float d2 = sc * (dot(x2a, fa) + dot(x2b, fb)) + bi * xs2;
        float d3 = sc * (dot(x3a, fa) + dot(x3b, fb)) + bi * xs3;
        if (r == 0u) { a00 += d0; a01 += d1; a02 += d2; a03 += d3; }
        else if (r == 1u) { a10 += d0; a11 += d1; a12 += d2; a13 += d3; }
        else if (r == 2u) { a20 += d0; a21 += d1; a22 += d2; a23 += d3; }
        else { a30 += d0; a31 += d1; a32 += d2; a33 += d3; }
    }
}

a00 = simd_sum(a00); a01 = simd_sum(a01); a02 = simd_sum(a02); a03 = simd_sum(a03);
a10 = simd_sum(a10); a11 = simd_sum(a11); a12 = simd_sum(a12); a13 = simd_sum(a13);
a20 = simd_sum(a20); a21 = simd_sum(a21); a22 = simd_sum(a22); a23 = simd_sum(a23);
a30 = simd_sum(a30); a31 = simd_sum(a31); a32 = simd_sum(a32); a33 = simd_sum(a33);

if (lane == 0u) {
    out[row0] = bfloat16_t(a00);
    if (M > 1u) out[ulong(N)+row0] = bfloat16_t(a01);
    if (M > 2u) out[2ul*ulong(N)+row0] = bfloat16_t(a02);
    if (M > 3u) out[3ul*ulong(N)+row0] = bfloat16_t(a03);
    if (row0+1u < N) {
        out[row0+1u] = bfloat16_t(a10);
        if (M > 1u) out[ulong(N)+row0+1u] = bfloat16_t(a11);
        if (M > 2u) out[2ul*ulong(N)+row0+1u] = bfloat16_t(a12);
        if (M > 3u) out[3ul*ulong(N)+row0+1u] = bfloat16_t(a13);
    }
    if (row0+2u < N) {
        out[row0+2u] = bfloat16_t(a20);
        if (M > 1u) out[ulong(N)+row0+2u] = bfloat16_t(a21);
        if (M > 2u) out[2ul*ulong(N)+row0+2u] = bfloat16_t(a22);
        if (M > 3u) out[3ul*ulong(N)+row0+2u] = bfloat16_t(a23);
    }
    if (row0+3u < N) {
        out[row0+3u] = bfloat16_t(a30);
        if (M > 1u) out[ulong(N)+row0+3u] = bfloat16_t(a31);
        if (M > 2u) out[2ul*ulong(N)+row0+3u] = bfloat16_t(a32);
        if (M > 3u) out[3ul*ulong(N)+row0+3u] = bfloat16_t(a33);
    }
}
