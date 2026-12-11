// Ultra-low-register 32-bit-load expert-deduplicated 4-bit Down projection (2 <= T <= 4, I=512, H=2048, gs=64).
// Dedicated 1-token fast path (4 accumulators, sequential row unpack -> ZERO spills, max occupancy!).
// Grid: (32, 512, T*8), Threadgroup: (32, 4, 1) -> 512 * 4 = 2048 output channels.
uint lane = thread_position_in_grid.x;
uint row_base = thread_position_in_grid.y * 4u;
uint u = thread_position_in_grid.z;

int e = uniq_exp[u];
if (e < 0) return;

int s0 = uniq_slots[u * 4u + 0u];
int s1 = uniq_slots[u * 4u + 1u];
int s2 = uniq_slots[u * 4u + 2u];
int s3 = uniq_slots[u * 4u + 3u];

const device uint* dwp = (const device uint*)dw;
const float4 kScale = float4(1.0f, 1.0f / 16.0f, 1.0f / 256.0f, 1.0f / 4096.0f);
ulong r0 = ulong(e) * 2048ul + ulong(row_base);

uint active = (s0 >= 0 ? 1u : 0u) + (s1 >= 0 ? 1u : 0u) + (s2 >= 0 ? 1u : 0u) + (s3 >= 0 ? 1u : 0u);

// Ultra-fast 1-token path (~65% of experts!): ONLY 4 accumulators, sequential 32-bit uint row loads!
if (active == 1u) {
    uint tok = (s0 >= 0) ? 0u : ((s1 >= 0) ? 1u : ((s2 >= 0) ? 2u : 3u));
    int slot = (s0 >= 0) ? s0 : ((s1 >= 0) ? s1 : ((s2 >= 0) ? s2 : s3));
    const device bfloat16_t* xbase = sel + (ulong(tok) * 8ul + ulong(slot)) * 512ul;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint step = 0u; step < 2u; ++step) {
        uint col = step * 256u + lane * 8u;
        uint g = col >> 6;
        uint uoff = col >> 3;

        const device bfloat16_t* xp = xbase + col;
        float4 xa = float4(xp[0], xp[1], xp[2], xp[3]);
        float4 xb = float4(xp[4], xp[5], xp[6], xp[7]);
        float xs = (xa.x + xa.y + xa.z + xa.w) + (xb.x + xb.y + xb.z + xb.w);
        xa *= kScale;
        xb *= kScale;

        {
            uint pw = dwp[r0 * 64ul + uoff];
            ushort pa = ushort(pw), pb = ushort(pw >> 16);
            float4 fa = float4(pa & 0x000Fu, pa & 0x00F0u, pa & 0x0F00u, pa & 0xF000u);
            float4 fb = float4(pb & 0x000Fu, pb & 0x00F0u, pb & 0x0F00u, pb & 0xF000u);
            a0 += float(ds[r0 * 8ul + g]) * (dot(xa, fa) + dot(xb, fb)) + float(db[r0 * 8ul + g]) * xs;
        }
        {
            uint pw = dwp[(r0 + 1ul) * 64ul + uoff];
            ushort pa = ushort(pw), pb = ushort(pw >> 16);
            float4 fa = float4(pa & 0x000Fu, pa & 0x00F0u, pa & 0x0F00u, pa & 0xF000u);
            float4 fb = float4(pb & 0x000Fu, pb & 0x00F0u, pb & 0x0F00u, pb & 0xF000u);
            a1 += float(ds[(r0 + 1ul) * 8ul + g]) * (dot(xa, fa) + dot(xb, fb)) + float(db[(r0 + 1ul) * 8ul + g]) * xs;
        }
        {
            uint pw = dwp[(r0 + 2ul) * 64ul + uoff];
            ushort pa = ushort(pw), pb = ushort(pw >> 16);
            float4 fa = float4(pa & 0x000Fu, pa & 0x00F0u, pa & 0x0F00u, pa & 0xF000u);
            float4 fb = float4(pb & 0x000Fu, pb & 0x00F0u, pb & 0x0F00u, pb & 0xF000u);
            a2 += float(ds[(r0 + 2ul) * 8ul + g]) * (dot(xa, fa) + dot(xb, fb)) + float(db[(r0 + 2ul) * 8ul + g]) * xs;
        }
        {
            uint pw = dwp[(r0 + 3ul) * 64ul + uoff];
            ushort pa = ushort(pw), pb = ushort(pw >> 16);
            float4 fa = float4(pa & 0x000Fu, pa & 0x00F0u, pa & 0x0F00u, pa & 0xF000u);
            float4 fb = float4(pb & 0x000Fu, pb & 0x00F0u, pb & 0x0F00u, pb & 0xF000u);
            a3 += float(ds[(r0 + 3ul) * 8ul + g]) * (dot(xa, fa) + dot(xb, fb)) + float(db[(r0 + 3ul) * 8ul + g]) * xs;
        }
    }
    float v0 = simd_sum(a0), v1 = simd_sum(a1), v2 = simd_sum(a2), v3 = simd_sum(a3);
    if (lane == 0u) {
        ulong o = (ulong(tok) * 8ul + ulong(slot)) * 2048ul + row_base;
        out[o + 0u] = bfloat16_t(v0); out[o + 1u] = bfloat16_t(v1);
        out[o + 2u] = bfloat16_t(v2); out[o + 3u] = bfloat16_t(v3);
    }
    return;
}

// Multi-token path: 16 accumulators, 1 row unpacked at a time (cuts register pressure in HALF!)
float a00=0, a01=0, a02=0, a03=0;
float a10=0, a11=0, a12=0, a13=0;
float a20=0, a21=0, a22=0, a23=0;
float a30=0, a31=0, a32=0, a33=0;

for (uint step = 0u; step < 2u; ++step) {
    uint col = step * 256u + lane * 8u;
    uint g = col >> 6;
    uint uoff = col >> 3;

    // Process 1 row at a time so only ONE (fa, fb) pair is live!
    for (uint rr = 0u; rr < 4u; ++rr) {
        ulong rx = r0 + ulong(rr);
        uint pw = dwp[rx * 64ul + uoff];
        ushort pa = ushort(pw), pb = ushort(pw >> 16);
        float4 fa = float4(pa & 0x000Fu, pa & 0x00F0u, pa & 0x0F00u, pa & 0xF000u);
        float4 fb = float4(pb & 0x000Fu, pb & 0x00F0u, pb & 0x0F00u, pb & 0xF000u);
        float sc = float(ds[rx * 8ul + g]), bi = float(db[rx * 8ul + g]);

        if (s0 >= 0) {
            const device bfloat16_t* xp = sel + ulong(s0) * 512ul + col;
            float4 xa = float4(xp[0], xp[1], xp[2], xp[3]); float4 xb = float4(xp[4], xp[5], xp[6], xp[7]);
            float xs = (xa.x+xa.y+xa.z+xa.w) + (xb.x+xb.y+xb.z+xb.w);
            xa *= kScale; xb *= kScale;
            float d = sc * (dot(xa, fa) + dot(xb, fb)) + bi * xs;
            if (rr == 0u) a00 += d; else if (rr == 1u) a10 += d; else if (rr == 2u) a20 += d; else a30 += d;
        }
        if (s1 >= 0) {
            const device bfloat16_t* xp = sel + (8ul + ulong(s1)) * 512ul + col;
            float4 xa = float4(xp[0], xp[1], xp[2], xp[3]); float4 xb = float4(xp[4], xp[5], xp[6], xp[7]);
            float xs = (xa.x+xa.y+xa.z+xa.w) + (xb.x+xb.y+xb.z+xb.w);
            xa *= kScale; xb *= kScale;
            float d = sc * (dot(xa, fa) + dot(xb, fb)) + bi * xs;
            if (rr == 0u) a01 += d; else if (rr == 1u) a11 += d; else if (rr == 2u) a21 += d; else a31 += d;
        }
        if (s2 >= 0) {
            const device bfloat16_t* xp = sel + (16ul + ulong(s2)) * 512ul + col;
            float4 xa = float4(xp[0], xp[1], xp[2], xp[3]); float4 xb = float4(xp[4], xp[5], xp[6], xp[7]);
            float xs = (xa.x+xa.y+xa.z+xa.w) + (xb.x+xb.y+xb.z+xb.w);
            xa *= kScale; xb *= kScale;
            float d = sc * (dot(xa, fa) + dot(xb, fb)) + bi * xs;
            if (rr == 0u) a02 += d; else if (rr == 1u) a12 += d; else if (rr == 2u) a22 += d; else a32 += d;
        }
        if (s3 >= 0) {
            const device bfloat16_t* xp = sel + (24ul + ulong(s3)) * 512ul + col;
            float4 xa = float4(xp[0], xp[1], xp[2], xp[3]); float4 xb = float4(xp[4], xp[5], xp[6], xp[7]);
            float xs = (xa.x+xa.y+xa.z+xa.w) + (xb.x+xb.y+xb.z+xb.w);
            xa *= kScale; xb *= kScale;
            float d = sc * (dot(xa, fa) + dot(xb, fb)) + bi * xs;
            if (rr == 0u) a03 += d; else if (rr == 1u) a13 += d; else if (rr == 2u) a23 += d; else a33 += d;
        }
    }
}

if (s0 >= 0) {
    float v0 = simd_sum(a00), v1 = simd_sum(a10), v2 = simd_sum(a20), v3 = simd_sum(a30);
    if (lane == 0u) {
        ulong o = ulong(s0) * 2048ul + row_base;
        out[o + 0u] = bfloat16_t(v0); out[o + 1u] = bfloat16_t(v1);
        out[o + 2u] = bfloat16_t(v2); out[o + 3u] = bfloat16_t(v3);
    }
}
if (s1 >= 0) {
    float v0 = simd_sum(a01), v1 = simd_sum(a11), v2 = simd_sum(a21), v3 = simd_sum(a31);
    if (lane == 0u) {
        ulong o = (8ul + ulong(s1)) * 2048ul + row_base;
        out[o + 0u] = bfloat16_t(v0); out[o + 1u] = bfloat16_t(v1);
        out[o + 2u] = bfloat16_t(v2); out[o + 3u] = bfloat16_t(v3);
    }
}
if (s2 >= 0) {
    float v0 = simd_sum(a02), v1 = simd_sum(a12), v2 = simd_sum(a22), v3 = simd_sum(a32);
    if (lane == 0u) {
        ulong o = (16ul + ulong(s2)) * 2048ul + row_base;
        out[o + 0u] = bfloat16_t(v0); out[o + 1u] = bfloat16_t(v1);
        out[o + 2u] = bfloat16_t(v2); out[o + 3u] = bfloat16_t(v3);
    }
}
if (s3 >= 0) {
    float v0 = simd_sum(a03), v1 = simd_sum(a13), v2 = simd_sum(a23), v3 = simd_sum(a33);
    if (lane == 0u) {
        ulong o = (24ul + ulong(s3)) * 2048ul + row_base;
        out[o + 0u] = bfloat16_t(v0); out[o + 1u] = bfloat16_t(v1);
        out[o + 2u] = bfloat16_t(v2); out[o + 3u] = bfloat16_t(v3);
    }
}
