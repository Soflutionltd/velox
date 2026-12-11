// High-occupancy 32-bit-load expert-deduplicated 4-bit Gate + Up + SwiGLU (2 <= T <= 4, H=2048, I=512, gs=64).
// 2 rows/simdgroup, 32-bit uint weight loads (8 nibbles/load!), dedicated 1-token fast path (65% of experts!).
// Grid: (32, 256, T*8), Threadgroup: (32, 4, 1) -> 256 * 2 = 512 intermediate rows.
uint lane = thread_position_in_grid.x;
uint row0 = thread_position_in_grid.y * 2u;
uint row1 = row0 + 1u;
uint u = thread_position_in_grid.z;

int e = uniq_exp[u];
if (e < 0) return;

int s0 = uniq_slots[u * 4u + 0u];
int s1 = uniq_slots[u * 4u + 1u];
int s2 = uniq_slots[u * 4u + 2u];
int s3 = uniq_slots[u * 4u + 3u];

ulong r0_u32 = (ulong(e) * 512ul + ulong(row0)) * 256ul; // 2048 / 8 = 256 uint32s/row
ulong r1_u32 = r0_u32 + 256ul;
ulong r0_s = (ulong(e) * 512ul + ulong(row0)) * 32ul;
ulong r1_s = r0_s + 32ul;

const device uint* gw0 = ((const device uint*)gw) + r0_u32;
const device uint* gw1 = ((const device uint*)gw) + r1_u32;
const device uint* uw0 = ((const device uint*)uw) + r0_u32;
const device uint* uw1 = ((const device uint*)uw) + r1_u32;

const float4 kScale = float4(1.0f, 1.0f / 16.0f, 1.0f / 256.0f, 1.0f / 4096.0f);

uint active = (s0 >= 0 ? 1u : 0u) + (s1 >= 0 ? 1u : 0u) + (s2 >= 0 ? 1u : 0u) + (s3 >= 0 ? 1u : 0u);

// Ultra-fast 1-token path (~65% of experts!): ZERO branches in loop, ONLY 4 float accumulators!
if (active == 1u) {
    uint tok = (s0 >= 0) ? 0u : ((s1 >= 0) ? 1u : ((s2 >= 0) ? 2u : 3u));
    int slot = (s0 >= 0) ? s0 : ((s1 >= 0) ? s1 : ((s2 >= 0) ? s2 : s3));
    const device bfloat16_t* xbase = x + ulong(tok) * 2048ul;

    float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
    for (uint step = 0u; step < 8u; ++step) {
        uint col = step * 256u + lane * 8u;
        uint g = col >> 6;
        uint uoff = col >> 3;

        const device bfloat16_t* xp = xbase + col;
        float4 xa = float4(xp[0], xp[1], xp[2], xp[3]);
        float4 xb = float4(xp[4], xp[5], xp[6], xp[7]);
        float xs = (xa.x + xa.y + xa.z + xa.w) + (xb.x + xb.y + xb.z + xb.w);
        xa *= kScale;
        xb *= kScale;

        // Row 0
        {
            uint pg = gw0[uoff], pu = uw0[uoff];
            ushort pga = ushort(pg), pgb = ushort(pg >> 16);
            ushort pua = ushort(pu), pub = ushort(pu >> 16);
            float4 wga = float4(pga & 0x000Fu, pga & 0x00F0u, pga & 0x0F00u, pga & 0xF000u);
            float4 wgb = float4(pgb & 0x000Fu, pgb & 0x00F0u, pgb & 0x0F00u, pgb & 0xF000u);
            float4 wua = float4(pua & 0x000Fu, pua & 0x00F0u, pua & 0x0F00u, pua & 0xF000u);
            float4 wub = float4(pub & 0x000Fu, pub & 0x00F0u, pub & 0x0F00u, pub & 0xF000u);
            g0 += float(gs[r0_s + g]) * (dot(xa, wga) + dot(xb, wgb)) + float(gb[r0_s + g]) * xs;
            u0 += float(us[r0_s + g]) * (dot(xa, wua) + dot(xb, wub)) + float(ub[r0_s + g]) * xs;
        }
        // Row 1
        {
            uint pg = gw1[uoff], pu = uw1[uoff];
            ushort pga = ushort(pg), pgb = ushort(pg >> 16);
            ushort pua = ushort(pu), pub = ushort(pu >> 16);
            float4 wga = float4(pga & 0x000Fu, pga & 0x00F0u, pga & 0x0F00u, pga & 0xF000u);
            float4 wgb = float4(pgb & 0x000Fu, pgb & 0x00F0u, pgb & 0x0F00u, pgb & 0xF000u);
            float4 wua = float4(pua & 0x000Fu, pua & 0x00F0u, pua & 0x0F00u, pua & 0xF000u);
            float4 wub = float4(pub & 0x000Fu, pub & 0x00F0u, pub & 0x0F00u, pub & 0xF000u);
            g1 += float(gs[r1_s + g]) * (dot(xa, wga) + dot(xb, wgb)) + float(gb[r1_s + g]) * xs;
            u1 += float(us[r1_s + g]) * (dot(xa, wua) + dot(xb, wub)) + float(ub[r1_s + g]) * xs;
        }
    }
    g0 = simd_sum(g0); u0 = simd_sum(u0);
    g1 = simd_sum(g1); u1 = simd_sum(u1);
    if (lane == 0u) {
        ulong o = (ulong(tok) * 8ul + ulong(slot)) * 512ul;
        out[o + row0] = bfloat16_t((g0 / (1.0f + exp(-g0))) * u0);
        out[o + row1] = bfloat16_t((g1 / (1.0f + exp(-g1))) * u1);
    }
    return;
}

// Multi-token path (2..4 tokens share this expert): 16 scalar accumulators, 1 row unpacked at a time!
float g0_0=0, g0_1=0, g0_2=0, g0_3=0;
float u0_0=0, u0_1=0, u0_2=0, u0_3=0;
float g1_0=0, g1_1=0, g1_2=0, g1_3=0;
float u1_0=0, u1_1=0, u1_2=0, u1_3=0;

for (uint step = 0u; step < 8u; ++step) {
    uint col = step * 256u + lane * 8u;
    uint g = col >> 6;
    uint uoff = col >> 3;

    // Row 0 weights
    {
        uint pg = gw0[uoff], pu = uw0[uoff];
        ushort pga = ushort(pg), pgb = ushort(pg >> 16);
        ushort pua = ushort(pu), pub = ushort(pu >> 16);
        float4 wga = float4(pga & 0x000Fu, pga & 0x00F0u, pga & 0x0F00u, pga & 0xF000u);
        float4 wgb = float4(pgb & 0x000Fu, pgb & 0x00F0u, pgb & 0x0F00u, pgb & 0xF000u);
        float4 wua = float4(pua & 0x000Fu, pua & 0x00F0u, pua & 0x0F00u, pua & 0xF000u);
        float4 wub = float4(pub & 0x000Fu, pub & 0x00F0u, pub & 0x0F00u, pub & 0xF000u);
        float gsc = float(gs[r0_s + g]), gbi = float(gb[r0_s + g]);
        float usc = float(us[r0_s + g]), ubi = float(ub[r0_s + g]);

        if (s0 >= 0) {
            const device bfloat16_t* xp = x + col;
            float4 xa = float4(xp[0], xp[1], xp[2], xp[3]); float4 xb = float4(xp[4], xp[5], xp[6], xp[7]);
            float xs = (xa.x+xa.y+xa.z+xa.w) + (xb.x+xb.y+xb.z+xb.w);
            xa *= kScale; xb *= kScale;
            g0_0 += gsc * (dot(xa, wga) + dot(xb, wgb)) + gbi * xs;
            u0_0 += usc * (dot(xa, wua) + dot(xb, wub)) + ubi * xs;
        }
        if (s1 >= 0) {
            const device bfloat16_t* xp = x + 2048ul + col;
            float4 xa = float4(xp[0], xp[1], xp[2], xp[3]); float4 xb = float4(xp[4], xp[5], xp[6], xp[7]);
            float xs = (xa.x+xa.y+xa.z+xa.w) + (xb.x+xb.y+xb.z+xb.w);
            xa *= kScale; xb *= kScale;
            g0_1 += gsc * (dot(xa, wga) + dot(xb, wgb)) + gbi * xs;
            u0_1 += usc * (dot(xa, wua) + dot(xb, wub)) + ubi * xs;
        }
        if (s2 >= 0) {
            const device bfloat16_t* xp = x + 4096ul + col;
            float4 xa = float4(xp[0], xp[1], xp[2], xp[3]); float4 xb = float4(xp[4], xp[5], xp[6], xp[7]);
            float xs = (xa.x+xa.y+xa.z+xa.w) + (xb.x+xb.y+xb.z+xb.w);
            xa *= kScale; xb *= kScale;
            g0_2 += gsc * (dot(xa, wga) + dot(xb, wgb)) + gbi * xs;
            u0_2 += usc * (dot(xa, wua) + dot(xb, wub)) + ubi * xs;
        }
        if (s3 >= 0) {
            const device bfloat16_t* xp = x + 6144ul + col;
            float4 xa = float4(xp[0], xp[1], xp[2], xp[3]); float4 xb = float4(xp[4], xp[5], xp[6], xp[7]);
            float xs = (xa.x+xa.y+xa.z+xa.w) + (xb.x+xb.y+xb.z+xb.w);
            xa *= kScale; xb *= kScale;
            g0_3 += gsc * (dot(xa, wga) + dot(xb, wgb)) + gbi * xs;
            u0_3 += usc * (dot(xa, wua) + dot(xb, wub)) + ubi * xs;
        }
    }
    // Row 1 weights
    {
        uint pg = gw1[uoff], pu = uw1[uoff];
        ushort pga = ushort(pg), pgb = ushort(pg >> 16);
        ushort pua = ushort(pu), pub = ushort(pu >> 16);
        float4 wga = float4(pga & 0x000Fu, pga & 0x00F0u, pga & 0x0F00u, pga & 0xF000u);
        float4 wgb = float4(pgb & 0x000Fu, pgb & 0x00F0u, pgb & 0x0F00u, pgb & 0xF000u);
        float4 wua = float4(pua & 0x000Fu, pua & 0x00F0u, pua & 0x0F00u, pua & 0xF000u);
        float4 wub = float4(pub & 0x000Fu, pub & 0x00F0u, pub & 0x0F00u, pub & 0xF000u);
        float gsc = float(gs[r1_s + g]), gbi = float(gb[r1_s + g]);
        float usc = float(us[r1_s + g]), ubi = float(ub[r1_s + g]);

        if (s0 >= 0) {
            const device bfloat16_t* xp = x + col;
            float4 xa = float4(xp[0], xp[1], xp[2], xp[3]); float4 xb = float4(xp[4], xp[5], xp[6], xp[7]);
            float xs = (xa.x+xa.y+xa.z+xa.w) + (xb.x+xb.y+xb.z+xb.w);
            xa *= kScale; xb *= kScale;
            g1_0 += gsc * (dot(xa, wga) + dot(xb, wgb)) + gbi * xs;
            u1_0 += usc * (dot(xa, wua) + dot(xb, wub)) + ubi * xs;
        }
        if (s1 >= 0) {
            const device bfloat16_t* xp = x + 2048ul + col;
            float4 xa = float4(xp[0], xp[1], xp[2], xp[3]); float4 xb = float4(xp[4], xp[5], xp[6], xp[7]);
            float xs = (xa.x+xa.y+xa.z+xa.w) + (xb.x+xb.y+xb.z+xb.w);
            xa *= kScale; xb *= kScale;
            g1_1 += gsc * (dot(xa, wga) + dot(xb, wgb)) + gbi * xs;
            u1_1 += usc * (dot(xa, wua) + dot(xb, wub)) + ubi * xs;
        }
        if (s2 >= 0) {
            const device bfloat16_t* xp = x + 4096ul + col;
            float4 xa = float4(xp[0], xp[1], xp[2], xp[3]); float4 xb = float4(xp[4], xp[5], xp[6], xp[7]);
            float xs = (xa.x+xa.y+xa.z+xa.w) + (xb.x+xb.y+xb.z+xb.w);
            xa *= kScale; xb *= kScale;
            g1_2 += gsc * (dot(xa, wga) + dot(xb, wgb)) + gbi * xs;
            u1_2 += usc * (dot(xa, wua) + dot(xb, wub)) + ubi * xs;
        }
        if (s3 >= 0) {
            const device bfloat16_t* xp = x + 6144ul + col;
            float4 xa = float4(xp[0], xp[1], xp[2], xp[3]); float4 xb = float4(xp[4], xp[5], xp[6], xp[7]);
            float xs = (xa.x+xa.y+xa.z+xa.w) + (xb.x+xb.y+xb.z+xb.w);
            xa *= kScale; xb *= kScale;
            g1_3 += gsc * (dot(xa, wga) + dot(xb, wgb)) + gbi * xs;
            u1_3 += usc * (dot(xa, wua) + dot(xb, wub)) + ubi * xs;
        }
    }
}

if (s0 >= 0) {
    float g0 = simd_sum(g0_0), u0 = simd_sum(u0_0), g1 = simd_sum(g1_0), u1 = simd_sum(u1_0);
    if (lane == 0u) {
        ulong o = ulong(s0) * 512ul;
        out[o + row0] = bfloat16_t((g0 / (1.0f + exp(-g0))) * u0);
        out[o + row1] = bfloat16_t((g1 / (1.0f + exp(-g1))) * u1);
    }
}
if (s1 >= 0) {
    float g0 = simd_sum(g0_1), u0 = simd_sum(u0_1), g1 = simd_sum(g1_1), u1 = simd_sum(u1_1);
    if (lane == 0u) {
        ulong o = (8ul + ulong(s1)) * 512ul;
        out[o + row0] = bfloat16_t((g0 / (1.0f + exp(-g0))) * u0);
        out[o + row1] = bfloat16_t((g1 / (1.0f + exp(-g1))) * u1);
    }
}
if (s2 >= 0) {
    float g0 = simd_sum(g0_2), u0 = simd_sum(u0_2), g1 = simd_sum(g1_2), u1 = simd_sum(u1_2);
    if (lane == 0u) {
        ulong o = (16ul + ulong(s2)) * 512ul;
        out[o + row0] = bfloat16_t((g0 / (1.0f + exp(-g0))) * u0);
        out[o + row1] = bfloat16_t((g1 / (1.0f + exp(-g1))) * u1);
    }
}
if (s3 >= 0) {
    float g0 = simd_sum(g0_3), u0 = simd_sum(u0_3), g1 = simd_sum(g1_3), u1 = simd_sum(u1_3);
    if (lane == 0u) {
        ulong o = (24ul + ulong(s3)) * 512ul;
        out[o + row0] = bfloat16_t((g0 / (1.0f + exp(-g0))) * u0);
        out[o + row1] = bfloat16_t((g1 / (1.0f + exp(-g1))) * u1);
    }
}
