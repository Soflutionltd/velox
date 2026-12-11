// Fused HC up (8-bit [8192, 256], gs=64) + sigmoid + stream mean(mix_w * normed)
// Works for 1 <= T <= 4, ZERO loop (K=256 = 32 lanes * 8 elems), ZERO [T, 8192] DRAM traffic!
// Grid: (32, 2048, 1), Threadgroup: (32, 4, 1) -> 1 simdgroup per output hidden channel j in 0..2047.
uint lane = thread_position_in_grid.x;
uint j = thread_position_in_grid.y;
if (j >= 2048u) return;

uint T = down_shape[0];
uint col = lane * 8u;     // 0..248
uint g = col >> 6;        // 0..3 (gs = 64)
uint c4 = col >> 2;       // 0..62

// Load down_silu [T, 256] ONCE into registers for all 4 streams!
const device bfloat16_t* d0p = down + col;
float4 x0a = float4(d0p[0], d0p[1], d0p[2], d0p[3]);
float4 x0b = float4(d0p[4], d0p[5], d0p[6], d0p[7]);
float xs0 = (x0a.x + x0a.y + x0a.z + x0a.w) + (x0b.x + x0b.y + x0b.z + x0b.w);

float4 x1a = 0, x1b = 0; float xs1 = 0;
float4 x2a = 0, x2b = 0; float xs2 = 0;
float4 x3a = 0, x3b = 0; float xs3 = 0;
if (T > 1u) {
    const device bfloat16_t* p = down + 256ul + col;
    x1a = float4(p[0], p[1], p[2], p[3]); x1b = float4(p[4], p[5], p[6], p[7]);
    xs1 = (x1a.x + x1a.y + x1a.z + x1a.w) + (x1b.x + x1b.y + x1b.z + x1b.w);
}
if (T > 2u) {
    const device bfloat16_t* p = down + 512ul + col;
    x2a = float4(p[0], p[1], p[2], p[3]); x2b = float4(p[4], p[5], p[6], p[7]);
    xs2 = (x2a.x + x2a.y + x2a.z + x2a.w) + (x2b.x + x2b.y + x2b.z + x2b.w);
}
if (T > 3u) {
    const device bfloat16_t* p = down + 768ul + col;
    x3a = float4(p[0], p[1], p[2], p[3]); x3b = float4(p[4], p[5], p[6], p[7]);
    xs3 = (x3a.x + x3a.y + x3a.z + x3a.w) + (x3b.x + x3b.y + x3b.z + x3b.w);
}

// Accumulate 4 streams s = 0..3 into mixed output channel j!
float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
const device uchar4* w4 = (const device uchar4*)w;

for (uint s = 0u; s < 4u; ++s) {
    uint row = s * 2048u + j;
    float sc = float(scales[ulong(row) * 4ul + g]);
    float bi = float(biases[ulong(row) * 4ul + g]);
    const device uchar4* wp = w4 + ulong(row) * 64ul + c4;
    float4 wa = float4(wp[0]);
    float4 wb = float4(wp[1]);

    float u0 = simd_sum(sc * (dot(x0a, wa) + dot(x0b, wb)) + bi * xs0);
    if (lane == 0u) {
        m0 += (1.0f / (1.0f + exp(-u0))) * float(normed[ulong(row)]);
    }
    if (T > 1u) {
        float u1 = simd_sum(sc * (dot(x1a, wa) + dot(x1b, wb)) + bi * xs1);
        if (lane == 0u) m1 += (1.0f / (1.0f + exp(-u1))) * float(normed[8192ul + ulong(row)]);
    }
    if (T > 2u) {
        float u2 = simd_sum(sc * (dot(x2a, wa) + dot(x2b, wb)) + bi * xs2);
        if (lane == 0u) m2 += (1.0f / (1.0f + exp(-u2))) * float(normed[16384ul + ulong(row)]);
    }
    if (T > 3u) {
        float u3 = simd_sum(sc * (dot(x3a, wa) + dot(x3b, wb)) + bi * xs3);
        if (lane == 0u) m3 += (1.0f / (1.0f + exp(-u3))) * float(normed[24576ul + ulong(row)]);
    }
}

if (lane == 0u) {
    out[j] = bfloat16_t(m0 * 0.25f);
    if (T > 1u) out[2048ul + j] = bfloat16_t(m1 * 0.25f);
    if (T > 2u) out[4096ul + j] = bfloat16_t(m2 * 0.25f);
    if (T > 3u) out[6144ul + j] = bfloat16_t(m3 * 0.25f);
}
