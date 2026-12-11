// Multi-token affine 4-bit quantized matvec (2 <= M <= 6, K % 256 == 0, gs in {64, 128}).
uint lane = thread_position_in_grid.x;
uint row = thread_position_in_grid.y;
uint N = w_shape[0];
if (row >= N) return;
uint M = x_shape[0];
uint K = x_shape[1];
uint num_groups = scales_shape[1];
uint gs_shift = ((K / num_groups) == 128) ? 7u : 6u;

const device uint* w_row = w + ulong(row) * ulong(K >> 3);
const device bfloat16_t* s_row = scales + ulong(row) * ulong(num_groups);
const device bfloat16_t* b_row = biases + ulong(row) * ulong(num_groups);

float acc[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
for (uint base = 0; base < K; base += 256) {
    uint col = base + lane * 8;
    uint g = col >> gs_shift;
    float sc = float(s_row[g]);
    float bi = float(b_row[g]);

    uint pk = w_row[col >> 3];
    float4 fw0 = float4(
        float(pk & 0xFu),
        float((pk >> 4) & 0xFu),
        float((pk >> 8) & 0xFu),
        float((pk >> 12) & 0xFu));
    float4 fw1 = float4(
        float((pk >> 16) & 0xFu),
        float((pk >> 20) & 0xFu),
        float((pk >> 24) & 0xFu),
        float((pk >> 28) & 0xFu));

    for (uint t = 0; t < M; ++t) {
        const device bfloat16_t* xt = x + ulong(t) * ulong(K) + col;
        float4 x0 = float4(float(xt[0]), float(xt[1]), float(xt[2]), float(xt[3]));
        float4 x1 = float4(float(xt[4]), float(xt[5]), float(xt[6]), float(xt[7]));
        float d = dot(x0, fw0) + dot(x1, fw1);
        float s = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);
        acc[t] += sc * d + bi * s;
    }
}
for (uint t = 0; t < M; ++t) {
    float total = simd_sum(acc[t]);
    if (lane == 0) out[ulong(t) * ulong(N) + row] = bfloat16_t(total);
}
