// Fused grouped RMSNorm + pre-shifted (1+w) weight multiply for Qwen4 Hyper-Connections.
// Input x: [B*T, 4, 2048] (contiguous view of [1, T, 8192]), w: [4, 2048], out: [B*T, 4, 2048].
// Grid: (256, 4, T), Threadgroup: (256, 1, 1) -> 1 threadgroup per (token, stream) = 8 elements/thread.
uint tid = thread_position_in_threadgroup.x;
uint stream = thread_position_in_grid.y;
uint tok = thread_position_in_grid.z;

const device bfloat16_t* row = x + (ulong(tok) * 4ul + ulong(stream)) * 2048ul;
const device bfloat16_t* wr = w + ulong(stream) * 2048ul;
device bfloat16_t* dst = out + (ulong(tok) * 4ul + ulong(stream)) * 2048ul;

uint off = tid * 8u;
float v0 = float(row[off + 0]), v1 = float(row[off + 1]);
float v2 = float(row[off + 2]), v3 = float(row[off + 3]);
float v4 = float(row[off + 4]), v5 = float(row[off + 5]);
float v6 = float(row[off + 6]), v7 = float(row[off + 7]);

float sq = v0*v0 + v1*v1 + v2*v2 + v3*v3 + v4*v4 + v5*v5 + v6*v6 + v7*v7;
sq = simd_sum(sq);

threadgroup float sg_sums[8];
uint sg = tid >> 5;
uint lane = tid & 31u;
if (lane == 0u) sg_sums[sg] = sq;
threadgroup_barrier(mem_flags::mem_threadgroup);

float total = 0.0f;
if (sg == 0u) {
    float val = (lane < 8u) ? sg_sums[lane] : 0.0f;
    total = simd_sum(val);
    if (lane == 0u) sg_sums[0] = rsqrt(total * (1.0f / 2048.0f) + 1e-6f);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
float inv = sg_sums[0];

dst[off + 0] = bfloat16_t(v0 * inv * float(wr[off + 0]));
dst[off + 1] = bfloat16_t(v1 * inv * float(wr[off + 1]));
dst[off + 2] = bfloat16_t(v2 * inv * float(wr[off + 2]));
dst[off + 3] = bfloat16_t(v3 * inv * float(wr[off + 3]));
dst[off + 4] = bfloat16_t(v4 * inv * float(wr[off + 4]));
dst[off + 5] = bfloat16_t(v5 * inv * float(wr[off + 5]));
dst[off + 6] = bfloat16_t(v6 * inv * float(wr[off + 6]));
dst[off + 7] = bfloat16_t(v7 * inv * float(wr[off + 7]));
