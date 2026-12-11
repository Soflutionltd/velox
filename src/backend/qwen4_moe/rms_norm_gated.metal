// Fused DeltaNet RMSNorm(y, weight) * sigmoid(z) with zero-copy read from fused all_proj [1, T, 12352]!
// If z_src last dim == 12352, z starts at offset 8192 inside each token row; otherwise reads z_src [T, 32, 128] directly.
// Inputs: y [T, 32, 128], z_src [1, T, 12352] (or [T, 32, 128]), weight [128]. Output: out [1, T, 4096].
// Grid: (128, 32, T), Threadgroup: (128, 1, 1).
uint d = thread_position_in_threadgroup.x; // 0..127
uint h = thread_position_in_grid.y;        // 0..31
uint t = thread_position_in_grid.z;        // 0..T-1
ulong off = (ulong(t) * 32ul + ulong(h)) * 128ul + d;

float yv = float(y[off]);
float sq = simd_sum(yv * yv);

threadgroup float sg_sums[4];
uint sg = d >> 5;
uint lane = d & 31u;
if (lane == 0u) sg_sums[sg] = sq;
threadgroup_barrier(mem_flags::mem_threadgroup);

if (sg == 0u) {
    float s = (lane < 4u) ? sg_sums[lane] : 0.0f;
    float total = simd_sum(s);
    if (lane == 0u) sg_sums[0] = rsqrt(total * (1.0f / 128.0f) + 1e-6f);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

ulong z_stride = ulong(z_src_shape[2]);
ulong z_off = (z_stride == 12352ul)
    ? (ulong(t) * 12352ul + 8192ul + ulong(h) * 128ul + d)
    : off;
float zv = float(z_src[z_off]);
float gate = 1.0f / (1.0f + exp(-zv));
out[off] = bfloat16_t(yv * sg_sums[0] * float(weight[d]) * gate);
