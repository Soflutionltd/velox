// Fused HC residual injection + next block grouped RMSNorm (saves 79 full-width launches + DRAM reads).
// Inputs: prev_hidden [1, T, 8192], branch [1, T, 2048], inj_w [1, T, 4], norm_w [4, 2048].
// Outputs: new_hidden [1, T, 8192], normed [1, T, 8192].
// Grid: (256, 4, T), Threadgroup: (256, 1, 1) -> 8 elements per thread.
uint tid = thread_position_in_threadgroup.x;
uint stream = thread_position_in_grid.y;
uint tok = thread_position_in_grid.z;

ulong row_off = (ulong(tok) * 4ul + ulong(stream)) * 2048ul;
const device bfloat16_t* h_in = prev_hidden + row_off;
const device bfloat16_t* br = branch + ulong(tok) * 2048ul;
const device bfloat16_t* wr = norm_w + ulong(stream) * 2048ul;
device bfloat16_t* h_out = new_hidden + row_off;
device bfloat16_t* n_out = normed + row_off;

float iw = float(inj_w[ulong(tok) * 4ul + ulong(stream)]);
uint off = tid * 8u;

// Match eager bf16 multiply + add rounding cleanly.
float v0 = float(bfloat16_t(float(h_in[off + 0]) + float(bfloat16_t(float(br[off + 0]) * iw))));
float v1 = float(bfloat16_t(float(h_in[off + 1]) + float(bfloat16_t(float(br[off + 1]) * iw))));
float v2 = float(bfloat16_t(float(h_in[off + 2]) + float(bfloat16_t(float(br[off + 2]) * iw))));
float v3 = float(bfloat16_t(float(h_in[off + 3]) + float(bfloat16_t(float(br[off + 3]) * iw))));
float v4 = float(bfloat16_t(float(h_in[off + 4]) + float(bfloat16_t(float(br[off + 4]) * iw))));
float v5 = float(bfloat16_t(float(h_in[off + 5]) + float(bfloat16_t(float(br[off + 5]) * iw))));
float v6 = float(bfloat16_t(float(h_in[off + 6]) + float(bfloat16_t(float(br[off + 6]) * iw))));
float v7 = float(bfloat16_t(float(h_in[off + 7]) + float(bfloat16_t(float(br[off + 7]) * iw))));

h_out[off + 0] = bfloat16_t(v0); h_out[off + 1] = bfloat16_t(v1);
h_out[off + 2] = bfloat16_t(v2); h_out[off + 3] = bfloat16_t(v3);
h_out[off + 4] = bfloat16_t(v4); h_out[off + 5] = bfloat16_t(v5);
h_out[off + 6] = bfloat16_t(v6); h_out[off + 7] = bfloat16_t(v7);

float sq = v0*v0 + v1*v1 + v2*v2 + v3*v3 + v4*v4 + v5*v5 + v6*v6 + v7*v7;
sq = simd_sum(sq);

threadgroup float sg_sums[8];
uint sg = tid >> 5;
uint lane = tid & 31u;
if (lane == 0u) sg_sums[sg] = sq;
threadgroup_barrier(mem_flags::mem_threadgroup);

if (sg == 0u) {
    float val = (lane < 8u) ? sg_sums[lane] : 0.0f;
    float total = simd_sum(val);
    if (lane == 0u) sg_sums[0] = rsqrt(total * (1.0f / 2048.0f) + 1e-6f);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
float inv = sg_sums[0];

n_out[off + 0] = bfloat16_t(v0 * inv * float(wr[off + 0]));
n_out[off + 1] = bfloat16_t(v1 * inv * float(wr[off + 1]));
n_out[off + 2] = bfloat16_t(v2 * inv * float(wr[off + 2]));
n_out[off + 3] = bfloat16_t(v3 * inv * float(wr[off + 3]));
n_out[off + 4] = bfloat16_t(v4 * inv * float(wr[off + 4]));
n_out[off + 5] = bfloat16_t(v5 * inv * float(wr[off + 5]));
n_out[off + 6] = bfloat16_t(v6 * inv * float(wr[off + 6]));
n_out[off + 7] = bfloat16_t(v7 * inv * float(wr[off + 7]));
