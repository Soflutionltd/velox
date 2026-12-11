// Adapted from Apple mlx-lm's gated_delta_step (MIT license) with zero-copy read of fused all_proj [1, T, 12352].
// in_a lives at offset 12288, in_b lives at offset 12320 inside each token row of all_proj!
// Inputs: q, k, v, all_proj, neg_exp_a, dt_bias, state. Outputs: out, next.
uint lane = thread_position_in_grid.x, row = thread_position_in_grid.y, h = thread_position_in_grid.z;
uint base = (h * 128 + row) * 128 + lane * 4;
ulong stride = ulong(all_proj_shape[2]); // 12352
float nea = neg_exp_a[h];
float dtb = dt_bias[h];
float mem[4];
for (uint i=0; i<4; ++i) mem[i] = state[base+i];
for (int t=0; t<q_shape[0]; ++t) {
    uint col = (t*16+h/2)*128 + lane*4, head = t*32+h;
    ulong ab_base = ulong(t) * stride;
    float av = float(all_proj[ab_base + 12288ul + h]) + dtb;
    float sp = (av > 20.0f) ? av : log(1.0f + exp(av));
    float gv = exp(nea * sp);
    float bv = 1.0f / (1.0f + exp(-float(all_proj[ab_base + 12320ul + h])));
    float pred = 0;
    for (uint i=0; i<4; ++i) { mem[i] *= gv; pred += mem[i]*k[col+i]; }
    for (uint d=1; d<=16; d*=2) pred += simd_shuffle_xor(pred,d);
    float delta = (float(v[head*128+row])-pred)*bv, y=0;
    for (uint i=0; i<4; ++i) { mem[i] += k[col+i]*delta; y += mem[i]*q[col+i]; }
    for (uint d=1; d<=16; d*=2) y += simd_shuffle_xor(y,d);
    if (!lane) out[head*128+row] = bfloat16_t(y);
}
for (uint i=0; i<4; ++i) next[base+i] = mem[i];
