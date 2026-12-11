// Fused MoE combine: sum_{k=0..7}(projected[t,k,c] * scores[t,k]) + sigmoid(sh_gate[t]) * sh_down[t,c].
// Replaces fused_moe_weighted_sum + fused_moe_add_shared = 2 kernels -> 1 kernel (saves 40 launches + DRAM round-trips!).
// Inputs: projected [T, 8, 2048], scores [1, T, 8], sh_down [1, T, 2048], sh_gate [1, T, 1].
// Output: out [1, T, 2048].
// Grid: (2048, T, 1), Threadgroup: (256, 1, 1).
uint c = thread_position_in_grid.x;
uint t = thread_position_in_grid.y;
if (c >= 2048u) return;

ulong pbase = ulong(t) * 8ul * 2048ul + c;
ulong sbase = ulong(t) * 8ul;

float acc = 0.0f;
acc += float(projected[pbase + 0ul * 2048ul]) * float(scores[sbase + 0u]);
acc += float(projected[pbase + 1ul * 2048ul]) * float(scores[sbase + 1u]);
acc += float(projected[pbase + 2ul * 2048ul]) * float(scores[sbase + 2u]);
acc += float(projected[pbase + 3ul * 2048ul]) * float(scores[sbase + 3u]);
acc += float(projected[pbase + 4ul * 2048ul]) * float(scores[sbase + 4u]);
acc += float(projected[pbase + 5ul * 2048ul]) * float(scores[sbase + 5u]);
acc += float(projected[pbase + 6ul * 2048ul]) * float(scores[sbase + 6u]);
acc += float(projected[pbase + 7ul * 2048ul]) * float(scores[sbase + 7u]);

float g = 1.0f / (1.0f + exp(-float(sh_gate[t])));
ulong obase = ulong(t) * 2048ul + c;
out[obase] = bfloat16_t(acc + g * float(sh_down[obase]));
