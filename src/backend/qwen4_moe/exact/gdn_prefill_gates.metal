// Gated DeltaNet prefill gates, one thread per (head, row).
//
// The softplus is MLX's logaddexp(x, 0) in T, which takes the fast exponential. The decode
// kernel (gdn_step.metal) takes the precise one and so differs from it on a single BF16
// input, -0.224609375; the reference has the same split between its two paths.
const uint at = thread_position_in_grid.y * HV + thread_position_in_grid.x;
const uint head = thread_position_in_grid.x;
const T bv = b[at];
const auto by = 1 / (1 + metal::precise::exp(metal::abs(bv)));
beta[at] = float(T((bv < T(0)) ? by : 1 - by));

const T shifted = T(float(a[at]) + float(dt_bias[head]));
const T exp_term = T(metal::fast::exp(float(T(-metal::abs(shifted)))));
const T log_term = T(omlx_log1p(float(exp_term)));
const T softplus = T(float(metal::max(shifted, T(0))) + float(log_term));
g[at] = metal::precise::exp(-(metal::precise::exp(float(A_log[head])) * float(softplus)));
