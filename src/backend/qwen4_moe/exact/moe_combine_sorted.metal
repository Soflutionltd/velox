// SPDX-License-Identifier: Apache-2.0
// Expert sum of a wide prompt chunk, read straight from the route-sorted expert rows, plus the
// gated shared expert. The sum runs in FP32 in selection order, as the reference does from
// 1024 rows on; moe_combine.metal rounds every term to BF16 instead.
// The shared-expert half is the one of moe_combine.metal, adapted from oMLX (Apache-2.0).
    const uint h = thread_position_in_grid.x;
    if (h >= uint(H)) return;
    const uint row = thread_position_in_grid.y;
    const device uint* at = restore + (size_t)row * K;
    const device T* sp = scores + (size_t)row * K;
    const device T* shp = shared + (size_t)row * H;
    float sum = 0.0f;
    for (int j = 0; j < K; ++j) {
        sum = fma(float(routed[(size_t)at[j] * H + h]), float(sp[j]), sum);
    }
    const T acc = T(sum);
    T s;
    if constexpr (metal::is_same<T, half>::value) {
        const T g = gate[row];
        auto y = 1 / (1 + metal::precise::exp(metal::abs(g)));
        s = (g < 0) ? y : 1 - y;
    } else {
        const float g = float(gate[row]);
        const T e = T(1.0f + float(T(metal::precise::exp(metal::abs(g)))));
        const T y = T(metal::precise::divide(1.0f, float(e)));
        s = g < 0.0f ? y : T(1.0f - float(y));
    }
    const T sh = T(float(s) * float(shp[h]));
    out[(size_t)row * H + h] = T(float(acc) + float(sh));
