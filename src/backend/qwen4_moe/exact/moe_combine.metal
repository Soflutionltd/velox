// SPDX-License-Identifier: Apache-2.0 AND MIT
// Weighted expert sum plus the gated shared expert, rounded like the composed ops.
// Adapted from oMLX (Apache-2.0), omlx/patches/qwen35_moe_router.py; the reduction orders
// follow MLX 0.32.2, Copyright (c) 2023 Apple Inc. (MIT):
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
    const uint h = thread_position_in_grid.x;
    if (h >= uint(H)) return;
    const uint row = thread_position_in_grid.y;
    const device T* rp = routed + (size_t)row * K * H + h;
    const device T* sp = scores + row * K;
    const device T* shp = shared + (size_t)row * H;
    T lane[8];
    for (int l = 0; l < 8; ++l) {
        lane[l] = T(0.0f);
    }
    for (int j = 0; j < K; ++j) {
        const T p = T(float(rp[j * H]) * float(sp[j]));
        lane[j % 8] = T(float(p) + float(lane[j % 8]));
    }
    T acc = lane[0];
    for (int l = 1; l < 8; ++l) {
        acc = T(float(lane[l]) + float(acc));
    }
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
