// SPDX-License-Identifier: Apache-2.0 AND MIT
// Gate logits of each row, with the one-row gemv arithmetic.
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
    const uint lane = thread_index_in_simdgroup;
    const int s = int(threadgroup_position_in_grid.y) * NSG +
                  int(simdgroup_index_in_threadgroup);
    const int expert = s / M;
    const int m = s % M;
    float result[1];
    omlx_router_gemv_rows<T, K, 1>(w + size_t(expert) * K, x + m * K, lane, result);
    if (lane == 0) {
      y[m * N + expert] = static_cast<T>(result[0]);
    }
