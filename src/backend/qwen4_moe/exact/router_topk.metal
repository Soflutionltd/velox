// SPDX-License-Identifier: Apache-2.0 AND MIT
// Softmax, top-k and renormalization of each row of gate logits.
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
    const uint window_row = threadgroup_position_in_grid.y;
    const auto logits_row = logits + window_row * uint(NE);
    const auto indices_row = indices + window_row * uint(K);
    const auto scores_row = scores + window_row * uint(K);
    {
    const auto logits = logits_row;
    const auto indices = indices_row;
    const auto scores = scores_row;

    const uint lane = thread_position_in_threadgroup.x;
    omlx_router_topk<T, NE>::template write<K>(logits, lane, indices, scores);

    }
