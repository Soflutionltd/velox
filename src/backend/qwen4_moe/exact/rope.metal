// SPDX-License-Identifier: MIT
// Partial rotary embedding of [T, H, D] rows into [1, H, T, D].
//
// The angle is `position * inv_freq` with the GPU's fast cos and sin; MLX's own rope
// rebuilds the frequencies with exp2 and lands one ULP away on some values.
// Adapted from the MRoPE kernel of mlx-vlm, Copyright (c) 2025 Prince Canuma (MIT):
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
const int heads = x_shape[1];
const int dim = x_shape[2];
const int rows = x_shape[0];
const int half_dim = ROT / 2;
const int slot = int(thread_position_in_grid.x);
const int h = int(thread_position_in_grid.y);
const int t = int(thread_position_in_grid.z);
const device T* row = x + (size_t(t) * heads + h) * dim;
device T* dst = out + (size_t(h) * rows + t) * dim;
if (slot >= half_dim) {
    const int pass = ROT + slot - half_dim;
    dst[pass] = row[pass];
    return;
}
const float position = static_cast<float>(span[0] + t * span[1]);
const float angle = position * inv_freq[slot];
const float c = metal::cos(angle);
const float s = metal::sin(angle);
const float xv = static_cast<float>(row[slot]);
const float xp = static_cast<float>(row[slot + half_dim]);
dst[slot] = static_cast<T>(xv * c - xp * s);
dst[slot + half_dim] = static_cast<T>(xp * c + xv * s);
