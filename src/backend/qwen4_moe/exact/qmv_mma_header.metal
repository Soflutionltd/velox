// SPDX-License-Identifier: MIT
// 8x8 simdgroup-matrix helpers of qmv_mma.metal.
// Adapted from MLX 0.32.5 (affine_qmv_mma, BaseMMAFrag), Copyright (c) 2023-2025
// Apple Inc.:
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
METAL_FUNC short2 qmv_mma_coord(ushort simd_lane_id) {
  const short qid = simd_lane_id / 4;
  const short fm = (qid & 4) + ((simd_lane_id / 2) % 4);
  const short fn = (qid & 2) * 2 + (simd_lane_id % 2) * 2;
  return short2{fn, fm};
}

METAL_FUNC void qmv_mma_acc(
    thread float2& d, thread float2& a, thread float2& b, thread float2& c) {
  metal::simdgroup_matrix<float, 8, 8> d_mat, a_mat, b_mat, c_mat;
  reinterpret_cast<thread float2&>(a_mat.thread_elements()) = a;
  reinterpret_cast<thread float2&>(b_mat.thread_elements()) = b;
  reinterpret_cast<thread float2&>(c_mat.thread_elements()) = c;
  simdgroup_multiply_accumulate(d_mat, a_mat, b_mat, c_mat);
  d = reinterpret_cast<thread float2&>(d_mat.thread_elements());
}
