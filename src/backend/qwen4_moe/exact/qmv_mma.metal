// SPDX-License-Identifier: MIT
// Quantized matmul of 3 to 16 rows, as MLX 0.32.5 runs it for wide projections.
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
  const int K = x_shape[1];
  const int N = w_shape[0];
  const int M = x_shape[0];
  const uint3 tid = threadgroup_position_in_grid;
  const uint simd_gid = simdgroup_index_in_threadgroup;
  const uint simd_lid = thread_index_in_simdgroup;
  const device T* scale_ptr = scales;
  const device T* bias_ptr = biases;
  const device T* x_ptr = x;
  static_assert(BN % 8 == 0, "BN should be divisible by 8");
  static_assert(TM == 1 || TM == 2, "qmv_mma takes at most 16 rows");
  static_assert(
      (bits >= 2 && bits <= 8 && bits != 7) &&
          (group_size == 32 || group_size == 64 || group_size == 128),
      "qmv_mma reads 2 to 8 bits (not 7) at group sizes 32, 64 and 128");

  using frag_t = float2;
  constexpr int BK = 128;
  constexpr short TN = BN / 8;
  // The lane's 32 values take bits words
  constexpr short words = bits;
  constexpr uint mask = (1 << bits) - 1;

  const short2 coord = qmv_mma_coord(simd_lid);
  const short fn = coord.x;
  const short fm = coord.y;
  const int row_bytes = K / 8 * bits;
  const int row_scales = K / group_size;

  const int y_col = tid.x * BN;
  auto wl = (const device uint8_t*)w +
      (y_col + fm) * static_cast<int64_t>(row_bytes) + 2 * fn * bits;
  const int64_t s_off =
      (y_col + fm) * static_cast<int64_t>(row_scales) + 16 * fn / group_size;
  scale_ptr += s_off;
  bias_ptr += s_off;
  x_ptr += fn * static_cast<int64_t>(K) + 16 * fm;

  bool x_rows[TM][2];
  frag_t C[TN][TM];
  _Pragma("clang loop unroll(full)")
  for (short mt = 0; mt < TM; mt++) {
    _Pragma("clang loop unroll(full)")
    for (short j = 0; j < 2; j++) {
      x_rows[mt][j] = 8 * mt + fn + j < M;
    }
    _Pragma("clang loop unroll(full)")
    for (short t = 0; t < TN; t++) {
      C[t][mt] = frag_t(0);
    }
  }

  for (int k = simd_gid * BK; k < K; k += WK * BK) {
    vec<T, 8> xs[TM][2][2];
    _Pragma("clang loop unroll(full)")
    for (short mt = 0; mt < TM; mt++) {
      _Pragma("clang loop unroll(full)")
      for (short j = 0; j < 2; j++) {
        const device T* xr = x_ptr + (8 * mt + j) * static_cast<int64_t>(K) + k;
        _Pragma("clang loop unroll(full)")
        for (short h = 0; h < 2; h++) {
          xs[mt][j][h] = x_rows[mt][j] ? *(const device vec<T, 8>*)(xr + 8 * h)
                                       : vec<T, 8>(0);
        }
      }
    }
    uint ws[TN][words];
    float sc[TN];
    float bs[TN];
    _Pragma("clang loop unroll(full)")
    for (short t = 0; t < TN; t++) {
      const device uint8_t* wt =
          wl + 8 * t * static_cast<int64_t>(row_bytes) + k / 8 * bits;
      if constexpr (words % 4 == 0) {
        _Pragma("clang loop unroll(full)")
        for (short l = 0; l < words; l += 4) {
          const uint4 v = *(const device uint4*)(wt + 4 * l);
          ws[t][l] = v.x;
          ws[t][l + 1] = v.y;
          ws[t][l + 2] = v.z;
          ws[t][l + 3] = v.w;
        }
      } else if constexpr (words % 2 == 0) {
        _Pragma("clang loop unroll(full)")
        for (short l = 0; l < words; l += 2) {
          const uint2 v = *(const device uint2*)(wt + 4 * l);
          ws[t][l] = v.x;
          ws[t][l + 1] = v.y;
        }
      } else {
        _Pragma("clang loop unroll(full)")
        for (short l = 0; l < words; l++) {
          ws[t][l] = ((const device uint*)wt)[l];
        }
      }
      const int64_t si =
          8 * t * static_cast<int64_t>(row_scales) + k / group_size;
      sc[t] = float(scale_ptr[si]);
      bs[t] = float(bias_ptr[si]);
    }

    _Pragma("clang loop unroll(full)")
    for (short g = 0; g < 4; g++) {
      frag_t b[4][TM];
      _Pragma("clang loop unroll(full)")
      for (short i = 0; i < 4; i++) {
        const short f = 4 * g + i;
        _Pragma("clang loop unroll(full)")
        for (short mt = 0; mt < TM; mt++) {
          b[i][mt] = frag_t(
              float(xs[mt][0][f / 8][f % 8]), float(xs[mt][1][f / 8][f % 8]));
        }
      }
      _Pragma("clang loop unroll(full)")
      for (short t = 0; t < TN; t++) {
        // p[i] holds weights 4g+i and 16+4g+i of the lane. With 0x6400 set
        // each half reads as 1024 + q, and taking 1024 off again is exact.
        uint p[4];
        if constexpr (bits == 4) {
          const uint lo = ws[t][g / 2];
          const uint hi = ws[t][2 + g / 2];
          const uint q = (g % 2) == 0 ? (lo & 0xffff) | (hi << 16)
                                      : (lo >> 16) | (hi & 0xffff0000);
          _Pragma("clang loop unroll(full)")
          for (short i = 0; i < 4; i++) {
            p[i] = (q >> (4 * i)) & 0x000f000f;
          }
        } else if constexpr (bits == 8) {
          _Pragma("clang loop unroll(full)")
          for (short i = 0; i < 4; i++) {
            p[i] = ((ws[t][g] >> (8 * i)) & 0xff) |
                (((ws[t][4 + g] >> (8 * i)) & 0xff) << 16);
          }
        } else {
          // Values 4g to 4g+3 and 16+4g to 16+4g+3, which can span two words
          uint q[2];
          _Pragma("clang loop unroll(full)")
          for (short h = 0; h < 2; h++) {
            const short bit = (16 * h + 4 * g) * bits;
            const short word = bit / 32;
            const short shift = bit % 32;
            q[h] = ws[t][word] >> shift;
            if (shift + 4 * bits > 32) {
              q[h] |= ws[t][word + 1] << (32 - shift);
            }
          }
          _Pragma("clang loop unroll(full)")
          for (short i = 0; i < 4; i++) {
            p[i] = ((q[0] >> (bits * i)) & mask) |
                (((q[1] >> (bits * i)) & mask) << 16);
          }
        }
        _Pragma("clang loop unroll(full)")
        for (short i = 0; i < 4; i++) {
          const half2 v = as_type<half2>(p[i] | 0x64006400) - half2(1024.0h);
          frag_t a(
              fma(float(v.x), sc[t], bs[t]), fma(float(v.y), sc[t], bs[t]));
          _Pragma("clang loop unroll(full)")
          for (short mt = 0; mt < TM; mt++) {
            qmv_mma_acc(C[t][mt], a, b[i][mt], C[t][mt]);
          }
        }
      }
    }
  }

  constexpr int tile_elems = TN * TM * 2;
  threadgroup float Ps[(WK - 1) * tile_elems * 32];
  if (simd_gid > 0) {
    threadgroup float* p = Ps + (simd_gid - 1) * tile_elems * 32 + simd_lid;
    _Pragma("clang loop unroll(full)")
    for (short t = 0; t < TN; t++) {
      _Pragma("clang loop unroll(full)")
      for (short mt = 0; mt < TM; mt++) {
        _Pragma("clang loop unroll(full)")
        for (short j = 0; j < 2; j++) {
          p[((t * TM + mt) * 2 + j) * 32] = C[t][mt][j];
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_gid == 0) {
    for (int s = 0; s < WK - 1; s++) {
      const threadgroup float* p = Ps + s * tile_elems * 32 + simd_lid;
      _Pragma("clang loop unroll(full)")
      for (short t = 0; t < TN; t++) {
        _Pragma("clang loop unroll(full)")
        for (short mt = 0; mt < TM; mt++) {
          _Pragma("clang loop unroll(full)")
          for (short j = 0; j < 2; j++) {
            C[t][mt][j] += p[((t * TM + mt) * 2 + j) * 32];
          }
        }
      }
    }
    _Pragma("clang loop unroll(full)")
    for (short mt = 0; mt < TM; mt++) {
      _Pragma("clang loop unroll(full)")
      for (short j = 0; j < 2; j++) {
        if (x_rows[mt][j]) {
          device T* yr =
              y + (8 * mt + fn + j) * static_cast<int64_t>(N) + y_col + fm;
          _Pragma("clang loop unroll(full)")
          for (short t = 0; t < TN; t++) {
            yr[8 * t] = static_cast<T>(C[t][mt][j]);
          }
        }
      }
    }
  }
