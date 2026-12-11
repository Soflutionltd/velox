// SPDX-License-Identifier: Apache-2.0
// `BaseMMAFrag<float, 8, 8>::mma` of MLX Steel (MIT, Copyright 2024 Apple Inc.).
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>

static inline float2 qsa_mma(float2 a, float2 b, float2 c) {
    metal::simdgroup_matrix<float, 8, 8> A, B, C, R;
    reinterpret_cast<thread float2&>(A.thread_elements()) = a;
    reinterpret_cast<thread float2&>(B.thread_elements()) = b;
    reinterpret_cast<thread float2&>(C.thread_elements()) = c;
    metal::simdgroup_multiply_accumulate(R, A, B, C);
    return reinterpret_cast<thread float2&>(R.thread_elements());
}
