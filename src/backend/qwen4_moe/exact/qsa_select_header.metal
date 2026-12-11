// SPDX-License-Identifier: Apache-2.0
// Copied from oMLX 0.8.5 `qsa_fast.py` (_DECODE_SELECT_HEADER).
// MLX's sum(maximum(head_scores, 0), axis=heads) / divisor for one block:
// maximum keeps NaN, the column reduce adds head by head onto 0, and the
// divide is IEEE.
inline float qsa_decode_block_score(
    const device float* head_scores, uint n, uint e, uint heads, float divisor) {
    float total = 0.0f;
    for (uint h = 0; h < heads; ++h) {
        const float v = head_scores[h * n + e];
        total = (metal::isnan(v) ? v : (v > 0.0f ? v : 0.0f)) + total;
    }
    return metal::precise::divide(total, divisor);
}

// Order of MLX's sort comparator as unsigned keys, for block scores: those
// are +0 (maximum turns -0 into +0), positive or NaN, and every NaN sorts
// equal and above +inf.
inline uint qsa_order_key(float score) {
    return metal::isnan(score) ? 0xFFFFFFFFu : as_type<uint>(score);
}
