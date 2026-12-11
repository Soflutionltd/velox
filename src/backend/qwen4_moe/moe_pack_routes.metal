// Single-simdgroup GPU expert deduplicator for speculative verify (2 <= T <= 4, topk = 8).
// Input: indices [T, 8] (uint32)
// Output: uniq_exp [32] (int32, -1 if unused), uniq_slots [32, 4] (int32, slot 0..7 or -1).
// Grid: (32, 1, 1), Threadgroup: (32, 1, 1).
uint lane = thread_position_in_threadgroup.x;
uint T = indices_shape[0];

threadgroup int tg_exp[32];
tg_exp[lane] = (lane < T * 8u) ? int(indices[lane]) : -1;
threadgroup_barrier(mem_flags::mem_threadgroup);

if (lane == 0u) {
    for (uint i = 0u; i < 32u; ++i) {
        uniq_exp[i] = -1;
        uniq_slots[i * 4u + 0u] = -1;
        uniq_slots[i * 4u + 1u] = -1;
        uniq_slots[i * 4u + 2u] = -1;
        uniq_slots[i * 4u + 3u] = -1;
    }
    uint count = 0u;
    for (uint t = 0u; t < T; ++t) {
        for (uint s = 0u; s < 8u; ++s) {
            int e = tg_exp[t * 8u + s];
            int found = -1;
            for (uint u = 0u; u < count; ++u) {
                if (uniq_exp[u] == e) {
                    found = int(u);
                    break;
                }
            }
            if (found < 0) {
                found = int(count);
                uniq_exp[count] = e;
                count++;
            }
            uniq_slots[uint(found) * 4u + t] = int(s);
        }
    }
}
