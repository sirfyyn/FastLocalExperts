// fle_wurf.h - FLE "Wurf" (22.12.2026): shared randomness of target sampler and draft head.
// The target draws x = argmax_i (logit_i + g_i) with g_i Gumbel noise that is a pure function of (seed, index of the generated token, token id): exactly the
// softmax distribution, one fresh independent noise vector per generated token.  The draft head knows the same g and drafts argmax_i (draft_logit_i / T_d + g_i).
// The output text does not depend on the draft at all; a draft is accepted when both draws agree (ordinary sample-and-match).
#pragma once
#include <cmath>
#include <cstdint>
#if defined(__CUDACC__)
#define FLE_WURF_HD __host__ __device__
#else
#define FLE_WURF_HD
#endif
#define FLE_WURF_FEAT 5   // per draft: log q(draft), max log q, entropy, margin of the draw (<= 10), log(1 - q(draft))

FLE_WURF_HD static inline uint64_t fle_wurf_mix(uint64_t z) {   // splitmix64 finalizer
    z += 0x9e3779b97f4a7c15ull;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}
// key of one generated token (index n of the request), then the noise of token id
FLE_WURF_HD static inline uint64_t fle_wurf_key(uint64_t seed, uint64_t n) { return fle_wurf_mix(fle_wurf_mix(seed) ^ (n * 0xd1b54a32d192ed03ull)); }
FLE_WURF_HD static inline float fle_wurf_gumbel(uint64_t key, uint32_t id) {
    const uint32_t h = (uint32_t) (fle_wurf_mix(key ^ ((uint64_t) id * 0x2545f4914f6cdd1dull)) >> 32);
    // u = (h + 0.5) / 2^32; -log(u) without the loss near u = 1
    const float e = h < 0x80000000u ? -logf(((float) h + 0.5f) * 2.3283064365386963e-10f) : -log1pf(-(((float) (~h) + 0.5f) * 2.3283064365386963e-10f));
    return -logf(e);
}
