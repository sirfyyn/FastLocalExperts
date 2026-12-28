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
#define FLE_WURF_OHNE 0xffffffffffffffffull   // as the seed of a chain: no noise (temperature 0; request seeds have 32 bits), the draft is the plain argmax
#define FLE_WURF_FEAT 5   // per draft: log q(draft), max log q, entropy, margin of the draw (<= 10), log(1 - q(draft))

// FLE_BASALT_FRUEH: what the drafter knows about this round before its chain runs (common/speculative.cpp to src/fle-basalt-shadow.cpp, llama_fle_frueh)
struct fle_frueh_req {
    int32_t         pos0;        // position of the sampled token = first row of the next window
    int32_t         id_last;     // the sampled token
    int32_t         n_vor;       // tokens in vor
    int32_t         vor[16];     // the text's last n_vor tokens before id_last, oldest first (more than an n-gram, or the whole text)
    int32_t         art;         // the target's sampler: 1 = draws with the noise below, 2 = takes the largest logit, 0 = not foreseen
    int32_t         top_k;
    float           top_p, temp;
    uint64_t        seed, n;     // the noise: index of the token drawn from the window's first row
    const float *   h0;          // [8192] the target's h row in front of id_last
    // the drafts the round will use, out of the chain's n drafts tok and their numbers feat: writes them to out[8], returns how many (0 = none, or not foreseen)
    int32_t      (* plan)(void * user, const int32_t * tok, const float * feat, int32_t n, int32_t * out);
    void *          user;
};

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
