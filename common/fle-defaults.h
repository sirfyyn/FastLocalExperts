#pragma once

// FLE v1.5.1: switches with a measured gain and identical outputs are on by default.
//   FLE_<NAME>=0   turns one of them off, FLE_<NAME>=1 keeps it on (recipes written for v1.5.0 keep working)
//   FLE_DEFAULTS=0 turns all of them off (upstream behaviour, e.g. for an A/B baseline)
// Each call site reads its switch once (static), so the check costs nothing per token.

#include <cstdlib>

inline bool fle_default_on(const char * name) {
    if (const char * v = std::getenv(name)) {
        return std::atoi(v) != 0;
    }
    const char * d = std::getenv("FLE_DEFAULTS");
    return !(d != nullptr && std::atoi(d) == 0);
}
