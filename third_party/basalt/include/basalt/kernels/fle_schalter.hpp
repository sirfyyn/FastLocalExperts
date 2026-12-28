// include/basalt/kernels/fle_schalter.hpp - FLE code (MIT like the rest of FLE): the integer switches of the decode window's levers.
// Each lever reads its environment variable once (a function-local static at the place of use); 0 is the behaviour before the lever.
#pragma once

#include <cstdlib>

namespace basalt::kernels {

inline int fle_schalter(const char* name, int standard) {
    const char* e = std::getenv(name);
    return e != nullptr && *e != '\0' ? std::atoi(e) : standard;
}

}  // namespace basalt::kernels
