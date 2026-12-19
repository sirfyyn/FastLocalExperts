#pragma once

// FLE: retired switches. Recipes and older production profiles still set these names, but they do not act in this
// line. Each entry says why, so a profile does not run silently without a lever it believes it has, and the switch
// inventory (schalter_inventar.py) can tell "retired, on purpose" apart from "lost in an update".
//   - set and listed here -> one warning line at start-up, nothing else changes
// Checked once in common_params_parse; nothing per token, no effect on outputs.

#include "log.h"

#include <cstdlib>

struct fle_ausgemustert_t {
    const char * name;
    const char * grund;
};

static const fle_ausgemustert_t FLE_AUSGEMUSTERT[] = {
    { "FLE_GDN_REPLAY", "R2b GDN replay (Nov 2026) is superseded by upstream replay #31669 since FLE v1.4.0 / llama.cpp v1.1.0; "
                        "already inert in the Kate production build 81b3c8861" },
    { "FLE_RS_WINDOW",  "R2a state window (Nov 2026) is superseded by upstream #30878/#31669 since FLE v1.4.0 / llama.cpp v1.1.0; "
                        "already inert in the Kate production build 81b3c8861" },
    { "FLE_DEC16",      "own IQ4_XS verify kernel (branch assim/kate-dec16), Kate agent -4.4 %, lcb -5.2 % (24.11.2026), never in production" },
    { "FLE_MEGA",       "persistent FFN kernel (branches assim/kate-mega, -megac), Kate -3.7 % (=1), -4.5 % (=2) (24.11.2026), never in production" },
    { "FLE_MMQ_PDL",    "mul_mat_q via PDL with L2 prefetch (branch assim/kate-mega), Kate -3.2 % (24.11.2026), never in production" },
    { "FLE_MMQ_VOR",    "mul_mat_q IQ4_XS x16 register prefetch (branch assim/kate-megac), Kate -2.4 % (24.11.2026), never in production" },
};

inline void fle_ausgemustert_melden() {
    for (const auto & a : FLE_AUSGEMUSTERT) {
        if (std::getenv(a.name) != nullptr) {
            LOG_WRN("FLE: %s is retired and has no effect in this build: %s\n", a.name, a.grund);
        }
    }
}
