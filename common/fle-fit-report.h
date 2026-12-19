#pragma once

// --fit-report: estimate the memory a start needs from the GGUF headers alone (no weights are read, no backend is
// initialised, no GPU is touched), print the budget against the free VRAM and suggest the largest context and the
// largest micro batch that fit.

struct common_params;

// prints the report to stdout; returns the process exit code (0 = the settings fit, 2 = they do not fit, 1 = error)
int fle_fit_report(const common_params & params);
