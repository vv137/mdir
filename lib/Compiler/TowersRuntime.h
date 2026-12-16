// Runtime entry points shared by TOWERS preflight and timing.
#pragma once

#include "mdir/Runtime/TrialABI.h"
#include <string>

namespace mdir::compiler {
struct TowersRuntime {
#define ENTRY(result, name, args) MdrtTrial##name##Fn name = nullptr;
  MDRT_TRIAL_ENTRIES(ENTRY)
#undef ENTRY
};

// Null if the CUDA runtime or any trial entry is unavailable.
const TowersRuntime *towersRuntime();
// Why towersRuntime() is null: the library that could not be loaded and the
// loader's message, or the missing entry. Empty when it is loaded.
const std::string &towersRuntimeError();
// Whether towersRuntime() is null because the CUDA driver (libcuda.so.1)
// cannot be loaded: a host without the driver, not a broken runtime.
bool towersRuntimeNoDriver();
} // namespace mdir::compiler
