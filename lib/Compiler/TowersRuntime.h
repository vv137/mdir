// Runtime entry points shared by TOWERS preflight and timing.
#pragma once

#include "mdir/Runtime/TrialABI.h"

namespace mdir::compiler {
struct TowersRuntime {
#define ENTRY(result, name, args) MdrtTrial##name##Fn name = nullptr;
  MDRT_TRIAL_ENTRIES(ENTRY)
#undef ENTRY
};

// Null if the CUDA runtime or any trial entry is unavailable.
const TowersRuntime *towersRuntime();
} // namespace mdir::compiler
