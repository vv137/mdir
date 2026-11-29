#include "TowersRuntime.h"

#if MDIR_HAS_CUDA
#include "mdir/Compiler/Simulation.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/Support/DynamicLibrary.h"
#include "llvm/Support/Path.h"

namespace mdir::tool {
namespace {
struct LoadedRuntime {
  llvm::sys::DynamicLibrary library;
  TowersRuntime entries;
  bool complete = false;

  LoadedRuntime() {
    llvm::SmallString<256> path(compiler::getRuntimeDirectory());
    if (path.empty())
      return;
    llvm::sys::path::append(path, "libmdrt_cuda.so");
    library = llvm::sys::DynamicLibrary::getLibrary(path.c_str());
    if (!library.isValid())
      return;
    complete = true;
#define ENTRY(result, name, args)                                              \
    entries.name = reinterpret_cast<MdrtTrial##name##Fn>(                       \
        library.getAddressOfSymbol("mdrtTrial" #name));                         \
    complete &= entries.name != nullptr;
    MDRT_TRIAL_ENTRIES(ENTRY)
#undef ENTRY
  }
};
} // namespace

const TowersRuntime *towersRuntime() {
  // Keep the temporary LLVM handle open for the process lifetime.
  static const LoadedRuntime runtime;
  return runtime.complete ? &runtime.entries : nullptr;
}
} // namespace mdir::tool
#endif
