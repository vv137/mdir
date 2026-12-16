#include "TowersRuntime.h"

#if MDIR_HAS_CUDA
#include "mdir/Compiler/Compile.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/Support/DynamicLibrary.h"
#include "llvm/Support/Path.h"

namespace mdir::compiler {
namespace {
struct LoadedRuntime {
  llvm::sys::DynamicLibrary library;
  TowersRuntime entries;
  bool complete = false;
  std::string error;

  LoadedRuntime() {
    llvm::SmallString<256> directory(getRuntimeDirectory());
    if (directory.empty()) {
      error = "the directory of the runtime libraries was not found";
      return;
    }
    // The CUDA runtime needs libmdrt.so. Load it from the same directory
    // first, in the order of the JIT engine (tools/mdir/Run.cpp), so that
    // the dependency does not rest on the search path recorded in the CUDA
    // runtime, which names the build tree that linked it (#1157).
    llvm::SmallString<256> host(directory);
    llvm::sys::path::append(host, "libmdrt.so");
    if (!llvm::sys::DynamicLibrary::getPermanentLibrary(host.c_str(), &error)
             .isValid()) {
      error = "cannot load '" + std::string(host) + "': " + error;
      return;
    }
    llvm::SmallString<256> path(directory);
    llvm::sys::path::append(path, "libmdrt_cuda.so");
    library = llvm::sys::DynamicLibrary::getLibrary(path.c_str(), &error);
    if (!library.isValid()) {
      error = "cannot load '" + std::string(path) + "': " + error;
      return;
    }
    error.clear();
    complete = true;
#define ENTRY(result, name, args)                                              \
    entries.name = reinterpret_cast<MdrtTrial##name##Fn>(                       \
        library.getAddressOfSymbol("mdrtTrial" #name));                         \
    if (!entries.name && complete)                                             \
      error = "'" + std::string(path) + "' lacks the entry mdrtTrial" #name;    \
    complete &= entries.name != nullptr;
    MDRT_TRIAL_ENTRIES(ENTRY)
#undef ENTRY
  }
};

const LoadedRuntime &loadedRuntime() {
  // Keep the temporary LLVM handle open for the process lifetime.
  static const LoadedRuntime runtime;
  return runtime;
}
} // namespace

const TowersRuntime *towersRuntime() {
  const LoadedRuntime &runtime = loadedRuntime();
  return runtime.complete ? &runtime.entries : nullptr;
}

const std::string &towersRuntimeError() { return loadedRuntime().error; }
} // namespace mdir::compiler
#endif
