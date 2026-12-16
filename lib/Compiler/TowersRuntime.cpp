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
  bool noDriver = false;
  std::string error;

  LoadedRuntime() {
    llvm::SmallString<256> directory(getRuntimeDirectory());
    if (directory.empty()) {
      error = "the directory of the runtime libraries was not found";
      return;
    }
    llvm::SmallString<256> path(directory);
    llvm::sys::path::append(path, "libmdrt_cuda.so");
    library = llvm::sys::DynamicLibrary::getLibrary(path.c_str(), &error);
    if (!library.isValid()) {
      // The CUDA runtime finds libmdrt.so beside it through $ORIGIN. A copy
      // whose search path names another tree finds it only once it is
      // loaded: load it from the same directory, as the JIT engine loads it
      // before the CUDA runtime (tools/mdir/Run.cpp), and try again (#1157).
      llvm::SmallString<256> host(directory);
      llvm::sys::path::append(host, "libmdrt.so");
      std::string message;
      if (!llvm::sys::DynamicLibrary::getPermanentLibrary(host.c_str(),
                                                          &message)
               .isValid()) {
        error = "cannot load '" + std::string(host) + "': " + message;
        return;
      }
      error.clear();
      library = llvm::sys::DynamicLibrary::getLibrary(path.c_str(), &error);
    }
    if (!library.isValid()) {
      // A host with the toolkit but without the driver: as a host without a
      // device, not an MDIR runtime that is broken.
      std::string probe;
      noDriver = llvm::StringRef(error).contains("libcuda.so") &&
                 !llvm::sys::DynamicLibrary::getLibrary("libcuda.so.1", &probe)
                      .isValid();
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

bool towersRuntimeNoDriver() { return loadedRuntime().noDriver; }
} // namespace mdir::compiler
#endif
