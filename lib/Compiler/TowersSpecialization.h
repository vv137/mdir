// Prepare the mixed pair region once and specialize its rectangular launch
// variants. An empty specialization means the program has no force-only region
// to time. In that case setup requests the rebuild-only image to measure
// populations.
#pragma once
#include "TowersTrialInputs.h"
#include "mdir/Conversion/TowersBuild.h"
#include "mdir/Dialect/MDExec/MDExecOps.h"
#include "mdir/Driver/System.h"
#include <memory>
#include <string>
#include <vector>

namespace mdir::compiler {
void emitTowersTrialInputs(mlir::ModuleOp module, kernels::TowersLayout layout,
                           md_exec::PairForOp term);

struct TowersCandidateImages {
  std::string force;
  std::string retries;
};

struct TowersSpecialization {
  struct Impl;
  std::shared_ptr<Impl> impl;
  explicit operator bool() const { return bool(impl); }

  std::string fingerprint() const;
  llvm::Expected<TowersBuffers> bindInputs() const;
  llvm::Expected<std::string> compileRebuild(bool widePack) const;
  llvm::Expected<std::vector<TowersCandidateImages>>
  compileForces(llvm::ArrayRef<driver::TowersShape> shapes,
                bool includeRetries) const;
};

llvm::Expected<TowersSpecialization>
prepareTowersSpecialization(const driver::Control &, const driver::System &,
                            kernels::TowersLayout layout, int device,
                            std::string *rebuildOnly, bool cache,
                            bool *timedVirial = nullptr);
} // namespace mdir::compiler
