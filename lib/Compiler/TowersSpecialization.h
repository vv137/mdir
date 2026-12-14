// Prepare the mixed pair region once and specialize its rectangular launch
// variants. An empty specialization means the program has no force-only region
// to time. In that case setup requests the rebuild-only image to measure
// populations.
#pragma once
#include "TowersTrialInputs.h"
#include "mdir/Conversion/TowersBuild.h"
#include "mdir/Dialect/MDExec/MDExecOps.h"
#include "mdir/Driver/System.h"
#include "llvm/Support/JSON.h"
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
  /// The setup rule of D[towers-pair-roles] for a requested "AUTO", "ON" or
  /// "OFF": the report, and in `on` whether the screen takes the roles.
  llvm::Expected<llvm::json::Object> resolvePairRoles(llvm::StringRef requested,
                                                      bool &on) const;
  /// Whether each TOWERS kernel of the program (force, force with virial,
  /// energy, virial) takes the roles at `shape`, and if not, why.
  llvm::json::Array pairRoleKernels(const driver::TowersShape &shape) const;
  llvm::Expected<std::string> compileRebuild(bool widePack) const;
  llvm::Expected<std::vector<TowersCandidateImages>>
  compileForces(llvm::ArrayRef<driver::TowersShape> shapes,
                bool includeRetries) const;
};

/// The physical correction of the excluded pairs (an `md_exec.tuple_for`
/// over the tuple set `excluded` that writes forces) of the force evaluation
/// of the direct pair region `term`: the one between `term` and the next
/// `md_exec.pair_for` of its block that reduces nothing, or, beside a `term`
/// that reduces the virial, reduces the virial as well (#1113). A null op
/// when the module has no loop over `excluded` at all, whose correction is
/// zero; an error that lists the module's loops over `excluded` when none of
/// them is that correction, or when there are several in that range (#1107).
llvm::Expected<md_exec::TupleForOp>
findTowersExclusionCorrection(md_exec::PairForOp term);

llvm::Expected<TowersSpecialization>
prepareTowersSpecialization(const driver::Control &, const driver::System &,
                            kernels::TowersLayout layout, int device,
                            std::string *rebuildOnly, bool cache,
                            bool *timedVirial = nullptr);
} // namespace mdir::compiler
