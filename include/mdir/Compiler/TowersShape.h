// Setup of the periodic TOWERS launch on the selected device.
#pragma once
#include "mdir/Compiler/ChoiceCache.h"
#include "mdir/Driver/System.h"
#include <array>
#include "llvm/Support/JSON.h"

#include <string>
#include <vector>

namespace mdir::compiler {
/// Inputs hashed into the key of the TOWERS setup trial in the choice
/// cache (D474, D[choice-planner-record]).
struct TowersShapeCacheKeyInputs {
  std::string cacheSalt;
  std::string deviceName;
  int multiprocessors = 0;
  int driverVersion = 0;
  std::string specFingerprint;
  double cutoff = 0.0;
  std::vector<std::string> candidates;
  /// The particles and the cells of the grid (D[choice-planner-record]).
  int64_t particles = 0;
  std::array<int64_t, 3> grid = {0, 0, 0};
};

/// The key of the choice cache (D[choice-planner-record], dimension
/// `towers_shape`) from device-model, grid/pair specialization, cutoff, and
/// candidate properties (omitting per-card UUID and exact box/tilt bits).
ChoiceKey buildTowersShapeChoiceKey(const TowersShapeCacheKeyInputs &inputs);
/// Its text.
std::string buildTowersShapeCacheKey(const TowersShapeCacheKeyInputs &inputs);

/// Records in `choice` whether spans are recorded, with the overrides of
/// the environment (D448).
void addSpansChoice(llvm::json::Object &choice, bool onDevice, bool trial);

/// Resolve the choice available before a timing trial. AUTO as the value
/// means an eligible input still needs the paired measurements.
llvm::json::Object initialStepGraphChoice(llvm::StringRef request,
                                          llvm::StringRef refusal,
                                          size_t particles, bool given = true,
                                          llvm::StringRef spansRefusal = {});
/// Where GRAPH is not eligible for `AUTO` (`graphRefusal`, from
/// `Control::stepGraphRefusal` or the setup trial), the value that an absent
/// key takes: SPANS, or LAUNCH where `spansRefusal` is not empty
/// (D466). Records the value, the reason and the refusal of
/// GRAPH (`graph_refusal`) in `choice`.
void resolveAutoWithoutGraph(llvm::json::Object &choice,
                             llvm::StringRef graphRefusal,
                             llvm::StringRef spansRefusal);

/// Report the TOWERS launch shape. With `setup`, resolve the shape for a run
/// and write its launch and grid settings to `resolved` when supplied.
/// Without `device`, use the CLI's MDRT_DEVICE selection. The report
/// gives the status of the choice cache in `cache`; the record of it
/// (`status`, `entry`, `refused`, `reason`; D[choice-planner-record]) goes
/// to `cacheRecord` when supplied, and not into the report, which the log
/// prints.
llvm::Expected<llvm::json::Object>
checkTowersShape(const driver::Control &control, const driver::System &system,
                 bool setup, llvm::StringRef checkpointHeight = {},
                 driver::TowersSetup *resolved = nullptr,
                 bool cache = true, std::optional<int64_t> device = {},
                 llvm::json::Object *cacheRecord = nullptr);
} // namespace mdir::compiler
