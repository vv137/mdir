// Setup of the periodic TOWERS launch on the selected device.
#pragma once
#include "mdir/Driver/System.h"
#include "llvm/Support/JSON.h"

namespace mdir::compiler {
/// Records in `choice` whether spans are recorded, with the overrides of
/// the environment (D448).
void addSpansChoice(llvm::json::Object &choice, bool onDevice, bool trial);

/// Resolve the choice available before a timing trial. AUTO as the value
/// means an eligible input still needs the paired measurements.
llvm::json::Object initialStepGraphChoice(llvm::StringRef request,
                                          llvm::StringRef refusal,
                                          size_t particles, bool given = true,
                                          llvm::StringRef spansRefusal = {});

/// Report the TOWERS launch shape. With `setup`, resolve the shape for a run
/// and write its launch and grid settings to `resolved` when supplied.
/// Without `device`, use the CLI's MDRT_DEVICE selection.
llvm::Expected<llvm::json::Object>
checkTowersShape(const driver::Control &control, const driver::System &system,
                 bool setup, llvm::StringRef checkpointHeight = {},
                 driver::TowersSetup *resolved = nullptr,
                 bool cache = true, std::optional<int64_t> device = {});
} // namespace mdir::compiler
