// Preflight of the periodic TOWERS launch on the selected device.
#pragma once
#include "mdir/Driver/System.h"
#include "llvm/Support/JSON.h"

namespace mdir::tool {
/// Resolve the choice available before a timing trial. AUTO as the value
/// means an eligible input still needs the paired measurements.
/// Records in `choice` whether spans are recorded, with the overrides of
/// the environment (D448).
void addSpansChoice(llvm::json::Object &choice, bool onDevice, bool trial);
llvm::json::Object initialStepGraphChoice(llvm::StringRef request,
                                         llvm::StringRef refusal, size_t particles,
                                          bool given = true,
                                          llvm::StringRef spansRefusal = {});
/// Where GRAPH is not eligible for `AUTO` (`graphRefusal`, from
/// `Control::stepGraphRefusal` or the setup trial), the value that an absent
/// key takes: SPANS, or LAUNCH where `spansRefusal` is not empty
/// (D[auto-step-graph]). Records the value, the reason and the refusal of
/// GRAPH (`graph_refusal`) in `choice`.
void resolveAutoWithoutGraph(llvm::json::Object &choice,
                             llvm::StringRef graphRefusal,
                             llvm::StringRef spansRefusal);
llvm::Expected<llvm::json::Object>
checkTowersShape(const driver::Control &control, const driver::System &system,
                 bool setup, llvm::StringRef checkpointHeight = {},
                 driver::TowersSetup *resolved = nullptr);
}
