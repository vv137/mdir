// Passes that convert one dialect to another.

#ifndef MDIR_CONVERSION_PASSES_H
#define MDIR_CONVERSION_PASSES_H

#include "mlir/Pass/Pass.h"
#include <memory>

namespace mlir {
namespace arith {
class ArithDialect;
} // namespace arith
namespace func {
class FuncDialect;
} // namespace func
namespace gpu {
class GPUDialect;
} // namespace gpu
namespace LLVM {
class LLVMDialect;
} // namespace LLVM
namespace memref {
class MemRefDialect;
} // namespace memref
namespace scf {
class SCFDialect;
} // namespace scf
namespace math {
class MathDialect;
} // namespace math
namespace vector {
class VectorDialect;
} // namespace vector
} // namespace mlir

namespace mdir {

/// The module's record of the chains of integration runs that
/// convert-md-exec-to-gpu lowered (D482): an array of dictionaries with
/// the function and the number of stages of each chain, in the order of
/// the lowering. A module without a chain has no record. `mdir run` takes
/// it off the module once the passes have run, for the record of
/// `[execution] integration_chain` (D[integration-chain-choice]).
inline constexpr llvm::StringLiteral kIntegrationChainsAttrName =
    "mdir.integration_chains";

namespace md_alg {
class MDAlgDialect;
} // namespace md_alg
namespace md_exec {
class MDExecDialect;
} // namespace md_exec
namespace mdrt {
class MDRTDialect;
} // namespace mdrt

#define GEN_PASS_DECL
#include "mdir/Conversion/Passes.h.inc"

#define GEN_PASS_REGISTRATION
#include "mdir/Conversion/Passes.h.inc"

/// Registers `mdir-gpu-lower-to-nvvm`: upstream `gpu-lower-to-nvvm-pipeline`,
/// with the same options, whose GPU modules are serialized by
/// `mdir-gpu-module-to-binary` (D214).
void registerGpuLowerToNVVMPipeline();

/// Registers the TOWERS step-graph pass (`mdir-towers-step-graph`, D439)
/// that the GPU lowering pipeline runs, for its tests.
void registerTowersStepGraph();

} // namespace mdir

#endif // MDIR_CONVERSION_PASSES_H
