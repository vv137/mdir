// The normal deviates of the noise of Langevin and Brownian dynamics: one
// block of Philox4x32-10 [Salmon2011] and the Box-Muller transform
// [BoxMuller1958]. See docs/dynamics.md, Section 2.2.6, and D[noise-f32].

#ifndef MDIR_DIALECT_MD_MDNOISE_H
#define MDIR_DIALECT_MD_MDNOISE_H

#include "mlir/IR/Builders.h"
#include "mlir/IR/Value.h"
#include "llvm/ADT/StringRef.h"

namespace mdir {
namespace md {

/// A unit attribute on an operation in a kernel whose floating-point
/// types the builder chose: `md-exec-assign-precision` keeps its operands
/// and results as they are instead of giving them the type of the kernel.
inline constexpr llvm::StringLiteral kFixedPrecisionAttrName =
    "md.fixed_precision";

/// The three normal deviates of the particle `id` at `step` under `seed`,
/// a `vector<3xf64>`: the four words of Philox4x32-10 on the counter
/// (step, id, stream 2 << 24) and the key `seed`, their uniforms, and the
/// Box-Muller transform of the two pairs, of which the first three numbers
/// are taken. With `binary32` the uniforms and the transform are binary32
/// (each uniform is (k + 1/2) 2^-32 rounded toward zero) and the deviates
/// are widened at the end; otherwise everything is binary64.
mlir::Value buildNormalDeviates(mlir::OpBuilder &builder, mlir::Location loc,
                                mlir::Value step, mlir::Value seed,
                                mlir::Value id, bool binary32);

} // namespace md
} // namespace mdir

#endif // MDIR_DIALECT_MD_MDNOISE_H
