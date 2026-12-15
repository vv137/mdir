// Owned noise constants and typed operands at the original particle loop.
#ifndef MDIR_LIB_DRIVER_NOISEIR_H
#define MDIR_LIB_DRIVER_NOISEIR_H

#include "mlir/IR/Value.h"

namespace mlir {
class OpBuilder;
}
namespace mdir::driver::builder {
struct NoiseIRInputs {
  mlir::Value velocities, masses, ids, step, seed;
};
struct NoiseIRConfig {
  double damping, spread;
};
/// The O step of Langevin dynamics on `velocities`. With `normals`, the
/// normal deviates of each particle come from that field (`buildNormals`
/// of the same step and seed) instead of being drawn here; the arithmetic
/// is the same.
mlir::Value buildNoise(mlir::OpBuilder &, const NoiseIRInputs &,
                        const NoiseIRConfig &, mlir::Value normals = {});
/// The three normal deviates of each particle at `step`, a field of the
/// type of `velocities` (D[langevin-fuse]).
mlir::Value buildNormals(mlir::OpBuilder &, const NoiseIRInputs &);
mlir::Value buildBrownianDrift(mlir::OpBuilder &, mlir::Value forces,
                                mlir::Value masses, double gamma);
} // namespace mdir::driver::builder
#endif
