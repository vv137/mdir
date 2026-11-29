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
mlir::Value buildNoise(mlir::OpBuilder &, const NoiseIRInputs &,
                        const NoiseIRConfig &);
mlir::Value buildBrownianDrift(mlir::OpBuilder &, mlir::Value forces,
                                mlir::Value masses, double gamma);
} // namespace mdir::driver::builder
#endif
