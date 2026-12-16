// Private rebuilt frame for timing compiled launch variants on one CUDA grid.
#pragma once
#include "TowersTrialInputs.h"
#include "mdir/Conversion/TowersBuild.h"

namespace mdir::compiler {
struct TowersTrial;
struct DropTowersTrial {
  void operator()(TowersTrial *) const;
};
using TrialFrame = std::unique_ptr<TowersTrial, DropTowersTrial>;
/// `order`, if not empty, is the order of the particles that the run takes
/// (D[unit-order]; entry `k` the particle of the input at place `k`): the
/// trial takes the positions, the excluded pairs, and the particle fields of
/// `parameters`, all given in the order of the input, in that order, so that
/// it times the packing and the masks of the exclusions of the run.
llvm::Expected<TrialFrame>
createTowersTrial(int device, const driver::System &system,
                  kernels::TowersLayout layout, const TowersBuffers &parameters,
                  llvm::ArrayRef<int32_t> order = {});
struct TowersPopulation {
  int maximum;
  double mean;
};
llvm::Expected<TowersPopulation>
readTowersPopulation(TowersTrial &frame, const std::string &rebuildImage);
llvm::Error setTowersTrialRebuild(TowersTrial &frame,
                                  const std::string &rebuildImage);
struct TowersTiming {
  float pairUs = 0, rebuildUs = 0;
  int64_t stripeRetries = 0;
  double total() const { return double(pairUs) + rebuildUs; }
};
llvm::Expected<TowersTiming>
measureTowersTrial(TowersTrial &frame, const std::string &forceImage,
                   const std::string &retriesImage,
                   const driver::TowersShape &shape, bool pressure);
} // namespace mdir::compiler
