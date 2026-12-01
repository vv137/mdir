#include "TowersSpecialization.h"
#include "TowersTrialBuffers.h"
#include "mdir/Compiler/Compile.h"
#include "mdir/Compiler/TowersShape.h"
#include "mdir/Conversion/TowersForce.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Parser/Parser.h"
#include "llvm/Support/raw_ostream.h"

using namespace mlir;
using namespace mdir;

namespace {
// Zero denotes a scalar passed by value.
using Sizes = SmallVector<size_t>;

bool matches(gpu::GPUModuleOp module, StringRef name,
             ArrayRef<size_t> sizes) {
  auto kernel = module.lookupSymbol<gpu::GPUFuncOp>(name);
  if (!kernel || kernel.getFunctionType().getNumInputs() != sizes.size()) {
    llvm::errs() << name << ": missing kernel or unexpected argument count\n";
    return false;
  }
  bool ok = true;
  for (auto [i, bytes] : llvm::enumerate(sizes)) {
    Type type = kernel.getFunctionType().getInput(i);
    size_t required = 0;
    if (auto mem = dyn_cast<MemRefType>(type)) {
      if (!mem.hasStaticShape() || !mem.getLayout().isIdentity()) {
        llvm::errs() << name << " argument " << i << ": unexpected " << type
                     << '\n';
        return false;
      }
      Type element = mem.getElementType();
      int64_t elements = mem.getNumElements();
      if (auto vector = dyn_cast<VectorType>(element)) {
        elements *= vector.getNumElements();
        element = vector.getElementType();
      }
      required = elements * element.getIntOrFloatBitWidth() / 8;
    }
    if (bytes != required) {
      llvm::errs() << name << " argument " << i << " (" << type << "): trial "
                   << bytes << " bytes, kernel " << required << " bytes\n";
      ok = false;
    }
  }
  return ok;
}

bool check(kernels::TowersLayout g, md_exec::PairForOp term,
           const compiler::TowersBuffers &parameters) {
  constexpr int exclusions = 3;
  kernels::TowersForceShape launch{32, 32, 32, 8, 2, false, true, exclusions, 2};
  launch.scalarScreen = true;
  launch.movingDispatch = true;
  launch.emitRetryCounter = true;
  launch.indexedExclusions = true;
  launch.virialYield = 1;
  if (!g.triclinic)
    launch.cartesianPositions =
        MemRefType::get({g.atoms, 3}, Float64Type::get(term.getContext()));
  OwningOpRef<ModuleOp> image(ModuleOp::create(term.getLoc()));
  if (failed(kernels::emitTowersBuild(*image, g)))
    return false;
  compiler::emitTowersTrialInputs(*image, g, term);
  if (failed(kernels::emitTowersForce(*image, g, term, launch, false, {})))
    return false;
  auto device = image->lookupSymbol<gpu::GPUModuleOp>("towers");
  const compiler::TowersTrialBufferSizes s(g, exclusions);
  size_t field = parameters.values[0].size(), table = parameters.values[1].size();
  Sizes inputs{s.positions, s.edgesBox, s.raw, s.box, s.geometry,
               s.rebuildStatus, s.charge, s.types, s.counts, s.keys,
               s.local, s.words, s.state, s.failed, s.arrivals, field};
  if (g.adaptiveCutoff)
    inputs.push_back(s.map);
  Sizes force{s.spans, s.packed, s.ids, s.geometry, s.words, s.state, 0,
              s.failed, s.bonds, s.inverse, g.triclinic ? s.raw : s.positions,
              s.box, s.exclusionIndex, field, s.packedTypes, table};
  Sizes finish = force;
  finish[4] = s.low;
  finish.append({s.high, s.words, s.arrivals, s.output, s.virial});
  force.push_back(s.virial);
  Sizes retries = force;
  retries.push_back(s.retries);
  return matches(device, "towers_trial_inputs", inputs) &&
         matches(device, "towers_setup",
                 {s.map, s.counts, s.rebuildStatus, s.box, s.geometry}) &&
         matches(device, "towers_insert",
                 {s.raw, s.charge, s.geometry, s.counts, s.keys, s.local, 0}) &&
         matches(device, "towers_pack",
                 {s.counts, s.keys, s.local, s.types, s.map, s.packed,
                  s.packedTypes, s.ids, s.inverse, s.spans, s.rebuildStatus}) &&
         matches(device, "towers_force_virial", force) &&
         matches(device, "towers_finish", finish) &&
         matches(device, "towers_count_stripe_retries", retries);
}
} // namespace

int main(int argc, char **argv) {
  if (argc != 2)
    return 1;
  MLIRContext context(compiler::getRegistry(), MLIRContext::Threading::DISABLED);
  context.loadAllAvailableDialects();
  auto source = parseSourceFile<ModuleOp>(argv[1], &context);
  if (!source)
    return 1;
  md_exec::PairForOp term;
  memref::GetGlobalOp table;
  source->walk([&](md_exec::PairForOp op) { term = op; });
  source->walk([&](memref::GetGlobalOp op) { table = op; });
  if (!term || !table)
    return 1;
  kernels::TowersLayout layout{64, 3, 3, 5, 2, 32, false, true, true, true};
  driver::Program program;
  program.fields.push_back({"charge", std::vector<double>(layout.atoms, 1.0)});
  llvm::ExitOnError take;
  auto parameters = take(
      compiler::bindTowersTrialInputs(program, term.getIns(), {table.getResult()}));
  if (parameters.fields != 1 || parameters.values.size() != 2)
    return 1;
  // The parsed field has a dynamic particle dimension. Use its static buffer
  // for bare-pointer kernel emission, as the trial specialization does.
  auto fieldView = term.getIns().front().getDefiningOp<memref::CastOp>();
  if (!fieldView)
    return 1;
  term.getInsMutable().assign(fieldView.getSource());
  if (!check(layout, term, parameters))
    return 1;
  if (compiler::TowersTrialBufferSizes(layout, 0).geometry != 432) {
    llvm::errs() << "triclinic geometry must hold 432 bytes\n";
    return 1;
  }
  layout.adaptiveCutoff = 1.0;
  if (!check(layout, term, parameters))
    return 1;
  if (compiler::TowersTrialBufferSizes(layout, 0).geometry != 456) {
    llvm::errs() << "adaptive triclinic geometry must hold 456 bytes\n";
    return 1;
  }
  layout.triclinic = false;
  layout.adaptiveCutoff = 0;
  if (!check(layout, term, parameters))
    return 1;
  layout.adaptiveCutoff = 1.0;
  if (!check(layout, term, parameters))
    return 1;

  // Verify TOWERS launch-shape cache key depends on device model, SM count,
  // driver version, pair specialization fingerprint (grid/height/capacity),
  // cutoff, and candidates (D[towers-shape-cache-key]).
  compiler::TowersShapeCacheKeyInputs base{
      "salt-v1", "NVIDIA GeForce RTX 4090", 128, 13020,
      "spec-hash-grid-5x5x11", 1.2,
      {R"({"threads":512,"blocks_per_sm":2,"split":2})"}};
  std::string baseKey = compiler::buildTowersShapeCacheKey(base);
  if (baseKey != compiler::buildTowersShapeCacheKey(base)) {
    llvm::errs() << "shape cache key is not deterministic\n";
    return 1;
  }
  auto assertMiss = [&](const char *label,
                        auto mutate) -> bool {
    auto other = base;
    mutate(other);
    if (compiler::buildTowersShapeCacheKey(other) == baseKey) {
      llvm::errs() << "shape cache key failed to distinguish " << label << '\n';
      return false;
    }
    return true;
  };
  if (!assertMiss("device model", [](auto &k) {
        k.deviceName = "NVIDIA GeForce RTX 5090";
      }) ||
      !assertMiss("SM count", [](auto &k) { k.multiprocessors = 170; }) ||
      !assertMiss("driver version", [](auto &k) { k.driverVersion = 13040; }) ||
      !assertMiss("grid/spec fingerprint", [](auto &k) {
        k.specFingerprint = "spec-hash-grid-6x5x11";
      }) ||
      !assertMiss("cutoff", [](auto &k) { k.cutoff = 1.0; }) ||
      !assertMiss("candidates", [](auto &k) {
        k.candidates.push_back(R"({"threads":256,"blocks_per_sm":2,"split":2})");
      }))
    return 1;
  return 0;
}
