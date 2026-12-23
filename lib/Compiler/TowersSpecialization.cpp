#include "TowersSpecialization.h"
#include "mdir/Compiler/Compile.h"
#include "mdir/Compiler/CompileCache.h"
#include "mdir/Conversion/GPUToBinary.h"
#include "mdir/Conversion/MDExecKernels.h"
#include "mdir/Conversion/TowersForce.h"
#include "mdir/Conversion/TowersRoles.h"
#include "mdir/Dialect/MD/MDOps.h"
#include "mdir/Driver/RigidUnits.h"
#include "mdir/Driver/System.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Transforms/RegionUtils.h"
#include "llvm/ADT/bit.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/ADT/Twine.h"
#include "llvm/Support/Format.h"
#include <algorithm>
#include <cmath>
#include <map>

using namespace mlir;
using namespace mdir;
using namespace mdir::driver;

struct mdir::compiler::TowersSpecialization::Impl {
  MLIRContext context{compiler::getRegistry(),
                      MLIRContext::Threading::DISABLED};
  OwningOpRef<ModuleOp> module;
  Program program;
  md_exec::PairForOp term, correction;
  SmallVector<Value> fields;
  int virialYield = -1;
  kernels::TowersLayout layout{};
  int exclusions = 0;
  int64_t typeCount = 0;
  std::string options;
  std::string fingerprint;
};

namespace {
bool runPipelineOn(ModuleOp module, StringRef pipeline) {
  PassManager pm(module.getContext(), ModuleOp::getOperationName(),
                 PassManager::Nesting::Implicit);
  return succeeded(parsePassPipeline(pipeline, pm)) &&
         succeeded(pm.run(module));
}

llvm::Expected<std::string> extractBinary(ModuleOp image, StringRef name) {
  auto binary = image.lookupSymbol<gpu::BinaryOp>(name);
  if (!binary || binary.getObjects().empty())
    return llvm::createStringError("towers_shape: missing compiled tower entry");
  return cast<gpu::ObjectAttr>(binary.getObjects()[0]).getObject().str();
}

llvm::Error lowerTrialModules(ModuleOp image, const std::string &options,
                              const std::string &diagnostic) {
  MLIRContext &context = *image.getContext();
  (void)mdir::takeGpuModuleStats(context);
  bool ok = runPipelineOn(
      image, "mdir-gpu-lower-to-nvvm{" + options +
                 " kernel-bare-ptr-calling-convention=true device-only=true}");
  (void)mdir::takeGpuModuleStats(context);
  if (!ok)
    return llvm::createStringError("towers_shape: could not compile trial: %s",
                                   diagnostic.c_str());
  return llvm::Error::success();
}

std::string shapeModuleStem(const TowersShape &shape) {
  return (llvm::Twine("t") + llvm::Twine(shape.threads) + "_b" +
          llvm::Twine(std::min<int64_t>(2, shape.blocksPerSM)) + "_s" +
          llvm::Twine(shape.split) + "_p" + llvm::Twine(shape.panel) + "_st" +
          llvm::Twine(shape.stripe) + "_r" + llvm::Twine(shape.records) + "_" +
          (shape.screen == "SCALAR" ? "scalar" : "mma") +
          (shape.pairRoles == "ON" ? "_roles" : ""))
      .str();
}

std::string computeFingerprint(ModuleOp module, md_exec::PairForOp term,
                               md_exec::PairForOp correction,
                               const kernels::TowersLayout &layout,
                               int exclusions, int64_t typeCount,
                               int virialYield, StringRef options) {
  std::string text;
  llvm::raw_string_ostream os(text);
  os << "towers-spec-v1 " << options << " " << virialYield << " " << exclusions
     << " " << typeCount << " " << layout.atoms << " " << layout.nx << " "
     << layout.ny << " " << layout.nz << " " << layout.reach << " "
     << layout.capacity << " " << int(layout.triclinic) << " "
     << int(layout.growCells) << " "
     << llvm::format_hex(llvm::bit_cast<uint64_t>(layout.adaptiveCutoff), 18)
     << "\n";
  // Print the specialized pair term(s) and referenced radial tables in a
  // self-contained module with canonical symbol and SSA names so unrelated
  // schedule or checkpoint IR outside the pair region does not shift the
  // fingerprint (D474).
  OwningOpRef<ModuleOp> canonical(ModuleOp::create(term.getLoc()));
  OpBuilder cb = OpBuilder::atBlockEnd(canonical->getBody());
  IRMapping map;
  llvm::DenseMap<StringRef, std::string> globalNames;
  llvm::SetVector<Value> external;
  for (md_exec::PairForOp region : {term, correction}) {
    if (!region)
      continue;
    getUsedValuesDefinedAbove(region->getRegion(0), region->getRegion(0),
                              external);
    for (Value operand : region->getOperands())
      external.insert(operand);
  }
  SmallVector<Type> argTypes;
  SmallVector<Value> argValues;
  SmallVector<std::pair<memref::GetGlobalOp, std::string>> globals;
  for (Value v : external) {
    if (auto gg = v.getDefiningOp<memref::GetGlobalOp>()) {
      auto [it, inserted] = globalNames.try_emplace(
          gg.getName(), "g" + std::to_string(globalNames.size()));
      if (inserted) {
        if (auto global = module.lookupSymbol<memref::GlobalOp>(gg.getName())) {
          auto cloned = cast<memref::GlobalOp>(cb.clone(*global));
          cloned.setSymName(it->second);
        }
      }
      globals.emplace_back(gg, it->second);
    } else {
      argValues.push_back(v);
      argTypes.push_back(v.getType());
    }
  }
  auto fn = func::FuncOp::create(cb, term.getLoc(), "pair_fingerprint",
                                 cb.getFunctionType(argTypes, {}));
  Block *entry = fn.addEntryBlock();
  cb.setInsertionPointToStart(entry);
  for (auto [v, arg] : llvm::zip(argValues, entry->getArguments()))
    map.map(v, arg);
  for (auto &[gg, sym] : globals) {
    Value g = memref::GetGlobalOp::create(cb, gg.getLoc(), gg.getType(), sym);
    map.map(gg.getResult(), g);
  }
  cb.clone(*term, map);
  if (correction)
    cb.clone(*correction, map);
  func::ReturnOp::create(cb, term.getLoc());
  OpPrintingFlags flags;
  flags.printGenericOpForm();
  canonical->print(os, flags);
  os << "\n";
  return compiler::getCacheEntryName(text, "");
}
} // namespace

// The production schedule fuses these operations into its particle loop.
void mdir::compiler::emitTowersTrialInputs(ModuleOp module,
                                           kernels::TowersLayout g,
                                           md_exec::PairForOp term) {
  auto device = module.lookupSymbol<gpu::GPUModuleOp>("towers");
  OpBuilder b = OpBuilder::atBlockEnd(device.getBody());
  auto loc = term ? term.getLoc() : module.getLoc();
  auto narrow = b.getI32Type(), wide = b.getI64Type();
  auto dbl = b.getF64Type(), real = b.getF32Type();
  auto mem = [](ArrayRef<int64_t> dims, Type t) {
    return MemRefType::get(dims, t);
  };
  bool cartesian = !g.triclinic && g.cells() <= g.atoms;
  int edges = g.cellInputWords();
  SmallVector<Type> args{mem({g.atoms, 3}, dbl),
                         mem({edges}, dbl),
                         mem({3, g.atoms}, dbl),
                         mem({g.boxSize()}, dbl),
                         mem({3, g.rawColumns()}, dbl),
                         mem({1}, narrow),
                         mem({g.atoms}, real),
                         mem({g.atoms}, narrow),
                         mem({g.countWords()}, narrow),
                         mem({g.keyWords()}, narrow),
                         mem({g.atoms}, VectorType::get({4}, real)),
                         mem({g.atoms, 3}, wide),
                         mem({2}, narrow),
                         mem({1}, wide),
                         mem({1}, narrow)};
  if (term)
    llvm::append_range(args, term.getIns().getTypes());
  if (g.adaptiveCutoff)
    args.push_back(mem({g.cells(), g.stencilFields()}, narrow));
  kernels::emitTowersEntry(
      b, loc, false, "towers_trial_inputs", args, g.atoms,
      [&](Value i, ValueRange a) {
        auto zero = kernels::createIndex(b, loc, 0);
        auto cell = vector::LoadOp::create(
            b, loc, VectorType::get({edges}, dbl), a[1], ValueRange{zero});
        kernels::TowersMovingRow row{g,     cartesian, a[0],  cell,  a[2], a[3],
                                     a[4],  a[5],      a[6],  a[7],  a[8], a[9],
                                     a[10], a[11],     a[12], a[13], a[14],
                                     g.adaptiveCutoff ? a.back() : Value()};
        auto fields = a.drop_front(15);
        if (g.adaptiveCutoff)
          fields = fields.drop_back();
        row.emit(b, loc, i, kernels::towersMovingBinGeometry(b, loc, g, cell),
                 fields);
      });
}

std::string mdir::compiler::TowersSpecialization::fingerprint() const {
  return impl->fingerprint;
}

llvm::Expected<mdir::compiler::TowersBuffers>
mdir::compiler::TowersSpecialization::bindInputs() const {
  llvm::SetVector<Value> captures;
  getUsedValuesDefinedAbove(impl->term->getRegion(0), impl->term->getRegion(0),
                            captures);
  if (impl->correction)
    getUsedValuesDefinedAbove(impl->correction->getRegion(0),
                              impl->correction->getRegion(0), captures);
  return bindTowersTrialInputs(impl->program, impl->fields,
                               captures.getArrayRef());
}

// The setup rule of D480: the roles that the IR of the pair
// region proves, and the particles that take each of them in the setup
// frame's inputs. "AUTO" takes the roles when two particles share none.
llvm::Expected<llvm::json::Object>
mdir::compiler::TowersSpecialization::resolvePairRoles(
    llvm::StringRef requested, bool &on) const {
  using llvm::json::Object;
  on = false;
  Object report{{"requested", requested.str()}};
  if (requested == "OFF") {
    report["value"] = "OFF";
    report["reason"] = "control";
    return report;
  }
  auto roles = kernels::analyzeTowersPairRoles(impl->term, impl->typeCount);
  Block &body = impl->term.getKernel().front();
  for (auto &c : roles.classes) {
    Type t = body.getArgument(2 + 2 * c.parameter).getType();
    if (c.table ? !t.isInteger(32) : !t.isF32()) {
      roles = {};
      roles.reason = "a role input of an unsupported type";
      break;
    }
  }
  if (!roles) {
    if (requested == "ON")
      return llvm::createStringError(
          "towers_shape: pair_roles = \"ON\" needs a pair region that is "
          "zero by the roles of its particles: %s",
          roles.reason.c_str());
    report["value"] = "OFF";
    report["reason"] = roles.reason;
    return report;
  }
  SmallVector<Value> tables;
  for (auto &c : roles.classes)
    if (c.table)
      tables.push_back(c.table);
  auto fields = bindTowersTrialInputs(impl->program, impl->fields, {});
  if (!fields)
    return fields.takeError();
  auto data = bindTowersTrialInputs(impl->program, {}, tables);
  if (!data)
    return data.takeError();
  // The types that take each table role.
  SmallVector<uint32_t> typeRoles;
  for (auto [k, table] : llvm::enumerate(tables)) {
    auto type = cast<MemRefType>(table.getType());
    auto vec = dyn_cast<VectorType>(type.getElementType());
    int64_t width = vec ? vec.getNumElements() : 1;
    int64_t rows = type.getDimSize(0), columns = type.getDimSize(1);
    const auto &bytes = data->values[k];
    if (int64_t(bytes.size()) != rows * columns * width * 4)
      return llvm::createStringError("towers_shape: unexpected type table");
    const float *x = reinterpret_cast<const float *>(bytes.data());
    uint32_t bits = 0;
    for (int64_t i = 0; i < rows; ++i)
      for (int64_t j = 0; j < columns; ++j)
        for (int64_t e = 0; e < width; ++e)
          if (!(x[(i * columns + j) * width + e] == 0.0f))
            bits |= (1u << i) | (1u << j);
    typeRoles.push_back(bits);
  }
  int64_t n = impl->layout.atoms;
  std::map<unsigned, int64_t> patterns;
  for (int64_t i = 0; i < n; ++i) {
    unsigned role = 0;
    int table = 0;
    for (auto [k, c] : llvm::enumerate(roles.classes)) {
      const auto &bytes = fields->values[c.parameter];
      bool has;
      if (c.table) {
        int32_t type = reinterpret_cast<const int32_t *>(bytes.data())[i];
        has = type < 0 || type >= c.types || (typeRoles[table] >> type) & 1;
        ++table;
      } else {
        has = !(reinterpret_cast<const float *>(bytes.data())[i] == 0.0f);
      }
      role |= unsigned(has) << k;
    }
    ++patterns[role];
  }
  bool disjoint = false;
  for (auto [p, np] : patterns)
    for (auto [q, nq] : patterns)
      if (!(p & q) && (p != q || np > 1))
        disjoint = true;
  // Beyond the radius at which a part of the region stops (the Coulomb
  // cutoff of D[coulomb-cutoff]) a pair must share a role of `farRoles`.
  bool farDisjoint = false;
  if (roles.nearRadius2 > 0)
    for (auto [p, np] : patterns)
      for (auto [q, nq] : patterns)
        if (!(p & q & roles.farRoles) && (p != q || np > 1))
          farDisjoint = true;
  llvm::json::Array classes;
  for (auto &c : roles.classes)
    classes.push_back(Object{
        {"input", c.parameter},
        {"kind", c.table ? "type with a nonzero row of a table" : "nonzero"},
        {"types", c.table ? llvm::json::Value(c.types) : llvm::json::Value(nullptr)}});
  Object counts;
  for (auto [p, np] : patterns) {
    std::string key = "{";
    for (int k = 0; k < int(roles.classes.size()); ++k)
      if (p >> k & 1)
        key += (key.size() > 1 ? "," : "") + std::to_string(k);
    counts[key + "}"] = np;
  }
  report["roles"] = std::move(classes);
  report["particles_by_roles"] = std::move(counts);
  report["pairs_sharing_none"] = disjoint;
  if (roles.nearRadius2 > 0) {
    llvm::json::Array far;
    for (int k = 0; k < int(roles.classes.size()); ++k)
      if (roles.farRoles >> k & 1)
        far.push_back(k);
    report["near_radius"] = std::sqrt(roles.nearRadius2) / driver::units::length;
    report["roles_beyond_near_radius"] = std::move(far);
    report["pairs_sharing_none_beyond_near_radius"] = farDisjoint;
  }
  on = requested == "ON" || disjoint || farDisjoint;
  report["value"] = on ? "ON" : "OFF";
  report["reason"] =
      requested == "ON" ? "control"
      : disjoint        ? "two particles of the setup frame share no role"
      : farDisjoint     ? "two particles of the setup frame share no role "
                          "beyond the near radius"
                        : "every two particles share a role";
  return report;
}

// Emit each pair region's kernels as the run lowers them (TowersDispatch)
// and read the decision that the emitter records (D480).
llvm::json::Array mdir::compiler::TowersSpecialization::pairRoleKernels(
    const TowersShape &shape) const {
  using llvm::json::Object;
  llvm::json::Array kernels;
  llvm::StringSet<> seen;
  SmallVector<md_exec::PairForOp> regions;
  impl->module->walk([&](md_exec::PairForOp op) {
    // The correction is the setup's own clone over the excluded set, not a
    // kernel of the run.
    if (op != impl->correction)
      regions.push_back(op);
  });
  auto components = [](Type type) -> int64_t {
    if (auto vector = dyn_cast<VectorType>(type))
      return vector.getNumElements();
    return 1;
  };
  for (md_exec::PairForOp op : regions) {
    kernels::TowersForceShape launch{
        int(shape.panel), int(shape.stripe), int(shape.threads),
        int(shape.records), int(std::min<int64_t>(2, shape.blocksPerSM)),
        false, true, impl->exclusions, int(shape.split)};
    launch.scalarScreen = shape.screen == "SCALAR";
    launch.pairRoles = true;
    launch.movingDispatch = true;
    launch.indexedExclusions = impl->exclusions != 0;
    launch.typeCount = impl->typeCount;
    for (auto [j, type] : llvm::enumerate(op.getResultTypes()))
      if (op.getOuts().size() == 1 && isa<VectorType>(type) &&
          (components(type) == 3 || components(type) == 9))
        launch.virialYield = 1 + j;
    unsigned count = op.getKernel().front().getTerminator()->getNumOperands();
    for (unsigned i = 0; i < count; ++i) {
      bool force = i < op.getOuts().size();
      if (int(i) == launch.virialYield)
        continue;
      unsigned reduction = i - op.getOuts().size();
      Type type = force ? Type() : op.getResult(reduction).getType();
      launch.output = force                    ? kernels::TowersOutput::Force
                      : !isa<VectorType>(type) ? kernels::TowersOutput::Energy
                      : components(type) == 9  ? kernels::TowersOutput::TensorVirial
                                               : kernels::TowersOutput::DiagonalVirial;
      launch.yieldIndex = i;
      std::string diagnostic;
      ScopedDiagnosticHandler handler(&impl->context, [&](Diagnostic &d) {
        diagnostic += d.str();
      });
      OwningOpRef<ModuleOp> temp(ModuleOp::create(op.getLoc()));
      Object entry;
      if (failed(kernels::emitTowersBuild(*temp, impl->layout)) ||
          failed(kernels::emitTowersForce(*temp, impl->layout, op, launch,
                                          false, {}))) {
        entry = Object{{"kernel", "unknown"},
                       {"value", "UNCHECKED"},
                       {"reason", "could not emit at setup: " + diagnostic}};
      } else if (auto d = (*temp)->getAttrOfType<DictionaryAttr>(
                     "mdir.towers_pair_roles_decision")) {
        entry = Object{{"kernel", d.getAs<StringAttr>("kernel").str()},
                       {"value", d.getAs<StringAttr>("value").str()},
                       {"reason", d.getAs<StringAttr>("reason").str()}};
      } else {
        continue;
      }
      std::string key = llvm::formatv("{0}", llvm::json::Value(Object(entry))).str();
      if (seen.insert(key).second)
        kernels.push_back(std::move(entry));
    }
  }
  return kernels;
}

llvm::Expected<std::string>
mdir::compiler::TowersSpecialization::compileRebuild(bool widePack) const {
  std::string diagnostic;
  ScopedDiagnosticHandler handler(&impl->context, [&](Diagnostic &d) {
    diagnostic += d.str() + "\n";
  });
  OwningOpRef<ModuleOp> image(ModuleOp::create(impl->term.getLoc()));
  kernels::TowersLayout g = impl->layout;
  g.widePack = widePack;
  if (failed(kernels::emitTowersBuild(*image, g)))
    return llvm::createStringError("towers_shape: could not compile rebuild: %s",
                                   diagnostic.c_str());
  emitTowersTrialInputs(*image, g, impl->term);
  StringRef name = widePack ? "towers_rebuild_wide" : "towers_rebuild";
  image->lookupSymbol<gpu::GPUModuleOp>("towers").setSymName(name);
  if (auto err = lowerTrialModules(*image, impl->options, diagnostic))
    return std::move(err);
  return extractBinary(*image, name);
}

llvm::Expected<std::vector<mdir::compiler::TowersCandidateImages>>
mdir::compiler::TowersSpecialization::compileForces(
    llvm::ArrayRef<TowersShape> shapes, bool includeRetries) const {
  std::string diagnostic;
  ScopedDiagnosticHandler handler(&impl->context, [&](Diagnostic &d) {
    diagnostic += d.str() + "\n";
  });
  OwningOpRef<ModuleOp> image(ModuleOp::create(impl->term.getLoc()));
  OpBuilder builder = OpBuilder::atBlockEnd(image->getBody());
  llvm::StringSet<> emitted;
  std::vector<std::pair<std::string, std::string>> names;
  names.reserve(shapes.size());
  for (const TowersShape &shape : shapes) {
    std::string stem = shapeModuleStem(shape);
    std::string forceName = "towers_force_" + stem;
    bool needsRetries =
        includeRetries && shape.records < shape.stripe * (shape.panel / 32);
    std::string retriesName = needsRetries ? "towers_retries_" + stem : "";
    names.emplace_back(forceName, retriesName);

    // The 4n force specialization uses a two-block compiler launch bound.
    // A higher control pin asks whether that compiled entry can reside there.
    kernels::TowersForceShape launch{
        int(shape.panel),
        int(shape.stripe),
        int(shape.threads),
        int(shape.records),
        int(std::min<int64_t>(2, shape.blocksPerSM)),
        false,
        true,
        impl->exclusions,
        int(shape.split)};
    launch.scalarScreen = shape.screen == "SCALAR";
    launch.pairRoles = shape.pairRoles == "ON";
    launch.movingDispatch = true;
    launch.indexedExclusions = impl->exclusions != 0;
    launch.typeCount = impl->typeCount;
    launch.virialYield = impl->virialYield;
    if (!impl->layout.triclinic && impl->layout.cells() <= impl->layout.atoms)
      launch.cartesianPositions = MemRefType::get(
          {impl->layout.atoms, 3}, Float64Type::get(&impl->context));

    if (emitted.insert(forceName).second) {
      launch.emitRetryCounter = false;
      launch.retryCounterOnly = false;
      auto device =
          gpu::GPUModuleOp::create(builder, impl->term.getLoc(), "towers");
      if (failed(kernels::emitTowersForce(*image, impl->layout, impl->term,
                                          launch, false, impl->correction)))
        return llvm::createStringError(
            "towers_shape: could not compile direct pair specialization: %s",
            diagnostic.c_str());
      device.setSymName(forceName);
    }
    if (needsRetries && emitted.insert(retriesName).second) {
      launch.emitRetryCounter = true;
      launch.retryCounterOnly = true;
      auto device =
          gpu::GPUModuleOp::create(builder, impl->term.getLoc(), "towers");
      if (failed(kernels::emitTowersForce(*image, impl->layout, impl->term,
                                          launch, false, impl->correction)))
        return llvm::createStringError(
            "towers_shape: could not compile stripe retry counter: %s",
            diagnostic.c_str());
      device.setSymName(retriesName);
    }
  }
  if (auto err = lowerTrialModules(*image, impl->options, diagnostic))
    return std::move(err);
  std::vector<TowersCandidateImages> results;
  results.reserve(shapes.size());
  for (const auto &[forceName, retriesName] : names) {
    auto force = extractBinary(*image, forceName);
    if (!force)
      return force.takeError();
    std::string retries;
    if (!retriesName.empty()) {
      auto bin = extractBinary(*image, retriesName);
      if (!bin)
        return bin.takeError();
      retries = std::move(*bin);
    }
    results.push_back({std::move(*force), std::move(retries)});
  }
  return results;
}

llvm::Expected<md_exec::TupleForOp>
mdir::compiler::findTowersExclusionCorrection(md_exec::PairForOp term) {
  auto overExcluded = [](md_exec::TupleForOp tuple) {
    auto *inc = tuple.getIncidence().getDefiningOp();
    auto name = inc
                    ? inc->getAttrOfType<FlatSymbolRefAttr>("md_exec.tuple_set")
                    : FlatSymbolRefAttr();
    return name && name.getValue() == "excluded";
  };
  auto reducesVirial = [](TypeRange types) {
    return llvm::any_of(types, [](Type type) {
      auto v = dyn_cast<VectorType>(type);
      return v && v.getElementType().isF64() &&
             (v.getNumElements() == 3 || v.getNumElements() == 9);
    });
  };
  // The correction is the loop over the excluded set that writes the forces
  // of term's evaluation. Beside a force-only term it reduces nothing; a
  // loop there that reduces belongs to an energy evaluation (#1107). Beside
  // a fused virial term, the direct region taken when every step evaluates
  // the virial (D470; e.g. a Trotter barostat whose period is only its two
  // closing steps, #1113), it reduces the virial too, and the energy on an
  // energy step. The kernel takes its force alone in either case.
  bool virialTerm = reducesVirial(term.getResultTypes());
  auto belongs = [&](md_exec::TupleForOp tuple) {
    return !tuple.getOuts().empty() &&
           (tuple.getReduce().empty() ||
            (virialTerm && reducesVirial(tuple.getResultTypes())));
  };
  md_exec::TupleForOp excluded;
  // Canonicalization can inline single-trip schedule loops so several steps
  // share term's block (#1024). Inspect only the exclusion corrections
  // belonging to term's force evaluation, stopping at the next direct pair.
  llvm::SmallPtrSet<Operation *, 4> range;
  for (Operation *op = term->getNextNode(); op; op = op->getNextNode()) {
    if (isa<md_exec::PairForOp>(op))
      break;
    auto tuple = dyn_cast<md_exec::TupleForOp>(op);
    if (!tuple || !overExcluded(tuple))
      continue;
    range.insert(tuple);
    if (!belongs(tuple))
      continue;
    if (excluded)
      return llvm::createStringError(
          "multiple physical corrections for the excluded set");
    excluded = tuple;
  }
  if (excluded)
    return excluded;
  // The direct pair region evaluates excluded pairs like any other, and the
  // exclusion pass of the force kernel subtracts that direct term before it
  // adds the correction. A program without any loop over the excluded set
  // (no Ewald, reaction-field or dispersion-Ewald share of the excluded
  // pairs, e.g. electrostatics = "CUTOFF") thus has an exact zero
  // correction. A program with such a loop that is not in term's force
  // evaluation would be timed and register-checked without its correction.
  SmallVector<std::string> found;
  term->getParentOfType<ModuleOp>().walk([&](md_exec::TupleForOp tuple) {
    if (!overExcluded(tuple))
      return;
    std::string kind;
    llvm::raw_string_ostream os(kind);
    if (tuple.getReduce().empty())
      os << "a force-only loop";
    else {
      os << "a loop reducing ";
      llvm::interleaveComma(tuple.getResultTypes(), os);
    }
    os << (range.contains(tuple) ? " in that range"
                                 : " outside that range");
    found.push_back(kind);
  });
  if (found.empty())
    return md_exec::TupleForOp();
  std::string list;
  for (auto [i, kind] : llvm::enumerate(found)) {
    if (i == 4) {
      list += "; and " + std::to_string(found.size() - i) + " more";
      break;
    }
    list += (i ? "; " : "") + kind;
  }
  return llvm::createStringError(
      "the physical correction of the excluded set is missing from the "
      "force evaluation of the direct pair region (no %s md_exec.tuple_for "
      "over @excluded before the next md_exec.pair_for); the program's "
      "loops over @excluded are: %s",
      virialTerm ? "force-only or virial-reducing" : "force-only", list.c_str());
}

llvm::Expected<mdir::compiler::TowersSpecialization>
mdir::compiler::prepareTowersSpecialization(const Control &control,
                                            const System &system,
                                            kernels::TowersLayout layout,
                                            int device,
                                            std::string *rebuildOnly,
                                            bool cache, bool *timedVirial) {
  // Construct the direct term through the normal force-field front end.
  // Its traversal is replaced after precision specialization.
  Control source = control;
  // Setup builds its program in the input atom order: the trial binds the
  // fields of that program as they are given. The trial frame then takes
  // positions, fields, and exclusions in the order of the run
  // (createTowersTrial, D483). Its private rebuild packs the atoms.
  source.reorder = false;
  source.unitOrder = "OFF";
  source.neighborStructure = NeighborStructure::Matrix;
  source.stepGraph = "LAUNCH";
  if (auto error = resolveRigidUnits(source, system))
    return std::move(error);
  auto program = buildProgram(source, system);
  if (!program)
    return program.takeError();
  auto state = std::make_shared<TowersSpecialization::Impl>();
  auto &context = state->context;
  compiler::shareThreadPool(context);
  context.loadAllAvailableDialects();
  std::string diagnostic;
  ScopedDiagnosticHandler handler(
      &context, [&](Diagnostic &d) { diagnostic += d.str() + "\n"; });
  auto fail = [&](StringRef why) {
    if (diagnostic.empty())
      return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                     "towers_shape: %s", why.str().c_str());
    return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                   "towers_shape: %s: %s", why.str().c_str(),
                                   diagnostic.c_str());
  };
  auto module = parseSourceString<ModuleOp>(program->module, &context);
  if (!module ||
      !runPipelineOn(
          *module,
          compiler::getPairRegionPipeline(source, *program) +
              "md-exec-assign-storage{memory=device tables=f32},canonicalize"))
    return fail("could not specialize direct pair region");
  // Prefer a plain force-only pair region even under a barostat, since it
  // dominates the run (I - 2 of every I steps). Fall back to the fused virial
  // region only when every step evaluates the virial (D470).
  md_exec::PairForOp term, virialTerm;
  int virialYield = -1;
  module->walk([&](md_exec::PairForOp op) {
    if (op.getOuts().size() != 1 ||
        op.getExchange(0) != md::Exchange::Antisymmetric)
      return WalkResult::advance();
    if (op.getReduce().empty()) {
      term = op;
      return WalkResult::interrupt();
    }
    if (control.barostat && !virialTerm) {
      for (auto [j, t] : llvm::enumerate(op.getResultTypes())) {
        auto v = dyn_cast<VectorType>(t);
        if (v && (v.getNumElements() == 3 || v.getNumElements() == 9)) {
          virialTerm = op;
          virialYield = j + 1;
          break;
        }
      }
    }
    return WalkResult::advance();
  });
  if (!term && virialTerm)
    term = virialTerm;
  else
    virialYield = -1;
  if (timedVirial)
    *timedVirial = virialYield > 0;
  if (!term && !rebuildOnly)
    return TowersSpecialization{};
  compiler::useCudaToolkit();
  auto options = compiler::getGpuOptions(source, device, cache);
  if (!options)
    return options.takeError();
  if (!term) {
    OwningOpRef<ModuleOp> image(ModuleOp::create(module->getLoc()));
    if (failed(kernels::emitTowersBuild(*image, layout)))
      return fail("could not emit setup rebuild");
    emitTowersTrialInputs(*image, layout, {});
    image->lookupSymbol<gpu::GPUModuleOp>("towers").setSymName("towers_rebuild");
    if (auto err = lowerTrialModules(*image, *options, diagnostic))
      return std::move(err);
    auto binary = extractBinary(*image, "towers_rebuild");
    if (!binary)
      return binary.takeError();
    *rebuildOnly = std::move(*binary);
    return TowersSpecialization{};
  }
  OpBuilder builder(term);
  int exclusions = system.topology ? system.topology->exclusions.size() : 0;
  // Bare-pointer kernel arguments need the static particle extent.
  // Keep the original fields for host input binding.
  SmallVector<Value> fields(term.getIns());
  auto specialize = [&](MutableOperandRange operands) {
    SmallVector<Value> fixed;
    for (OpOperand &operand : operands) {
      Value value = operand.get();
      auto type = cast<MemRefType>(value.getType());
      SmallVector<int64_t> dims(type.getShape());
      dims[0] = layout.atoms;
      auto sized = MemRefType::get(dims, type.getElementType(),
                                   type.getLayout(), type.getMemorySpace());
      fixed.push_back(type == sized ? value
                                    : memref::CastOp::create(
                                          builder, term.getLoc(), sized, value)
                                          .getResult());
    }
    operands.assign(fixed);
  };
  specialize(term.getInsMutable());
  specialize(term.getOutsMutable());
  md_exec::PairForOp correction;
  if (exclusions) {
    auto found = findTowersExclusionCorrection(term);
    if (!found)
      return fail(llvm::toString(found.takeError()));
    md_exec::TupleForOp excluded = *found;
    correction = cast<md_exec::PairForOp>(builder.clone(*term));
    Block &body = correction.getKernel().front();
    for (auto &op : llvm::make_early_inc_range(llvm::reverse(body)))
      op.erase();
    builder.setInsertionPointToEnd(&body);
    Value force;
    if (excluded) {
      auto coords = excluded.getCoordinates();
      if (coords.size() != 1 ||
          coords.front().members != ArrayRef<int64_t>({0, 1}) ||
          excluded.getArity() != 2 || !excluded.getParameters().empty() ||
          excluded.getOuts().size() != 1)
        return fail("unsupported physical exclusion correction");
      Block &old = excluded.getKernel().front();
      IRMapping map;
      map.map(old.getArgument(0), body.getArgument(1));
      for (auto [i, field] : llvm::enumerate(excluded.getIns())) {
        auto it = llvm::find(fields, field);
        if (it == fields.end())
          return fail("exclusion field is absent from the direct pair");
        auto j = it - fields.begin();
        for (int a : {0, 1})
          map.map(old.getArgument(1 + 2 * i + a),
                  body.getArgument(2 + 2 * j + a));
      }
      for (auto &op : old.without_terminator())
        builder.clone(op, map);
      force = map.lookup(old.getTerminator()->getOperand(0));
    } else {
      // No loop over the excluded set in the program: the correction is
      // exactly zero (findTowersExclusionCorrection).
      auto vector = body.getArgument(1).getType();
      force = arith::ConstantOp::create(builder, term.getLoc(), vector,
                                        builder.getZeroAttr(vector));
    }
    md_exec::YieldOp::create(builder, term.getLoc(), ValueRange{force});
  }
  // Prepare both bodies before collecting their bare-pointer kernel inputs.
  // Insert shared casts before the correction (the earlier of the two ops).
  builder.setInsertionPoint(correction ? correction : term);
  DenseMap<Value, Value> tables;
  for (auto region : {term, correction}) {
    if (!region)
      continue;
    auto prepared = region.walk([&](md::LookupOp lookup) {
      Value source = lookup.getTable();
      auto &table = tables[source];
      if (!table) {
        auto type = getTowersTableType(*program, source);
        if (!type)
          return WalkResult::interrupt();
        table = source;
        if (type != source.getType())
          table = memref::CastOp::create(builder, lookup.getLoc(), type, source);
      }
      lookup.getTableMutable().assign(table);
      return WalkResult::advance();
    });
    if (prepared.wasInterrupted())
      return fail("unsupported pair parameter table");
    kernels::lowerLookups(region);
    // Immutable radial tables are inputs shared by every lane.
    region.walk([&](memref::GetGlobalOp global) {
      global->moveBefore(builder.getInsertionBlock(),
                         builder.getInsertionPoint());
    });
  }
  state->module = std::move(module);
  state->program = std::move(*program);
  state->term = term;
  state->correction = correction;
  state->fields = std::move(fields);
  state->virialYield = virialYield;
  state->layout = layout;
  state->exclusions = exclusions;
  state->typeCount = system.topology ? system.topology->getNumTypes() : 0;
  state->options = std::move(*options);
  state->fingerprint = computeFingerprint(
      *state->module, state->term, state->correction, state->layout,
      state->exclusions, state->typeCount, state->virialYield, state->options);
  return TowersSpecialization{std::move(state)};
}
