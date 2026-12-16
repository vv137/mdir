// Device timing of a private, rebuilt and certified frame at a fixed grid.
#include "TowersTrial.h"
#include "TowersCell.h"
#include "TowersRuntime.h"
#include "TowersTrialBuffers.h"
#include "mdir/Conversion/TowersForce.h"
#include "mdir/Conversion/TowersLaunch.h"
#include "mdir/Support/ForceWords.h"
#if MDIR_HAS_CUDA
#include "llvm/ADT/STLExtras.h"
#include <algorithm>
#include <string>
#include <vector>

namespace mdir::compiler {
struct TowersTrial {
  int device, atoms, cells, exclusions;
  kernels::TowersLayout layout;
  const TowersRuntime &api;
  int sms = 1;
  size_t fields = 0;
  bool cartesian = false;
  void *handle{};
  void *rebuildModule{};
  enum RebuildKernel { Setup, Inputs, Insert, Pack, RebuildSize };
  void *rebuildFn[RebuildSize]{};
  static constexpr int iterations = 9;
  uint64_t positions{}, edgesBox{}, raw{}, box{}, charge{}, types{}, map{},
      counts{}, rebuildStatus{}, geometry{}, keys{}, local{}, packed{},
      packedTypes{}, ids{}, inverse{}, spans{}, state{}, failed{}, words{},
      low{}, high{}, bonds{}, index{}, arrivals{}, virial{}, output{},
      retries{};
  std::vector<uint64_t> parameters;
  std::string error;

  bool check(int32_t result, const char *operation) {
    if (result == 0)
      return true;
    const char *name = api.ErrorName(result);
    error = std::string(operation) + " failed (" + (name ? name : "CUDA") + ")";
    return false;
  }
  bool allocate(uint64_t &ptr, size_t bytes, const void *input = nullptr) {
    int32_t stage;
    int32_t result = api.Allocate(handle, bytes, input, &ptr, &stage);
    if (stage == MDRT_TRIAL_ENTER)
      return check(result, "enter trial context");
    if (stage == MDRT_TRIAL_ALLOCATE)
      return check(result, "cuMemAlloc");
    return check(result, input ? "copy trial input"
                               : "initialize trial buffer");
  }
  bool loadRebuild(const std::string &image) {
    if (rebuildModule) {
      api.Unload(handle, rebuildModule);
      rebuildModule = nullptr;
      for (auto &fn : rebuildFn)
        fn = nullptr;
    }
    const char *names[RebuildSize] = {"towers_setup", "towers_trial_inputs",
                                      "towers_insert", "towers_pack"};
    int32_t stage;
    int32_t result = api.Load(handle, image.data(), &rebuildModule, &stage);
    const char *operation = stage == MDRT_TRIAL_ENTER
                                ? "enter trial context"
                                : "load trial rebuild specialization";
    if (!check(result, operation))
      return false;
    for (int k = 0; k < RebuildSize; ++k)
      if (!check(api.Function(handle, rebuildModule, names[k], -1,
                              &rebuildFn[k]),
                 names[k]))
        return false;
    return true;
  }
  bool setup(const driver::System &system, const TowersBuffers &input,
             llvm::ArrayRef<int32_t> order) {
    TowersCell cell(system);
    // In the order of the run (D[unit-order]): place k holds the particle
    // order[k] of the input, and particle i is at place rank[i].
    std::vector<double> placed;
    std::vector<int32_t> rank;
    TowersBuffers permuted;
    const TowersBuffers &buffers = order.empty() ? input : permuted;
    const double *coordinates = system.positions.data();
    if (!order.empty()) {
      size_t n = order.size();
      rank.resize(n);
      placed.resize(system.positions.size());
      for (size_t k = 0; k != n; ++k) {
        rank[order[k]] = int32_t(k);
        for (int a = 0; a != 3; ++a)
          placed[3 * k + a] = system.positions[3 * size_t(order[k]) + a];
      }
      coordinates = placed.data();
      permuted = input;
      for (size_t f = 0; f != input.fields; ++f) {
        const auto &from = input.values[f];
        auto &to = permuted.values[f];
        size_t width = from.size() / n;
        for (size_t k = 0; k != n; ++k)
          std::copy_n(from.data() + size_t(order[k]) * width, width,
                      to.data() + k * width);
      }
    }
    cartesian = !cell.triclinic && cells <= atoms;
    std::array<double, 6> cellEdges{system.box[0],  system.box[1],
                                    system.box[2],  system.tilt[0],
                                    system.tilt[1], system.tilt[2]};
    std::vector<std::pair<unsigned, unsigned>> pairs;
    if (system.topology)
      pairs = system.topology->exclusions;
    for (auto &[i, j] : pairs) {
      if (!rank.empty()) {
        i = unsigned(rank[i]);
        j = unsigned(rank[j]);
      }
      if (i > j)
        std::swap(i, j);
    }
    llvm::sort(pairs);
    std::vector<int32_t> edges;
    edges.reserve(2 * pairs.size());
    using Index = kernels::TowersExclusionIndex;
    std::vector<uint32_t> indexRows(size_t(atoms) * Index::Columns);
    for (auto [i, j] : pairs) {
      size_t row = size_t(i) * Index::Columns;
      unsigned gap = j - i;
      if (gap >= 1 && gap <= 32)
        indexRows[row + Index::ForwardMask] |= uint32_t{1} << (gap - 1);
      auto &maximum = indexRows[row + Index::Maximum];
      maximum = std::max(maximum, j);
      edges.push_back(i);
      edges.push_back(j);
    }
    const TowersTrialBufferSizes bytes(layout, exclusions);
    fields = buffers.fields;
    int cooperative = 0;
    if (!check(api.Attribute(device, MDRT_TRIAL_COOPERATIVE_LAUNCH,
                             &cooperative),
               "query cooperative launch support") ||
        (cooperative &&
         !check(api.Attribute(device, MDRT_TRIAL_MULTIPROCESSOR_COUNT, &sms),
                "query cooperative grid size")) ||
        !check(api.Start(handle), "cuStreamCreate") ||
        !allocate(retries, bytes.retries) ||
        !allocate(positions, bytes.positions, coordinates) ||
        !allocate(edgesBox, bytes.edgesBox, cellEdges.data()) ||
        !allocate(raw, bytes.raw) ||
        !allocate(box, bytes.box,
                  cell.triclinic ? cell.lattice.data() : system.box) ||
        !allocate(map, bytes.map) || !allocate(counts, bytes.counts) ||
        !allocate(rebuildStatus, bytes.rebuildStatus) ||
        !allocate(geometry, bytes.geometry) ||
        !allocate(charge, bytes.charge) || !allocate(types, bytes.types) ||
        !allocate(keys, bytes.keys) || !allocate(local, bytes.local) ||
        !allocate(packed, bytes.packed) ||
        !allocate(packedTypes, bytes.packedTypes) ||
        !allocate(ids, bytes.ids) || !allocate(inverse, bytes.inverse) ||
        !allocate(spans, bytes.spans) || !allocate(state, bytes.state) ||
        !allocate(failed, bytes.failed) || !allocate(words, bytes.words) ||
        !allocate(low, bytes.low) || !allocate(high, bytes.high) ||
        !allocate(arrivals, bytes.arrivals) || !allocate(virial, bytes.virial) ||
        !allocate(output, bytes.output))
      return false;
    if (exclusions &&
        (!allocate(bonds, bytes.bonds, edges.data()) ||
         !allocate(index, bytes.exclusionIndex, indexRows.data())))
      return false;
    parameters.resize(buffers.values.size());
    for (size_t i = 0; i < parameters.size(); ++i)
      if (!allocate(parameters[i], buffers.values[i].size(),
                    buffers.values[i].data()))
        return false;
    return check(api.Synchronize(handle, 1), "initialize trial buffers");
  }
};

// All objects created for one candidate are released on errors and on success.
namespace {
struct Sample {
  TowersTrial &f;
  void *module{}, *retriesModule{}, *graph{}, *exec{};
  void *forceFn{}, *finishFn{}, *retriesFn{};
  int threads = 0, shared = 0, split = 1;
  bool capturing = false, pressure = false;
  ~Sample() {
    if (capturing)
      f.api.CaptureEnd(f.handle, nullptr);
    if (exec || graph)
      f.api.DestroyGraph(f.handle, graph, exec);
    if (retriesModule)
      f.api.Unload(f.handle, retriesModule);
    if (module)
      f.api.Unload(f.handle, module);
  }
  bool launchFn(void *fn, int64_t blocks, int block, std::vector<void *> args,
                int dynamic = 0) {
    return f.check(
        f.api.Launch(f.handle, fn, blocks, block, dynamic, args.data(), 0),
        "launch trial kernel");
  }
  bool rebuild() {
    int forward = 0;
    std::vector<void *> args{
        &f.positions,     &f.edgesBox, &f.raw,   &f.box,    &f.geometry,
        &f.rebuildStatus, &f.charge,   &f.types, &f.counts, &f.keys,
        &f.local,         &f.words,    &f.state, &f.failed, &f.arrivals};
    for (size_t i = 0; i < f.fields; ++i)
      args.push_back(&f.parameters[i]);
    if (f.layout.adaptiveCutoff)
      args.push_back(&f.map);
    if (!launchFn(f.rebuildFn[TowersTrial::Inputs], (f.atoms + 127) / 128, 128,
                  args))
      return false;
    if (f.cells > f.atoms &&
        (!launchFn(f.rebuildFn[TowersTrial::Setup], (f.cells + 127) / 128, 128,
                   {&f.map, &f.counts, &f.rebuildStatus, &f.box,
                    &f.geometry}) ||
         !launchFn(f.rebuildFn[TowersTrial::Insert], (f.atoms + 127) / 128, 128,
                   {&f.raw, &f.charge, &f.geometry, &f.counts, &f.keys,
                    &f.local, &forward})))
      return false;
    return launchFn(f.rebuildFn[TowersTrial::Pack], (f.cells + 3) / 4, 128,
                    {&f.counts, &f.keys, &f.local, &f.types, &f.map, &f.packed,
                     &f.packedTypes, &f.ids, &f.inverse, &f.spans,
                     &f.rebuildStatus});
  }
  bool checkInitialRebuild() {
    int overflow = 0;
    if (!launchFn(f.rebuildFn[TowersTrial::Setup], (f.cells + 127) / 128, 128,
                  {&f.map, &f.counts, &f.rebuildStatus, &f.box, &f.geometry}) ||
        !rebuild() ||
        !f.check(f.api.Synchronize(f.handle, 0), "check initial rebuild") ||
        !f.check(f.api.Read(f.handle, &overflow, f.rebuildStatus, 4),
                 "read rebuild status"))
      return false;
    if (overflow) {
      f.error =
          "trial cell capacity must be at least " + std::to_string(overflow);
      return false;
    }
    return true;
  }
  bool pair(bool count = false) {
    float scale = mdir::forceWordScale;
    std::vector<void *> args{&f.spans, &f.packed, &f.ids, &f.geometry,
                             &f.words, &f.state,  &scale, &f.failed};
    if (f.exclusions)
      args.insert(args.end(),
                  {&f.bonds, &f.inverse, f.cartesian ? &f.positions : &f.raw,
                   &f.box, &f.index});
    for (size_t i = 0; i < f.fields; ++i)
      args.push_back(&f.parameters[i]);
    args.push_back(&f.packedTypes);
    for (size_t i = f.fields; i < f.parameters.size(); ++i)
      args.push_back(&f.parameters[i]);
    auto n = f.atoms;
    auto blocks =
        kernels::towersForceBlocks(f.cells, split, f.exclusions, threads);
    if (pressure) {
      args.push_back(&f.virial);
      if (!f.check(f.api.Clear(f.handle, f.virial,
                               TowersTrialBufferSizes::virial),
                   "clear virial"))
        return false;
    }
    if (count) {
      args.push_back(&f.retries);
      return launchFn(retriesFn, blocks, threads, args, shared);
    }
    if (!launchFn(forceFn, blocks, threads, args, shared))
      return false;
    if (pressure)
      args.pop_back();
    args[4] = &f.low;
    args.insert(args.end(), {&f.high, &f.words, &f.arrivals, &f.output});
    if (pressure)
      args.push_back(&f.virial);
    int grid =
        std::min<int64_t>(f.sms, kernels::towersFinishBlocks(n, threads));
    if (grid == 1)
      return launchFn(finishFn, 1, threads, args, shared);
    return f.check(f.api.Launch(f.handle, finishFn, grid, threads, shared,
                                args.data(), 1),
                   "launch towers_finish");
  }
  bool loadForce(const std::string &forceImage,
                 const std::string &retriesImage) {
    const char *forceName =
        pressure ? "towers_force_virial" : "towers_force";
    int32_t stage;
    int32_t result = f.api.Load(f.handle, forceImage.data(), &module, &stage);
    const char *operation = stage == MDRT_TRIAL_ENTER
                                ? "enter trial context"
                                : "load trial specialization";
    if (!f.check(result, operation) ||
        !f.check(f.api.Function(f.handle, module, forceName, -1, &forceFn),
                 forceName) ||
        !f.check(f.api.Function(f.handle, module, "towers_finish", -1,
                                &finishFn),
                 "towers_finish") ||
        !f.check(f.api.SetDynamicShared(f.handle, forceFn, shared),
                 forceName) ||
        !f.check(f.api.SetDynamicShared(f.handle, finishFn, shared),
                 "towers_finish"))
      return false;
    if (!retriesImage.empty()) {
      result =
          f.api.Load(f.handle, retriesImage.data(), &retriesModule, &stage);
      operation = stage == MDRT_TRIAL_ENTER
                      ? "enter trial context"
                      : "load trial retry specialization";
      if (!f.check(result, operation) ||
          !f.check(f.api.Function(f.handle, retriesModule,
                                  "towers_count_stripe_retries", -1,
                                  &retriesFn),
                   "towers_count_stripe_retries") ||
          !f.check(f.api.SetDynamicShared(f.handle, retriesFn, shared),
                   "towers_count_stripe_retries"))
        return false;
    }
    return checkInitialRebuild();
  }
  bool measure(const std::string &forceImage, const std::string &retriesImage,
               TowersTiming &timing) {
    if (!loadForce(forceImage, retriesImage))
      return false;
    capturing = true;
    if (!f.check(f.api.CaptureBegin(f.handle), "begin trial graph"))
      return false;
    auto mark = [&](int i) {
      return f.check(f.api.Mark(f.handle, i), "record trial boundary");
    };
    if (!mark(0))
      return false;
    for (int i = 0; i < f.iterations; ++i)
      if (!rebuild() || !mark(2 * i + 1) || !pair() || !mark(2 * i + 2))
        return false;
    if (!f.check(f.api.CaptureEnd(f.handle, &graph), "end trial graph"))
      return false;
    capturing = false;
    if (!f.check(f.api.Instantiate(f.handle, graph, &exec),
                 "instantiate trial graph") ||
        !f.check(f.api.Replay(f.handle, exec), "warm trial graph") ||
        !f.check(f.api.Replay(f.handle, exec), "launch trial graph") ||
        !f.check(f.api.Synchronize(f.handle, 0), "wait for trial"))
      return false;
    int fatal = 0;
    if (!f.check(f.api.Read(f.handle, &fatal, f.state, 4),
                 "read trial certificate"))
      return false;
    if (fatal) {
      f.error =
          "trial failed force certification, status " + std::to_string(fatal);
      return false;
    }
    for (int i = 0; i < 2 * f.iterations; ++i) {
      float ms;
      if (!f.check(f.api.Elapsed(f.handle, i, i + 1, &ms),
                   "read trial interval"))
        return false;
      (i % 2 ? timing.pairUs : timing.rebuildUs) +=
          ms * (1000.0f / f.iterations);
    }
    if (!retriesImage.empty()) {
      std::vector<int64_t> counts(size_t(f.cells) * split);
      size_t bytes = counts.size() * sizeof(int64_t);
      if (!f.check(f.api.Clear(f.handle, f.retries, bytes),
                   "clear retry counts") ||
          !rebuild() || !pair(true) ||
          !f.check(f.api.Synchronize(f.handle, 0), "wait for retry count") ||
          !f.check(f.api.Read(f.handle, counts.data(), f.retries, bytes),
                   "read stripe retries"))
        return false;
      for (auto count : counts)
        timing.stripeRetries += count;
    }
    return true;
  }
};
} // namespace

llvm::Expected<TrialFrame>
createTowersTrial(int device, const driver::System &system,
                  kernels::TowersLayout layout, const TowersBuffers &buffers,
                  llvm::ArrayRef<int32_t> order) {
  auto *api = towersRuntime();
  if (!api)
    return llvm::createStringError(
        "towers_shape: missing CUDA graph trial entry points");
  TrialFrame f(new TowersTrial{
      device, layout.atoms, layout.cells(),
      system.topology ? int(system.topology->exclusions.size()) : 0, layout,
      *api});
  int32_t stage;
  int32_t result = api->Open(device, 2 * f->iterations + 1, &f->handle, &stage);
  const char *operation = "create trial boundary";
  if (stage == MDRT_TRIAL_RETAIN)
    operation = "retain trial context";
  else if (stage == MDRT_TRIAL_ENTER)
    operation = "enter trial context";
  if (!f->check(result, operation) || !f->setup(system, buffers, order))
    return llvm::createStringError("towers_shape: %s", f->error.c_str());
  return f;
}

llvm::Expected<TowersPopulation>
readTowersPopulation(TowersTrial &f, const std::string &rebuildImage) {
  if (!f.loadRebuild(rebuildImage))
    return llvm::createStringError("towers_shape: %s", f.error.c_str());
  Sample sample{f};
  if (!sample.checkInitialRebuild())
    return llvm::createStringError("towers_shape: %s", f.error.c_str());
  // Field zero is the owner's own cell. Packing clears the insertion counts
  // and publishes the full population in the second word of each span.
  std::vector<int> counts(f.cells);
  if (!f.check(f.api.ReadStrided(f.handle, counts.data(), f.spans + sizeof(int),
                                 2 * sizeof(int) * f.layout.stencilFields(),
                                 sizeof(int), f.cells),
               "read setup cell populations"))
    return llvm::createStringError("towers_shape: %s", f.error.c_str());
  int64_t total = 0;
  for (int count : counts)
    total += count;
  if (total != f.atoms)
    return llvm::createStringError("towers_shape: incomplete setup population");
  return TowersPopulation{*std::max_element(counts.begin(), counts.end()),
                          double(total) / f.cells};
}

llvm::Error setTowersTrialRebuild(TowersTrial &f,
                                  const std::string &rebuildImage) {
  if (!f.loadRebuild(rebuildImage))
    return llvm::createStringError("towers_shape: %s", f.error.c_str());
  return llvm::Error::success();
}

llvm::Expected<TowersTiming>
measureTowersTrial(TowersTrial &f, const std::string &forceImage,
                   const std::string &retriesImage,
                   const driver::TowersShape &shape, bool pressure) {
  Sample sample{f};
  sample.pressure = pressure;
  sample.threads = shape.threads;
  sample.shared = 8 * shape.records;
  sample.split = shape.split;
  TowersTiming us;
  if (!sample.measure(forceImage, retriesImage, us))
    return llvm::createStringError("towers_shape: %s", f.error.c_str());
  return us;
}

void DropTowersTrial::operator()(TowersTrial *f) const {
  if (f->rebuildModule && f->handle)
    f->api.Unload(f->handle, f->rebuildModule);
  if (f->handle)
    f->api.Close(f->handle);
  delete f;
}

} // namespace mdir::compiler
#endif
