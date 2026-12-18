#include "mdir/Compiler/TowersShape.h"
#include "TowersCell.h"
#include "TowersHeight.h"
#include "TowersRuntime.h"
#include "TowersSpecialization.h"
#include "TowersTrial.h"
#include "TowersTrialRecord.h"
#include "mdir/Compiler/Compile.h"
#include "mdir/Compiler/CompileCache.h"
#include "mdir/Driver/UnitOrder.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>
#include <numeric>
#include <random>
#include <set>

using namespace mdir::driver;
using llvm::json::Object;
using llvm::json::Value;
namespace {
llvm::Error refusal(llvm::StringRef reason) {
  return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                 "towers_shape: %s", reason.str().c_str());
}
struct Limits {
  bool supportsMma;
  std::string uuid;
  std::string name;
  int driver;
  int multiprocessors;
  int device, blockBytes, smBytes, reserved, threads, smThreads, blocks;
};
#if MDIR_HAS_CUDA
// The results of the driver API that mdrtTrialDevice passes on, from cuInit
// or cuDeviceGet: CUDA_ERROR_NO_DEVICE (cuInit) and CUDA_ERROR_INVALID_DEVICE
// (cuDeviceGet, for an ordinal past the visible devices). Any other result
// is one of cuInit.
constexpr int32_t cudaNoDevice = 100, cudaInvalidDevice = 101;
#endif
// What the CUDA runtime of the TOWERS setup is (`cuda_runtime` of
// `device_unavailable`): only an unavailable one makes `mdir check` warn.
enum class CudaRuntime { Loaded, Unavailable, NoDriver, NotBuilt };
// No limits when no device can be asked; `absent` then says why: the CUDA
// runtime that could not be loaded, the driver that is not installed, or
// the device that could not be had (#1157). Setup refuses with that
// reason; preflight reports it.
llvm::Expected<std::optional<Limits>>
deviceLimits(bool requireMma, std::optional<int64_t> ordinal,
             std::string &absent, CudaRuntime &runtime) {
#if MDIR_HAS_CUDA
  const auto *api = mdir::compiler::towersRuntime();
  runtime = api ? CudaRuntime::Loaded
                : mdir::compiler::towersRuntimeNoDriver()
                      ? CudaRuntime::NoDriver
                      : CudaRuntime::Unavailable;
  if (runtime == CudaRuntime::NoDriver)
    absent = "no CUDA driver is installed (" +
             mdir::compiler::towersRuntimeError() + ")";
  else if (!api)
    absent = "the CUDA runtime is unavailable (" +
             mdir::compiler::towersRuntimeError() + ")";
  if (api) {
    int32_t device;
    const char *environment = std::getenv("MDRT_DEVICE");
    int64_t selected = ordinal.value_or(environment ? std::atoi(environment) : 0);
    bool inRange = selected >= 0 && selected <= INT32_MAX;
    int32_t status =
        inRange ? api->Device(static_cast<int32_t>(selected), &device) : -1;
    if (!inRange)
      absent = "the CUDA device ordinal " + std::to_string(selected) +
               " is out of range";
    else if (status == cudaNoDevice)
      absent = "no CUDA device is visible";
    else if (status == cudaInvalidDevice)
      absent = "CUDA device " + std::to_string(selected) +
               " is not available (CUDA error " + std::to_string(status) + ")";
    else if (status)
      absent = "the CUDA driver could not be initialized (CUDA error " +
               std::to_string(status) + ")";
    if (status == 0) {
      int major, minor;
      if (api->Attribute(device, MDRT_TRIAL_COMPUTE_CAPABILITY_MAJOR, &major) ||
          api->Attribute(device, MDRT_TRIAL_COMPUTE_CAPABILITY_MINOR, &minor))
        return refusal("could not query CUDA compute capability");
      Limits l{};
      l.supportsMma = major > 7 || (major == 7 && minor >= 5);
      if (requireMma && !l.supportsMma)
        return refusal("screen MMA requires mma.sync m16n8k8 f16 (sm_75 or newer)");
      for (auto [field, key] :
           {std::pair{&l.blockBytes, MDRT_TRIAL_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN},
            {&l.smBytes, MDRT_TRIAL_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR},
            {&l.reserved, MDRT_TRIAL_RESERVED_SHARED_MEMORY_PER_BLOCK},
            {&l.threads, MDRT_TRIAL_MAX_THREADS_PER_BLOCK},
            {&l.smThreads, MDRT_TRIAL_MAX_THREADS_PER_MULTIPROCESSOR},
            {&l.blocks, MDRT_TRIAL_MAX_BLOCKS_PER_MULTIPROCESSOR},
            {&l.multiprocessors, MDRT_TRIAL_MULTIPROCESSOR_COUNT}}) {
        if (api->Attribute(device, key, field))
          return refusal("could not query CUDA launch limits");
      }
      char uuid[16];
      char name[256] = {};
      if (api->Identity(device, uuid, &l.driver) ||
          api->Name(device, name, sizeof(name)))
        return refusal("could not query CUDA device identity");
      l.uuid = llvm::toHex(llvm::StringRef(uuid, sizeof(uuid)),
                           /*LowerCase=*/true);
      l.name = name;
      l.device = device;
      return l;
    }
  }
#else
  runtime = CudaRuntime::NotBuilt;
  absent = "MDIR was built without CUDA";
#endif
  return std::nullopt;
}

#if MDIR_HAS_CUDA
llvm::Error occupancyRefusal(int registers, int blocks, int64_t resident) {
  return llvm::createStringError(
      llvm::inconvertibleErrorCode(),
      "towers_shape: compiled pair uses %d registers per thread and admits "
      "%d resident blocks, below blocks_per_sm=%lld",
      registers, blocks, static_cast<long long>(resident));
}
llvm::Expected<Object> checkRegisters(int device, const TowersShape &shape,
                                      const std::string &image, bool pressure,
                                      bool require = true) {
  const auto *api = mdir::compiler::towersRuntime();
  if (!api)
    return refusal("missing CUDA function for compiled register check");
  void *trial;
  int32_t stage;
  if (api->Open(device, 0, &trial, &stage)) {
    if (stage == MDRT_TRIAL_RETAIN)
      return refusal("could not retain device context for register check");
    return refusal("could not enter device context for register check");
  }
  auto drop = llvm::scope_exit([&] { api->Close(trial); });
  void *module = nullptr;
  auto cleanup = llvm::scope_exit([&] {
    if (module)
      api->Unload(trial, module);
  });
  if (api->Load(trial, image.data(), &module, &stage)) {
    if (stage == MDRT_TRIAL_ENTER)
      return refusal("could not enter device context for register check");
    return refusal("could not load compiled pair specialization");
  }
  void *pair;
  int registers, blocks;
  if (api->Function(trial, module,
                    pressure ? "towers_force_virial" : "towers_force", -1,
                    &pair) ||
      api->FunctionAttribute(trial, pair, MDRT_TRIAL_NUM_REGS, &registers) ||
      api->SetDynamicShared(trial, pair, 8 * shape.records) ||
      api->Occupancy(trial, pair, shape.threads, 8 * shape.records, &blocks))
    return refusal(
        "could not query compiled pair register count and occupancy");
  if (require && blocks < shape.blocksPerSM)
    return occupancyRefusal(registers, blocks, shape.blocksPerSM);
  return Object{{"registers_per_thread", registers},
                {"resident_blocks", blocks}};
}
#endif

using Cell = std::array<int, 3>;
struct FrameSpans {
  int64_t column = 1, plate = 1;
  int capacity = 32, cells = 1;
  int startMaximum = 0;
  double startMean = 0;
};

llvm::Expected<FrameSpans> measureSpans(const System &system, double cutoff,
                                        int reach, bool reserve) {
  mdir::compiler::TowersCell geometry(system);
  FrameSpans maximum;
  Cell dims;
  for (int i = 0; i < 3; ++i) {
    double n = geometry.bins(i, reach, cutoff, reserve);
    if (!(n >= (i == 2 ? 2 * reach + 1 : 3) && n < INT32_MAX / 4))
      return refusal("cell height is unsupported for this box and cutoff");
    dims[i] = int(n);
  }
  // Only centers whose column or plate touches an occupied cell affect either
  // maximum.
  std::map<Cell, std::array<int64_t, 2>> spans;
  std::map<Cell, int> counts;
  for (size_t i = 0; i < system.getNumParticles(); ++i) {
    Cell cell;
    auto point = geometry.coordinates(&system.positions[3 * i]);
    for (int a = 0; a < 3; ++a) {
      double length = geometry.triclinic ? 1 : system.box[a];
      double x = std::fmod(point[a], length);
      if (x < 0)
        x += length;
      cell[a] = std::min(dims[a] - 1, int(x / (length / dims[a])));
    }
    maximum.startMaximum = std::max(maximum.startMaximum, ++counts[cell]);
  }
  for (const auto &[cell, count] : counts) {
    auto add = [&](int x, int y, int z, int plane) {
      Cell owner{(cell[0] + dims[0] + x) % dims[0],
                 (cell[1] + dims[1] + y) % dims[1],
                 (cell[2] + dims[2] + z) % dims[2]};
      spans[owner][plane] += count;
    };
    for (int z = -reach; z <= reach; ++z)
      add(0, 0, z, 0);
    for (Cell offset : {Cell{0, 0, 0}, Cell{1, 0, 0}, Cell{1, 1, 0},
                        Cell{0, 1, 0}, Cell{-1, 1, 0}})
      add(offset[0], offset[1], 0, 1);
  }
  for (const auto &entry : spans) {
    maximum.column = std::max(maximum.column, entry.second[0]);
    maximum.plate = std::max(maximum.plate, entry.second[1]);
  }
  maximum.startMean =
      counts.empty() ? 0 : double(system.getNumParticles()) / counts.size();
  maximum.capacity = mdir::compiler::towersCellCapacity(maximum.startMaximum,
                                                    maximum.startMean);
  // Slot offsets, including the growth pool, are signed 32-bit indices.
  int64_t limit =
      (INT32_MAX - int64_t(system.getNumParticles())) / maximum.capacity;
  for (int bins : dims) {
    if (maximum.cells > limit / bins) {
      maximum.cells = 0;
      break;
    }
    maximum.cells *= bins;
  }
  return maximum;
}

llvm::Expected<TowersShape>
derive(const TowersShape &given, const System &system, int reach,
       const FrameSpans &maximum, const Limits &limits, bool halfStripe = false,
       bool halfRecords = false) {
  TowersShape s = given;
  if (s.threads == 0)
    s.threads = 512;
  if (s.blocksPerSM == 0)
    s.blocksPerSM = 2;
  if (s.split == 0)
    s.split = 1;
  s.cellHeight = reach == 2 ? "HALF" : "FULL";
  if (s.threads > limits.threads ||
      s.threads * s.blocksPerSM > limits.smThreads ||
      s.blocksPerSM > std::min(4, limits.blocks))
    return refusal(
        "thread count or resident blocks exceeds the block or SM launch limit");
  if (!s.panel || !s.stripe) {
    auto roundWarp = [](int64_t n) { return (n + 31) / 32 * 32; };
    if (!s.panel)
      s.panel = std::min({roundWarp((maximum.column + s.split - 1) / s.split),
                          int64_t(512), 2 * s.threads});
    if (!s.stripe)
      s.stripe = std::min(roundWarp(maximum.plate), s.threads);
    if (!given.stripe && halfStripe)
      s.stripe = roundWarp((s.stripe + 1) / 2);
  }
  if (s.panel > 2 * s.threads || s.stripe > s.threads)
    return refusal("panel or stripe exceeds the supported worker spans");
  auto tableTypes = system.topology
                        ? system.topology->getNumTypes()
                        : (system.types.empty()
                               ? 0
                               : size_t(*std::max_element(system.types.begin(),
                                                          system.types.end())) +
                                     1);
  int64_t table = tableTypes <= 32 ? int64_t(8 * tableTypes * tableTypes) : 0;
  auto fixed = [&]() {
    int64_t tile = 48 * (s.panel + s.stripe) + 16;
    return tile + (tile + table <= 48 * 1024 ? table : 0);
  };
  auto available = [&]() {
    return std::min<int64_t>(limits.smBytes / s.blocksPerSM,
                             limits.blockBytes) -
           limits.reserved - fixed();
  };
  auto minimum = [&]() {
    return 8 * (given.records ? given.records : s.panel / 32);
  };
  while (!given.panel && s.panel > 32 && fixed() > 48 * 1024)
    s.panel -= 32;
  while (!given.stripe && s.stripe > 32 &&
         (s.stripe * s.panel >= (1 << 18) || fixed() > 48 * 1024 ||
          available() < minimum()))
    s.stripe -= 32;
  if (s.stripe * s.panel >= (1 << 18))
    return refusal("panel times stripe exceeds the record prefix");
  if (!s.records)
    s.records = std::min((available() - 128) / 8,
                         s.stripe * (s.panel / 32) / (halfRecords ? 2 : 1));
  int64_t bytes =
      fixed() + 8 * std::max(s.panel / 32, s.records) + limits.reserved;
  if (fixed() > 48 * 1024 || bytes > limits.blockBytes)
    return refusal("shared memory per block exceeds the tile or device limit");
  if (bytes * s.blocksPerSM > limits.smBytes)
    return refusal(
        "shared memory per SM cannot hold the requested resident blocks");
  if (s.records < s.panel / 32 || s.records > s.stripe * (s.panel / 32))
    return refusal("record capacity is outside the panel and stripe limits");
  return s;
}

// Enumerate at one already resolved height. A supplied field stays fixed
// throughout, including partial pins. Resource rounding can make distinct
// proposals coincide, especially on small frames.
std::vector<TowersShape> launchCandidates(const TowersShape &given,
                                          const System &system, int reach,
                                          const FrameSpans &maximum,
                                          const Limits &limits) {
  std::vector<TowersShape> candidates;
  std::set<std::array<int64_t, 6>> seen;
  for (int64_t threads : {128, 256, 512})
    for (int64_t residency : {1, 2})
      for (int64_t split : {1, 2}) {
        TowersShape proposal = given;
        if (!proposal.threads)
          proposal.threads = threads;
        if (!proposal.blocksPerSM)
          proposal.blocksPerSM = residency;
        if (!proposal.split)
          proposal.split = split;
        for (bool halfStripe : {false, true})
          for (bool halfRecords : {false, true}) {
            auto shape = derive(proposal, system, reach, maximum, limits,
                                halfStripe, halfRecords);
            if (!shape) {
              llvm::consumeError(shape.takeError());
              continue;
            }
            if (seen.insert({shape->threads, shape->blocksPerSM, shape->split,
                             shape->panel, shape->stripe, shape->records})
                    .second)
              candidates.push_back(*shape);
          }
      }
  return candidates;
}

Object fields(const TowersShape &s, bool provenance) {
  Object result;
  for (auto [key, field] : {std::pair{"threads", s.threads},
                            {"blocks_per_sm", s.blocksPerSM},
                            {"stripe", s.stripe},
                            {"panel", s.panel},
                            {"records", s.records},
                            {"split", s.split}})
    result[key] = provenance ? Value(field ? "control" : "AUTO")
                  : field    ? Value(field)
                             : Value("AUTO");
  result["pack"] = provenance ? Value(s.pack.empty() ? "AUTO" : "control")
                              : Value(s.pack.empty() ? "AUTO" : s.pack);
  result["screen"] = provenance ? Value(s.screen == "AUTO" ? "AUTO" : "control")
                                : Value(s.screen);
  result["pair_roles"] =
      provenance ? Value(s.pairRoles == "AUTO" ? "AUTO" : "control")
                 : Value(s.pairRoles);
  result["cell_height"] =
      provenance ? Value(s.cellHeight.empty() ? "AUTO" : "control")
                 : Value(s.cellHeight.empty() ? "AUTO" : s.cellHeight);
  return result;
}
#if MDIR_HAS_CUDA
std::string resolvePack(const TowersShape &given, mdir::compiler::TowersPopulation pop,
                        Object &report) {
  report["population_source"] = "device spans";
  report["maximum_population"] = pop.maximum;
  report["mean_population"] = pop.mean;
  report["pack_rule"] = "AUTO selects WIDE when maximum_population > 128";
  if (!given.pack.empty())
    return given.pack;
  return pop.maximum > 128 ? "WIDE" : "COMPACT";
}
llvm::Expected<TowersShape>
timeCandidates(const Control &control, const System &system,
               const Limits &limits, const mdir::kernels::TowersLayout &layout,
               const mdir::compiler::TowersSpecialization &spec,
               bool timedVirial,
               std::vector<TowersShape> &candidates, Object &report,
               bool useCache, std::string *winnerImage,
               Object *cacheRecord) {
  using namespace mdir;
  using namespace mdir::compiler;
  auto start = std::chrono::steady_clock::now();
  if (candidates.empty())
    return refusal("no launch satisfies the supplied pins and device limits");
  auto parameters = spec.bindInputs();
  if (!parameters)
    return parameters.takeError();
  bool initialWide = control.towersShape.pack == "WIDE";
  auto rebuildImage = spec.compileRebuild(initialWide);
  if (!rebuildImage)
    return rebuildImage.takeError();
  double cutoff = control.cutoffDistance * units::length;
  // The trial takes the particles in the order of the run (D483).
  auto frame = createTowersTrial(
      limits.device, system, layout, *parameters,
      driver::getFixedUnitOrder(control, system.topology.get()));
  if (!frame)
    return frame.takeError();
  auto population = readTowersPopulation(**frame, *rebuildImage);
  if (!population)
    return population.takeError();
  auto pack = resolvePack(control.towersShape, *population, report);
  for (auto &candidate : candidates)
    candidate.pack = pack;
  if (candidates.size() == 1) {
    report["selection"] = "single candidate";
    report["winner"] = fields(candidates.front(), false);
    report["cells"] = llvm::json::Array{Object{
        {"shape", fields(candidates.front(), false)}, {"median_us", nullptr}}};
    report["margin_us"] = nullptr;
    report["below_noise"] = nullptr;
    report["trial_cost_ms"] = 0.0;
    return candidates.front();
  }
  // Key on the device model, SM count, driver version, pair specialization
  // fingerprint (which includes the 3D grid, cell height, and cell capacity),
  // cutoff, and feasible proposals—omitting per-card UUID and exact box/tilt
  // bits so other cards of the same model and NPT continuations on the same
  // grid reuse the winning launch (D474).
  auto doubleTripleBits = [](const double (&v)[3]) {
    llvm::json::Array out;
    for (double x : v)
      out.push_back(
          llvm::formatv("{0}", llvm::format_hex(llvm::bit_cast<uint64_t>(x), 18))
              .str());
    return out;
  };
  auto doubleTripleJson = [](const double (&v)[3]) {
    return llvm::json::Array{v[0], v[1], v[2]};
  };
  auto arrayMatches = [](const llvm::json::Array *saved,
                         const llvm::json::Array &current) {
    if (!saved || saved->size() != current.size())
      return false;
    for (size_t i = 0; i < current.size(); ++i)
      if ((*saved)[i] != current[i])
        return false;
    return true;
  };
  TowersShapeCacheKeyInputs keyInputs;
  keyInputs.cacheSalt = compiler::getCacheSalt();
  keyInputs.deviceName = limits.name;
  keyInputs.multiprocessors = limits.multiprocessors;
  keyInputs.driverVersion = limits.driver;
  keyInputs.specFingerprint = spec.fingerprint();
  keyInputs.cutoff = cutoff;
  keyInputs.particles = int64_t(system.getNumParticles());
  keyInputs.grid = {layout.nx, layout.ny, layout.nz};
  keyInputs.candidates.reserve(candidates.size());
  for (const auto &s : candidates)
    keyInputs.candidates.push_back(
        llvm::formatv("{0}", Value(fields(s, false))).str());
  ChoiceKey key = buildTowersShapeChoiceKey(keyInputs);
  llvm::json::Array currentBoxBits = doubleTripleBits(system.box);
  llvm::json::Array currentTiltBits = doubleTripleBits(system.tilt);
  // The one cache of the measured choices (D[choice-planner-record]).
  ChoiceCache cache =
      ChoiceCache::open("towers_shape", useCache, "cache=False");
  // The status of the cache goes into the report, which the log prints;
  // the entry, a path of this machine, and the reasons go into the record
  // of the choice alone (`cacheRecord`, resolved_choices.towers_shape).
  auto setCache = [&](Object record) {
    report["cache"] = *record.getString("status");
    if (cacheRecord)
      *cacheRecord = std::move(record);
  };
  std::string refused;
  {
    ChoiceLookup hit = cache.lookup(
        key, [&](const Object &value, const Object &) -> std::string {
          auto index = value.getInteger("winner_index");
          if (!index || *index < 0 || size_t(*index) >= candidates.size())
            return "its winner is not among the candidates";
          if (!value.getArray("cells"))
            return "it lacks the timed cells";
          return "";
        });
    if (!cache.isOn())
      setCache(Object{{"status", "off"}, {"reason", cache.getOffReason()}});
    if (!hit.found && !hit.refused.empty()) {
      refused = hit.refused;
      Object record{{"status", "refused"}, {"refused", refused}};
      if (!hit.entry.empty())
        record["entry"] = hit.entry;
      setCache(std::move(record));
    }
    if (hit.found) {
      Object saved = std::move(hit.value);
      int64_t index = *saved.getInteger("winner_index");
      double cost = saved.getNumber("trial_cost_ms").value_or(0);
      std::optional<Object> source;
      if (const auto *savedSource = hit.record.getObject("cache_source")) {
        Object info = *savedSource;
        bool sameDevice =
            savedSource->getString("device_uuid_hex").value_or("") ==
            limits.uuid;
        bool sameBox =
            arrayMatches(hit.record.getArray("cache_source_box_bits"),
                         currentBoxBits) &&
            arrayMatches(hit.record.getArray("cache_source_tilt_bits"),
                         currentTiltBits);
        info["same_device"] = sameDevice;
        info["same_box"] = sameBox;
        source = std::move(info);
      }
      for (auto &kv : saved)
        report[kv.first] = std::move(kv.second);
      report["selection"] = "grid cache";
      report["recorded_trial_cost_ms"] = cost;
      report["trial_cost_ms"] = 0.0;
      setCache(Object{{"status", "hit"}, {"entry", hit.entry}});
      if (source)
        report["cache_source"] = std::move(*source);
      return candidates[index];
    }
  }

  if ((pack == "WIDE") != initialWide) {
    auto resolvedRebuild = spec.compileRebuild(pack == "WIDE");
    if (!resolvedRebuild)
      return resolvedRebuild.takeError();
    if (auto err = setTowersTrialRebuild(**frame, *resolvedRebuild))
      return std::move(err);
  }
  auto compiled = spec.compileForces(candidates, /*includeRetries=*/true);
  if (!compiled)
    return compiled.takeError();

  struct Candidate {
    unsigned index;
    TowersCandidateImages images;
    TowersTiming initial;
    std::array<TowersTiming, 5> repeat{};
  };
  std::vector<Candidate> trials;
  std::string firstRefusal;
  auto measure = [&](const Candidate &c, TowersTiming &us) -> llvm::Error {
    auto result = measureTowersTrial(**frame, c.images.force, c.images.retries,
                                     candidates[c.index], timedVirial);
    if (!result)
      return result.takeError();
    us = *result;
    return llvm::Error::success();
  };
  for (auto [idx, s] : llvm::enumerate(candidates)) {
    auto registers = checkRegisters(limits.device, s, (*compiled)[idx].force,
                                    timedVirial, false);
    if (!registers)
      return registers.takeError();
    int blocks = registers->getInteger("resident_blocks").value();
    if (blocks < s.blocksPerSM) {
      if (firstRefusal.empty())
        firstRefusal = llvm::toString(occupancyRefusal(
            registers->getInteger("registers_per_thread").value(), blocks,
            s.blocksPerSM));
      continue;
    }
    Candidate trial{unsigned(idx), std::move((*compiled)[idx]), {}};
    if (auto err = measure(trial, trial.initial))
      return std::move(err);
    trials.push_back(std::move(trial));
  }
  if (trials.empty())
    return llvm::createStringError("%s", firstRefusal.c_str());
  auto measurement = [&](const TowersTiming &t, const TowersShape &shape,
                         llvm::StringRef totalKey) {
    Object record{{"shape", fields(shape, false)},
                  {"pair_us", t.pairUs},
                  {"rebuild_us", t.rebuildUs},
                  {"stripe_retries", t.stripeRetries}};
    record[totalKey] = t.total();
    return record;
  };
  int64_t timed = trials.size();
  std::map<int, Object> splits;
  for (auto &trial : trials) {
    const auto &shape = candidates[trial.index];
    auto &group = splits[shape.split];
    if (!group.getArray("candidates"))
      group["candidates"] = llvm::json::Array{};
    group.getArray("candidates")
        ->push_back(measurement(trial.initial, shape, "initial_us"));
  }
  std::stable_sort(trials.begin(), trials.end(),
                   [](const auto &a, const auto &b) {
                     return a.initial.total() < b.initial.total();
                   });
  // Report a repeated measurement for each feasible split. If the five
  // fastest all share a split, retain the fastest launch of the other split.
  size_t keep = std::min<size_t>(5, trials.size());
  auto split = [&](const Candidate &c) { return candidates[c.index].split; };
  if (splits.size() == 2 &&
      llvm::all_of(llvm::ArrayRef(trials).take_front(keep),
                   [&](const Candidate &c) {
                     return split(c) == split(trials.front());
                   })) {
    auto other = llvm::find_if(trials, [&](const Candidate &c) {
      return split(c) != split(trials.front());
    });
    std::iter_swap(trials.begin() + keep, other);
    ++keep;
  }
  trials.resize(keep);
  std::vector<unsigned> order(trials.size());
  std::iota(order.begin(), order.end(), 0);
  std::mt19937 shuffle(0);
  for (unsigned rep = 0; rep < 5; ++rep) {
    std::shuffle(order.begin(), order.end(), shuffle);
    for (unsigned i : order)
      if (auto err = measure(trials[i], trials[i].repeat[rep]))
        return std::move(err);
  }
  llvm::json::Array finalists;
  std::map<int, const Candidate *> winners;
  for (auto &c : trials) {
    llvm::stable_sort(c.repeat,
                      [](auto &a, auto &b) { return a.total() < b.total(); });
    const auto &shape = candidates[c.index];
    finalists.push_back(measurement(c.repeat[2], shape, "median_us"));
    auto &best = winners[shape.split];
    if (!best || c.repeat[2].total() < best->repeat[2].total())
      best = &c;
  }
  llvm::json::Array records;
  std::vector<std::array<double, 5>> times;
  std::vector<unsigned> indices;
  for (auto [split, best] : winners) {
    auto &group = splits.at(split);
    for (auto &kv :
         measurement(best->repeat[2], candidates[best->index], "median_us"))
      group[kv.first] = std::move(kv.second);
    records.push_back(std::move(group));
    auto &totals = times.emplace_back();
    llvm::transform(best->repeat, totals.begin(),
                    [](auto &sample) { return sample.total(); });
    indices.push_back(best->index);
  }
  Object summary = towersTrialRecord(std::move(records), std::move(times));
  unsigned best = indices[*summary.getInteger("winner_cell")];
  summary["winner_index"] = int64_t(best);
  summary["finalists"] = std::move(finalists);
  summary["timed_candidates"] = timed;
  summary["trial_cost_ms"] = std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - start)
                                 .count();
  if (cache.isOn()) {
    Object record{
        {"cache_source",
         Object{{"device_name", limits.name},
                {"device_uuid_hex", limits.uuid},
                {"driver_version", limits.driver},
                {"box_nm", doubleTripleJson(system.box)},
                {"tilt_nm", doubleTripleJson(system.tilt)}}},
        {"cache_source_box_bits", std::move(currentBoxBits)},
        {"cache_source_tilt_bits", std::move(currentTiltBits)}};
    std::string entry;
    if (auto err =
            cache.store(key, Object(summary), std::move(record), &entry)) {
      std::string error = llvm::toString(std::move(err));
      report["cache_error"] = error;
      // A refused entry that could not be replaced stays refused.
      if (refused.empty())
        setCache(Object{{"status", "miss"}, {"reason", error}});
    } else {
      // Stored, and if an entry was refused first, the reason as well.
      Object stored{{"status", "stored"}, {"entry", entry}};
      if (!refused.empty())
        stored["refused"] = refused;
      setCache(std::move(stored));
    }
  }
  for (auto &kv : summary)
    report[kv.first] = std::move(kv.second);
  report["selection"] = "setup trial";
  if (winnerImage) {
    for (auto &c : trials) {
      if (c.index == best) {
        *winnerImage = std::move(c.images.force);
        break;
      }
    }
  }
  return candidates[best];
}
#endif
} // namespace

mdir::compiler::ChoiceKey mdir::compiler::buildTowersShapeChoiceKey(
    const TowersShapeCacheKeyInputs &inputs) {
  ChoiceKey key;
  key.dimension = "towers_shape";
  // The format of the timing and of its entry (D474).
  key.format = 4;
  key.salt = inputs.cacheSalt;
  key.device = {inputs.deviceName, inputs.multiprocessors,
                inputs.driverVersion};
  key.program = "spec " + inputs.specFingerprint;
  key.particles = inputs.particles;
  key.grid = inputs.grid;
  llvm::raw_string_ostream os(key.detail);
  os << "towers-moving-split-timing-v4\ncutoff "
     << llvm::format_hex(llvm::bit_cast<uint64_t>(inputs.cutoff), 18) << "\n";
  for (const auto &candidate : inputs.candidates)
    os << candidate << "\n";
  return key;
}

std::string mdir::compiler::buildTowersShapeCacheKey(
    const TowersShapeCacheKeyInputs &inputs) {
  return buildTowersShapeChoiceKey(inputs).getText();
}

llvm::Expected<Object>
mdir::compiler::checkTowersShape(const Control &control, const System &system,
                             bool setup, llvm::StringRef checkpointHeight,
                             TowersSetup *resolved, bool cache,
                             std::optional<int64_t> device,
                             Object *cacheRecord) {
  if (!control.periodic)
    return refusal("cell height requires a periodic box");
  TowersCell geometry(system);
  std::string absent;
  CudaRuntime runtime = CudaRuntime::Loaded;
  auto limits = deviceLimits(control.towersShape.screen == "MMA", device,
                             absent, runtime);
  if (!limits)
    return limits.takeError();
  auto given = control.towersShape;
  Object result{{"requested", control.towersShapeTable
                                  ? Value(fields(given, false))
                                  : Value("AUTO")},
                {"source", fields(given, true)}};
  if (*limits) {
    if (given.screen == "AUTO") {
      given.screen = (**limits).supportsMma ? "MMA" : "SCALAR";
      result["screen_reason"] = (**limits).supportsMma
                                    ? "device supports m16n8k8"
                                    : "device lacks m16n8k8";
    } else {
      result["screen_reason"] = "control";
    }
  }
  if (!checkpointHeight.empty()) {
    if (checkpointHeight != "FULL" && checkpointHeight != "HALF")
      return refusal("checkpoint tower height must be FULL or HALF");
    given.cellHeight = checkpointHeight.str();
    (*result.getObject("source"))["cell_height"] = "checkpoint";
  }
  double cutoff = control.cutoffDistance * units::length;
  int reach = given.cellHeight == "HALF" ? 2 : 1;
  if (given.cellHeight.empty()) {
    reach = selectTowersReach(geometry.heights.data(), cutoff,
                              system.getNumParticles());
  }
  auto choices = towersCells(geometry.heights.data(), cutoff,
                             reach == 1 ? "FULL" : "HALF", given.split);
  llvm::json::Array planned;
  for (auto cell : choices)
    planned.push_back(Object{{"cell_height", cell.reach == 1 ? "FULL" : "HALF"},
                             {"split", cell.split}});
  result["candidate_cells"] = std::move(planned);
  if (choices.empty())
    return refusal("cell height is unsupported for this box and cutoff");
  bool adaptiveGrid = control.barostat &&
                      geometry.adaptiveGrid(reach, cutoff, system.getNumParticles());
  bool reserve = control.barostat && !adaptiveGrid;
  std::array<int, 3> dims;
  llvm::json::Array gridBins;
  for (int axis = 0; axis < 3; ++axis) {
    dims[axis] = int(geometry.bins(axis, reach, cutoff, reserve));
    gridBins.push_back(dims[axis]);
  }
  result["grid_bins"] = std::move(gridBins);
  result["adaptive_grid"] = adaptiveGrid;
  if (!*limits) {
    if (setup)
      return refusal("launch resources need a CUDA device: " + absent);
    TowersShape partial = given;
    partial.cellHeight = reach == 1 ? "FULL" : "HALF";
    result["effective"] = fields(partial, false);
    result["register_check"] = "register check runs at setup";
    const char *cudaRuntime[] = {"loaded", "unavailable", "no driver",
                                 "not built"};
    result["device_unavailable"] =
        Object{{"cuda_runtime", cudaRuntime[int(runtime)]}, {"reason", absent}};
    return result;
  }
  auto maximum = measureSpans(system, cutoff, reach, reserve);
  if (!maximum)
    return maximum.takeError();
  if (!maximum->cells)
    return refusal("tower grid exceeds the signed 32-bit slot range");
  result["start_maximum_population"] = maximum->startMaximum;
  result["start_mean_population"] = maximum->startMean;
  result["cell_capacity"] = maximum->capacity;
  result["capacity_rule"] =
      "multiple of 8 at least start_mean_population + 2 sqrt(start_mean_population), start_maximum_population and 32";
  auto candidates = launchCandidates(given, system, reach, *maximum, **limits);
  llvm::json::Array proposals;
  for (const auto &candidate : candidates)
    proposals.push_back(fields(candidate, false));
  result["launch_candidates"] = std::move(proposals);
  auto shape = derive(given, system, reach, *maximum, **limits);
  if (!shape && !candidates.empty()) {
    llvm::consumeError(shape.takeError());
    shape = candidates.front();
  }
  if (!shape)
    return shape.takeError();
#if MDIR_HAS_CUDA
  llvm::SmallString<256> deviceLibrary(getCudaToolkitRoot());
  llvm::sys::path::append(deviceLibrary, "nvvm", "libdevice",
                          "libdevice.10.bc");
  if (!setup && !llvm::sys::fs::exists(deviceLibrary)) {
    result["effective"] = fields(*shape, false);
    result["register_check"] = "register check runs at setup";
    return result;
  }
  kernels::TowersLayout layout{
      int(system.getNumParticles()), dims[0], dims[1], dims[2], reach,
      maximum->capacity, false, true, geometry.triclinic, true};
  if (adaptiveGrid)
    layout.adaptiveCutoff = cutoff;
  std::string rebuildOnly;
  bool timedVirial = false;
  auto spec = prepareTowersSpecialization(control, system, layout,
                                          (*limits)->device,
                                          setup ? &rebuildOnly : nullptr,
                                          cache, &timedVirial);
  if (!spec)
    return spec.takeError();
  // The screen's roles (D480), resolved before the trial
  // so that it times the kernels that the run takes.
  if (*spec) {
    bool on = false;
    auto roles = spec->resolvePairRoles(given.pairRoles, on);
    if (!roles)
      return roles.takeError();
    for (auto &candidate : candidates)
      candidate.pairRoles = on ? "ON" : "OFF";
    shape->pairRoles = on ? "ON" : "OFF";
#if MDIR_HAS_CUDA
    // The roles take shared memory of their own. A launch that was pinned
    // in full and fits without them keeps them off under AUTO, so that an
    // input that ran before still runs.
    if (on && given.pairRoles == "AUTO" && candidates.size() == 1) {
      auto images = spec->compileForces({*shape}, /*includeRetries=*/false);
      if (!images)
        return images.takeError();
      auto check = checkRegisters((*limits)->device, *shape,
                                  (*images)[0].force, timedVirial,
                                  /*require=*/false);
      if (!check)
        return check.takeError();
      if (check->getInteger("resident_blocks").value_or(0) <
          shape->blocksPerSM) {
        candidates[0].pairRoles = shape->pairRoles = "OFF";
        (*roles)["value"] = "OFF";
        (*roles)["reason"] =
            "the pinned launch does not keep its resident blocks with them";
      }
    }
#endif
    result["pair_roles_choice"] = std::move(*roles);
  } else {
    if (given.pairRoles == "ON")
      return refusal("pair_roles = \"ON\" needs a force-only pair region");
    shape->pairRoles = "OFF";
    result["pair_roles_choice"] =
        Object{{"requested", given.pairRoles},
               {"value", "OFF"},
               {"reason", "no force-only region"}};
  }
  if (!*spec) {
    if (setup) {
      auto frame = createTowersTrial(
          (*limits)->device, system, layout, {},
          driver::getFixedUnitOrder(control, system.topology.get()));
      if (!frame)
        return frame.takeError();
      auto population = readTowersPopulation(**frame, rebuildOnly);
      if (!population)
        return population.takeError();
      shape->pack = resolvePack(given, *population, result);
    }
    result["selection"] = "derived shape (no force-only region)";
    result["register_check"] = "no force-only region";
  } else {
    result["force_kernel"] =
        timedVirial ? "towers_force_virial" : "towers_force";
    std::string winnerImage;
    if (setup) {
      shape = timeCandidates(control, system, **limits, layout, *spec,
                             timedVirial, candidates, result, cache,
                             &winnerImage, cacheRecord);
      if (!shape)
        return shape.takeError();
    } else {
      result["selection"] =
          candidates.size() == 1 ? "single candidate" : "setup trial pending";
    }
    if (winnerImage.empty()) {
      auto images = spec->compileForces({*shape}, /*includeRetries=*/false);
      if (!images)
        return images.takeError();
      winnerImage = std::move((*images)[0].force);
    }
    auto compiled =
        checkRegisters((*limits)->device, *shape, winnerImage, timedVirial,
                       /*require=*/setup || candidates.size() <= 1);
    if (!compiled)
      return compiled.takeError();
    if (!setup && candidates.size() > 1 &&
        compiled->getInteger("resident_blocks").value() < shape->blocksPerSM) {
      // Preflight evaluates a provisional shape before setup times the
      // candidate set (#1078). When that provisional shape misses compiled
      // occupancy, accept if another candidate satisfies it, matching
      // timeCandidates()'s feasibility rule.
      int firstRegs = compiled->getInteger("registers_per_thread").value();
      int firstBlocks = compiled->getInteger("resident_blocks").value();
      auto sameLaunch = [](const TowersShape &a, const TowersShape &b) {
        return a.threads == b.threads && a.blocksPerSM == b.blocksPerSM &&
               a.split == b.split && a.panel == b.panel &&
               a.stripe == b.stripe && a.records == b.records;
      };
      auto tryCandidate =
          [&](const TowersShape &candidate,
              const std::string &image) -> llvm::Expected<bool> {
        auto check = checkRegisters((*limits)->device, candidate, image,
                                    timedVirial, /*require=*/false);
        if (!check)
          return check.takeError();
        if (check->getInteger("resident_blocks").value() >=
            candidate.blocksPerSM) {
          *shape = candidate;
          *compiled = std::move(*check);
          return true;
        }
        return false;
      };
      bool feasible = false;
      std::optional<size_t> probed;
      int targetBlocks = std::max(1, firstBlocks);
      for (int pass = 0; pass < 3 && !probed; ++pass) {
        for (size_t i = 0; i < candidates.size(); ++i) {
          const auto &c = candidates[i];
          if (sameLaunch(*shape, c) || c.blocksPerSM > targetBlocks)
            continue;
          if (pass == 0 &&
              (c.threads != shape->threads || c.split != shape->split))
            continue;
          if (pass == 1 && c.threads != shape->threads)
            continue;
          probed = i;
          break;
        }
      }
      if (probed) {
        auto images = spec->compileForces({candidates[*probed]},
                                          /*includeRetries=*/false);
        if (!images)
          return images.takeError();
        auto ok = tryCandidate(candidates[*probed], (*images)[0].force);
        if (!ok)
          return ok.takeError();
        feasible = *ok;
      }
      if (!feasible) {
        std::vector<TowersShape> remaining;
        for (size_t i = 0; i < candidates.size(); ++i) {
          if ((probed && i == *probed) || sameLaunch(*shape, candidates[i]))
            continue;
          remaining.push_back(candidates[i]);
        }
        if (!remaining.empty()) {
          auto images =
              spec->compileForces(remaining, /*includeRetries=*/false);
          if (!images)
            return images.takeError();
          for (size_t i = 0; i < remaining.size(); ++i) {
            auto ok = tryCandidate(remaining[i], (*images)[i].force);
            if (!ok)
              return ok.takeError();
            if (*ok) {
              feasible = true;
              break;
            }
          }
        }
      }
      if (!feasible)
        return occupancyRefusal(firstRegs, firstBlocks, shape->blocksPerSM);
    }
    result["register_check"] = std::move(*compiled);
    // Each kernel's own decision at the chosen launch (D480):
    // a requested "ON" refuses a kernel without the roles, and AUTO records
    // why that kernel keeps the screen of before.
    if (shape->pairRoles == "ON") {
      llvm::json::Array kernels = spec->pairRoleKernels(*shape);
      for (const llvm::json::Value &k : kernels) {
        const Object *entry = k.getAsObject();
        if (given.pairRoles == "ON" && entry->getString("value") != "ON")
          return refusal(("pair_roles = \"ON\", but the " +
                          entry->getString("kernel").value_or("").str() +
                          " kernel takes no roles: " +
                          entry->getString("reason").value_or("").str())
                             .c_str());
      }
      if (auto *choice = result.getObject("pair_roles_choice"))
        (*choice)["kernels"] = std::move(kernels);
    }
  }
  if (resolved) {
    resolved->launch = *shape;
    resolved->capacity = maximum->capacity;
    resolved->adaptiveGrid = adaptiveGrid;
    for (int a = 0; a < 3; ++a)
      resolved->bins[a] = dims[a];
  }
#endif
  result["effective"] = fields(*shape, false);
  return result;
}

void mdir::compiler::addSpansChoice(Object &choice, bool onDevice, bool trial) {
  // Whether the runtime records spans (D448): the value,
  // unless MDRT_SPANS says otherwise or a variable that observes each
  // launch turns them off. The record says which.
  auto value = choice.getString("value");
  bool on = onDevice && !trial && value && (*value == "SPANS" || *value == "GRAPH");
  if (onDevice && !trial) {
    const char *forced = std::getenv("MDRT_SPANS");
    if (forced && *forced) {
      on = std::strcmp(forced, "0") != 0;
      choice["spans_reason"] = std::string("MDRT_SPANS=") + forced;
    }
    for (const char *observer : {"MDRT_WAIT", "MDRT_PROFILE", "MDRT_TRACE"})
      if (on && std::getenv(observer)) {
        on = false;
        choice["spans_reason"] = std::string(observer) + " observes each launch";
      }
  }
  choice["spans"] = on;
}

void mdir::compiler::resolveAutoWithoutGraph(Object &choice,
                                         llvm::StringRef graphRefusal,
                                         llvm::StringRef spansRefusal) {
  // AUTO chooses between LAUNCH and GRAPH only where GRAPH can run. Where
  // it cannot, AUTO is the key not given: SPANS, the default, whose
  // results are bitwise those of LAUNCH (D448), or LAUNCH where SPANS is
  // refused too (D466).
  choice["graph_refusal"] = graphRefusal.str();
  if (spansRefusal.empty()) {
    choice["value"] = "SPANS";
    choice["reason"] =
        (graphRefusal + "; AUTO keeps the default, SPANS").str();
  } else {
    choice["value"] = "LAUNCH";
    choice["reason"] = (graphRefusal + "; " + spansRefusal).str();
  }
}

llvm::json::Object mdir::compiler::initialStepGraphChoice(llvm::StringRef request,
    llvm::StringRef refusal, size_t particles, bool given,
    llvm::StringRef spansRefusal) {
  Object choice{{"requested", request.str()}, {"value", request.str()},
                {"category", "setup trial"}, {"reason", "fixed choice"}};
  // SPANS, the default, records the work between host boundaries and
  // replays a sequence that repeats as a CUDA graph (D448).
  // Without the key it is a rule of the target; a given SPANS that the
  // target refuses is an error of the caller.
  if (request == "SPANS" && !given) {
    choice["category"] = "rule";
    choice["reason"] = spansRefusal.empty()
                           ? "the default on the GPU target"
                           : spansRefusal.str();
    if (!spansRefusal.empty())
      choice["value"] = "LAUNCH";
  }
  if (request != "AUTO")
    return choice;
  // Smallest measured LAUNCH winner in the six-input RTX 4090 comparison.
  constexpr size_t threshold = 408609;
  if (!refusal.empty()) {
    choice["category"] = "rule";
    resolveAutoWithoutGraph(choice, refusal, spansRefusal);
  } else if (particles >= threshold) {
    choice["value"] = "LAUNCH";
    choice["category"] = "rule";
    choice["reason"] = "particle count reaches the LAUNCH threshold";
    choice["inputs"] = Object{{"particles", particles}, {"threshold", threshold}};
  } else {
    choice["reason"] = "setup trial pending";
  }
  return choice;
}
