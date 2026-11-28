// Optional execution provenance, independent of the compiled schedule (D168).
#include "Manifest.h"
#include "BuildInfo.h"
#include "llvm/Config/llvm-config.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/DynamicLibrary.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/SHA256.h"
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <ctime>
#include <fstream>
#include <filesystem>
#include <limits>
#include <set>

using namespace mdir;
using namespace mdir::tool;
using llvm::StringRef;
using llvm::json::Object;
using llvm::json::Value;

// Match the units of allocateMatrix/mdrtMatrixGrow and the MATRIX row
// metadata, and the alignment of transportAllocate's arena slices.
static uint64_t distributedBufferGranule(int role) {
  if (role == MdirMatrixEntries || role == MdirMatrixRows)
    return sizeof(int32_t);
  if (role >= MdirHaloPlans && role <= MdirTransportScratch)
    return 256;
  return 1;
}

DistributedBufferProjection
mdir::tool::projectDistributedBuffer(int role, uint64_t peak,
                                    llvm::ArrayRef<std::pair<int64_t, uint64_t>> samples,
                                    int64_t steps) {
  for (const auto &[step, bytes] : samples)
    peak = std::max(peak, bytes);

  // Keep startup demand in the peak floor and fit only the active tail.
  auto tail = samples.drop_front(samples.size() / 2);
  size_t n = 0;
  long double meanStep = 0, meanBytes = 0;
  for (const auto &[step, bytes] : tail) {
    if (!bytes)
      continue;
    ++n;
    meanStep += step;
    meanBytes += bytes;
  }
  long double slope = 0, spread = 0, bytes = peak;
  if (n) {
    meanStep /= n;
    meanBytes /= n;
    long double covariance = 0, variance = 0;
    for (const auto &[step, demand] : tail) {
      if (!demand)
        continue;
      long double delta = step - meanStep;
      covariance += delta * (demand - meanBytes);
      variance += delta * delta;
    }
    if (variance > 0)
      slope = std::max(0.0L, covariance / variance);
    long double low = std::numeric_limits<long double>::infinity();
    long double high = -low;
    for (const auto &[step, demand] : tail) {
      if (!demand)
        continue;
      long double residual = demand - slope * step;
      low = std::min(low, residual);
      high = std::max(high, residual);
    }
    spread = high - low;
    bytes = std::max(bytes, slope * steps + high + spread);
  }
  uint64_t granule = distributedBufferGranule(role);
  // Saturate projections too large for a pin record so admission can
  // reject them before converting to serialized integer byte counts.
  uint64_t limit = uint64_t(INT64_MAX) / granule;
  long double blocks = std::ceil(bytes / granule);
  uint64_t pin = (blocks >= static_cast<long double>(limit) ? limit
                    : static_cast<uint64_t>(blocks)) * granule;
  return {peak, pin, static_cast<double>(slope), static_cast<double>(spread), n};
}

uint64_t mdir::tool::productionBufferPin(int role, const MdirBufferPlacement &placement,
                                        uint64_t trialPin, uint64_t productionProjection) {
  uint64_t granule = distributedBufferGranule(role);
  uint64_t limit = uint64_t(INT64_MAX) / granule * granule;
  uint64_t highwater = std::min(placement.highwater, limit);
  uint64_t blockHeadroom = placement.multi ? std::min(placement.largest, limit - highwater) : 0;
  uint64_t bytes = std::min(std::max({highwater + blockHeadroom, trialPin, productionProjection}),
                            limit);
  return (bytes + granule - 1) / granule * granule;
}

// A continued manifest can have several invocations. Pin the latest start,
// retaining its measurements as a TOML comment beside the runnable value.
llvm::Expected<std::string> mdir::tool::getExecutionPins(StringRef path) {
  std::ifstream file(path.str());
  if (!file) return llvm::createStringError("cannot open manifest '%s'", path.str().c_str());
  std::optional<Object> choices, productionBuffers;
  std::optional<int64_t> invocation;
  std::string line;
  while (std::getline(file, line)) {
    auto record = llvm::json::parse(line);
    if (!record) return record.takeError();
    auto *event = record->getAsObject();
    if (!event) return llvm::createStringError("expected a manifest event");
    if (event->getString("event") == "start") {
      choices.reset();
      productionBuffers.reset();
      invocation = event->getInteger("invocation");
      if (auto *resolved = event->getObject("resolved_choices")) choices = *resolved;
    } else if (event->getString("event") == "end" &&
               event->getString("status") == "completed" &&
               event->getInteger("invocation") == invocation) {
      if (auto *resolved = event->getObject("resolved_choices"))
        if (auto *buffers = resolved->getObject("distributed_buffers");
            buffers && buffers->get("production"))
          productionBuffers = *buffers;
    }
  }
  if (file.bad()) return llvm::createStringError("cannot read manifest");
  auto *step = choices ? choices->getObject("step_graph") : nullptr;
  auto mode = step ? step->getString("value") : std::nullopt;
  if (mode != "GRAPH" && mode != "LAUNCH")
    return llvm::createStringError("latest manifest start has no resolved step_graph");
  std::string text;
  llvm::raw_string_ostream os(text);
  os << "[execution]\n# step_graph " << Value(Object(*step))
     << "\nstep_graph = \"" << *mode << "\"\n";
  if (auto *shape = choices->getObject("towers_shape")) {
    os << "neighbor_structure = \"TOWERS\"\ntowers_shape = { ";
    for (StringRef key : {"threads", "blocks_per_sm", "panel", "stripe", "records", "split"}) {
      auto value = shape->getInteger(key);
      if (!value || *value < 1) return llvm::createStringError("incomplete TOWERS launch shape");
      os << key << " = " << *value << ", ";
    }
    if (auto pack = shape->getString("pack")) {
      if (pack != "COMPACT" && pack != "WIDE" && pack != "AUTO")
        return llvm::createStringError("invalid TOWERS pack");
      os << "pack = \"" << *pack << "\", ";
    }
    auto height = shape->getString("cell_height");
    if (height != "FULL" && height != "HALF")
      return llvm::createStringError("incomplete TOWERS cell height");
    os << "cell_height = \"" << *height << "\" }\n";
  }
  if (auto *list = choices->getObject("pairlist_distance")) {
    auto reach = list->getNumber("value_angstrom");
    if (!reach || !std::isfinite(*reach) || *reach <= 0)
      return llvm::createStringError("invalid resolved pair-list distance");
    os << "\n[energy]\npairlist_distance = " << Value(*reach) << '\n';
  }
  if (const auto *buffers = productionBuffers ? &*productionBuffers
                                               : choices->getObject("distributed_buffers")) {
    const auto *trial = buffers->getArray("trial_bytes_by_rank");
    const auto *ranks = productionBuffers ? buffers->getArray("production")
                                          : trial ? trial : buffers->getArray("bytes_by_rank");
    if (buffers->get("trial_bytes_by_rank") &&
        (!trial || !ranks || trial->size() != ranks->size()))
      return llvm::createStringError("incomplete distributed trial buffer sizes");
    if (!ranks || ranks->empty() || !choices->getObject("pairlist_distance"))
      return llvm::createStringError("incomplete distributed buffer pin");
    auto steps = buffers->getInteger("qualified_steps");
    if ((productionBuffers || buffers->get("qualified_steps")) && (!steps || *steps < 1))
      return llvm::createStringError("invalid distributed buffer qualification");
    const auto *samples = buffers->getArray("production_samples");
    if (buffers->get("production_samples") && (!samples || samples->size() != ranks->size()))
      return llvm::createStringError("incomplete distributed production buffer samples");
    os << "\n[distribute]\nbuffer_bytes = [\n";
    for (size_t rank = 0; rank < ranks->size(); ++rank) {
      auto *sizes = (*ranks)[rank].getAsObject();
      const auto *projection = trial ? (*trial)[rank].getAsObject() : nullptr;
      const auto *rankSamples = samples ? (*samples)[rank].getAsObject() : nullptr;
      if (samples && (!rankSamples || rankSamples->size() != MdirDistributedBuffers))
        return llvm::createStringError("incomplete distributed production buffer samples");
      if (trial && (!projection || projection->size() != MdirDistributedBuffers))
        return llvm::createStringError("incomplete distributed trial buffer sizes");
      if (!sizes || sizes->size() != MdirDistributedBuffers)
        return llvm::createStringError("incomplete distributed rank buffer sizes");
      os << "  { ";
      const char *separator = "";
      for (int slot = 0; slot < MdirDistributedBuffers; ++slot) {
        auto name = mdirDistributedBufferName(slot);
        auto bytes = sizes->getInteger(name);
        if (productionBuffers) {
          const auto *stats = sizes->getObject(name);
          auto highwater = stats ? stats->getInteger("highwater") : std::nullopt;
          auto largest = stats ? stats->getInteger("largest") : std::nullopt;
          auto multi = stats ? stats->getBoolean("multi") : std::nullopt;
          auto floor = projection ? projection->getInteger(name) : std::optional<int64_t>(0);
          if (!highwater || !largest || !multi || !floor || *floor < 0 ||
              *largest < 0 || *highwater < *largest)
            return llvm::createStringError("invalid distributed production buffer placement");
          MdirBufferPlacement placement{uint64_t(*highwater), uint64_t(*largest), *multi};
          uint64_t productionProjection = 0;
          if (rankSamples) {
            const auto *entries = rankSamples->getArray(name);
            if (!entries)
              return llvm::createStringError("missing distributed production buffer series");
            std::vector<std::pair<int64_t, uint64_t>> series;
            series.reserve(entries->size());
            int64_t previous = 0;
            for (const auto &entry : *entries) {
              const auto *pair = entry.getAsArray();
              if (!pair || pair->size() != 2)
                return llvm::createStringError("invalid distributed production buffer sample");
              auto at = (*pair)[0].getAsInteger();
              auto demand = (*pair)[1].getAsInteger();
              if (!at || *at <= previous || *at > *steps ||
                  !demand || *demand < 0 || *demand > *highwater)
                return llvm::createStringError("invalid distributed production buffer sample");
              series.emplace_back(*at, *demand);
              previous = *at;
            }
            productionProjection = projectDistributedBuffer(slot, *highwater, series, *steps).pin;
          }
          bytes = static_cast<int64_t>(productionBufferPin(slot, placement, *floor,
                                                           productionProjection));
        }
        if (!bytes || *bytes < 0)
          return llvm::createStringError("invalid distributed buffer size");
        os << separator << name << " = " << *bytes;
        separator = ", ";
      }
      os << " },\n";
    }
    os << "]\n";
    if (steps)
      os << "buffer_qualified_steps = " << *steps << '\n';
  }
  return text;
}

llvm::json::Object mdir::tool::getManifestBuild() {
  Value dirty = StringRef(MDIR_GIT_DIRTY) == "unknown"
                    ? Value(nullptr) : Value(StringRef(MDIR_GIT_DIRTY) == "yes");
  return Object{{"version", MDIR_VERSION}, {"git_commit", MDIR_GIT_COMMIT},
                {"dirty", std::move(dirty)}, {"llvm_version", LLVM_VERSION_STRING},
                {"mlir_version", LLVM_VERSION_STRING},
                {"cuda_toolkit_version", MDIR_CUDA_VERSION}};
}

std::string mdir::tool::getBuildVersion() {
  std::string version = std::string(MDIR_VERSION) + " (" + MDIR_GIT_COMMIT;
  if (StringRef(MDIR_GIT_DIRTY) == "yes")
    version += ", with changes";
  return version + ")";
}

std::string mdir::tool::hashInput(StringRef data) {
  return llvm::toHex(llvm::SHA256::hash(llvm::arrayRefFromStringRef(data)), true);
}

InputPaths mdir::tool::getManifestInputs(StringRef controlFile,
                                        const driver::Control &c,
                                        const driver::System &s) {
  InputPaths inputs = {{"control", controlFile.str()}, {"coordinates", c.pdbFile},
      {"amber_topology", c.prmtopFile}, {"amber_coordinates", c.amberCoordinateFile},
      {"gromacs_topology", c.gromacsTopologyFile},
      {"gromacs_coordinates", c.gromacsCoordinateFile},
      {"charmm_structure", c.charmmStructureFile},
      {"charmm_coordinates", c.charmmCoordinateFile}, {"checkpoint", c.restartInput}};
  for (const auto &path : c.charmmParameterFiles)
    inputs.push_back({"charmm_parameters", path});
  for (const auto &function : c.functions)
    if (!function.valuesFile.empty())
      inputs.push_back({"tabulated_function", function.valuesFile});
  if (s.topology)
    for (const auto &path : s.topology->sourceFiles)
      inputs.push_back({"gromacs_topology", path});
  return inputs;
}

static std::string absolutePath(StringRef path) {
  // real_path cannot resolve a dangling final symlink. Follow its target
  // first, even when the output that it will name has not been created.
  std::filesystem::path candidate(path.str());
  for (unsigned links = 0; links != 40; ++links) {
    std::error_code error;
    auto target = std::filesystem::read_symlink(candidate, error);
    if (error)
      break;
    candidate = target.is_absolute() ? target : candidate.parent_path() / target;
  }
  std::string spelling = candidate.string();
  path = spelling;
  llvm::SmallString<256> result;
  if (!llvm::sys::fs::real_path(path, result))
    return result.str().str();
  result = path;
  llvm::sys::fs::make_absolute(result);
  // Outputs need not exist yet. Resolve their containing directory so
  // two spellings through a directory symlink cannot overwrite one file.
  llvm::SmallString<256> parent;
  if (!llvm::sys::fs::real_path(llvm::sys::path::parent_path(result), parent)) {
    llvm::sys::path::append(parent, llvm::sys::path::filename(result));
    return parent.str().str();
  }
  llvm::sys::path::remove_dots(result, true);
  return result.str().str();
}

static bool sameFile(StringRef a, StringRef b) {
  return absolutePath(a) == absolutePath(b) || llvm::sys::fs::equivalent(a, b);
}

llvm::Error mdir::tool::checkManifestPath(StringRef path,
                                          const InputPaths &inputs,
                                          llvm::ArrayRef<std::string> outputs) {
  if (path.empty())
    return llvm::Error::success();
  if (llvm::sys::fs::is_directory(path))
    return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                   "manifest '%s' is a directory", path.str().c_str());
  for (const auto &[role, input] : inputs)
    if (!input.empty() && sameFile(path, input))
      return llvm::createStringError(llvm::inconvertibleErrorCode(),
          "manifest '%s' names an input of the run, '%s'", path.str().c_str(), input.c_str());
  for (const auto &output : outputs)
    if (!output.empty() && sameFile(path, output))
      return llvm::createStringError(llvm::inconvertibleErrorCode(),
          "manifest '%s' names another output of the run, '%s'",
          path.str().c_str(), output.c_str());
  return llvm::Error::success();
}

llvm::Error mdir::tool::checkTabulatedInputs(
    const InputPaths &inputs, llvm::ArrayRef<std::string> outputs) {
  for (const auto &[role, input] : inputs) {
    if (role != "tabulated_function")
      continue;
    for (const std::string &output : outputs)
      if (!output.empty() && sameFile(output, input))
        return llvm::createStringError(llvm::inconvertibleErrorCode(),
            "output '%s' names '%s', a tabulated input of the run",
            output.c_str(), input.c_str());
  }
  return llvm::Error::success();
}

llvm::Expected<llvm::json::Array>
mdir::tool::hashManifestInputs(const InputPaths &inputs) {
  llvm::json::Array result;
  std::set<std::string> seen;
  for (const auto &[role, path] : inputs) {
    if (path.empty())
      continue;
    std::string absolute = absolutePath(path);
    if (!seen.insert(absolute).second)
      continue;
    auto buffer = llvm::MemoryBuffer::getFile(path, false, false);
    if (!buffer)
      return llvm::createStringError(buffer.getError(), "cannot hash input '%s'", path.c_str());
    StringRef data = (*buffer)->getBuffer();
    result.push_back(Object{{"role", role}, {"path", absolute},
        {"bytes", static_cast<int64_t>(data.size())}, {"sha256", hashInput(data)}});
  }
  return result;
}

llvm::Expected<Value> mdir::tool::getManifestDevice(driver::Target target) {
  if (target == driver::Target::CPU)
    return Value(nullptr);
  // The JIT has loaded the kernels and made the runtime's selected context
  // current. Query that context, respecting both device-selection variables.
  auto library = llvm::sys::DynamicLibrary::getPermanentLibrary("libcuda.so.1");
  if (!library.isValid())
    return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                   "cannot open the CUDA driver for the manifest");
  auto version = reinterpret_cast<int (*)(int *)>(
      library.getAddressOfSymbol("cuDriverGetVersion"));
  auto capability = reinterpret_cast<int (*)(int *, int *, int)>(
      library.getAddressOfSymbol("cuDeviceComputeCapability"));
  auto current = reinterpret_cast<int (*)(int *)>(
      library.getAddressOfSymbol("cuCtxGetDevice"));
  auto name = reinterpret_cast<int (*)(char *, int, int)>(
      library.getAddressOfSymbol("cuDeviceGetName"));
  struct UUID { unsigned char bytes[16]; };
  auto uuid = reinterpret_cast<int (*)(UUID *, int)>(
      library.getAddressOfSymbol("cuDeviceGetUuid"));
  int device = -1, driverVersion = 0, major = 0, minor = 0;
  char deviceName[256] = {};
  UUID id{};
  if (!current || !name || !uuid || !version || !capability || current(&device) ||
      version(&driverVersion) || capability(&major, &minor, device) ||
      name(deviceName, sizeof(deviceName), device) || uuid(&id, device))
    return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                   "cannot query the CUDA device for the manifest");
  // MDIR uses the driver API and does not require libcudart. Report a
  // runtime API version only if a runtime has actually been loaded.
  auto runtimeVersion = reinterpret_cast<int (*)(int *)>(
      llvm::sys::DynamicLibrary::SearchForAddressOfSymbol("cudaRuntimeGetVersion"));
  int runtime = 0;
  Value runtimeAPI = runtimeVersion && runtimeVersion(&runtime) == 0
                         ? Value(runtime) : Value(nullptr);
  return Value(Object{{"api", "driver"}, {"driver_api_version", driverVersion},
      {"runtime_api_version", std::move(runtimeAPI)},
      {"compute_capability", llvm::json::Array{major, minor}},
      {"visible_index", device}, {"name", std::string(deviceName)},
      {"uuid_hex", llvm::toHex(llvm::ArrayRef<uint8_t>(id.bytes, 16), true)}});
}

static std::string timestamp() {
  std::time_t now = std::time(nullptr);
  std::tm utc{};
  gmtime_r(&now, &utc);
  char text[32];
  std::strftime(text, sizeof(text), "%Y-%m-%dT%H:%M:%SZ", &utc);
  return text;
}

Manifest::~Manifest() {
  if (file)
    std::fclose(file);
}

llvm::Error Manifest::write(Object event) {
  event["schema_version"] = 1;
  event["invocation"] = invocation;
  event["timestamp_utc"] = timestamp();
  std::string line = llvm::formatv("{0}\n", Value(std::move(event))).str();
  if (std::fwrite(line.data(), 1, line.size(), file) != line.size() ||
      std::fflush(file) != 0)
    return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                   "cannot write manifest '%s'", path.c_str());
  return llvm::Error::success();
}

llvm::Error Manifest::open(const std::string &given, bool append) {
  path = given;
  if (append && llvm::sys::fs::exists(path)) {
    std::ifstream previous(path);
    if (!previous)
      return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                     "cannot read manifest '%s'", path.c_str());
    int64_t last = 0;
    bool ended = false;
    for (std::string line; std::getline(previous, line);) {
      auto json = llvm::json::parse(line);
      const Object *record = json ? json->getAsObject() : nullptr;
      int64_t number = record ? record->getInteger("invocation").value_or(0) : 0;
      auto event = record ? record->getString("event") : std::nullopt;
      bool refused = event && *event == "refused" && record->getString("reason");
      bool start = event && *event == "start";
      bool end = event && *event == "end";
      bool valid = record && record->getInteger("schema_version") == 1 && number > 0 &&
          record->getString("timestamp_utc") &&
          (((start || refused) && number == last + 1) ||
           (event && *event == "domain_setup" && last > 0 && number == last && !ended && record->getArray("domains")) ||
           (end && last > 0 && number == last && !ended));
      if (end && record) {
        auto status = record->getString("status");
        valid &= status && (*status == "completed" || *status == "stopped" || *status == "refused");
      }
      if (!json)
        llvm::consumeError(json.takeError());
      // A partial last line is kept for diagnosis, never silently repaired.
      if (!valid || previous.eof() || number == std::numeric_limits<int64_t>::max())
        return llvm::createStringError(llvm::inconvertibleErrorCode(),
            "manifest '%s' has malformed or unsupported history; use a new manifest path",
            path.c_str());
      last = number;
      ended = end || refused;
    }
    if (previous.bad())
      return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                     "cannot read manifest '%s'", path.c_str());
    invocation = last + 1;
  }
  file = std::fopen(path.c_str(), append ? "a" : "w");
  if (!file)
    return llvm::createStringError(llvm::inconvertibleErrorCode(),
                                   "cannot open manifest '%s'", path.c_str());
  return llvm::Error::success();
}

llvm::Error Manifest::start(const std::string &given, bool append, Object metadata) {
  if (auto e = open(given, append)) return e;
  began = std::chrono::steady_clock::now();
  metadata["event"] = "start";
  return write(std::move(metadata));
}

llvm::Error Manifest::refuse(const std::string &given, llvm::StringRef reason) {
  if (auto e = open(given, true)) return e;
  return write(Object{{"event", "refused"}, {"reason", reason}});
}

llvm::Error Manifest::domainSetup(llvm::json::Array domains) {
  if (!file) return llvm::Error::success();
  return write(Object{{"event", "domain_setup"}, {"domains", std::move(domains)}});
}

llvm::Error Manifest::finish(StringRef status, int64_t step, StringRef reason,
                             Object resolvedChoices) {
  if (!file)
    return llvm::Error::success();
  double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
  Object event{{"event", "end"}, {"status", status}, {"step", step},
               {"reason", reason}, {"elapsed_seconds", elapsed}};
  if (!resolvedChoices.empty())
    event["resolved_choices"] = std::move(resolvedChoices);
  return write(std::move(event));
}
