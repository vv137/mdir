//===- ChoiceCache.cpp - The one cache of the measured choices ------------===//
//
// D[choice-planner-record]: the entries of every dimension in `choices/` of
// the compile cache, one format, one reader that takes an entry whole or
// refuses it with its reason.
//
//===----------------------------------------------------------------------===//

#include "mdir/Compiler/ChoiceCache.h"
#include "llvm/Support/DynamicLibrary.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include <cstdlib>

using namespace mdir;
using namespace mdir::compiler;
using llvm::StringRef;
using llvm::json::Object;
using llvm::json::Value;

ChoiceDevice ChoiceDevice::getCurrent() {
  ChoiceDevice device;
  auto library = llvm::sys::DynamicLibrary::getPermanentLibrary("libcuda.so.1");
  if (!library.isValid())
    return device;
  auto init = reinterpret_cast<int (*)(unsigned)>(
      library.getAddressOfSymbol("cuInit"));
  auto get = reinterpret_cast<int (*)(int *, int)>(
      library.getAddressOfSymbol("cuDeviceGet"));
  auto name = reinterpret_cast<int (*)(char *, int, int)>(
      library.getAddressOfSymbol("cuDeviceGetName"));
  auto attribute = reinterpret_cast<int (*)(int *, int, int)>(
      library.getAddressOfSymbol("cuDeviceGetAttribute"));
  auto version = reinterpret_cast<int (*)(int *)>(
      library.getAddressOfSymbol("cuDriverGetVersion"));
  if (!init || !get || !name || init(0))
    return device;
  int ordinal = 0;
  if (const char *chosen = std::getenv("MDRT_DEVICE"); chosen && *chosen)
    ordinal = std::atoi(chosen);
  int handle = 0;
  char text[256] = {};
  if (get(&handle, ordinal) || name(text, sizeof(text), handle))
    return device;
  device.model = text;
  // CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT.
  constexpr int multiprocessorCount = 16;
  if (attribute)
    (void)attribute(&device.multiprocessors, multiprocessorCount, handle);
  if (version)
    (void)version(&device.driver);
  return device;
}

std::string ChoiceKey::getText() const {
  std::string text;
  llvm::raw_string_ostream os(text);
  os << "mdir choices " << ChoiceCache::entryFormat << "\n"
     << "dimension " << dimension << " " << format << "\n"
     << salt << (salt.empty() || StringRef(salt).ends_with("\n") ? "" : "\n")
     << "device " << Value(device.model) << " " << device.multiprocessors
     << " " << device.driver << "\n"
     << "program " << program << "\n"
     << "particles " << particles << "\n"
     << "grid " << grid[0] << " " << grid[1] << " " << grid[2] << "\n"
     << detail;
  return text;
}

Object ChoiceKey::getFields() const {
  return Object{{"dimension", dimension},
                {"format", format},
                {"device_model", device.model},
                {"multiprocessors", device.multiprocessors},
                {"driver", device.driver},
                {"program", program},
                {"particles", particles},
                {"grid", llvm::json::Array{grid[0], grid[1], grid[2]}}};
}

ChoiceCache ChoiceCache::open(StringRef dimension, bool on, StringRef why) {
  ChoiceCache cache;
  cache.dimension = dimension.str();
  if (!on) {
    cache.off = why.str();
    return cache;
  }
  CompileCacheLocation location = CompileCacheConfig::locate();
  cache.config = std::move(location.config);
  if (!cache.config || !cache.config->opened) {
    cache.config.reset();
    cache.off = location.reason.empty() ? "the compile cache is off"
                                        : "the compile cache is off: " +
                                              location.reason;
  }
  return cache;
}

static std::string getEntryName(const ChoiceKey &key) {
  return getCacheEntryName(key.getText(), ".json");
}

std::string ChoiceCache::getEntryPath(const ChoiceKey &key) const {
  if (!isOn())
    return "";
  llvm::SmallString<256> path(config->opened->getPath());
  llvm::sys::path::append(path, "choices", getEntryName(key));
  return std::string(path);
}

ChoiceLookup ChoiceCache::lookup(
    const ChoiceKey &key,
    llvm::function_ref<std::string(const Object &, const Object &)> check)
    const {
  ChoiceLookup result;
  if (!isOn())
    return result;
  std::string name = getEntryName(key);
  result.entry = getEntryPath(key);
  auto buffer = readPlainCacheEntry(*config->opened, "choices", name);
  if (!buffer)
    return result;
  auto refuse = [&](const llvm::Twine &why) {
    result.refused = why.str();
    return result;
  };
  auto parsed = llvm::json::parse(buffer->getBuffer());
  if (!parsed) {
    std::string why = llvm::toString(parsed.takeError());
    return refuse("it is not JSON (" + why + ")");
  }
  const Object *object = parsed->getAsObject();
  if (!object)
    return refuse("it is not a JSON object");
  std::optional<int64_t> format = object->getInteger("format");
  if (!format)
    return refuse("it names no format");
  if (*format != entryFormat)
    return refuse(llvm::formatv("its format is {0}, not {1}", *format,
                                entryFormat));
  if (object->getString("dimension") != StringRef(dimension))
    return refuse("it is of another dimension");
  auto text = object->getString("key");
  if (!text || *text != key.getText())
    return refuse("it holds another key");
  const Object *value = object->getObject("value");
  if (!value)
    return refuse("it lacks its value");
  const Object *record = object->getObject("record");
  if (!record)
    return refuse("it lacks its record");
  if (check)
    if (std::string why = check(*value, *record); !why.empty())
      return refuse(why);
  touchCacheEntry(*config->opened, "choices", name);
  result.found = true;
  result.value = *value;
  result.record = *record;
  return result;
}

llvm::Error ChoiceCache::store(const ChoiceKey &key, Object value,
                               Object record, std::string *entry) const {
  if (!isOn())
    return llvm::Error::success();
  Object object{{"format", entryFormat},
                {"dimension", dimension},
                {"key", key.getText()},
                {"key_fields", key.getFields()},
                {"value", std::move(value)},
                {"record", std::move(record)}};
  // Compact, so that the entry begins with kChoiceTag: the keys of an
  // object are written sorted, and `dimension` sorts first.
  std::string text = llvm::formatv("{0}", Value(std::move(object))).str();
  text += "\n";
  uint64_t bytes = 0;
  if (llvm::Error error = writePlainCacheEntry(
          *config->opened, "choices", getEntryName(key), text, &bytes))
    return error;
  noteCacheStores(*config->opened, bytes, config->maxBytes);
  if (entry)
    *entry = getEntryPath(key);
  return llvm::Error::success();
}
