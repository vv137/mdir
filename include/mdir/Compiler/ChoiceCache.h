// The one cache of the automatic choices that a run measures
// (D[choice-planner-record], #1146).
//
// Every choice that a timed trial makes (the skins of D281, the launch of
// TOWERS of D474) keeps it in the directory `choices/` of the compile
// cache, one JSON file a key, under the bound and the eviction of the
// compile cache and off with it (docs/compile-cache.md, docs/driver.md).
#ifndef MDIR_COMPILER_CHOICECACHE_H
#define MDIR_COMPILER_CHOICECACHE_H

#include "mdir/Compiler/CompileCache.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/JSON.h"
#include <array>
#include <cstdint>
#include <optional>
#include <string>

namespace mdir {
namespace compiler {

/// The device that a choice was measured on: its model as the driver names
/// it, the count of its multiprocessors, and the version of the driver.
/// The card itself (its UUID) is not part of it, so that another card of
/// the same model takes the choice (D474).
struct ChoiceDevice {
  std::string model;
  int multiprocessors = 0;
  int driver = 0;
  /// The device that a GPU run takes (the one MDRT_DEVICE names, else the
  /// first), from the driver; empty fields where the driver cannot tell.
  static ChoiceDevice getCurrent();
};

/// What a choice depends on. The text of the key holds every field, so
/// that a key never takes the choice of another.
struct ChoiceKey {
  /// The dimension (`skins`, `towers_shape`) and the format of its value.
  std::string dimension;
  int64_t format = 1;
  /// The build: getSkinSalt or getCacheSalt, as the dimension keyed it
  /// before (D401, D474).
  std::string salt;
  ChoiceDevice device;
  /// The fingerprint of what is compiled and measured.
  std::string program;
  int64_t particles = 0;
  /// The grid of the dimension: the cells of TOWERS; zeros for none.
  std::array<int64_t, 3> grid = {0, 0, 0};
  /// The rest of what the dimension depends on, one item a line.
  std::string detail;

  std::string getText() const;
  /// The fields of the key, for the entry and the record.
  llvm::json::Object getFields() const;
};

/// What a lookup found.
struct ChoiceLookup {
  /// An entry was taken: `value` and `record` hold it.
  bool found = false;
  /// Why the entry for the key was refused, or empty.
  std::string refused;
  /// The file of the entry, read or refused; empty if the cache is off.
  std::string entry;
  llvm::json::Object value, record;
};

/// The cache of one dimension.
class ChoiceCache {
public:
  /// The cache of `dimension` in the compile cache of the environment
  /// (CompileCacheConfig::fromEnvironment), off where that is off; `on`
  /// false turns it off as well, with `why`.
  static ChoiceCache open(llvm::StringRef dimension, bool on = true,
                          llvm::StringRef why = {});

  bool isOn() const { return config && config->opened; }
  /// Why the cache is off, or empty.
  const std::string &getOffReason() const { return off; }

  /// The entry for `key`. An entry is taken whole or refused: one that is
  /// not JSON, not an object, of another format or dimension, of another
  /// key, without its value and record, or that `check` refuses (it
  /// returns the reason, or an empty string to accept) is refused, and the
  /// dimension measures as with no entry. A hit marks the entry as used.
  ChoiceLookup
  lookup(const ChoiceKey &key,
         llvm::function_ref<std::string(const llvm::json::Object &value,
                                        const llvm::json::Object &record)>
             check = nullptr) const;

  /// Stores `value` and `record` for `key`; `entry` takes the file. The
  /// bytes count toward the bound of the compile cache.
  llvm::Error store(const ChoiceKey &key, llvm::json::Object value,
                    llvm::json::Object record,
                    std::string *entry = nullptr) const;

  /// The file of the entry for `key`, whether or not it exists; empty if
  /// the cache is off.
  std::string getEntryPath(const ChoiceKey &key) const;

  /// The format of an entry, whatever its dimension.
  static constexpr int64_t entryFormat = 1;

private:
  std::string dimension, off;
  std::optional<CompileCacheConfig> config;
};

} // namespace compiler
} // namespace mdir

#endif
