#pragma once

#include "mdir/Conversion/TowersForce.h"
#include <cstddef>
#include <cstdint>

namespace mdir::compiler {
struct TowersTrialBufferSizes {
  // Reserve room for the full tensor, including for diagonal virial kernels.
  static constexpr size_t virial =
      kernels::towersVirialLimbs * 9 * sizeof(int64_t);

  explicit TowersTrialBufferSizes(const kernels::TowersLayout &g,
                                  int exclusions) {
    const size_t n = g.atoms, cells = g.cells(), slots = g.slots();
    positions = raw = 3 * n * sizeof(double);
    edgesBox = g.cellInputWords() * sizeof(double);
    box = g.boxSize() * sizeof(double);
    geometry = 3 * g.rawColumns() * sizeof(double);
    map = cells * g.stencilFields() * sizeof(int32_t);
    spans = 2 * map;
    counts = g.countWords() * sizeof(int32_t);
    keys = g.keyWords() * sizeof(int32_t);
    inverse = g.inverseWords() * sizeof(int32_t);
    charge = n * sizeof(float);
    types = n * sizeof(int32_t);
    local = 4 * n * sizeof(float);
    packed = 4 * slots * sizeof(float);
    packedTypes = ids = slots * sizeof(int32_t);
    rebuildStatus = arrivals = sizeof(int32_t);
    state = 2 * sizeof(int32_t);
    failed = sizeof(int64_t);
    words = low = high = 3 * n * sizeof(int64_t);
    bonds = size_t(exclusions) * 2 * sizeof(int32_t);
    exclusionIndex = n * kernels::TowersExclusionIndex::Columns * sizeof(int32_t);
    // One frame serves either split. The pressure-coupled finish publishes
    // integer force words.
    retries = 2 * cells * sizeof(int64_t);
    output = words;
  }

  size_t positions, edgesBox, raw, box, geometry, map, spans, counts, keys,
      inverse, charge, types, local, packed, packedTypes, ids, rebuildStatus,
      arrivals, state, failed, words, low, high, bonds, exclusionIndex, retries,
      output;
};
} // namespace mdir::compiler
