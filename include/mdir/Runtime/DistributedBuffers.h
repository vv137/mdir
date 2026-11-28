#ifndef MDIR_RUNTIME_DISTRIBUTEDBUFFERS_H
#define MDIR_RUNTIME_DISTRIBUTEDBUFFERS_H

#include <stdint.h>

enum MdirDistributedBuffer {
  MdirMatrixEntries,
  MdirMatrixRows,
  MdirImageSlots,
  MdirTupleIncidence,
  MdirDeviceScratch,
  MdirHaloPlans,
  MdirHaloImageSlots,
  MdirHaloExchange,
  MdirHaloPairIds,
  MdirTuplePlans,
  MdirTupleImports,
  MdirTransportScratch,
  MdirPME,
  MdirDistributedBuffers
};

struct MdirBufferPlacement {
  uint64_t highwater, largest, multi;
};

static inline void mdirNoteBufferPlacement(struct MdirBufferPlacement *placement,
                                           uint64_t end, uint64_t extent, int multi) {
  if (end > placement->highwater) placement->highwater = end;
  if (extent > placement->largest) placement->largest = extent;
  if (multi) placement->multi = 1;
}

static inline const char *mdirDistributedBufferName(int slot) {
  static const char *const names[] = {
    "matrix_entries", "matrix_rows", "image_slots", "tuple_incidence",
    "device_scratch", "halo_plans", "halo_image_slots", "halo_exchange", "halo_pair_ids", "tuple_plans",
    "tuple_imports", "transport_scratch", "pme"
  };
  return names[slot];
}

#endif
