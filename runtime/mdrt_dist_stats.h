#ifndef MDRT_DIST_STATS_H
#define MDRT_DIST_STATS_H
#include <stdint.h>

// The compiled step and its host runtime share these event codes.
enum DistPhase { DistPairs = 1, DistOther, DistCopy, DistSum, DistReduce,
                 DistMigration, DistWait, DistList, DistPack, DistIntra, DistInter,
                 DistIntegrate, DistOutput, DistState, DistHaloBuild, DistIntraHalo, DistInterHalo, DistPhaseCount, DistStep };

#ifdef __cplusplus
extern "C" {
#endif
extern int mdrtBufferTracing;
void mdrtBufferTraceBegin(int rank, int64_t firstStep, const uint64_t *pin, int trial);
void mdrtBufferTraceCountBuild(void);
void mdrtBufferTrace(const char *event, int role, uint64_t bytes, uint64_t offset,
                     uint64_t arena, uint64_t capacity, const char *site);
#ifdef __cplusplus
}
#endif

// Opaque device storage freed with the halo that fixes its row identities.
struct DistDeviceMatrix {
  void *data;
  void (*release)(void *);
};

struct DistObserver {
  void *context;
  void (*domain)(void *, int64_t, int64_t, int64_t, const double *, const double *);
  void (*migration)(void *, int64_t, int64_t);
  void (*transfer)(void *, int64_t, int64_t, int64_t, int reverse);
  void (*phase)(void *, int64_t);
};
#endif
