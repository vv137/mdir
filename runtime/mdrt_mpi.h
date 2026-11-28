#ifndef MDRT_MPI_H
#define MDRT_MPI_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Rank intervals are consecutive in the global domain order. */
int64_t mdrtMPIDomainBound(int64_t domains, int64_t end);
int mdrtMPIOwner(int64_t domains, int64_t domain);
void mdrtMPIPlaceDomains(const int64_t grid[3], const double edges[3]);
int mdrtMPINode(int peer);
void mdrtMPIStartNCCL(void);
uint64_t mdrtMPITrialMemoryAvailable(void);
void mdrtMPIBeginDistributedBuffers(const uint64_t *pin, int trial, int64_t firstStep);
void mdrtMPIReadDistributedBuffers(uint64_t *out);
/* Add this rank's transport interval maxima by role and reset the interval. */
void mdrtMPIReadBufferDemand(uint64_t *out);
struct MdirBufferPlacement;
void mdrtMPIBeginBufferProduction(void);
void mdrtMPIReadBufferProduction(struct MdirBufferPlacement *out);
void mdrtMPIFinish(void);
int mdrtMPIRank(void);
int mdrtMPISize(void);
void mdrtMPIRowsToRoot(double *values, int64_t count, int owner);
struct FaceExchange;
struct FaceExchange *mdrtMPIBeginFaces(int64_t count, int64_t *offsets);
int64_t *mdrtMPIFinishFaces(struct FaceExchange *, const int64_t *local,
                            int64_t *offsets);
void mdrtMPIBroadcastIndices(int64_t *values, int64_t count, int root);
void mdrtMPIBroadcastWords(void *values, int64_t count, int root);
int mdrtMPIGatherDomainPartials(double *first, int64_t domains, int64_t stride,
                                int64_t width);
void mdrtMPIBroadcast(double *values, int64_t count, int root);
void mdrtMPIExchange(void *send, int *sendCounts, int *sendOffsets,
                     void *recv, int *recvCounts, int *recvOffsets, int words);
int mdrtMPIAllTrue(int predicate);
int mdrtMPIActive(void);
void mdrtMPIGatherWords(const int64_t *send, int64_t *recv, int count);
void mdrtMPIGatherTimes(const double *send, double *recv, int count);
void mdrtMPIAllGatherDoubles(const double *send, double *recv, int count);
int mdrtMPIMax(int value);
void mdrtMPIAbort(const char *reason);

#ifdef __cplusplus
}
#endif
#endif
