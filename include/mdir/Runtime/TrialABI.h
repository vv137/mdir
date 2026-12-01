/* Isolated CUDA timing trials (D463). No CUDA header needed. */
#ifndef MDIR_RUNTIME_TRIAL_ABI_H
#define MDIR_RUNTIME_TRIAL_ABI_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* CUDA device and function attribute numbers. */
enum MdrtTrialDeviceAttribute {
  MDRT_TRIAL_MAX_THREADS_PER_BLOCK = 1,
  MDRT_TRIAL_MULTIPROCESSOR_COUNT = 16,
  MDRT_TRIAL_MAX_THREADS_PER_MULTIPROCESSOR = 39,
  MDRT_TRIAL_COMPUTE_CAPABILITY_MAJOR = 75,
  MDRT_TRIAL_COMPUTE_CAPABILITY_MINOR = 76,
  MDRT_TRIAL_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR = 81,
  MDRT_TRIAL_COOPERATIVE_LAUNCH = 95,
  MDRT_TRIAL_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN = 97,
  MDRT_TRIAL_MAX_BLOCKS_PER_MULTIPROCESSOR = 106,
  MDRT_TRIAL_RESERVED_SHARED_MEMORY_PER_BLOCK = 111
};
enum MdrtTrialFunctionAttribute {
  MDRT_TRIAL_NUM_REGS = 4
};

/* Open, Allocate, and Load can report the last stage attempted. */
enum MdrtTrialStage {
  MDRT_TRIAL_RETAIN,
  MDRT_TRIAL_ENTER,
  MDRT_TRIAL_CREATE_EVENT,
  MDRT_TRIAL_ALLOCATE,
  MDRT_TRIAL_INITIALIZE,
  MDRT_TRIAL_LOAD
};

/* Status entries return CUresult (zero on success). Open retains the
   primary context and creates the fixed event array. Start creates the
   non-blocking stream when needed. Close releases the trial and its buffers.
   Destroy graphs and unload modules before Close. Use the same thread for
   all operations in a capture, and serialize calls on each trial. A null
   graph output to CaptureEnd discards an active capture. ReadStrided
   takes the source pitch in bytes and packs its rows on the host.
   Allocate copies input or zero-fills when input is null. Function leaves
   dynamic shared memory unchanged when dynamicShared is negative. */
#define MDRT_TRIAL_ENTRIES(ENTRY)                                              \
  ENTRY(int32_t, Device, (int32_t ordinal, int32_t *device))                   \
  ENTRY(int32_t, Attribute, (int32_t device, int32_t attribute, int32_t *value))\
  ENTRY(int32_t, Identity, (int32_t device, char uuid[16], int32_t *version))  \
  ENTRY(int32_t, Name, (int32_t device, char *name, int32_t length))           \
  ENTRY(int32_t, Open, (int32_t device, int32_t events, void **trial,          \
                        int32_t *stage))                                       \
  ENTRY(int32_t, Start, (void *trial))                                         \
  ENTRY(int32_t, Close, (void *trial))                                         \
  ENTRY(int32_t, Allocate, (void *trial, uint64_t bytes, const void *input,    \
                            uint64_t *pointer, int32_t *stage))                \
  ENTRY(int32_t, Read, (void *trial, void *host, uint64_t device,              \
                        uint64_t bytes))                                       \
  ENTRY(int32_t, ReadStrided, (void *trial, void *host, uint64_t device,       \
                               uint64_t pitch, uint64_t width, uint64_t rows)) \
  ENTRY(int32_t, Clear, (void *trial, uint64_t pointer, uint64_t bytes))       \
  ENTRY(int32_t, Synchronize, (void *trial, int32_t wholeContext))             \
  ENTRY(int32_t, Load, (void *trial, const void *image, void **module,         \
                        int32_t *stage))                                       \
  ENTRY(int32_t, Unload, (void *trial, void *module))                          \
  ENTRY(int32_t, Function, (void *trial, void *module, const char *name,       \
                            int32_t dynamicShared, void **function))           \
  ENTRY(int32_t, SetDynamicShared, (void *trial, void *function, int32_t bytes))\
  ENTRY(int32_t, FunctionAttribute, (void *trial, void *function,              \
                                     int32_t attribute, int32_t *value))       \
  ENTRY(int32_t, Occupancy, (void *trial, void *function, int32_t threads,     \
                             uint64_t shared, int32_t *blocks))                \
  ENTRY(int32_t, Launch, (void *trial, void *function, uint32_t gridX,         \
                          uint32_t blockX, uint32_t shared, void **args,       \
                          int32_t cooperative))                                \
  ENTRY(int32_t, CaptureBegin, (void *trial))                                  \
  ENTRY(int32_t, Mark, (void *trial, int32_t index))                           \
  ENTRY(int32_t, CaptureEnd, (void *trial, void **graph))                      \
  ENTRY(int32_t, Instantiate, (void *trial, void *graph, void **exec))         \
  ENTRY(int32_t, Replay, (void *trial, void *exec))                            \
  ENTRY(int32_t, DestroyGraph, (void *trial, void *graph, void *exec))         \
  ENTRY(int32_t, Elapsed, (void *trial, int32_t first, int32_t last, float *ms))\
  ENTRY(const char *, ErrorName, (int32_t result))

#define MDRT_TRIAL_DECLARE(result, name, args) \
  typedef result (*MdrtTrial##name##Fn) args;   \
  result mdrtTrial##name args;
MDRT_TRIAL_ENTRIES(MDRT_TRIAL_DECLARE)
#undef MDRT_TRIAL_DECLARE

#ifdef __cplusplus
}
#endif

#endif
