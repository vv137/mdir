#include "mdir/Runtime/TrialABI.h"

#include <cuda.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static void require(int condition, const char *message) {
  if (!condition) {
    fprintf(stderr, "trial ABI: %s\n", message);
    exit(1);
  }
}

static void check(int32_t result, const char *call) {
  if (result) {
    const char *name = mdrtTrialErrorName(result);
    fprintf(stderr, "%s failed (%s)\n", call, name ? name : "CUDA");
    exit(1);
  }
}

#define CHECK(call) check((call), #call)

static const char ptx[] =
    ".version 6.0\n"
    ".target sm_70\n"
    ".address_size 64\n"
    ".visible .entry store_answer(.param .u64 output) {\n"
    "  .reg .u64 %address;\n"
    "  .reg .u32 %value;\n"
    "  ld.param.u64 %address, [output];\n"
    "  mov.u32 %value, 42;\n"
    "  st.global.u32 [%address], %value;\n"
    "  ret;\n"
    "}\n";

int main(void) {
  int32_t device;
  void *trial, *module, *kernel, *graph, *exec;
  uint64_t pointer;
  uint32_t input[] = {3, 17, 5, 19};
  uint32_t output[2];
  float ms;
  CUcontext current;

  CHECK(mdrtTrialDevice(0, &device));
  char name[256] = {0};
  CHECK(mdrtTrialName(device, name, (int32_t)sizeof(name)));
  require(name[0] != '\0', "non-empty device name");
  require(mdrtTrialName(device, NULL, 16) != 0, "null name status");
  require(mdrtTrialName(device, name, 0) != 0, "zero-length name status");
  CHECK(mdrtTrialOpen(device, 2, &trial, NULL));
  CHECK(mdrtTrialStart(trial));
  CHECK(mdrtTrialAllocate(trial, sizeof(input), input, &pointer, NULL));
  CHECK(mdrtTrialSynchronize(trial, 1));
  CHECK(mdrtTrialReadStrided(trial, output, pointer + sizeof(uint32_t),
                            2 * sizeof(uint32_t), sizeof(uint32_t), 2));
  require(output[0] == 17 && output[1] == 19, "strided input copy");
  CHECK(mdrtTrialClear(trial, pointer, sizeof(input)));
  CHECK(mdrtTrialSynchronize(trial, 0));
  CHECK(mdrtTrialRead(trial, output, pointer, sizeof(output)));
  require(output[0] == 0 && output[1] == 0, "stream clear");

  CHECK(mdrtTrialLoad(trial, ptx, &module, NULL));
  int32_t missing = mdrtTrialFunction(trial, module, "missing", -1, &kernel);
  require(missing != 0 && mdrtTrialErrorName(missing), "missing function status");
  CHECK(cuCtxGetCurrent(&current));
  require(!current, "context restored after failed lookup");
  CHECK(mdrtTrialFunction(trial, module, "store_answer", -1, &kernel));

  CHECK(mdrtTrialCaptureBegin(trial));
  CHECK(mdrtTrialMark(trial, 0));
  require(mdrtTrialMark(trial, 2) != 0, "out-of-range event status");
  CHECK(mdrtTrialCaptureEnd(trial, NULL));

  void *args[] = {&pointer};
  CHECK(mdrtTrialCaptureBegin(trial));
  CHECK(mdrtTrialMark(trial, 0));
  CHECK(mdrtTrialLaunch(trial, kernel, 1, 1, 0, args, 0));
  CHECK(mdrtTrialMark(trial, 1));
  CHECK(mdrtTrialCaptureEnd(trial, &graph));
  CHECK(mdrtTrialInstantiate(trial, graph, &exec));
  CHECK(mdrtTrialReplay(trial, exec));
  CHECK(mdrtTrialReplay(trial, exec));
  CHECK(mdrtTrialSynchronize(trial, 0));
  CHECK(mdrtTrialElapsed(trial, 0, 1, &ms));
  require(isfinite(ms) && ms >= 0.0f, "elapsed event interval");
  CHECK(mdrtTrialRead(trial, output, pointer, sizeof(output)));
  require(output[0] == 42 && output[1] == 0, "replayed kernel result");

  CHECK(mdrtTrialDestroyGraph(trial, graph, exec));
  CHECK(mdrtTrialUnload(trial, module));
  CHECK(mdrtTrialClose(trial));
  CHECK(cuCtxGetCurrent(&current));
  require(!current, "context restored after close");
  puts("trial ABI OK");
  return 0;
}
