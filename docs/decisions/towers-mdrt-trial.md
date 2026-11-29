# D[towers-mdrt-trial]

Recorded 2026-11-29.

**The TOWERS setup trial and compiled register check use status-returning entries of the CUDA runtime.** Issue #1071, after D432 (launch selection).

## 1. The cause

TOWERS had separate CUDA driver loaders for device limits, compiled register
checks, and timing. The loaders duplicated driver symbol resolution and
made the tool responsible for CUDA context and resource lifetimes.

The existing `mgpu*` entries are for compiled runs. Driver failures can
abort the process or, during module loading, exit it. Those entries also
use the run's context and streams, memory pool, recorded spans, kernel
table, and memory accounts. Setup must be able to return a failure to the
selector and release the resources of a private trial.

## 2. The trial ABI

`include/mdir/Runtime/TrialABI.h` declares the `mdrtTrial*` entries and their
function pointer types without CUDA headers. TOWERS resolves them once from
`libmdrt_cuda.so` in the compiler's runtime directory. It keeps the library
open for the process lifetime and uses LLVM's `getLibrary`, which leaves
the JIT's permanent-library search list alone.

Device entries query the device, attributes, UUID, and driver version.
A trial retains the device's primary context, creates a fixed event array,
and starts a private non-blocking stream for timing. Setup creates the
events and queries cooperative launch limits before starting the stream.
The compiled register check uses the same context lifetime with zero events
and without starting a stream. Each trial operation makes its context
current and restores the caller's context when it returns.

Trial entries return the CUDA status to the caller, with zero for success.
`mdrtTrialErrorName` supplies CUDA's name for a status when available. The
entries leave error handling to the caller and do not use the run's state.
Candidate modules and graphs are destroyed by the caller, including on
error. An unfinished capture is ended and its graph discarded. Closing the
trial synchronizes its stream, frees its allocations, destroys its events
and stream, restores the caller's context, and releases the primary
context.

## 3. Preserved behavior

The selector keeps its candidate order, warm and timed graph replays,
and the nine rebuild and force intervals of each sample. The rule for
choosing a shape and the cache key stay the same. Setup uses the same
refusal and error messages and the same `towers_shape` manifest records,
including `cells`, `finalists`, `candidates`, and `stripe_retries`. Trial
buffers, kernels, and timings remain outside the run's memory accounts
and profile.

## 4. Validation

`test/Runtime/trial-abi-gpu.test` covers a strided read, stream-ordered
clear, failed kernel lookup, capture abandonment, graph replay, and
event timing. The existing `test/Driver/towers-*.test` cases retain their
expectations.

RTX 4090, to be filled from measurements. Compare the selected shapes,
candidate records and stripe retry counts, and timing margins for main
and this branch.

| Input | Ensemble | Selected shape (main) | Selected shape (branch) | Candidates equal | `stripe_retries` equal | `margin_us` (main / branch) |
|---|---|---|---|---|---|---|
| JAC | NVT | — | — | — | — | — |
| JAC | NPT | — | — | — | — | — |
| TIP3P 10k | NVT | — | — | — | — | — |
| TIP3P 10k | NPT | — | — | — | — | — |
| Trp-cage ff19SB+OPC | NVT | — | — | — | — | — |
| Trp-cage ff19SB+OPC | NPT | — | — | — | — | — |
| Trp-cage ff14SB+TIP3P | NVT | — | — | — | — | — |
| Trp-cage ff14SB+TIP3P | NPT | — | — | — | — | — |
| Factor IX | NVT | — | — | — | — | — |
| Factor IX | NPT | — | — | — | — | — |
