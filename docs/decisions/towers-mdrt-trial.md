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

1. [measured] The comparison used one job on RTX 4090 and the control files
   for JAC (23,558 atoms), TIP3P 10k, Trp-cage ff19SB+OPC (8,602 atoms,
   triclinic rhombic dodecahedron), Trp-cage ff14SB+TIP3P (6,545 atoms,
   triclinic), and Factor IX. Each system ran in NVT and NPT for 200 steps
   per run with `neighbor_structure = "TOWERS"` and `towers_shape` set to
   AUTO. Each input ran on main, branch, branch, and main, in that order
   (A1, B1, B2, A2). Each run started with a fresh, empty compile cache.
   All 40 selections came from a setup trial, with zero grid-cache hits.

2. [measured] For each input, all four runs had the same `launch_candidates`
   and `candidate_cells`, the same 24 or 48 candidates per cell in the same
   order, and the same `stripe_retries` for each candidate. The best shape
   for each cell and `finalists` follow the timings. All other non-timing
   fields of `effective.towers_shape` agreed.

3. [measured] The winner differed between the two main runs on six of the
   ten inputs. These winners differed only in `records` (full or halved
   capacity) or `blocks_per_sm`. Branch winners showed the same kinds of
   variation. `below_noise` was false in all 40 runs.

   | Input | Ensemble | Winner `median_us` main (A1, A2) | Winner `median_us` branch (B1, B2) | Initial trial time, branch / main (median ratio over candidates) | `margin_us` main (A1, A2) / branch (B1, B2) | Winner equal across the four runs |
   |---|---|---|---|---:|---|---|
   | JAC | NVT | 53.93, 53.93 | 54.04, 53.93 | 0.9996 | 5.01, 4.78 / 5.01, 4.66 | No |
   | JAC | NPT | 74.52, 74.64 | 74.64, 74.52 | 1.0014 | 7.17, 7.05 / 7.28, 7.05 | No |
   | TIP3P 10k | NVT | 36.64, 36.64 | 36.52, 36.64 | 1.0000 | 3.64, 3.75 / 3.75, 3.64 | No |
   | TIP3P 10k | NPT | 45.51, 45.40 | 45.40, 45.40 | 1.0011 | 2.84, 2.84 / 2.84, 3.19 | No |
   | Trp-cage ff19SB+OPC | NVT | 102.17, 101.49 | 102.17, 101.60 | 1.0000 | 59.85, 60.53 / 59.96, 60.07 | No |
   | Trp-cage ff19SB+OPC | NPT | 149.73, 149.73 | 149.62, 149.62 | 0.9997 | 138.92, 138.92 / 139.15, 139.15 | Yes |
   | Trp-cage ff14SB+TIP3P | NVT | 73.73, 73.39 | 73.39, 73.39 | 0.9991 | 38.57, 38.80 / 38.68, 38.80 | Yes |
   | Trp-cage ff14SB+TIP3P | NPT | 109.00, 108.89 | 108.77, 108.77 | 1.0002 | 88.18, 88.29 / 88.52, 88.41 | No |
   | Factor IX | NVT | 152.80, 152.12 | 153.26, 152.58 | 1.0021 | 23.89, 24.01 / 24.35, 23.78 | No |
   | Factor IX | NPT | 211.06, 210.83 | 210.94, 211.40 | 1.0007 | 11.72, 11.38 / 11.15, 11.83 | No |

4. [measured] Setup-trial `trial_cost_ms` agreed within 4% between main and
   branch and between the two main runs. On JAC NVT, main took 77,740 and
   77,504 ms, and the branch took 77,902 and 77,865 ms.

5. [measured] In the full manifests, the build's dirty flag was the only
   non-timing field that differed consistently between main and branch.
   The memory records were equal.

6. [measured] `mdir check --json` produced byte-identical output on main
   and branch for all ten inputs. Both binaries gave the same refusal on
   the four Trp-cage inputs (issue #1078). For each manifest, `mdir pin`
   produced identical output from both binaries.

7. [measured] With API-error reporting off, `compute-sanitizer` memcheck
   found zero errors in a JAC NPT run that included its setup trial and
   held the device for 133 s. With API-error reporting on, every report came
   from the existing kernel parameter count probe in the run's launch path,
   where `cuFuncGetParamInfo` queries past the last parameter.

8. [measured] The TOWERS tests (`test/Driver/towers-*` and
   `test/Runtime/towers-*`) and `test/Runtime/trial-abi-gpu.test` passed on
   RTX 4090.

9. [derived] The trial's candidates and records agree, and its timings
   agree within the run-to-run variation of main, so the branch selects
   shapes that main would select.
