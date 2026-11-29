# D[towers-parallel-trial]

Recorded 2026-11-30.

## 1. Decision

Compile the shared TOWERS setup rebuild kernels (`towers_setup`, `towers_trial_inputs`, `towers_insert`, `towers_pack`) once per pack mode in their own GPU module instead of inside every candidate image, fingerprint the lowered pair specialization IR directly for the grid-cache key without pre-compiling candidate 0, and compile all candidate force and stripe-retry GPU modules together in parallel on the shared compile thread pool (`MDIR_COMPILE_THREADS`, D211/D214).

Previously, `timeCandidates` in `lib/Compiler/TowersShape.cpp` compiled each of the 44–48 launch candidates serially on a single call to `mdir-gpu-lower-to-nvvm` per candidate, embedding all four rebuild/input kernels plus `towers_force`, `towers_finish`, and (when `records < stripe * (panel / 32)`) a second full copy of the force kernel (`towers_count_stripe_retries`) into a single `gpu.module("towers")` every time. In addition, candidate 0 was compiled before checking the grid cache—and compiled twice when `AUTO` resolved `pack = "WIDE"`—purely to read initial cell populations and hash its binary into the cache key. This made cold setup trials take 76–124 s (up to 189 s on NPT before #1094), 4–9× longer than compiling the entire production program.

Changes:

- `include/mdir/Conversion/TowersForce.h`, `lib/Conversion/MDExecKernels/TowersForce.cpp`: add `bool retryCounterOnly = false` to `TowersForceShape` so `towers_count_stripe_retries` can be emitted into its own `gpu.module` independently of `towers_force` and `towers_finish`.
- `lib/Compiler/TowersSpecialization.h`, `lib/Compiler/TowersSpecialization.cpp`: replace the single-image emitter with `TowersSpecialization`, exposing:
  - `fingerprint()` (BLAKE3 hash of the lowered pair specialization IR and GPU target options, requiring zero GPU compilation),
  - `bindInputs()` (host input binding without compiling a force kernel),
  - `compileRebuild(bool widePack)` (compiles only the 4 rebuild/input kernels once in `@towers_rebuild` or `@towers_rebuild_wide`),
  - `compileForces(ArrayRef<TowersShape>, bool includeRetries)` (emits all candidate `@towers_force_<shape>` modules and, when requested and `records < stripe * (panel / 32)`, separate `@towers_retries_<shape>` modules into one `ModuleOp` and lowers/serializes all of them in parallel on `compiler::getThreadPool()` via `gpu.module(canonicalize,cse),mdir-gpu-lower-to-nvvm`). Canonical shape-based module names keep PTX and cubin compile-cache entries reusable across pin subsets and runs.
- `lib/Compiler/TowersTrial.h`, `lib/Compiler/TowersTrial.cpp`: load the rebuild CUDA module once on `TowersTrial` and load per-candidate force and optional stripe-retry modules separately in `Sample`.
- `lib/Compiler/TowersShape.cpp`: resolve initial populations and `pack` using `compileRebuild`, check the `.shape` grid cache using `fingerprint()` before compiling any force kernel, and batch-compile all candidates on a cache miss.

## 2. User-visible design

No control-file keys, defaults, candidate sets, winner-selection rules, checkpoint formats, manifest schemas, or overwrite behaviors change. `MDIR_COMPILE_THREADS` now also bounds the thread pool used by TOWERS setup-trial candidate compilation (documented in `docs/environment.md`). The `.shape` grid cache key advances to `towers-moving-split-timing-v3` because the specialization hash comes from the pair IR fingerprint rather than candidate 0's binary.
