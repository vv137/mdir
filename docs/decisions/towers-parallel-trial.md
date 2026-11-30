# D[towers-parallel-trial]

Recorded 2026-11-30.

## 1. Decision

Compile the shared TOWERS setup rebuild kernels (`towers_setup`, `towers_trial_inputs`, `towers_insert`, `towers_pack`) once per pack mode in their own GPU module instead of inside every candidate image, fingerprint the lowered pair specialization IR directly for the grid-cache key without pre-compiling candidate 0, and compile all candidate force and stripe-retry GPU modules together in parallel on the shared compile thread pool (`MDIR_COMPILE_THREADS`, D211/D214).

Previously, `timeCandidates` in `lib/Compiler/TowersShape.cpp` compiled each of the 44–48 launch candidates serially on a single call to `mdir-gpu-lower-to-nvvm` per candidate, embedding all four rebuild/input kernels plus `towers_force`, `towers_finish`, and (when `records < stripe * (panel / 32)`) a second full copy of the force kernel (`towers_count_stripe_retries`) into a single `gpu.module("towers")` every time. In addition, candidate 0 was compiled before checking the grid cache—and compiled twice when `AUTO` resolved `pack = "WIDE"`—purely to read initial cell populations and hash its binary into the cache key. This made cold setup trials take 79–189 s (76–124 s with plain-kernel NPT trials), 4–9× longer than compiling the entire production program.

Changes:

- `include/mdir/Conversion/TowersForce.h`, `lib/Conversion/MDExecKernels/TowersForce.cpp`: add `bool retryCounterOnly = false` to `TowersForceShape` so `towers_count_stripe_retries` can be emitted into its own `gpu.module` independently of `towers_force` and `towers_finish`, and declare `@__nv_fmod` inside the `gpu.module` when absent (previously inherited implicitly from `emitTowersBuild`).
- `lib/Conversion/GPUToBinary/GPUToBinary.cpp`: add `device-only` option (default `false`) to `mdir-gpu-lower-to-nvvm` for modules containing only `gpu.module` ops, nesting every conversion, canonicalization, and CSE pass under `gpu.module` so the entire lowering—not only `convert-gpu-to-nvvm` and `mdir-gpu-module-to-binary`—runs in parallel across `MDIR_COMPILE_THREADS`.
- `lib/Compiler/TowersSpecialization.h`, `lib/Compiler/TowersSpecialization.cpp`: replace the single-image emitter with `TowersSpecialization`:
  - `fingerprint()` hashes the lowered pair specialization IR (including referenced radial `memref.global` tables) and GPU target options via BLAKE3 without compiling any kernel;
  - `bindInputs()` binds host trial input buffers without compiling a force kernel;
  - `compileRebuild(bool widePack)` compiles only the four rebuild/input kernels once in `@towers_rebuild` or `@towers_rebuild_wide`;
  - `compileForces(ArrayRef<TowersShape>, bool includeRetries)` emits all candidate `@towers_force_<shape>` modules and (when requested and `records < stripe * (panel / 32)`) separate `@towers_retries_<shape>` modules into one `ModuleOp` and lowers/serializes them in parallel via `mdir-gpu-lower-to-nvvm{... device-only=true}`. Canonical shape-based module names keep PTX and cubin compile-cache entries reusable across pin subsets and runs.
- `lib/Compiler/TowersTrial.h`, `lib/Compiler/TowersTrial.cpp`: load the rebuild CUDA module once on `TowersTrial` and load per-candidate force and optional stripe-retry modules separately in `Sample`.
- `lib/Compiler/TowersShape.cpp`: resolve initial populations and `pack` via `compileRebuild`, check the `.shape` grid cache via `fingerprint()` before compiling any force kernel, batch-compile all candidates on a cache miss, and reuse the winning candidate's compiled force binary directly for `register_check`.

## 2. User-visible design

No control-file keys, defaults, candidate sets, winner-selection rules, checkpoint formats, manifest schemas, or overwrite behaviors change. `MDIR_COMPILE_THREADS` now also bounds the thread pool used by TOWERS setup-trial candidate compilation (`docs/environment.md`). The `.shape` grid cache key advances to `towers-moving-split-timing-v3` because the specialization hash comes from the pair IR fingerprint rather than candidate 0's binary.

## 3. Validation

1. **Device-only parallel lowering (`test/Conversion/gpu-device-only-nvvm.mlir`):** verifies that `mdir-gpu-lower-to-nvvm{... device-only=true}` lowers multiple `gpu.module` ops (including `math.cttz`) to byte-identical PTX across `MDIR_COMPILE_THREADS=1` and `MDIR_COMPILE_THREADS=4`.
2. **Thread-count invariance and targeted GPU tests:** `test/Driver/towers-selector-gpu.test` verifies identical `launch_candidates`, `register_check`, and per-candidate `stripe_retries` between `MDIR_COMPILE_THREADS=1` and `MDIR_COMPILE_THREADS=4` with fresh caches; `test/Driver/towers-shape-gpu.test`, `test/Driver/towers-python-gpu.test`, `test/Driver/towers-virial-exclusions-gpu.test`, `test/Driver/towers-pressure-restart-gpu.test`, and `test/Driver/towers-trial-buffers.test` pass.
3. **Exact candidate and retry parity against `main` (`1c7a6c893`) on RTX 4090 (`mixed`):** across Hexagonal 34,779 NVT (44 candidates, 38 timed), Hexagonal 34,779 NPT (44/38), JAC NPT (48/48), and Factor IX NPT (48/48), `launch_candidates`, `timed_candidates`, and every candidate's `stripe_retries` match `main` identically (0 mismatches).
4. **CPU and `double` modes:** unchanged (TOWERS runs on GPU in `mixed` precision only).

## 4. Timing

RTX 4090 (idle device), mixed precision, `TOWERS AUTO`, `main` (`1c7a6c893`) vs this branch. Cold trials start from an empty compile cache; warm-PTX trials delete only `gpu/*.shape` while keeping cached PTX/cubins; grid-hit setup reports total wall time minus production compile time when `selection == "grid cache"`.

| System (`TOWERS AUTO`) | `MDIR_COMPILE_THREADS` | Cold trial (`main` $\to$ branch) | Speedup | Warm-PTX trial (`main` $\to$ branch) | Speedup | Grid-hit setup (`main` $\to$ branch) |
|---|---:|---:|---:|---:|---:|---:|
| Hexagonal 34,779 NVT (60°, 12 Å PME, `WIDE`, 44/38) | 8 | $122.15\ \mathrm{s} \to$ **$14.02\ \mathrm{s}$** | **8.71×** | $27.26\ \mathrm{s} \to$ **$3.83\ \mathrm{s}$** | **7.13×** | $3.07\ \mathrm{s} \to$ **$1.99\ \mathrm{s}$** |
| Hexagonal 34,779 NVT (single-thread deduplication) | 1 | $124.66\ \mathrm{s} \to$ **$83.49\ \mathrm{s}$** | **1.49×** | $30.09\ \mathrm{s} \to$ **$19.69\ \mathrm{s}$** | **1.53×** | $4.29\ \mathrm{s} \to$ **$2.90\ \mathrm{s}$** |
| Hexagonal 34,779 NPT (60°, 12 Å PME, `WIDE`, 44/38) | 8 | $188.71\ \mathrm{s} \to$ **$23.63\ \mathrm{s}$** | **7.99×** | $34.07\ \mathrm{s} \to$ **$5.07\ \mathrm{s}$** | **6.73×** | $3.60\ \mathrm{s} \to$ **$2.20\ \mathrm{s}$** |
| JAC NPT (23,558 atoms, 8 Å PME, `COMPACT`, 48/48) | 8 | $79.35\ \mathrm{s} \to$ **$9.45\ \mathrm{s}$** | **8.40×** | $13.85\ \mathrm{s} \to$ **$2.01\ \mathrm{s}$** | **6.89×** | $2.34\ \mathrm{s} \to$ **$2.07\ \mathrm{s}$** |
| Factor IX NPT (90,906 atoms, 8 Å PME, `COMPACT`, 48/48) | 8 | $83.14\ \mathrm{s} \to$ **$10.14\ \mathrm{s}$** | **8.20×** | $14.03\ \mathrm{s} \to$ **$2.34\ \mathrm{s}$** | **6.00×** | $3.19\ \mathrm{s} \to$ **$2.78\ \mathrm{s}$** |

Runtime MD throughput is unchanged because the production kernels are untouched.
