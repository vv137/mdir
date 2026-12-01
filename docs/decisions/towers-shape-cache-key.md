# D[towers-shape-cache-key]

Recorded 2026-12-01.

## 1. Decision

Key the TOWERS setup-trial `.shape` cache entry (`towers-moving-split-timing-v4`) on what the winning launch shape depends on—the CUDA device model name, SM count, CUDA driver version, specialized pair IR fingerprint (which includes the 3D cell grid, cell height, cell capacity, triclinic flag, adaptive cutoff, exclusions, type count, target options, and pair IR), cutoff bits, and feasible candidate list—instead of the individual card's UUID and exact box/tilt bits (#1098).

Record the provenance of every relaxed field inside the cached `.shape` entry and expose it on every `selection = "grid cache"` hit in `effective.towers_shape.cache_source` (both the setup log line and the run manifest): `device_name`, `device_uuid_hex`, `driver_version`, `box_nm`, `tilt_nm`, `same_device`, and `same_box`.

Changes:

- `include/mdir/Runtime/TrialABI.h`, `runtime/mdrt_cuda.c`: add `mdrtTrialName(int32_t device, char *name, int32_t length)` wrapping `cuDeviceGetName` in the isolated CUDA trial ABI (D463).
- `include/mdir/Compiler/TowersShape.h`, `lib/Compiler/TowersShape.cpp`:
  - query device model name (`mdrtTrialName`) and SM count (`MDRT_TRIAL_MULTIPROCESSOR_COUNT`) in `deviceLimits()` alongside the lowercase 32-hex device UUID and driver version;
  - extract `buildTowersShapeCacheKey()` using `towers-moving-split-timing-v4` keyed on build salt, JSON-quoted device model name, SM count, driver version, pair specialization fingerprint, cutoff bits, and candidate list (omitting UUID and box/tilt);
  - store `cache_source` (`device_name`, `device_uuid_hex`, `driver_version`, `box_nm`, `tilt_nm`, plus internal exact box/tilt hex bits) in `.shape` cache entries and emit `cache_source` with `same_device` and `same_box` booleans on `"grid cache"` hits.
- `lib/Compiler/TowersSpecialization.cpp`: canonicalize `computeFingerprint()` by cloning `term`, `correction`, and referenced `memref.global` radial tables into a self-contained module with canonical symbol (`@g0`, `@g1`, ...) and SSA names so unrelated schedule or checkpoint IR outside the pair region cannot shift the fingerprint on continuations or step-count changes.
- `docs/run-manifest.schema.json`: add `cache_source` under `effective.towers_shape`.
- Tests: `test/Runtime/Inputs/trial_abi.c`, `test/Driver/TowersTrialBuffersTest.cpp`, `test/Driver/Inputs/check_towers_selector.py`.

## 2. User-visible design

No control-file keys, defaults, candidate sets, winner-selection rules, checkpoint formats, or overwrite behaviors change.

- The `.shape` grid cache key advances to `towers-moving-split-timing-v4`: runs on another GPU of the same model (same SM count and CUDA driver) and NPT continuations or frames whose box changes while keeping the same grid `(nx, ny, nz)`, cell height, cell capacity, and feasible candidate list now reuse the cached winner (`selection = "grid cache"`).
- Any change to device model, SM count, CUDA driver, grid dimensions, cell height, cell capacity, cutoff, pair specialization, or candidate list still misses and runs the setup trial.
- On every `"grid cache"` hit, `towers_shape.cache_source` in the setup log and run manifest (`docs/run-manifest.schema.json`) records the source run's `device_name`, `device_uuid_hex`, `driver_version`, `box_nm`, `tilt_nm`, and whether the current run matched (`same_device`, `same_box`).

## 3. Validation

In progress: cross-card (two RTX 4090 cards) and cross-box (NPT continuation frames) winner stability measurements, CPU key-invariance and negative tests, GPU cache-hit/miss integration tests, and full RTX 4090 GPU test suite.
