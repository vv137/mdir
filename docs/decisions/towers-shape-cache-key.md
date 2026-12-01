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

1. **Cross-card stability across two RTX 4090 GPUs (distinct card UUIDs, same driver, `TOWERS AUTO`, fresh `.shape` cache):**

| System (`TOWERS AUTO`) | Grid / capacity | Card A winner (`median_us`) | Card B winner (`median_us`) | Card A winner on Card B ($\Delta$) |
|---|---|---|---|---|
| Hexagonal 34,779 NVT | `[5, 5, 11]` / `152` | `(512, 2, 2, 352, 256, 1408)` ($185.69\ \mu\mathrm{s}$) | `(512, 2, 2, 352, 256, 1408)` ($188.07\ \mu\mathrm{s}$) | identical ($+0.00\ \mu\mathrm{s}$, $+0.00\%$) |
| Hexagonal 34,779 NPT | `[5, 5, 11]` / `152` | `(512, 2, 2, 352, 256, 1408)` ($206.73\ \mu\mathrm{s}$) | `(512, 2, 2, 352, 256, 1408)` ($209.35\ \mu\mathrm{s}$) | identical ($+0.00\ \mu\mathrm{s}$, $+0.00\%$) |
| JAC NPT | `[7, 7, 15]` / `48` | `(256, 2, 1, 192, 192, 1152)` ($54.39\ \mu\mathrm{s}$) | `(256, 2, 1, 192, 192, 1152)` ($55.86\ \mu\mathrm{s}$) | identical ($+0.00\ \mu\mathrm{s}$, $+0.00\%$) |
| Factor IX NPT | `[17, 10, 9]` / `80` | `(512, 2, 1, 224, 352, 2437)` ($145.18\ \mu\mathrm{s}$) | `(512, 2, 1, 224, 352, 1232)` ($142.45\ \mu\mathrm{s}$) | $142.90\ \mu\mathrm{s}$ ($+0.46\ \mu\mathrm{s}$, $+0.32\%$) |

2. **Cross-box stability across NPT continuation frames (same RTX 4090, fresh `.shape` cache):**
   - `JAC NPT`: step 0 (`[7, 7, 15]`, `cap = 48`) selects `(256, 2, 1, 192, 192, 1152)` ($54.39\ \mu\mathrm{s}$); step 2,500 changes the plate-derived `stripe` (`192` $\to$ `224`) so `launch_candidates` differs and properly misses; step 5,000 preserves `grid_bins`, `cell_capacity`, and `launch_candidates` and selects the exact same winner `(256, 2, 1, 192, 192, 1152)` ($54.39\ \mu\mathrm{s}$, $0.00\ \mu\mathrm{s}$ diff).
   - `Hexagonal 34,779 NPT`: step 0 (`[5, 5, 11]`, `cap = 152`), step 2,500, and step 5,000 all preserve `grid_bins`, `cell_capacity`, and `launch_candidates` and select the exact same winner `(512, 2, 2, 352, 256, 1408)` ($206.73\ \mu\mathrm{s}$, $203.89\ \mu\mathrm{s}$, $203.78\ \mu\mathrm{s}$).
3. **End-to-end cross-card and cross-box cache hits + manifest schema validation:**
   - Populating the `v4` `.shape` cache on RTX 4090 card A and running on card B hits `selection = "grid cache"` on all four cases (`JAC NPT` step 0 and step 5,000, `Hexagonal 34,779 NPT` step 0 and step 5,000) with `cache_source.same_device = false`, distinct `device_uuid_hex` vs `device.uuid_hex`, `cache_source.same_box = true` at step 0 and `false` at step 5,000, and all start manifests passing `docs/run-manifest.schema.json`.
4. **Unit and regression tests:**
   - `test/Driver/towers-trial-buffers.test` (CPU): verifies `buildTowersShapeCacheKey()` determinism and misses on distinct device model, SM count, driver version, pair specialization / grid fingerprint, cutoff, and candidates.
   - `test/Runtime/trial-abi-gpu.test`: verifies `mdrtTrialName()` returns a non-empty device name and rejects invalid arguments.
   - `test/Driver/towers-selector-gpu.test`: verifies same-box hit (`same_device = true`, `same_box = true`), rescaled same-grid box hit (`same_box = false`, source box recorded), schedule-length change hit (`steps = 100` $\to$ `200`), changed-grid box miss (`selection = "setup trial"`), and `v4` header contents (device model present, UUID absent).
   - `test/Driver/manifest.test` and `test/Driver/manifest-gpu.test` pass.
5. **CPU and `double` modes:** unchanged (TOWERS runs on GPU in `mixed` precision only).
