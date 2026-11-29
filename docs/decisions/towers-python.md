# D[towers-python]

Recorded 2026-11-29.

**TOWERS launch shape selection, pack specialization, and the setup trial live in the shared compiler library.** Issue #1071, part 2, after D[towers-mdrt-trial].

## 1. Where TOWERS setup lives

`lib/Compiler` owns TOWERS setup, alongside the choice of skins. Setup
uses the compile cache and the compiler's GPU lowering. `MDIRCompiler`
already links `MDIRDriver`, which supplies the control and system inputs.
Putting setup in `lib/Driver` would require the reverse dependency.

`include/mdir/Compiler/TowersShape.h` exposes `checkTowersShape`,
`initialStepGraphChoice`, and `addSpansChoice` to the CLI and future
callers. The specialization, timing, and trial headers stay private to
the compiler and its tests. The trial resolves the `mdrtTrial*` entries
from `libmdrt_cuda.so` at run time.

## 2. Proposed Python interface — PENDING DECISION

- (P1) `mdir.NeighborStructure.Towers`, as `neighbor_structure = "TOWERS"`.
- (P2) `Execution.towers_shape` accepts `mdir.Auto` (the default, as
  `"AUTO"`. `mdir.Auto` is already the Python form of `"AUTO"` for the
  reaches, D281) or a `dict` whose keys and values are those of the
  control file's inline table (`threads`, `blocks_per_sm`, `panel`,
  `stripe`, `records`, `split`, `cell_height`, `pack`, `screen`.
  Strings are as in TOML, e.g. `{"screen": "SCALAR", "pack": "WIDE"}`).
  A partial dict pins only its keys, as a partial inline table does.
  Unknown keys or values are refused with the control file's messages.
  Reading it back returns `mdir.Auto` or the dict as given.
- (P3) `Program.plan["towers_shape"]` gives the setup report, the same
  object as the manifest's `effective.towers_shape` (including
  `effective`, `selection`, `cells`, `finalists`, `candidates`,
  `stripe_retries`, `requested`, `source`). `Program.plan["towers_cell_height"]`
  gives the manifest's `effective.towers_cell_height`. Both keys are
  absent (key missing) when the program is not TOWERS. The TOWERS grid
  cache key starts with `compiler::getCacheSalt()`, which includes the
  binary image identity. The `mdir` executable and the Python extension
  each populate their own grid cache entries.
- (P4) A segmented simulation of one Program reuses its resolved shape
  (`compile_stats["program_reused"]`). `cache=False` runs the trial again.

Alternatives the maintainer may prefer

- (A1) `towers_shape` as a small class
  `mdir.TowersShape(threads=..., pack=..., screen=...)` instead of a dict.
- (A2) The string `"AUTO"` instead of `mdir.Auto` (as `Execution.step_graph`
  takes `"AUTO"`).
- (A3) The report under `compile_stats["towers_shape"]` instead of
  `Program.plan`.

## 3. Validation

Pending.
