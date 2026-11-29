# D[towers-python]

Recorded 2026-11-29.

**TOWERS launch shape selection, pack specialization, and the setup trial live in the shared compiler library.** Issue #1071, part 2, after D463.

## 1. Where TOWERS setup lives

`lib/Compiler` owns TOWERS setup, alongside the choice of skins. Setup
uses the compile cache and the compiler's GPU lowering. `MDIRCompiler`
already links `MDIRDriver`, which supplies the control and system inputs.
Putting setup in `lib/Driver` would require the reverse dependency.

`include/mdir/Compiler/TowersShape.h` exposes `checkTowersShape`,
`initialStepGraphChoice`, and `addSpansChoice` to front ends. The
specialization, timing, and trial headers stay private to
the compiler and its tests. The trial resolves the `mdrtTrial*` entries
from `libmdrt_cuda.so` at run time.

## 2. Python interface

The maintainer ruled on P1–P3 on 2026-11-29.

- (P1) `mdir.NeighborStructure.Towers`, as `neighbor_structure = "TOWERS"`.
- (P2) `Execution.towers_shape` accepts `mdir.Auto` (the default, as
  `"AUTO"` for the reaches in D281) or a `dict` whose keys and values are those of the
  control file's inline table (`threads`, `blocks_per_sm`, `panel`,
  `stripe`, `records`, `split`, `cell_height`, `pack`, `screen`).
  For example, `{"screen": "SCALAR", "pack": "WIDE"}` pins two fields.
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
  (`compile_stats["program_reused"]`). `cache=False` bypasses the grid
  cache and repeats setup.

Python resolves the shape after preparing the system and before building
the program IR. Segmented simulations use LAUNCH for both `"LAUNCH"` and
`"AUTO"` requests and refuse SPANS and GRAPH. TOWERS requires the GPU
target, mixed precision, and deterministic mode off. New Python TOWERS
checkpoints record the resolved height in the existing
`/parameters/mdir/towers_cell_height` field. On continuation, a saved
height differing from the Program's height resolves the simulation's
shape again before building its segmented engine.

## 3. Validation

[measured] `test/Driver/towers-python-gpu.test` passed on an RTX 4090.
It compares Python and CLI runs of 20 steps with the same seed and pinned
TOWERS shapes. The rectangular system is the solvated Amber dipeptide.
The triclinic system is the GROMACS rhombic dodecahedron of water.
The reference is the CLI checkpoint for final positions and forces and
the CLI energy file for total, potential, and kinetic energies at steps
0, 10, and 20. Outside deterministic mode, TOWERS accumulates binary32
forces in an order that varies between runs, so independent runs of the
same executable can differ bitwise.
The tolerances apply componentwise to account for force accumulation,
its propagation into positions, and energy summation and output rounding.

| Case | Quantity | Max reference | Max difference | Tolerance (relative + floor) |
|---|---|---|---|---|
| Rectangular NVT | Final positions | 2.855 nm | $2.56\times10^{-8}$ nm | 0 + $10^{-6}$ nm |
| Rectangular NVT | Final forces | 2105 kJ/mol/nm | 0.0256 kJ/mol/nm | $5\times10^{-5}$ + 0.05 kJ/mol/nm |
| Rectangular NVT | Energies | 2848 kcal/mol | $7.8\times10^{-5}$ kcal/mol | $10^{-6}$ + $2\times10^{-3}$ kcal/mol |
| Rectangular NPT | Final positions | 2.855 nm | $3.82\times10^{-8}$ nm | 0 + $10^{-6}$ nm |
| Rectangular NPT | Final forces | 2106 kJ/mol/nm | 0.0120 kJ/mol/nm | $5\times10^{-5}$ + 0.05 kJ/mol/nm |
| Rectangular NPT | Energies | 2848 kcal/mol | $8.2\times10^{-5}$ kcal/mol | $10^{-6}$ + $2\times10^{-3}$ kcal/mol |
| Triclinic NVT | Final positions | 3.029 nm | $2.78\times10^{-8}$ nm | 0 + $10^{-6}$ nm |
| Triclinic NVT | Final forces | 14175 kJ/mol/nm | 0.0078 kJ/mol/nm | $5\times10^{-5}$ + 0.05 kJ/mol/nm |
| Triclinic NVT | Energies | 2984 kcal/mol | $3.33\times10^{-4}$ kcal/mol | $10^{-6}$ + $2\times10^{-3}$ kcal/mol |
| Triclinic NPT | Final positions | 3.033 nm | $6.12\times10^{-8}$ nm | 0 + $10^{-6}$ nm |
| Triclinic NPT | Final forces | 14068 kJ/mol/nm | 0.0166 kJ/mol/nm | $5\times10^{-5}$ + 0.05 kJ/mol/nm |
| Triclinic NPT | Energies | 2988 kcal/mol | $1.91\times10^{-4}$ kcal/mol | $10^{-6}$ + $2\times10^{-3}$ kcal/mol |

[measured] Repeat runs on the RTX 4090 used the same pinned shapes, seed,
and 20-step length. The last column gives the larger of the componentwise
position and force ratios to their respective budgets from the table above.

| Case | Pair | Positions max (nm) | Forces max (kJ/mol/nm) | Max ratio to budget |
|---|---|---:|---:|---:|
| Rectangular NVT | CLI vs CLI | $2.32\times10^{-8}$ | 0.0072 | 0.062 |
| Rectangular NVT | Python vs Python | $2.76\times10^{-8}$ | 0.0014 | 0.028 |
| Rectangular NVT | Python vs CLI (first pair) | $2.12\times10^{-8}$ | 0.0027 | 0.027 |
| Rectangular NVT | Python vs CLI (second pair) | $2.15\times10^{-8}$ | 0.0073 | 0.063 |
| Triclinic NPT | CLI vs CLI | $3.16\times10^{-8}$ | 0.0078 | 0.049 |
| Triclinic NPT | Python vs Python | $2.97\times10^{-8}$ | 0.0083 | 0.050 |
| Triclinic NPT | Python vs CLI (first pair) | $3.07\times10^{-8}$ | 0.0078 | 0.068 |
| Triclinic NPT | Python vs CLI (second pair) | $3.11\times10^{-8}$ | 0.0078 | 0.039 |

The Python-vs-CLI differences in these repeats are within the scale of
the CLI-vs-CLI baseline. The largest ratio in the repeat measurements was
0.068, giving a margin of about 15 against the test budget.

[measured] With `MDRT_TRACE`, the pinned Python run launched `towers_force`
with 128 threads per block, matching the pinned `threads` value. Python
AUTO on the rectangular case selected by `"setup trial"` over 48 candidates.

[measured] Python AUTO selection reports `selection` and `effective` in
`Program.plan["towers_shape"]` and reports `towers_cell_height` in
`Program.plan`. A second `Simulation` of the same `Program` has
`compile_stats["program_reused"]` set to `True` and the same effective
shape. Compiling with `cache=False` repeats the setup trial and reports
`selection` as `"setup trial"`. The unknown-key, bad-value, and CPU-target
tests raise `mdir.InputError` with the control file's messages.

[measured] Compared with the parent branch's head, the move produced
byte-identical `mdir check --json` output and identical `mdir pin` output
for JAC NPT and Trp-cage ff19SB+OPC NVT on an RTX 4090 (four runs each,
with fresh caches). The candidates and per-candidate `stripe_retries`
agreed, and the winner medians were within run-to-run variation (JAC NPT
74.30, 74.52 / 74.18, 74.30 µs and Trp-cage 101.60, 101.26 / 101.72,
101.60 µs). With no device visible, `mdir check --json` was byte-identical.
With the cache kept, a second `mdir run` of JAC NPT reported `"grid cache"`
at both the parent head and this branch, with the same effective shape.

Full suite: at the final head (in the PR).
