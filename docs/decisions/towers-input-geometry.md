# D[towers-input-geometry]

Recorded 2026-11-28.

**The per-atom input kernel of the TOWERS moving dispatch recomputes the cell geometry only when the lattice words of the cell change. It keeps the words of the last geometry in the box buffer, which starts as NaN. The divisions of the fractional conversion stay.** Issue #1050, after D428 (TOWERS), D450 (the device mirror of the cell) and D452 (the coupling step on the device).

## 1. What changes

The input kernel (`TowersMovingRow::emit`, `lib/Conversion/MDExecKernels/TowersBuild.cpp`, launched by `Dispatch::inputs` in `lib/Conversion/MDExecToGPU/TowersDispatch.cpp`) clears the force words, converts each position to fractional coordinates, and bins it. Its thread 0 also stored the lattice in the box buffer and computed the geometry of the bins (`TowersBuild::geometry`) at every evaluation. On a triclinic cell that is, for each axis, a cross product, a square root, nine binary64 divisions (by the norm, by the bins, and for the bin width and its reciprocal) and the stores of the lattice row, the bin step, the unit face normal, the slab height and the bin width: 27 divisions and 3 square roots in one thread, before the compiler folds the constant ones.

Thread 0 now loads the nine (triclinic) or three (rectangular) words of the box buffer and compares them bit for bit with the lattice words of the current cell. If all are equal and none is NaN, it only clears the rebuild status, as the geometry did. Otherwise it stores the lattice and computes the geometry as before. No key is added; the trajectory is unchanged.

1. [derived] The geometry is a function of the lattice words and of the grid (the bins per axis). The arithmetic is the same at every evaluation, so equal words give equal geometry words. A comparison of bit patterns, not of values, also separates $+0$ from $-0$.
2. [derived] The box buffer starts as NaN, written once by a kernel after its allocation. A NaN word fails the comparison, so the first evaluation computes the geometry, and a cell with a NaN word recomputes it at every evaluation, as before.
3. [derived] Sites of one entry share scratch buffers by name (`Dispatch::buffer`). The box and geometry buffers are now named by the grid (`box 6x6x14`, `geometry 6x6x14`), so two sites share them only when their geometries agree.
4. [derived] Only thread 0 of the input kernel writes the box and geometry buffers. The force kernels and `towers_setup` read them. With more cells than atoms, `towers_setup` still computes the geometry from the box at every evaluation.
5. [derived] On a rectangular pressure-coupled grid (D456) the geometry also takes the bin widths and active bin counts of the adaptive grid (`towersMovingBinGeometry`). They are computed from the cell edges and constants of the program, so they too change only with the lattice words, and a change of the active count recomputes the geometry with the scaling that caused it. The buffers are named by the grid and by the cutoff of the adaptive grid.
6. [derived] Under a barostat the cell changes at each scaling, and the evaluation after it recomputes the geometry. In graph replay (D450) the kernel reads the cell from the mirror and compares it in the same way. The setup trial (`tools/mdir/TowersSpecialization.cpp`) allocates its own buffers and keeps the computation at every evaluation.

## 2. The probe: which thread costs the time

Two variants of the main program, traced with Nsight Systems on RTX 4090 over 4,000 steps of NVT under TOWERS (the input kernel's duration over the 3,564 launches of graph replay; the controls of the gap table, `towers_shape` from setup):

- `recip`: the three reciprocals of the diagonal of the lattice computed once by the host per launch and multiplied in the fractional conversion of every thread, in place of the divisions. This changes the rounding of the fractional coordinates, so it was a probe only.
- `skip`: thread 0 skips the geometry when the cell is unchanged (this decision).

| Input | Cell | Atoms | main (µs, median) | `recip` | `skip` | `recip` + `skip` |
|---|---|---:|---:|---:|---:|---:|
| Trp-cage ff19SB+OPC | triclinic | 8,602 | 9.82 | 9.09 | 5.09 | 4.67 |
| Trp-cage ff14SB+TIP3P | triclinic | 6,545 | 10.46 | 9.09 | 4.93 | 4.51 |
| TIP3P 10k | rectangular | 9,989 | 3.36 | — | 3.36 | — |

1. [measured] Thread 0's geometry is the fixed cost of the issue: skipping it removes 4.7 µs (ff19SB) and 5.5 µs (ff14SB) of the median. Hypothesis (b).
2. [measured] The divisions of the conversion cost at most 0.4 µs on top (`recip` + `skip` against `skip`). Hypothesis (a) is the smaller part.
3. [measured] On the rectangular cell the geometry is three pairs of divisions and the kernel does not change.

## 3. The input kernel with this change

Main and the built change traced back to back in one job, input by input, and again in a second job in the opposite order (Nsight Systems, RTX 4090, 4,000 NVT steps under TOWERS; median and p10–p90 over the 3,564 graph launches, per job):

| Input | Cell | main (µs) | change (µs) |
|---|---|---|---|
| Trp-cage ff19SB+OPC | triclinic | 9.34 (9.15–10.50); 9.38 (9.15–10.53) | 4.77 (3.39–5.25); 4.58 (3.39–5.09) |
| Trp-cage ff14SB+TIP3P | triclinic | 10.40 (9.22–11.65); 10.08 (9.18–11.55) | 4.67 (3.62–5.15); 4.48 (3.26–4.96) |
| JAC | rectangular | 3.58 (3.55–4.00); 3.58 (3.55–4.03) | 3.33 (3.30–3.71); 3.33 (3.30–3.74) |
| TIP3P 10k | rectangular | 3.30 (3.01–3.36); 3.36 (3.01–3.39) | 3.33 (3.01–3.36); 3.33 (2.98–3.36) |

[measured] The median falls by 4.7 µs (ff19SB) and 5.7 µs (ff14SB) on the triclinic cells and by 0.25 µs on JAC, whose geometry is three pairs of divisions; TIP3P 10k is unchanged.

From single traces of each build under NPT (C-rescale every 10 steps; separate jobs):

1. [measured] In NPT the launches over 8 µs, those that recompute the geometry, are one launch per coupling period of 10 steps (396 in 4,000 steps, all of one kernel of the launch path) and 4 to 6 of the 3,168 graph launches. On main every launch takes over 8 µs on the triclinic cells.
2. [measured] The kernel that writes NaN into the box runs once per run: the kernels launched once in the trace grow by one (190 to 191, ff19SB NPT; 159 to 160, ff14SB NPT).

## 4. Why the divisions stay

1. [derived] The quotient of the fractional conversion is stored in the coordinates that the force kernel reads (`raw`) and enters the binary32 local coordinates through the lattice product. A product by a rounded reciprocal differs from the correctly rounded quotient in the last bit for some positions. Such a difference changes the binary32 coordinates only rarely, so a few frames could agree by chance; the force words would not be bitwise those of main by construction.
2. [hypothesis] A correctly rounded quotient from a stored reciprocal takes a product and residual corrections (two fused multiply-adds each), so it would save less than the 0.4 µs that the plain product saved. Not measured.
3. This decision keeps the divisions. The 0.4 µs is recorded as measured and not taken.

## 5. What remains

1. [measured] With the geometry skipped, the input kernel on the triclinic cells is bimodal: about 15% of the launches take 3.1–3.6 µs, the rest 4.5–5.1 µs. The pack kernel that follows (`towers_pack`) is slower in the same steps (median 7.2 against 4.7 µs, ff19SB), on main as well, and is not bimodal on the rectangular cell (2.6 µs).
2. [hypothesis] Both kernels take a longer path in the same steps because of the population of the cells: members beyond the capacity go to the overflow lists of the build. Not tested here; left to #1056. The 3 µs of the rectangular cells is therefore not reached on the triclinic cells.

## 6. Validation

TOWERS runs only on the GPU in mixed precision, so there is no CPU or `double` arm.

**Trajectory identity.** Two runs of main with the default controls differ after 10 steps. With reaction field ($\epsilon_{\mathrm{rf}} = 78.5$) in place of PME and `MDIR_TUPLE_SUMS=integer-direct`, main repeats itself bit for bit. In that configuration, two runs of main and one of this change were compared after 200 steps from the same frame: the forces, positions and velocities of every particle in the checkpoint, as text of 17 significant digits (RTX 4090).

| Case | Cell | Atoms | main = main again | change = main |
|---|---|---:|---|---|
| Trp-cage ff19SB+OPC NVT, two frames | triclinic | 8,602 | identical | identical |
| Trp-cage ff14SB+TIP3P NVT, two frames | triclinic | 6,545 | identical | identical |
| Trp-cage ff14SB+TIP3P in a truncated octahedron (tleap `solvateOct`, 10 Å), NVT, two frames | triclinic | 17,507 | identical | identical |
| Trp-cage ff19SB+OPC NPT (C-rescale every 10 steps; volume +0.5%) | triclinic | 8,602 | identical | identical |
| Trp-cage ff14SB+TIP3P NPT | triclinic | 6,545 | identical | identical |
| Octahedron NPT | triclinic | 17,507 | identical | identical |
| TIP3P 10k NVT and NPT | rectangular | 9,989 | identical | identical |
| JAC NVT | rectangular | 23,558 | differs | not comparable |

[measured] Each of these runs evaluates the TOWERS forces at every step from a kept geometry (NVT) or from one recomputed after a scaling (NPT), and every word of the state matches main. The pairs were not enumerated again: the binning is the same arithmetic on the same words, and identical trajectories imply the force words of main at every step.

**The test.** `test/Driver/towers-input-geometry-gpu.test` runs the dipeptide under C-rescale at 500 bar, which compresses the cell by 2.4% between steps 100 and 200, in a rectangular and a triclinic cell, with LAUNCH and with GRAPH. A run of 200 steps is compared with 100 steps continued from the checkpoint of the same run at step 100, within ten times the spread of two uninterrupted runs (at least $10^{-5}$ relative in positions). The continued run starts without a geometry, so a geometry kept from an earlier cell shows as a difference.

| Build | Relative position error, rectangular (bound) | triclinic | triclinic, GRAPH | Result |
|---|---:|---:|---:|---|
| this change | 6.7e-8 (1e-5) | 8.3e-8 (1e-5) | 1.0e-7 (1e-5) | pass |
| main | | | | pass |
| geometry computed only while the box is NaN (a stale geometry) | 3.0e-2 (1e-5) | | | fails |

The test also runs the contracting case of D456: at a cutoff of 7.35 Å the y edge of the dipeptide starts at 29.718 Å with four active bins and contracts across 29.4 Å (2.902 nm at step 100, 2.880 nm at step 200), so the active count of y drops to three. The continued run agrees within the bound (positions 4.7e-6 against a bound of 6.8e-5). Measured on main fbd4be159 with this change rebased; the trajectory identity of Section 6 was repeated there on both Trp-cage inputs, the octahedron and TIP3P 10k, NVT and NPT, with the same result.

## 7. Throughput

On main fbd4be159 (after D453–D456), Trp-cage NVT only, two jobs in opposite orders, three runs per arm per job:

| Input | main (µs/step) | change (µs/step) | change/main, per job |
|---|---:|---:|---|
| Trp-cage ff19SB+OPC | 131.33 ± 3.22 | 123.81 ± 3.01 | 0.943, 0.943 |
| Trp-cage ff14SB+TIP3P | 103.65 ± 2.41 | 96.07 ± 2.45 | 0.929, 0.925 |

[measured] The step saves 7.5 and 7.6 µs: D453 made thread 0's geometry longer (the diagonal axes and supports), which the skip removes as well. The table below is on the earlier base 7c4780269.

RTX 4090, 2 fs, TOWERS, two jobs (main then change, change then main), three runs per arm per job, trimmed stationary rate:

| Input | Ensemble | main (µs/step) | change (µs/step) | change/main, per job |
|---|---|---:|---:|---|
| Trp-cage ff19SB+OPC | NVT | 159.42 ± 1.99 | 154.57 ± 2.11 | 0.971, 0.969 |
| Trp-cage ff19SB+OPC | NPT | 203.13 ± 2.58 | 199.05 ± 2.71 | 0.981, 0.979 |
| Trp-cage ff14SB+TIP3P | NVT | 119.99 ± 1.46 | 114.52 ± 1.51 | 0.955, 0.953 |
| Trp-cage ff14SB+TIP3P | NPT | 154.50 ± 2.35 | 150.59 ± 2.50 | 0.975, 0.974 |
| JAC | NVT | 98.50 ± 1.12 | 98.39 ± 1.27 | 1.000, 0.998 |
| TIP3P 10k | NVT | 70.71 ± 0.71 | 70.68 ± 0.70 | 0.999, 1.000 |

[measured] Means ± SD over the six runs of both jobs; the SD is mostly the difference between the clocks of the two jobs (SM medians 2,685–2,700 and 2,745–2,760 MHz). The step saves 4.9 µs (ff19SB) and 5.5 µs (ff14SB) in NVT, 4.1 and 3.9 µs in NPT; the rectangular inputs are unchanged.
