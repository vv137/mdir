# D[pme-tile-points-rtx4090]

Recorded at its merge.

**On an RTX 4090, the reciprocal sums of PME in f32 spread through tiles of 8 points (D282) from 300,000 points of the grid instead of 500,000; the scatter policy (D420) takes the entry by the device's model, which the pipeline now passes to `md-exec-choose-scatter` as `device-class`.** Issue #1164.

*Before.* `tileMinPoints` was 500,000 on every device (D282, measured in 2026-10 on the Amber suite: JAC at 512 bins slower with tiles, Factor IX and up faster). The policy tables had a key for the device class, but no input gave one, so every entry had the empty class.

*Measurements.* RTX 4090, TOWERS NVT (Langevin) at 2 fs, mixed precision, JAC, DHFR, TYK2, and BACE with their own control files and TOWERS shapes; nsys traces of 8,000 steps, the last 4,000 analyzed; the kernels of the spreading a step (the weights, the binning, and the tiles or the bricks); two exclusive jobs, which ran the two modes in opposite orders (`MDIR_PME_SPREAD=global` for the bricks of D108, `tiles8`).

| System | Atoms | Grid | Points | Atoms a point | Bricks, µs | Tiles of 8, µs | Tiles − bricks, µs |
|---|---|---|---|---|---|---|---|
| JAC | 23,558 | $54^3$ | 157,464 | 0.150 | 14.33, 14.51 | 17.32, 17.54 | +3.0 |
| DHFR | 23,558 | $54^3$ | 157,464 | 0.150 | 14.48, 14.66 | 16.20, 16.34 | +1.7 |
| TYK2 | 48,940 | $60^3$ | 216,000 | 0.227 | 23.94, 24.13 | 24.49, 24.56 | +0.5 |
| JAC | 23,558 | $64^3$ | 262,144 | 0.090 | 13.83, 14.05 | 15.43, 15.67 | +1.6 |
| TYK2 | 48,940 | $64^3$ | 262,144 | 0.187 | 24.00, 24.27 | 22.75, 22.90 | −1.3 |
| TYK2 | 48,940 | $70^3$ (its own) | 343,000 | 0.143 | 24.47, 24.70 | 22.11, 22.35 | −2.4 |
| JAC | 23,558 | $72^3$ | 373,248 | 0.063 | 14.27, 14.52 | 15.78, 15.97 | +1.5 |
| BACE | 69,983 | $80^3$ (its own) | 512,000 | 0.137 | 33.44, 33.83 | 27.91, 28.28 | −5.5 |

JAC and DHFR are two inputs of the same protein with different coordinates and cutoffs (8 and 9 Å). The grids marked "its own", and those of JAC and DHFR, are those of the default spacing of 1.2 Å.

*The threshold.* The cost of the tiles grows with the bins, that of the bricks with the particles. At the default spacing the systems have 0.14 to 0.15 atoms a point, so the points stand for the atoms; on those grids the difference goes from +1.7 to +3.0 µs at 157,464 points to −2.4 µs at 343,000, which crosses zero near 250,000 points by a straight line through the four. A sparser grid, a finer spacing than the default, favors the bricks longer: JAC at $64^3$ and $72^3$ kept them 1.5 µs faster. The entry takes 300,000 points: TYK2's grid of 343,000 takes the tiles, JAC's and DHFR's keep the bricks, and the margin above the crossing covers grids a little sparser than the default. A much sparser grid above the threshold is slower with the tiles: JAC at $72^3$ = 373,248 points (0.063 atoms a point) now takes them and spreads 1.5 µs slower. A rule by the atoms a point, or a timing at setup, would follow such grids too; the policy keeps one threshold of points, as before.

*The whole step.* TOWERS NVT at 2 fs, the rate of the last third of each run, three runs of each binary a job, interleaved, two exclusive jobs in opposite orders: TYK2 208.61 and 211.50 µs a step on `main` against 206.37 and 209.31 with the entry (−2.24 and −2.19 µs, −1.1 %); JAC 108.36 and 110.04 against 108.40 and 109.91 (+0.04 and −0.13 µs, its grid keeps the bricks).

*The class.* Thresholds of performance go by the model of the device, features by its architecture. The class is the device's NVML name without "NVIDIA" and "GeForce", letters and digits alone (`RTX4090` for "NVIDIA GeForce RTX 4090"). `getGpuPipelineOptions()` adds it as `device-class=` to the options of `mdir-gpu-lower-to-nvvm` where NVML gives the architecture, and `getPipeline()` passes it to `md-exec-choose-scatter`. The options are part of the key of the compile cache, so a program compiled on another model is compiled again. There is no class where `MDIR_GPU_ARCH` names the architecture (the program may run on another device), where the devices that a CUDA index may name differ in model, and for a MIG instance. Other devices of `sm_89` (an RTX 4080, an L40S) and every other architecture keep 500,000; the entry's measurement covers `sm_89`.

*Correctness.* The tiles add the same terms in another order (D282). One step of $10^{-6}$ ps of TYK2 in mixed precision: the forces of tiles of 8 points against the bricks differ by a relative rms of $9.4\times10^{-8}$, two runs of the bricks by $1.1\times10^{-7}$; the energies by $2.2\times10^{-8}$ of the largest of their columns ($7.5\times10^{-9}$ between two runs of the bricks), within the bounds of `test/Driver/pme-tiles-gpu.test` ($2\times10^{-6}$ and $10^{-5}$).
