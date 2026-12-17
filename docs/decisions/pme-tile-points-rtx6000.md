# D[pme-tile-points-rtx6000]

Recorded at its merge.

**On an RTX PRO 6000 Blackwell Max-Q, the reciprocal sums of PME in f32 spread through tiles of 8 points (D282) from 600,000 points of the grid instead of 500,000; the scatter policy takes the entry by the device's class (D[pme-tile-points-rtx4090]).** Issue #1167.

*Before.* `tileMinPoints` was 500,000 on every device other than the RTX 4090 (D282, D[pme-tile-points-rtx4090]). On an RTX PRO 6000 Blackwell Max-Q, BACE's grid of 512,000 points took the tiles.

*Measurements.* RTX PRO 6000 Blackwell Max-Q, TOWERS NVT (Langevin) at 2 fs, mixed precision, with the control files and the method of D[pme-tile-points-rtx4090] (nsys traces of 8,000 steps, the last 4,000 analyzed; the kernels of the spreading a step: the weights, the binning, and the tiles or the bricks); two exclusive jobs a set, which ran the two modes in opposite orders (`MDIR_PME_SPREAD=global` for the bricks of D108, `tiles8`).

| System | Atoms | Grid | Points | Bricks, µs | Tiles of 8, µs | Tiles − bricks, µs |
|---|---|---|---|---|---|---|
| JAC | 23,558 | $54^3$ | 157,464 | 8.36, 8.08 | 13.68, 13.30 | +5.3 |
| DHFR | 23,558 | $54^3$ | 157,464 | 8.58, 8.30 | 12.94, 12.54 | +4.3 |
| TYK2 | 48,940 | $60^3$ | 216,000 | 13.80, 13.46 | 19.63, 18.98 | +5.7 |
| JAC | 23,558 | $64^3$ | 262,144 | 8.31, 8.04 | 12.05, 11.87 | +3.8 |
| TYK2 | 48,940 | $64^3$ | 262,144 | 13.82, 13.38 | 17.79, 17.32 | +4.0 |
| TYK2 | 48,940 | $70^3$ (its own) | 343,000 | 14.35, 13.97 | 16.79, 16.15 | +2.3 |
| JAC | 23,558 | $72^3$ | 373,248 | 8.78, 8.52 | 11.80, 11.46 | +3.0 |
| TYK2 | 48,940 | $80^3$ | 512,000 | 14.54, 14.18 | 16.92, 16.39 | +2.3 |
| BACE | 69,983 | $64^3$ | 262,144 | 17.92, 17.38 | 22.42, 21.78 | +4.5 |
| BACE | 69,983 | $72^3$ | 373,248 | 18.37, 17.83 | 19.86, 19.21 | +1.4 |
| BACE | 69,983 | $80^3$ (its own) | 512,000 | 18.59, 18.05 | 20.23, 19.69 | +1.6 |
| TYK2 | 48,940 | $96^3$ | 884,736 | 15.12, 14.89 | 19.57, 19.19 | +4.4 |
| BACE | 69,983 | $96^3$ | 884,736 | 19.35, 18.70 | 21.74, 21.04 | +2.4 |
| ApoA1 | 92,224 | $96^3$ (its own) | 884,736 | 24.85, 24.25 | 24.39, 23.59 | −0.6 |
| BACE | 69,983 | $112^3$ | 1,404,928 | 20.78, 20.23 | 24.27, 23.65 | +3.5 |
| ApoA1 | 92,224 | $120^3$ | 1,728,000 | 26.02, 25.65 | 28.32, 27.71 | +2.2 |

*The threshold.* On this device the bricks spread faster than on an RTX 4090 (TYK2's grid 14.0 to 14.4 µs against 24.5 to 24.7), and they stay faster on every grid of JAC, DHFR, TYK2, and BACE measured, up to 1,404,928 points. ApoA1 at its own grid is the first system measured where the tiles gain. The crossing follows the particles rather than the points: grids of 884,736 points go either way, with 48,940 and 69,983 atoms to the bricks and 92,224 to the tiles; the larger systems of D282 (Cellulose, STMV) took the tiles on this device. The entry takes 600,000 points: BACE's grid of 512,000 points keeps the bricks, ApoA1's of 884,736 takes the tiles. A rule by the particles would separate these systems better; the policy keeps one threshold of points, as before, until the automatic choices are planned together (#1146).

*The whole step.* TOWERS NVT at 2 fs on the same device, the rate of the last third of each run, three runs of each binary a job, interleaved, two exclusive jobs in opposite orders: BACE 253.08 and 246.92 µs a step on `main` against 251.01 and 244.61 with the entry (−2.07 and −2.31 µs, −0.9 %); TYK2 194.49 and 194.05 against 194.38 and 193.67 (−0.11 and −0.38 µs; its grid keeps the bricks on both).

*Correctness.* The tiles add the same terms in another order (D282); the strategy and its validation are those of D[pme-tile-points-rtx4090], unchanged here.
