# D[towers-triclinic-npt-grid]

Recorded 2026-11-29.

**Extend the adaptive pressure-coupled TOWERS grid of D456 to triclinic cells, selecting the active bin count on each axis from the perpendicular face heights of the current cell.** Part 1 of issue #1077.

## 1. Context and what changes

D456 removed the one-bin barostat reserve on rectangular TOWERS grids by allocating the nominal fine grid when it has at most one bin per atom and contracting the active bin count by one on any axis whose bin width falls below the cutoff stencil requirement. Triclinic cells still took the fixed reserve of D450 at setup, which drops one bin on every reducible axis for the whole run. On a hexagonal cell whose fine grid is $5 \times 5 \times 11$ (such as the 34,779-atom cell of #1077), the fixed reserve reduces the grid to $4 \times 4 \times 10$, growing the bin volume by $1.72\times$ and lowering the NPT rate to $0.71$–$0.74$ of the NVT rate.

On a triclinic cell with at most one fine-grid cell per atom and at least one axis above its minimum stencil count ($2r_a + 1$, with $r_0 = r_1 = 1$ and $r_2 = \mathrm{reach}$), setup now allocates the nominal fine grid and enables the adaptive grid:

- `tools/mdir/TowersCell.h`: `TowersCell::adaptiveGrid` no longer excludes triclinic cells.
- `include/mdir/Conversion/TowersBuild.h`: `TowersLayout::activeBinsColumn()` places the active bin count at column 18 on triclinic cells and column 3 on rectangular cells (`rawColumns()` becomes 19 for adaptive triclinic grids), avoiding collision with the triclinic lattice columns (columns 3–5).
- `lib/Conversion/MDExecKernels/TowersBuild.cpp`:
  - `towersMovingBinGeometry` computes the three perpendicular face heights $h_a$ of the current triclinic cell using the same cross-product formula as `TowersBuild::geometry`. On a reducible axis with nominal count $n > 2r_a + 1$, the active count is $n$ while $h_a / n \ge r_c / r_a$ and drops to $n - 1$ otherwise. The fractional bin width is $1 / n_{\mathrm{active}}$ and the reciprocal quarter-cell width is $4 / (1 / n_{\mathrm{active}})$. All emitted operations are pure (`arith`, `vector`, `math`), so the device cell mirror of D450 updates them across CUDA graph chunks in `step_graph = "GRAPH"`.
  - `TowersBuild::geometry` divides each triclinic lattice vector and perpendicular face height by the active count to form the Cartesian bin step vectors $\mathbf s_a$, the perpendicular slab widths $h_a / n_{\mathrm{active}}$, and the four-axis cross-section supports of D453, and writes the active bin count to `activeBinsColumn()`. The geometry cache of D458 compares all nine lattice words, so any scaling or shear recomputes the active geometry.
  - `emitTowersBuild` permits `adaptiveCutoff > 0` on triclinic moving layouts.
- `lib/Conversion/MDExecKernels/TowersForce.cpp`:
  - `Force::activeBins` reads `g.activeBinsColumn()`.
  - `Force::closestImage` multiplies the active slab width by the active bin count when bounding whole perpendicular face heights.
  - `Force::exclusion` scales periodic image shifts by the active bin count on each triclinic axis.

This changes the internal grid choice for triclinic pressure-coupled TOWERS runs. Control-file keys, defaults, checkpoint format, manifest schema (`grid_bins` and `adaptive_grid`), pressure-coupling interval, and direct virial formula are unchanged.

## 2. Validation

1. **Unit tests (CPU):**
   - `test/Driver/TowersTrialBuffersTest.cpp` (`towers-trial-buffers.test`): verifies that an adaptive triclinic layout allocates a 456-byte geometry buffer ($3 \times 19 \times 8$) and matches the bare-pointer argument sizes of all seven trial and force kernels.
   - `test/Driver/TowersHeightTest.cpp` (`towers-height-triclinic.test`): verifies `TowersCell::adaptiveGrid` on a 60° hexagonal cell ($5 \times 5 \times 11$ at 34,779 atoms, adaptive), a sparse hexagonal cell ($275 > 100$ atoms, non-adaptive), and a minimum-grid triclinic cell ($3 \times 3 \times 5$, non-adaptive).
2. **Contracting triclinic boundary tests (GPU, `mixed`):**
   - `test/Driver/step-graph-npt-gpu.test`: adds a tilted-dipeptide NPT case at 7.35 Å cutoff whose nominal grid is $3 \times 4 \times 3$ (`adaptive_grid = true`) and whose $y$ face height contracts across $4 \times 7.35 = 29.40$ Å into three active bins; verifies `LAUNCH` vs `GRAPH` agreement within the LAUNCH spread bound.
   - `test/Driver/towers-input-geometry-gpu.test`: adds a contracting tilted-dipeptide `GRAPH` continuation case across the same 29.40 Å boundary ($y$ face height 2.9004 nm at step 100, 2.8781 nm at step 200), verifying D458 cached-geometry continuation parity (position error $5.17 \times 10^{-6}$ vs spread $6.01 \times 10^{-6}$, velocity error $3.80 \times 10^{-4}$ vs spread $3.81 \times 10^{-4}$).
3. **Independent binary64 oracle on live contracted triclinic grids (RTX 4090, `mixed` vs CPU `double` and GPU `GROUPS` `double`):**
   Two strongly tilted rigid-water (SETTLE, PME order 4) systems were equilibrated at 1 bar, run 100 steps of NPT at 5,000 bar from a nominal $4 \times 4 \times 3$ adaptive grid (`adaptive_grid = true`) so both lateral face heights $h_x, h_y$ contracted strictly below $4 r_c$ into active $3 \times 3 \times 3$ bins inside the $4 \times 4 \times 3$ allocation, and their final contracted frame's potential energy, total virial, and per-atom forces were compared against independent CPU `double` (and GPU `GROUPS` `double`, which matched CPU `double` to every printed digit):

| System | Nominal $\to$ active bins | $h_x, h_y$ (Å) vs $4 r_c$ (Å) | Quantity | TOWERS (`mixed`) | CPU `double` oracle | Rel. diff | Tolerance |
|---|---|---|---:|---:|---:|---:|---:|
| Rhombic dodecahedron (1,209 atoms, $c_x = a_x/2$, $c_y = b_y/2$, $r_c = 5.694$ Å) | $4 \times 4 \times 3 \to 3 \times 3 \times 3$ | $23.002 \to 21.989$ vs $22.776$ | Potential energy (kcal/mol) | $-3003.8602$ | $-3003.8605$ | $9.99 \times 10^{-8}$ | $10^{-4}$ |
| | | | Total virial (kcal/mol) | $1128.1567$ | $1128.1506$ | $5.41 \times 10^{-6}$ | $10^{-3}$ |
| | | | Per-atom forces (rel. RMS) | — | $\lVert\mathbf F\rVert_2 = 31045.1$ kJ/(mol nm) | $1.27 \times 10^{-6}$ | $10^{-4}$ |
| 60° hexagonal water (2,400 atoms, $b_x = a_x/2$, $r_c = 7.461$ Å) | $4 \times 4 \times 3 \to 3 \times 3 \times 3$ | $30.144 \to 29.029$ vs $29.844$ | Potential energy (kcal/mol) | $-5355.4741$ | $-5355.4766$ | $4.67 \times 10^{-7}$ | $10^{-4}$ |
| | | | Total virial (kcal/mol) | $2120.4153$ | $2120.4055$ | $4.62 \times 10^{-6}$ | $10^{-3}$ |
| | | | Per-atom forces (rel. RMS) | — | $\lVert\mathbf F\rVert_2 = 41990.8$ kJ/(mol nm) | $1.03 \times 10^{-6}$ | $10^{-4}$ |

   `LAUNCH` vs `GRAPH` over the 100 contracting steps agreed within the LAUNCH spread bound on both systems (position error $7.91 \times 10^{-7}$ vs spread $4.93 \times 10^{-7}$ on the dodecahedron; $1.35 \times 10^{-6}$ vs spread $5.72 \times 10^{-7}$ on the hexagonal cell).
4. **CPU and `double` modes:** unchanged (TOWERS runs on GPU in `mixed` precision only).

## 3. Timing

RTX 4090 (idle device), mixed precision, 2 fs, `step_graph = "SPANS"`, 20,000 steps per run (steady-state rate over steps 10,000–20,000), four interleaved repeats per arm in ABBA order (`main` at `3f3ccbbb1` vs this branch). Primary system: 34,779-atom (11,593 rigid TIP3P waters) 60° hexagonal cell matching #1077's exact dimensions ($a = b = 77.22$ Å at 60°, $c = 67.61$ Å, $h_x = h_y = 66.87$ Å, $h_z = 67.61$ Å, PME at 12 Å on a $64^3$ grid, V-rescale 300 K / C-rescale 1 bar at 25-step interval). Control: JAC NPT from the Amber suite (rectangular, 23,558 atoms).

| System and arm | Grid bins | Capacity | Mean ± SD (ns/day) | Mean ± SD (ms/step) | Change vs `main` |
|---|---|---:|---:|---:|---:|
| Hexagonal 34,779 NVT, GROUPS (`main`) | — | — | 797.1 ± 2.0 | 0.2167 ± 0.0005 | — |
| Hexagonal 34,779 NPT, GROUPS (`main`) | — | — | 787.6 ± 3.1 | 0.2193 ± 0.0010 | — |
| Hexagonal 34,779 NVT, TOWERS AUTO (`main`) | 5, 5, 11 | 152 | 828.3 ± 1.9 | 0.2087 ± 0.0005 | — |
| Hexagonal 34,779 NVT, TOWERS AUTO (`branch`, null control) | 5, 5, 11 | 152 | 828.7 ± 1.6 | 0.2085 ± 0.0006 | +0.04% |
| Hexagonal 34,779 NPT, TOWERS AUTO (`main`) | 4, 4, 10 | 248 | 612.5 ± 1.6 | 0.2820 ± 0.0008 | — |
| Hexagonal 34,779 NPT, TOWERS AUTO (`branch`, adaptive) | 5, 5, 11 | 152 | 768.4 ± 1.0 | 0.2250 ± 0.0000 | **+25.5%** ($-57.0$ µs/step) |
| Hexagonal 34,779 NPT, TOWERS pinned shape (`main`) | 4, 4, 10 | 248 | 600.7 ± 1.1 | 0.2875 ± 0.0006 | — |
| Hexagonal 34,779 NPT, TOWERS pinned shape (`branch`, adaptive) | 5, 5, 11 | 152 | 768.0 ± 1.2 | 0.2250 ± 0.0000 | **+27.9%** ($-62.5$ µs/step) |
| JAC NPT, TOWERS AUTO (`main`, rectangular control) | 7, 7, 15 | 48 | 1547.3 ± 3.9 | 0.1118 ± 0.0005 | — |
| JAC NPT, TOWERS AUTO (`branch`, rectangular control) | 7, 7, 15 | 48 | 1545.0 ± 1.0 | 0.1120 ± 0.0000 | −0.15% (within SD) |

1. [measured] On the hexagonal NPT cell, eliminating the fixed one-bin reserve restores the fine $5 \times 5 \times 11$ grid (capacity 152 instead of 248) and raises TOWERS NPT throughput from 612.5 to 768.4 ns/day (+25.5%, from 0.739× to 0.928× of its NVT rate). At fixed launch shape (`threads=256, blocks_per_sm=2, panel=352, stripe=256, records=1408, split=2, HALF, WIDE`), the fine grid improves throughput from 600.7 to 768.0 ns/day (+27.9%, $-62.5$ µs/step).
2. [measured] The virial kernel's register count on the winning NPT shape also falls from 168 (`blocks_per_sm=1, threads=128`) to 128 (`blocks_per_sm=2, threads=256`).
3. [measured] Both null controls (hexagonal NVT TOWERS and rectangular JAC NPT TOWERS) are unchanged within one standard deviation.
4. [observed] The remaining 16.5 µs/step gap between adaptive NPT (225.0 µs/step) and NVT (208.5 µs/step) reflects the barostat/virial overhead and the fact that NVT selects `threads=512, blocks_per_sm=2` (64 registers on `towers_force`), whereas NPT's setup trial checks occupancy against `towers_force_virial` (128 registers), which admits at most 256 threads at `blocks_per_sm=2`.
