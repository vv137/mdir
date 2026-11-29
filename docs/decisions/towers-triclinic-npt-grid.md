# D[towers-triclinic-npt-grid]

Recorded 2026-11-29.

**Extend the adaptive pressure-coupled TOWERS grid of D456 to triclinic cells, selecting the active bin count on each axis from the perpendicular face heights of the current cell.** Part 1 of issue #1077.

D456 removed the one-bin barostat reserve on rectangular TOWERS grids by allocating the nominal fine grid when it has at most one bin per atom and contracting the active bin count by one on any axis whose bin width falls below the cutoff stencil requirement. Triclinic cells still took the fixed reserve of D450 at setup, which drops one bin on every reducible axis for the whole run. On a hexagonal cell whose fine grid is $5 \times 5 \times 11$ (such as the 34,779-atom protein–DNA system of #1077), the fixed reserve reduces the grid to $4 \times 4 \times 10$, growing the bin volume by $1.72\times$ and lowering the NPT rate to $0.71$ of the NVT rate.

On a triclinic cell with at most one fine-grid cell per atom and at least one axis above its minimum stencil count, setup now allocates the nominal fine grid and enables the adaptive grid:

- `towersMovingBinGeometry` computes the three perpendicular face heights $h_a$ of the current cell using the same cross-product formula as `TowersBuild::geometry`. On a reducible axis with nominal count $n > 2r_a + 1$ ($r_0 = r_1 = 1$, $r_2 = \text{reach}$), the active count is $n$ while $h_a / n \ge r_c / r_a$, and drops to $n - 1$ otherwise. The fractional bin width is $1 / n_{\text{active}}$ and the reciprocal quarter-cell width is $4 n_{\text{active}}$.
- `TowersBuild::geometry` divides each triclinic lattice vector and perpendicular face height by the active count to form the Cartesian bin step vectors $\mathbf s_a$, the perpendicular slab widths $h_a / n_{\text{active}}$, and the four-axis cross-section supports of D453. It records the active bin count in a trailing column of the raw geometry buffer (column 18 on triclinic cells, column 3 on rectangular cells), so it does not collide with the triclinic lattice columns.
- `TowersBuild::insert`, `TowersBuild::mapActiveCell`, `Force::closestImage`, and `Force::exclusion` all read the active bin counts while retaining the nominal pitch for cell IDs, allocations, and padded launch counts. In `Force::closestImage`, the whole-face height lower bound multiplies the active slab width by the active count; in `Force::exclusion`, periodic image shifts scale by the active count on each axis.
- All host expressions in `towersMovingBinGeometry` are pure arithmetic (`arith`, `vector`, `math`), so the device mirror of D450 updates them across CUDA graph chunks in `step_graph = "GRAPH"`. The geometry cache of D458 compares all nine lattice words, so any scaling or shear recomputes the active geometry.

This changes the internal grid choice for triclinic pressure-coupled TOWERS runs. Control-file keys, defaults, checkpoint format, manifest schema (`grid_bins` and `adaptive_grid`), pressure-coupling interval, and direct virial formula are unchanged.
