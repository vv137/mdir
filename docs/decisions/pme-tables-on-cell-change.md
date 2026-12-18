# D[pme-tables-on-cell-change]

Recorded at its merge.

**On a device, an evaluation of a PME sum computes the per-axis tables of the influence function (D104) only when their inputs differ, bit for bit, from those of the last computation into the same buffer; the tables take a buffer of their own, shared only by the sums that compute the same tables.** Issue #1162.

*Before.* Every evaluation launched the kernel of the tables (`mdrt_gpu_pme_tables`, `_dispersion`, `_p3m`, `mdrt_gpu_pme_radial_spline_tables`, `mdrt_gpu_pme_prolate_tables`, and their triclinic variants), and with the prolate window also `mdrt_gpu_pme_prolate_coefficients`. The kernel computes, for each point of each edge, the wave number $m_a$, its square, and the factor of the edge (Section 2 of [pme.md](../pme.md)). Its inputs are the cell, $\beta$, the Coulomb constant $f$, the grid $K_1, K_2, K_3$, and the moduli of the window. At a fixed cell all of these are fixed, and the kernel wrote the same numbers at every step.

*Now.* The host keeps, for each buffer of tables, the words of the inputs of its last computation: the cell (3 or 6 binary64 numbers, compared as their bits), the address of the buffer of the moduli, the bits of $\beta$ and $f$, the three sizes of the grid, and a hash of the names of the kernels that write the buffer. They are in memory of the host allocated where the function begins, with a first word that says "never computed". An evaluation compares the words with those of its own inputs and launches the kernels only if one differs, and then stores its words. So:

- a call of the program computes the tables at its first evaluation;
- at a fixed cell (NVT, NVE) it computes them once;
- under a barostat it computes them after each change of the cell, and an evaluation at a trial cell that is rejected computes them again for the cell it returns to;
- the tables of the same sum at several sites of the program (the start and the specializations of the step) are computed once for all of them.

The tables an evaluation uses are those the kernel computes from the same inputs, so the results are bitwise those of before.

*The buffer.* D315 lets every buffer of the scratch of a sum be shared with any buffer of the same type and length of another sum, because a sum reads nothing of its scratch that it has not written in the same evaluation. The tables are now read across evaluations, so they no longer take that rule. They take a buffer of their own, shared only by the sums with the same type of grid, buffer of moduli, grid, order, $\beta$, $f$, and kind (dispersion, prolate, spline assignment, P3M). A Coulomb sum and the dispersion sum of LJ-PME on one grid therefore keep their tables in two buffers; before, they shared one. The buffer adds $3(K_1+K_2+K_3)$ numbers of the grid's type per distinct sum (five with P3M, and the words of the prolate spectrum), 2.5 KiB for a grid of $70^3$ in f32.

*Graph replay.* With `step_graph = "GRAPH"` (D439, D450) the host's branches in a chunk of TOWERS steps are decided once, at capture. Modules made for it (`mdir.towers_dt`) launch the kernel at every evaluation, as before.

*Scope.* The CPU target is unchanged: the host computes the tables in the convolution (D104).
