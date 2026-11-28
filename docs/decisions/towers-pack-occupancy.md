# D[towers-pack-occupancy]

Recorded 2026-11-29.

**The primary capacity of a TOWERS cell is the least multiple of 8 that is at least $m + \lceil 3\sqrt{m}\,\rceil$ and at least 32, where $m$ is the largest cell population of the starting frame. It was $m$ rounded up to a multiple of 8. The overflow chain stays the exact fallback, and the pack choice (D434) does not change.** Issue #1056, after D428 (TOWERS) and D434 (the pack specialization).

## 1. The cause

The moving build of TOWERS gives each cell a fixed number of primary slots, the capacity, and one reserve slot per atom (`TowersBuild::insert` and the `towers_pack` entry, `lib/Conversion/MDExecKernels/TowersBuild.cpp`). Insertion stores the key of an atom whose rank in its cell is below the capacity in the cell's slots. A key at a higher rank is chained to the cell's list by an atomic exchange on the list head. The pack then has lane 0 of the cell's warp walk that list serially, copying each key into a span taken from the reserve pool, before the warp sorts the whole span. The result is exact, but its cost is a chain of dependent loads in one lane, and the input kernel waits for the exchanges.

Setup set the capacity to the largest starting population rounded up to a multiple of 8 (`measureSpans`, `tools/mdir/TowersShape.cpp`). Both Trp-cage inputs start at a multiple of 8: 208 for ff19SB+OPC (8,602 atoms) and 160 for ff14SB+TIP3P (6,545 atoms), each on 45 cells at HALF height. They had no headroom, so in most evaluations at least one cell overflowed. TIP3P 10k starts at 51 and JAC at 44, which the rounding takes to 56 and 48.

1. [measured] A probe build (not committed) counted, at every pack, the largest cell population, the cells and atoms over capacity, and the cells of each sort class, and printed them from a one-thread kernel after the pack. Nsight Systems traced the same run: RTX 4090, NVT, 4,000 steps, 4,002 evaluations. In µs, medians. The probe's atomics lengthen the pack kernel, so only the two columns of one row compare:

   | Base | Input | Capacity | Evaluations with overflow | Input kernel, no overflow / overflow | Pack kernel (probed), no overflow / overflow |
   |---|---|---:|---:|---|---|
   | #1053 head | Trp-cage ff19SB+OPC | 208 | 3,416 of 4,002 | 3.62 / 5.09 | 14.56 / 18.46 |
   | #1053 head | Trp-cage ff14SB+TIP3P | 160 | 3,000 of 4,002 | 3.42 / 4.96 | 11.46 / 16.61 |
   | #1053 head | TIP3P 10k | 56 | 18 of 4,002 | 2.56 / 3.84 | 26.30 / 29.02 |
   | main | Trp-cage ff19SB+OPC | 208 | 3,272 of 4,002 | 11.74 / 11.84 | 13.09 / 16.83 |
   | main | Trp-cage ff14SB+TIP3P | 160 | 2,815 of 4,002 | 12.00 / 12.22 | 10.62 / 15.30 |
   | main | TIP3P 10k | 56 | 152 of 4,002 | 3.04 / 3.78 | 26.08 / 28.54 |

2. [measured] The first atom over capacity costs most of the difference. On the #1053 head, ff19SB+OPC, the input kernel took 4.93 µs with one atom over and 5.18 µs with 12 or more; the pack kernel took 17.82 and 19.58 µs.
3. [measured] On main the input kernel of a triclinic cell lasts as long as thread 0's geometry (#1050, PR #1053). That hides the split there, and #1053 exposes it.
4. [measured] With 24 more slots (capacity 232 and 184, through a variable of the probe build), no evaluation overflowed in 4,000 steps. The pack kernel was unimodal. Without the probe, its median fell from 7.07 to 4.58 µs on ff19SB+OPC and from 6.21 to 4.42 µs on ff14SB+TIP3P (#1053 head). On the same base the input kernel's median went from 5.12 to 3.55 µs and from 4.77 to 3.46 µs.
5. [measured] The sort class does not change. On the Trp-cage cells every cell stays between 129 and 256 atoms, in the eight-keys-per-lane network of the WIDE pack (D434). On TIP3P 10k every cell stays at or below 64.
6. [derived] A run of TIP3P 10k overflows in about 4% of its evaluations (item 1, and 4,138 of 100,002 below). Its pack kernel spans 250 cells, so the serial walk of one warp is mostly hidden by the others. The 45-cell Trp-cage grid has too few warps for that.

## 2. The rule

The population $p$ of a cell fluctuates. In an open subvolume of a fluid that is large compared with the range of the correlations, the number of molecules fluctuates by $\langle\delta N_\mathrm{mol}^2\rangle = \langle N_\mathrm{mol}\rangle\rho_\mathrm{mol}k_BT\kappa_T$. For rigid molecules of $n_\mathrm{site}$ sites that lie whole in the cell, $p = n_\mathrm{site}N_\mathrm{mol}$ and $\sigma_p^2 = n_\mathrm{site}\langle p\rangle\rho_\mathrm{mol}k_BT\kappa_T$.

1. [derived] For water at 300 K, $\rho_\mathrm{mol}k_BT\kappa_T = 0.062$ ($\rho_\mathrm{mol} = 3.33\times10^{28}$ m$^{-3}$, $\kappa_T = 4.5\times10^{-10}$ Pa$^{-1}$). Then $\sigma_p^2 < \langle p\rangle$ for up to 16 sites a molecule. Since the starting maximum $m$ is above the mean, $\sigma_p < \sqrt m$.
2. [derived] Molecules cut by a cell face (the cells are 6–12 Å) and the solute add to $\sigma_p$, so item 1 bounds only the bulk part. The headroom is therefore three times the bound, $\lceil 3\sqrt m\,\rceil$, and the measurement below checks it.
3. [measured] Probe build, main, RTX 4090, 100,000 steps each (100,002 evaluations). The largest population of any cell in any evaluation:

   | Input | Ensemble | $m$ | Largest | $(\text{largest} - m)/\sqrt m$ | Evaluations with overflow at the old capacity | Old capacity | New capacity |
   |---|---|---:|---:|---:|---:|---:|---:|
   | Trp-cage ff19SB+OPC | NVT | 208 | 233 | 1.73 | 84,511 | 208 | 256 |
   | Trp-cage ff19SB+OPC | NPT | 208 | 236 | 1.94 | 85,175 | 208 | 256 |
   | Trp-cage ff14SB+TIP3P | NVT | 160 | 180 | 1.58 | 72,933 | 160 | 200 |
   | Trp-cage ff14SB+TIP3P | NPT | 160 | 186 | 2.06 | 74,842 | 160 | 200 |
   | TIP3P 10k | NVT | 51 | 62 | 1.54 | 4,138 | 56 | 80 |
   | TIP3P 10k | NPT | 51 | 61 | 1.40 | 1,087 | 56 | 80 |
   | JAC | NVT | 44 | 52 | 1.21 | 2,110 | 48 | 64 |
   | JAC | NPT | 44 | 53 | 1.36 | 957 | 48 | 64 |

   No largest population reaches the new capacity, so none of these runs would have overflowed with it.
4. [derived] The memory cost is the added slots times 28 bytes (a key, a packed binary32 position and charge, a type and an atom ID). That is 45 × 48 slots (60 KB) for ff19SB+OPC, 45 × 40 (50 KB) for ff14SB+TIP3P, 250 × 24 (168 KB) for TIP3P 10k and 735 × 16 (329 KB) for JAC.
5. [derived] The capacity is a constant of the compiled TOWERS kernels: the pitch of the slots of a cell and the bound of the primary ranks. The force traversal reads each span from its first slot and count, which do not depend on the pitch, and the pack places the same sorted keys at the same ranks. The force words are therefore the same as before, which the validation checks.
6. [derived] The pack choice keys on the starting population, not on the capacity. AUTO still selects WIDE when the largest population exceeds 128 (D434): WIDE on the Trp-cage cells and COMPACT on TIP3P 10k and JAC. A COMPACT run whose population later exceeds 128 rank-scans that cell, as before.
7. [derived] An adaptive rectangular grid under a barostat (D456) that rebuilds at the reserved count on an axis has larger cells than the starting frame's fine grid, so their populations scale with the ratio of the counts and can exceed the headroom. The overflow chain covers this exactly. It did not occur in the runs of item 3.

The setup record (log and manifest `effective.towers_shape`) gives `start_maximum_population`, `cell_capacity` and `capacity_rule`. No control-file key is added.

## 3. Validation

1. [measured] Force words. An interposer of the CUDA driver (in the scratch area, not committed) copied the certified force words ($N \times 3$ fixed-point 64-bit integers) after each `towers_finish` launch of 50-step runs in `step_graph = "LAUNCH"`, with PME, RTX 4090. Four runs per input: main, main again, this change, and main with the capacity lowered by 16 slots below the starting maximum (through a variable of the probe build: 192, 144, 40 and 32 slots), so that the overflow chain runs from the first evaluation. The last three took the launch shape that main's setup chose. At the first evaluation the words of all four runs were bitwise equal on Trp-cage ff19SB+OPC, Trp-cage ff14SB+TIP3P, TIP3P 10k and JAC, each in NVT and in NPT (eight inputs, $3N$ words each, none zero on ff19SB+OPC).
2. [measured] Later evaluations are not comparable this way: two runs of main already differ in the positions of a few atoms after the first step (in the last bits; for example 72 of the 8,602 atoms of ff19SB+OPC under NVE with reaction field), and the trajectories separate from there. The comparison is therefore of the words of one frame, with the overflow chain, the old pitch and the new pitch.
3. [measured] The exact overflow path keeps its own coverage: the rebuild test sorts dense fixtures with cells above both network limits against independently sorted keys at an explicit capacity (D434), independent of this rule.
4. The CPU test `test/Driver/towers-height.test` checks the rule at the starting maxima 208, 160, 51, 44 and 10 (capacities 256, 200, 80, 64 and 32). The old rule gives 208 and 160 for the first two and fails it. `test/Driver/towers-selector-gpu.test` checks on the device that the setup record's `cell_capacity` follows the rule from its `start_maximum_population`, and that this equals the device's maximum population.

## 4. Timing

Pending.
