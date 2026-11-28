# D[towers-pack-occupancy]

Recorded 2026-11-29.

**The primary capacity of a TOWERS cell is the least multiple of 8 that is at least $\bar p + 2\sqrt{\bar p}$, the largest cell population $m$ of the starting frame, and 32, where $\bar p$ is the mean starting population of the occupied cells. It was $m$ rounded up to a multiple of 8. The overflow chain stays the exact fallback, and the pack choice (D434) does not change.** Issue #1056, after D428 (TOWERS) and D434 (the pack specialization).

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
6. [derived] An overflowing evaluation of TIP3P 10k costs about as much as one of Trp-cage (item 1), but only 1–4% of its evaluations overflow (§2), against 73–85% on the Trp-cage cells. The expected cost a step is therefore about 0.1 µs there and about 3 µs on the Trp-cage cells.

## 2. The rule

The population $p$ of a cell fluctuates. In an open subvolume of a fluid that is large compared with the range of the correlations, the number of molecules fluctuates by $\langle\delta N_\mathrm{mol}^2\rangle = \langle N_\mathrm{mol}\rangle\rho_\mathrm{mol}k_BT\kappa_T$. For rigid molecules of $n_\mathrm{site}$ sites that lie whole in the cell, $p = n_\mathrm{site}N_\mathrm{mol}$ and $\sigma_p^2 = n_\mathrm{site}\langle p\rangle\rho_\mathrm{mol}k_BT\kappa_T$.

1. [derived] For water at 300 K, $\rho_\mathrm{mol}k_BT\kappa_T = 0.062$ ($\rho_\mathrm{mol} = 3.33\times10^{28}$ m$^{-3}$, $\kappa_T = 4.5\times10^{-10}$ Pa$^{-1}$). Then $\sigma_p^2 < \langle p\rangle$ for up to 16 sites a molecule: $\sqrt{\bar p}$ bounds the bulk standard deviation, and $\bar p + 2\sqrt{\bar p}$ is at least two of them above the mean.
2. [derived] $m$ is the largest of many cells, so it lies further above the mean on larger grids. From the starting frames, $(m - \bar p)/\sqrt{\bar p}$ is 1.22 on ff19SB+OPC and 1.21 on ff14SB+TIP3P (45 cells each), 1.75 on TIP3P 10k (250 cells) and 2.11 on JAC (735 cells). A headroom measured from $m$ therefore moves the capacities of the larger grids, whose overflow is already rare, and leaves the small grids short.
3. [measured] Probe build, main, RTX 4090, 100,000 steps each (100,002 evaluations). The largest population of any cell in any evaluation, and the share of evaluations with an overflow at the old and the new capacity:

   | Input | Ensemble | $\bar p$ | $m$ | Largest | Old capacity | Overflow | New capacity | Overflow |
   |---|---|---:|---:|---:|---:|---:|---:|---:|
   | Trp-cage ff19SB+OPC | NVT | 191.16 | 208 | 233 | 208 | 84.51% | 224 | 0.84% |
   | Trp-cage ff19SB+OPC | NPT | 191.16 | 208 | 236 | 208 | 85.17% | 224 | 1.47% |
   | Trp-cage ff14SB+TIP3P | NVT | 145.44 | 160 | 180 | 160 | 72.93% | 176 | 0.11% |
   | Trp-cage ff14SB+TIP3P | NPT | 145.44 | 160 | 186 | 160 | 74.84% | 176 | 0.39% |
   | TIP3P 10k | NVT | 39.96 | 51 | 62 | 56 | 4.14% | 56 | 4.14% |
   | TIP3P 10k | NPT | 39.96 | 51 | 61 | 56 | 1.09% | 56 | 1.09% |
   | JAC | NVT | 32.05 | 44 | 52 | 48 | 2.11% | 48 | 2.11% |
   | JAC | NPT | 32.05 | 44 | 53 | 48 | 0.96% | 48 | 0.96% |

   The capacity at which about 1% of the evaluations overflow is $\bar p$ plus 2.4 to 2.8 $\sqrt{\bar p}$ on all four inputs.
4. [measured] An earlier version of this decision took $m + \lceil 3\sqrt m\,\rceil$ (256, 200, 80 and 64). It removed the overflow from all eight runs of item 3, but the larger capacities of TIP3P 10k and JAC changed their steps by −1.5% to +1.0%, depending on the input and the base, with overflow rare before and after (JAC on main, pinned launch shape: −0.51% NVT and −1.40% NPT). A sweep of the capacity of JAC on main (48, 56, 64; pinned shape; two jobs in opposite orders) gave NVT −0.40% and −0.53%, NPT −0.47% and −1.26%. The input kernel's duration on these rectangular cells moves with the capacity alone, without overflow, by up to 1.1 µs and with either sign (#1067). The rule of this decision leaves those capacities unchanged. On the Trp-cage cells, on the #1053 head, 224 slots gave +3.04% (NVT) and +2.20% (NPT) and 256 gave +2.47% and +1.65% on ff19SB+OPC; 176 and 200 gave +3.35% and +3.21% (NVT) and +1.55% and +1.98% (NPT) on ff14SB+TIP3P (three passes in each of two jobs of opposite orders, launch shape pinned).
5. [derived] The memory cost is the added slots times 28 bytes (a key, a packed binary32 position and charge, a type and an atom ID): 45 × 16 slots (20 KB) on each Trp-cage input; none on TIP3P 10k and JAC.
6. [derived] The capacity is a constant of the compiled TOWERS kernels: the pitch of the slots of a cell and the bound of the primary ranks. The force traversal reads each span from its first slot and count, which do not depend on the pitch, and the pack places the same sorted keys at the same ranks. The force words are therefore the same as before, which §3 checks.
7. [derived] The pack choice keys on the starting population, not on the capacity. AUTO still selects WIDE when the largest population exceeds 128 (D434): WIDE on the Trp-cage cells and COMPACT on TIP3P 10k and JAC. A COMPACT run whose population later exceeds 128 rank-scans that cell, as before.
8. Open: for an inhomogeneous frame, whose $m$ lies far above $\bar p + 2\sqrt{\bar p}$, the rule reduces to the old one and leaves the headroom to the rounding. An adaptive rectangular grid under a barostat (D456) that rebuilds at the reserved count on an axis has larger cells than the starting fine grid, and their populations can exceed the capacity. The overflow chain covers both exactly.

The setup record (log and manifest `effective.towers_shape`) gives `start_maximum_population`, `start_mean_population`, `cell_capacity` and `capacity_rule`. No control-file key is added.

## 3. Validation

1. [measured] Force words. An interposer of the CUDA driver (in the scratch area, not committed) copied the certified force words ($N \times 3$ fixed-point 64-bit integers) after each `towers_finish` launch of 50-step runs in `step_graph = "LAUNCH"`, with PME, RTX 4090. Four runs per input: main, main again, this change (capacities 224, 176, 56 and 48), and main with the capacity lowered 16 slots below the starting maximum (through a variable of the probe build: 192, 144, 40 and 32 slots), so that the overflow chain runs from the first evaluation (the probe counted 21, 24, 114 and 324 overflowing cells in it). The last three took the launch shape that main's setup chose. At the first evaluation the words of all four runs were bitwise equal on Trp-cage ff19SB+OPC, Trp-cage ff14SB+TIP3P, TIP3P 10k and JAC, each in NVT and in NPT: eight inputs, $3N$ words each, none zero on ff19SB+OPC. The earlier capacities of §2 item 4 (256, 200, 80, 64) gave the same result.
2. [measured] The first evaluation of these runs is a force-and-virial evaluation (`towers_force_virial`), so the ordinary `towers_force` kernel was not compared on a common frame. Later evaluations cannot be compared this way: two runs of main already differ in the positions of a few atoms after the first step (in the last bits; 72 of the 8,602 atoms of ff19SB+OPC under NVE with reaction field), and the trajectories separate from there. On the recipe of #1050's validation (reaction field, 200 steps, its starting frame) and on the commit it validated, two runs of that commit now differ at step 200 too, and the starting excluded Coulomb energy they print differs in its last digits from the one #1050's run printed.
3. [measured] The exact overflow path keeps its own coverage: the rebuild test sorts dense fixtures with cells above both network limits against independently sorted keys at an explicit capacity (D434), independent of this rule.
4. The CPU test `test/Driver/towers-height.test` checks the rule on the starting maxima and means of the four inputs and of two synthetic frames (capacities 224, 176, 56, 48, 32 and 120). The old rule gives 208 and 160 for the first two and fails it. `test/Driver/towers-selector-gpu.test` checks on the device that the setup record's `cell_capacity` follows the rule from `start_maximum_population` and `start_mean_population`, and that the first equals the device's maximum population.

## 4. Timing

RTX 4090, 2 fs, the gap-table controls of the four inputs under TOWERS. The launch shape was pinned in every arm to the effective shape of main's setup, so that only the capacity differs.

1. [measured] Whole step. 100,000 steps a run, rate from step 50,000 on, three passes per arm interleaved with main in each of two jobs of opposite orders; mean ± sample SD of the six runs, and the paired change ± SD:

   | Input | Ensemble | Capacity | main (ns/day) | This change (ns/day) | Change |
   |---|---|---|---:|---:|---:|
   | Trp-cage ff19SB+OPC | NVT | 208 → 224 | 1344.7 ± 8.4 | 1369.6 ± 7.4 | +1.86% ± 0.11% |
   | Trp-cage ff19SB+OPC | NPT | 208 → 224 | 888.5 ± 4.9 | 901.2 ± 4.8 | +1.44% ± 0.08% |
   | Trp-cage ff14SB+TIP3P | NVT | 160 → 176 | 1700.5 ± 10.6 | 1740.0 ± 12.9 | +2.32% ± 0.41% |
   | Trp-cage ff14SB+TIP3P | NPT | 160 → 176 | 1158.9 ± 12.4 | 1179.7 ± 11.7 | +1.80% ± 1.38% |
   | TIP3P 10k | NVT | 56 | 2525.6 ± 13.6 | 2526.8 ± 13.2 | +0.05% ± 0.16% |
   | TIP3P 10k | NPT | 56 | 2281.1 ± 12.9 | 2283.1 ± 10.1 | +0.09% ± 0.16% |
   | JAC | NVT | 48 | 1796.6 ± 10.5 | 1795.5 ± 9.2 | −0.06% ± 0.17% |
   | JAC | NPT | 48 | 1503.4 ± 8.9 | 1503.0 ± 9.0 | −0.03% ± 0.17% |

   TIP3P 10k and JAC keep their capacities and compile the same kernels, so their rows are a null control.
2. [measured] Kernels. Nsight Systems, 4,000 steps after an untimed run, median over 4,003 launches of the input kernel (the per-atom `pair_for` launch before each pack) and of `towers_pack`, in µs, two jobs of opposite arm orders (first; second). "#1053" is the head of that PR, with and without this change:

   | Input | main | This change | #1053 | #1053 with this change |
   |---|---|---|---|---|
   | Trp-cage ff19SB+OPC NVT | 12.13 / 7.11; 12.54 / 7.10 | 12.16 / 4.61; 12.54 / 4.74 | 4.96 / 7.01; 5.12 / 7.26 | 3.52 / 4.58; 3.65 / 4.74 |
   | Trp-cage ff19SB+OPC NPT | 12.16 / 7.10; 12.38 / 7.04 | 12.10 / 4.58; 12.54 / 4.77 | 4.99 / 6.88; 5.12 / 7.10 | 3.49 / 4.54; 3.62 / 4.74 |
   | Trp-cage ff14SB+TIP3P NVT | 13.28 / 6.30; 13.25 / 6.46 | 12.22 / 4.19; 12.51 / 4.29 | 4.80 / 6.46; 4.99 / 6.59 | 3.68 / 4.48; 3.68 / 4.54 |
   | Trp-cage ff14SB+TIP3P NPT | 13.15 / 6.34; 12.54 / 6.08 | 12.13 / 4.22; 12.54 / 4.29 | 4.86 / 6.27; 4.99 / 6.40 | 3.36 / 4.13; 3.49 / 4.32 |
   | TIP3P 10k NVT | 3.30 / 2.53; 3.30 / 2.56 | 3.30 / 2.56; 3.17 / 2.46 | 2.53 / 2.37; 2.75 / 2.59 | 2.72 / 2.56; 2.66 / 2.50 |
   | TIP3P 10k NPT | 3.30 / 2.56; 3.33 / 2.56 | 3.30 / 2.53; 3.20 / 2.46 | 3.33 / 2.53; 3.23 / 2.46 | 3.36 / 2.56; 3.26 / 2.50 |
   | JAC NVT | 3.84 / 3.07; 4.03 / 3.17 | 4.00 / 3.17; 3.87 / 3.07 | 3.68 / 3.20; 3.71 / 3.20 | 3.42 / 3.01; 3.68 / 3.17 |
   | JAC NPT | 3.58 / 3.01; 3.55 / 3.04 | 3.49 / 2.98; 3.62 / 3.14 | 3.42 / 2.98; 3.55 / 3.07 | 3.42 / 2.98; 3.58 / 3.07 |

   Each entry is input / pack. On the Trp-cage cells the pack kernel's median falls by 1.8 to 2.5 µs on either base. The input kernel's falls by 1.1 to 1.5 µs on the #1053 head, where it is no longer set by thread 0's geometry; on main that geometry hides it. No launch of these traces took the recovery path (`towers_recover`).
