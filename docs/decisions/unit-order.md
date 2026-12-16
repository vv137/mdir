# D[unit-order]

Recorded at its merge.

**The members of each unit follow one another in the state: under the order by cells (D44) a cell orders its particles by their rank in the order of the units instead of by number, and without it (TOWERS, or `spatial_order = false` with `unit_order = "ON"`) the entry puts the particles once in the order of the units. The order of the units is the order of the input, except that each unit takes the place of its first member, its members in their order of the input. `[execution] unit_order` (`AUTO`, `ON`, `OFF`) chooses it; the choice and the counts of the units go into the record of automatic choices.** Issue #1149.

*Units.* A unit is a group of particles that a kernel takes together: a group of SHAKE (a heavy atom and its hydrogens), a rigid water, a virtual site with the atom that places it. Its anchor is that of D110: the heavy atom, the oxygen, the anchor of the first atom that places the site. A unit is the set of particles with the same anchor at the end of the chain of anchors. The order of the units sorts the particles by (the smallest number of their unit, their number). A particle in no unit keeps its place relative to the others. A unit lies within one molecule, so each molecule keeps its range of places, and an input whose units are contiguous, such as JAC, is left as it is. A first version sorted by (the anchor, whether the particle is not the anchor, its number); it also moved the hydrogen H1 that the cap ACE of Amber lists before its carbon CH3 (the two particles it moved in the dipeptide below), a group that was contiguous, and so changed the rounding of a dipeptide in water for no gain.

*Before.* The fused integration kernel (D110, D111) splits the particles into warps at a stride of $32 - (w - 1)$ places, $w$ the widest group, and moves a boundary past a group whose members follow one another. A group whose members do not follow one another and lie in two warps goes to the second kernel (D481, D482). Under TOWERS the state keeps the order of the input (`program.reorders` is false), and in TYK2 the hydrogens of a residue follow all of its heavy atoms: 470 of its 1,505 groups of SHAKE went to the second kernel at every step. The order by cells puts a particle in the cell of its anchor, so that the members of a group share a cell; the comment of the kernel took that to keep them together. Within the cell, however, the order was by number, and the particles of the cell whose numbers lie between those of the members came between them: at the input coordinates of TYK2, 1,274 groups were not contiguous and 235 lay across warps. JAC, whose hydrogens follow their heavy atoms, had none in either order.

| Order | TYK2 | JAC |
|---|---:|---:|
| Input (TOWERS, `spatial_order = false`) | 470 | 0 |
| Cells, within a cell by number (MATRIX, GROUPS), at the input coordinates | 235 | 0 |
| Cells, within a cell by the order of the units | 0 | 0 |
| The order of the units, fixed | 0 | 0 |

*Order by cells.* `md_exec.spatial_order` orders a cell by an integer field of the particles, `unit_rank`, the place of each in the order of the units, instead of by the identities. The field is permuted with the state as every field is, so each order by cells at a checkpoint segment takes the ranks of the particles where they are. The members of a unit share a cell through their anchor and have consecutive ranks, so no other particle of the cell comes between them. The order is still a function of the positions and the identities alone, so a run that continues from a checkpoint arrives at the order of the run that was not interrupted.

*Fixed order.* Without an order by cells, the entry takes the order of the units once, before anything else: `md_exec.spatial_order` with `ranks` writes each particle to the place of its rank (a permutation, positions not read), and the fields and the tuples are permuted and renumbered as the order by cells does at a segment. A start always receives the state in the order of the input with the identities $0, \dots, n - 1$, so the order is a function of the input alone, and the outputs and checkpoints keep the identities of the input as under the order by cells. TOWERS reads the excluded pairs as the program gives them: each pair ascending, the list sorted, searched by bisection behind a mask of the next 32 numbers. A renumbered relation has neither property, so under a fixed order the program gives the excluded pairs already by their places in the order of the units, sorted, and the entry takes them as they are (`Program::TupleSet::placed`). A first version that left them in the numbers of the input gave an energy at step 0 about five times that of the order of the input. The setup trial of TOWERS builds its program in the order of the input. Langevin dynamics draws its noise by identity, so the random stream does not change.

*Choice.* `AUTO`, the default, takes the order of the units, except with `spatial_order = false`, which asks for the order of the input. `ON` with `spatial_order = false` takes the fixed order. A minimization and a program of frames keep the order of the input, and a distributed run its own domains: there `AUTO` resolves to `OFF` and `ON` is refused. An order of the units that moves no particle leaves the program as it is. The record, in the manifest (`resolved_choices.unit_order`), `mdir check --json`, and the log (`MDIR: unit_order`), holds the request, the value, the reason, the order (`INPUT`, `CELLS`, `CELLS_BY_UNITS`, `UNITS`), the number of units, the widest, the units wider than a warp, and, for an order that does not depend on the positions, the particles moved, the units not contiguous, and the units across boundaries of 32, 128, and 1024 places and across the warps of the integration kernel. `mdir check` prints the units wider than a warp as a count. A unit wider than a warp, a rigid group or a large group of virtual sites, still takes the second kernel, which stays correct for any order.

*Rounding.* The order changes which particle sits at which place, so it changes the order of the sums of the forces and of the reductions, not their terms. In double precision on the CPU, 100 steps of Langevin dynamics of 855 atoms of propane and water give the energies of the order that the order of the units replaces to $10^{-9}$ of the largest magnitude of each column and the state, by identity, to about $10^{-11}$ (bound $10^{-8}$); on a device in the deterministic mode, to about $5\times10^{-13}$. Under TOWERS in mixed precision, 20 steps give the forces to $5\times10^{-5}$ of the largest magnitude and the energies to $3\times10^{-7}$, as much as two runs in the order of the input differ.

*Bitwise.* An input whose units are contiguous runs the program of `main`: in the deterministic mode (MATRIX), 1000 steps of JAC under Langevin dynamics and with velocity rescaling, and 17 of the 19 programs of OPC water with a dipeptide of D482 (400 steps each, double and mixed precision), give rows of the log and checkpoints identical to `main` to the bit; the other two, of Brownian dynamics, stop at step 1 with the same failure of the set `settles` in both builds, with identical rows. The rates and the ensemble averages below were measured with the first key; the orders of JAC and TYK2 are the same under both keys (no hydrogen of either precedes its heavy atom), and 1000 steps of TYK2 in the deterministic mode give identical rows and checkpoints with the two builds.

*Ensemble averages.* NVT Langevin dynamics at 300 K, 2 fs, 50,000 steps from the same input, three seeds per build, the means of the second half of each run (mixed precision, so runs of one build differ as well); the mean over seeds and its standard error:

| System | Structure | $\langle T\rangle$ `main` (K) | this change | $\langle U\rangle$ `main` (kcal/mol) | this change |
|---|---|---:|---:|---:|---:|
| JAC | TOWERS | 299.93 ± 0.32 | 300.38 ± 0.08 | −72,411.6 ± 15.0 | −72,401.7 ± 10.6 |
| JAC | MATRIX | 300.17 ± 0.15 | 300.26 ± 0.23 | −72,396.2 ± 8.7 | −72,388.8 ± 13.2 |
| TYK2 | TOWERS | 300.14 ± 0.25 | 299.90 ± 0.16 | −155,613.2 ± 21.9 | −155,625.7 ± 8.4 |
| TYK2 | MATRIX | 299.97 ± 0.23 | 300.11 ± 0.09 | −155,655.4 ± 16.1 | −155,634.1 ± 26.8 |

Every difference is within 1.4 combined standard errors.

*Rates* (RTX 4090, 2 fs, NVT; the rate of the last third of each run, two runs of each build interleaved in each of two jobs on two devices; µs per step, the mean of the two runs of a job, the two jobs separated by a slash; TOWERS with its shape fixed):

| System | Structure | Thermostat | `main` | this change |
|---|---|---|---:|---:|
| JAC | TOWERS | Langevin | 110.7 / 113.8 | 110.9 / 113.7 |
| JAC | TOWERS | velocity rescaling | 94.8 / 97.8 | 94.6 / 97.6 |
| JAC | MATRIX | Langevin | 138.8 / 143.7 | 138.8 / 143.8 |
| JAC | MATRIX | velocity rescaling | 122.0 / 127.1 | 121.9 / 126.9 |
| TYK2 | TOWERS | Langevin | 240.8 / 247.1 | 215.9 / 221.2 |
| TYK2 | TOWERS | velocity rescaling | 199.1 / 203.9 | 187.3 / 191.8 |
| TYK2 | MATRIX | Langevin | 438.6 / 444.8 | 407.2 / 412.3 |
| TYK2 | MATRIX | velocity rescaling | 388.6 / 392.5 | 374.2 / 378.3 |

JAC, whose program does not change, is within 0.2 µs. TYK2 takes 24.9 to 32.5 µs a step less under Langevin dynamics and 11.8 to 14.4 less with velocity rescaling (TOWERS with Langevin dynamics: 800 instead of 718 ns/day in the first job). A trace of each build of TYK2 puts the difference in the integration kernels (the first kernel and the second together): under TOWERS 68.9 against 48.7 µs a step for the chain of Langevin dynamics and 36.0 against 24.0 for the run of velocity rescaling, with the force kernel of TOWERS within 1.7 µs. The gain is more than the second kernel took alone (D482: 21.9 µs for the four stages); the trace does not separate the two kernels, and the rest is presumably the first kernel, whose warps no longer store the values of the members of listed groups for the second kernel (not measured apart). The excluded pairs that the mask of TOWERS does not cover (a partner more than 32 numbers ahead) fall from 29 to 4 of 69,785, too few to matter.

*Not chosen.* An order by space for TOWERS: TOWERS bins the particles itself at every rebuild, and an order of the state by space adds nothing to it. Padding the partitions to the units: the order makes the units contiguous, so the boundary rule of D110 suffices. The order of the units for distributed runs, whose midpoint ownership would take fewer exceptions, waits for its own validation.

`test/Driver/unit-order.test` (the choice, the record, the refusals, CPU runs against the order of the input); `test/Driver/python-unit-order.test` (the key in Python, the refusal for a program of frames); `test/Driver/unit-order-gpu.test` (no group across warps under TOWERS, the state against the order of the input, a continuation in either order).
