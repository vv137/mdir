# D[towers-pair-roles]

Recorded at its merge.

**The TOWERS screen drops a candidate whose two particles share no role of the pair region, a role being an input without which the compiler proves every output of the region is zero (a nonzero charge, a type with a nonzero row of the Lennard-Jones table).** Forces, energy and virial are unchanged bit for bit. The order of records, ranks and exclusion blocks is unchanged. Issue #1143, the first step of #1124.

## 1. Why

In four-site water the oxygen carries Lennard-Jones without charge, and the hydrogens and the extra point carry charge without Lennard-Jones. An oxygen and a charged site of another molecule therefore share no interaction. Their pair term is zero at every distance, yet the screen passed the pair and the body ran. On ubiquitin in OPC water at 9 Å these pairs are 35.1 % of the evaluated pairs (the census of #1124).

## 2. The rule

`analyzeTowersPairRoles` (`lib/Conversion/MDExecKernels/TowersRoles.cpp`) reads the IR of the pair region. It finds at most four roles, and proves that every yield (force, energy, virial) is $\pm0$ at a pair whose role sets are disjoint. A role is one of two things:

- a scalar f32 input of the region that is not zero (the charge);
- an i32 type input whose row or column has a nonzero entry, in a rank-2 table of at most 32 types that the region indexes by the types of both endpoints (the C6/C12 table of Lennard-Jones).

Each value of the region gets a set of clauses. A clause is a conjunction of atoms "endpoint $e$ lacks role $c$", and the value is $\pm0$ whenever one of its clauses holds. The rules, derived in Section 4.8 of the paper, are these:

- A product is zero on the clauses of one factor when the other factor is finite. The analysis tracks finiteness: a division by a value that is not a nonzero constant, and a negative power, are not finite.
- A sum is zero only on the conjunction of a clause of each term.
- A select whose condition compares a value with zero is zero where both of its branches are.
- A table entry indexed by the two types is zero when either endpoint lacks the role.

The yields must be zero for each of the $2^{m_\mathrm r}$ choices of one lacking endpoint per role. A region that the analysis does not cover gets no roles, and its screen is the screen of before. Examples are a custom pair expression that does not vanish with the charges, a soft-core term, or an operation that the analysis does not know. No molecule or residue names enter. Virtual sites are particles (D68) and take their own roles.

Each kernel analyzes its own region (force, force with virial, energy, virial). Only a kernel whose region is proven takes the roles. A kernel goes without them for one of three reasons, which it records: the analysis does not prove its region; a role input is not an f32 field or an i32 type indexing a run-time table (the type and capture check of the emitter); or the role arrays would take its tile past 48 KiB of static shared memory. The setup emits every TOWERS kernel of the program at the chosen launch and lists each one's decision in `pair_roles_choice.kernels` (kernel, value, reason), in the log line and the manifest. `pair_roles = "ON"` from the control file refuses a build in which any kernel goes without the roles, at setup and again when the run is lowered; AUTO keeps them where they are proven and records the others.

The limits are four roles per region and 32 types for a table role. A region with more than four roles, or a Lennard-Jones table of more than 32 types, gets no role from the excess: with more than 32 types the Lennard-Jones table gives no role, and AUTO then decides from the charge role alone, which proves nothing for a region whose Lennard-Jones term does not vanish with the charges. No system of the Amber suite reaches that bound (Lennard-Jones types: JAC 16, Factor IX 19, Cellulose 8, STMV 20), nor ubiquitin-OPC (18); a force field with more types (CHARMM36 with many residues, say) takes no roles until the bound is raised.

The finiteness rules take data as finite: a table entry and a loaded value are bounded, and so are $\sqrt{x}$ and a remainder, which the regions take of $r^2\ge0$ and by a nonzero period only. An infinite table entry (an infinite $C_{12}$ with a zero charge, say) would give NaN on the full pair list and zero under the screen; the tables of a force field are finite.

## 3. In the kernel

The stage of each tile writes one role byte per slot. A field role reads the charge from the packed position's fourth word (or from the staged field). A table role reads the slot's type and looks up a per-type role word. Each launch builds that word in shared memory from the table it reads: one strided pass over the $n^2$ entries, an OR of row and column bits, and an atomic OR per warp. A NaN input, or a type outside the table, takes the role, so such a pair is kept.

In the screen, each 32-source group votes one mask per role, with one warp ballot each. The candidate word is ANDed with $\bigvee_{c\in\mathsf r_t}\mathsf b_c$ of the target $t$ before the records are written. The records, the rank partition among the workers, the order of the bits, and the exclusion blocks are unchanged.

The roles take `panel + stripe + 16` more bytes of shared memory, which count against the tile budget. A shape at the edge of its occupancy may therefore need fewer records: on ubiquitin-OPC, `records = 2090` at two blocks of 512 threads per SM fits without roles but not with them. The setup trial takes this into account, and AUTO chose 1600 records there both on `main` and with the roles.

Because the roles are read from the data at every launch, the masks follow any change of charges or tables during a run: the free-energy $\lambda$, a Python update of the parameters, or a compilation reused with new data. No refusal is needed for these.

## 4. Why the bits are unchanged

The pair loop rounds each force component to a Q18 integer word, and keeps the energy and the fused virial in integer limbs. A dropped pair's outputs are $\pm0$, which round to the integer 0, and integer sums do not depend on the order of their terms. The exclusion pass re-evaluates every excluded pair whatever the screen kept, and subtracts the region's value there, which is also $\pm0$ for disjoint roles. Since $u_{ij}\equiv0$ for these pairs, $U$, every force, and the virial are the same sums term by term, and every ensemble average is unchanged.

## 5. Setup and keys

`[execution] towers_shape` takes the field `pair_roles`:

- `"AUTO"` (the default) takes the roles when the force region is proven and two particles of the setup frame share no role. A launch pinned in full that keeps its `blocks_per_sm` only without the roles keeps them off, so an input that ran before still runs (Cellulose with the shape pinned by `step-graph-size.test` is one).
- `"ON"` takes them whenever the region is proven. It is refused otherwise, by `mdir check` and `mdir run`, when there is no force-only region, and when any kernel of the build goes without the roles (section 2).
- `"OFF"` keeps the screen of before.

The log line `MDIR: TOWERS launch shape` and the manifest carry `pair_roles_choice`. It holds the request, the value, the reason, the roles (input number and kind), the particles by role set, and `pairs_sharing_none`. The effective shape gives `pair_roles`, which the replayed `[execution]` of a manifest pins. The shape cache keys the candidates with it, and the compiled module carries the attribute `mdir.towers_pair_roles`. Python takes the field in `Execution.towers_shape`.

On JAC (TIP3P, every particle charged), AUTO keeps the screen without roles.

## 6. Validation

TOWERS runs only in mixed precision and outside deterministic mode (`towersExecutionRefusal`). The comparison is therefore on the integer outputs of TOWERS itself, against `main` (9f446c786). A local instrumentation, not committed, copied them to the host after each launch:

- the force words after the cooperative finish;
- the energy limbs;
- the fused virial limbs.

Only the evaluations at an input frame are comparable. After the first step, the positions depend on the PME spread and the bonded sums, whose atomics add in no fixed order, so two runs of `main` already differ there.

**Bitwise, at the input frame, on an RTX 4090, with pinned identical shapes.** Each case is NVT and NPT (C-rescale) at 2 fs. On ubiquitin-OPC (25,929 particles, 9 Å) the roles were on by AUTO, with the MMA screen, and with SCALAR on the equilibrated frame. On JAC (23,558 atoms, 8 Å) the roles were forced with `ON`, where the masks pass everything. The frames are the input and two later frames (steps 400 and 800 of a `main` run).

| System | Frames | Ensembles | Force words | Energy limbs | Fused virial limbs |
|---|---|---|---|---|---|
| ubiquitin-OPC, MMA | 3 | NVT, NPT | identical (6/6) | identical (6/6) | identical (6/6) |
| ubiquitin-OPC, SCALAR | 1 | NVT | identical | identical | identical |
| JAC, `ON` | 3 | NVT, NPT | identical (6/6) | identical (6/6) | identical (6/6) |

The ubiquitin-OPC rows were rerun after the energy and force-with-virial kernels took the roles as well (`pair_roles_choice.kernels`: `towers_force`, `towers_force_virial` and `towers_energy` all on), against the same `main`: the force words, the energy limbs of both energy evaluations and the fused virial limbs at the input frame are identical in all seven runs.

**Candidates of the screen** (the pairs that the body runs for), at the input frame, at the same pinned shape:

| System | Launch | `main` | Roles | Change |
|---|---|---|---|---|
| ubiquitin-OPC | `towers_force`, mean of the 9 launches of steps 1–9 | 5,275,974 | 3,424,321 | −35.1 % |
| ubiquitin-OPC | `towers_energy`, step 0 | 5,276,209 | 3,424,410 | −35.1 % |
| JAC | `towers_energy`, step 0 | 2,497,351 | 2,497,351 | 0 |
| JAC | `towers_force`, mean of the 9 launches of steps 1–9 | 2,497,853 | 2,497,853 | 0 |

**The test.** `test/Driver/towers-pair-roles-gpu.test` uses alanine dipeptide in OPC water (1,570 particles: 387 with Lennard-Jones alone, 1,161 with charge alone, 22 with both). Under NVT and NPT, with both screens, it checks that the forces on the waters at the input frame are identical bit for bit with and without the roles. The solute's forces and the energies are held within 64 binary32 roundings, because the bonded sums add in no fixed order (an observed 1.1e-5 of 3.6e3 kJ/mol/nm on one atom). It also checks that AUTO takes the roles, and it has a negative test for each refusal: `ON` with a harmonic custom pair term, and an invalid value. Three mutations of the mask, each built and run locally and not committed, fail the test:

| Mutation | Largest difference of a water force (kJ/mol/nm) |
|---|---|
| the charge mask dropped | 3.24e3 |
| the Lennard-Jones mask dropped | 1.32e3 |
| the masks of the roles joined by AND instead of OR | 3.56e3 |

**Timing.** These runs used an RTX 4090 at 2 fs with the AUTO shape, in exclusive jobs. Each job ran `main` and the roles interleaved (main, roles, roles, main in one job and the reverse in the other), two runs each per system. The rate is that of the last third of a 15,000-step run. The `towers_force` time is the median launch of a 120-step trace without its first third. The two jobs ran on two cards whose rates differ by about 4 %, so each ratio is taken within its job.

| System | Quantity | Job 1: `main` | Job 1: roles | Ratio | Job 2: `main` | Job 2: roles | Ratio |
|---|---|---|---|---|---|---|---|
| ubiquitin-OPC NVT | ns/day | 1416.7, 1417.5 | 1496.0, 1490.4 | 1.054 | 1359.1, 1350.8 | 1435.8, 1432.0 | 1.058 |
| ubiquitin-OPC NPT | ns/day | 1054.0, 1056.0 | 1120.0, 1121.3 | 1.062 | 1013.1, 1013.6 | 1076.8, 1077.6 | 1.063 |
| JAC NVT (roles off by AUTO) | ns/day | 1831.7, 1832.7 | 1833.1, 1836.0 | 1.001 | 1761.6, 1762.4 | 1762.5, 1767.3 | 1.002 |
| ubiquitin-OPC NVT | `towers_force` µs | 70.4, 71.0 | 62.7, 62.7 | 0.887 | 71.1, 71.3 | 62.4, 62.8 | 0.880 |
| ubiquitin-OPC NPT | `towers_force` µs | 71.5, 71.5 | 62.7, 62.7 | 0.876 | 71.9, 71.6 | 63.2, 58.7 | 0.849 |
| JAC NVT | `towers_force` µs | 41.9, 41.7 | 41.9, 41.9 | 1.003 | 42.0, 41.9 | 42.0, 42.0 | 1.002 |

The force launch on ubiquitin-OPC is 12 % shorter for 35 % fewer candidates. The screen, the record writes and the stage are unchanged in amount, and gain nothing. The whole step is 5–6 % shorter.
