# Roadmap

Status: each row says where its item stands and what comes next, with the
issues that hold the work (#603); the history of an item is its decisions,
in [decisions.md](decisions.md), whose rows hold the measurements. The
results measured as the first milestone was built are in
[validation.md](validation.md), Section 1, and the principles that the work
follows are in [principles.md](principles.md).

**Milestones** (D169; M2 split into M2a and M2b by D195):

| Milestone | Scope | Status |
|---|---|---|
| M1 | An all-atom protein in water with an Amber force field, on one node, CPU and GPU; at least the rate of pmemd.cuda on every system of the Amber suite | Done (D114, 2026-10-02); released as 0.1.0. Under one protocol for both programs (D327) the target holds on every system ([white paper, Section 10](paper/10-performance.md)) |
| M2a | The Python API (Section 6) | Done: items 1 to 8 of [python.md](python.md), Section 4; the last was `observe` in the Python model (D232, #188) |
| M2b | Differentiable simulation: tunable parameters, a frame evaluator with derivative rules, PyTorch then JAX adapters, and trajectory reweighting [[ThalerZavadlav2021]](references.md#thalerzavadlav2021) (Section 6.1) | In progress: the derivative in the tunables (D230, #203), the frame evaluator and its PyTorch adapter, and the JAX adapter on the CPU and on a CUDA device, with a second pass for the derivative in the tunables (D371, D373, D375; three of its six parts). Next: the reweighting example after the single-owner builder line (#719, #568), the rest of JAX, and force matching (#726: the tangent of a potential in the positions is in the IR, D376; the evaluator and the adapters next); the reweighting example of the control file is in (examples/kcl-osmotic, #140) |
| M3 | Learned potentials on one GPU: ML1 steps 1 to 3, the IR of ML4, PaiNN in stages, and MACE in stages (Section 7, D287) | In progress: ML1 (D270, D273, D277), ML4's baselines (D286), its IR (D288, D289), PaiNN in stages (D294, D293) and step 4b (D299, D302, D303, D318, D329), with the outlined body marker contract (D353, #647). Next: the rest of step 4b (#462), MACE in stages (#377) |
| M4 | Distributed execution: ML2, ML3, ML5, and distributed particle mesh Ewald (Section 7) | In progress, ML2 beside M3: `md_dist` in the compiler on an in-process executor (D275, D276, D279, D290, D307, D308, D310, D313, D332), and a trajectory on domains with migration and halo reuse (D399, #38). D447 runs finite-range CPU trajectories from the control file. Next: asynchronous halos (#481, #536), then the transports (#828); ML3, ML5, and distributed PME are planned |

The size sweeps of M3 take boxes of more than 99,999 waters (D339, #550).
Features of classical MD (Section 5) continue between milestones.
Periodic geometry in single and mixed precision uses one binary32-exact cell per step (D443, #966).

TOWERS (#931, D428) rebuilds rectangular and fractional triclinic
grids and evaluates mixed-precision force, energy and direct virial
through compiler entries. The certified path checks narrow sums and
uses two-limb replay on demand before publication. Exclusion replay uses the
closest periodic image. Setup retains the system-based AUTO height rule. At that height it
measures competing eligible launches with the moving rebuild, force and
finish entries, and caches the results (D432); under pressure coupling it
prefers the plain force-only region when available so the launch shape is
tuned for the non-virial steps that dominate the run (D470).
The setup trial and compiled register check use isolated CUDA runtime entries (D463, #1071).
Setup compiles the shared rebuild kernels once per pack mode, checks the grid cache from the pair IR fingerprint before compiling force kernels, and lowers candidate force and stripe-retry GPU modules in parallel across `MDIR_COMPILE_THREADS` (D471); the grid cache keys on device model, SM count, driver, grid/pair specialization, cutoff, and feasible candidates instead of per-card UUID and exact box bits, recording provenance in `cache_source` (D474).
The Python front end exposes TOWERS, its optional shape pins, and the setup
report for segmented simulations (D468, #1071).
Setup reads the initial cell populations and specializes one pack kernel for the run (D434); the primary cell capacity covers the mean starting population $\bar p$ plus $2\sqrt{\bar p}$, so that cells rarely take the serial overflow chain (D461, #1056).
Graph replay of ordinary TOWERS steps (D439) runs under stochastic cell rescaling; the chunk kernels read the cell's launch arguments from a device mirror (D450, #1017). With device coupling, a V-rescale step without output reads nothing on the host, and C-rescale reads its pressures for the new cell (D452, #1026). Next: the new cell of a scaling on the device, which needs grids fixed under a barostat. Programs without an eligible direct region use the derived pair shape. Moving dispatch initializes its topology exclusion index at entry, before the evaluations that use it, and its input kernel recomputes the cell geometry only when the cell changes (D458, #1050).
Moving pressure steps with a compatible virial yield accumulate direct force and virial in one traversal. In D455, with exclusions, their target records cached an exact exclusion window, and each tower block added each nonzero binary64 virial component once.
The slot method accumulates the direct virial during the staged force flush, with Q28 slot forces and exact three-limb cancellation by the exclusion blocks (D457).
Ordinary steps certify and publish the force in one cooperative launch. The force loop reuses the target within each record and selects zero contributions outside the cutoff when its pair region permits (D430). The force grid compacts large exclusion lists and schedules them among the tower splits (D431). D442 extends the screen to Volta and lowers certification votes for both Volta and Turing. On triclinic cells the lateral filter takes a four-axis bound on the distance to the column, and each traversing block converts the binary64 tile geometry once (D453, #1035). The screen drops the candidates whose particles share no role that the pair region proves, such as the oxygen of four-site water with the charged sites of another molecule, with the bits unchanged (D480, #1143; first step of #1124). A Coulomb cutoff below the Lennard-Jones cutoff, `[energy] coulomb_cutoff`, extends that screen to the pairs beyond it; at matched force error it makes TYK2 at most about 1% faster and JAC slower, since the finer mesh and the Lennard-Jones between the two cutoffs cost what it saves, so it is a user option without an automatic choice (D[coulomb-cutoff], #1170; an automatic choice would belong to the planner, #1146). TOWERS remains an explicit choice. Double precision is tracked in #937.
A rectangular (D456) or triclinic (D465) pressure-coupled moving grid can adapt when its fine grid has at most one bin per atom and at least one axis can spare a bin. It uses the fine count while the perpendicular bin width covers the stencil and falls back by one bin on a contracting axis where the stencil still fits.

Physical constants (#805): D394 centralizes C/C++
definitions and derives native and expression coefficients from the exact
SI defining constants and CODATA 2022 permittivity; output bits change.
The shared generated Python module starts with the pressure lifter;
remaining Python consumers and the duplicate-definition check follow in part 2.

## 1. Robustness (under way)

| Item | State and next |
|---|---|
| Robust differentiation (#15) | Done: activity analysis (D182), rule coverage (D183), the f64 checker (D184), singular-point conventions (D185), term names in diagnostics (D186), and declared transposes of `md` with `--md-check-transposes` (D295, #451) |
| Principles of development | Done ([principles.md](principles.md)) |
| Tests under compute-sanitizer; short runs of the Amber suite | Done (`test/Sanitizer`, `test/Scale`) |
| Full-suite wall time (#485) | Done in part: two Slurm shards (D309), the release tier for the long Python matrices (D324, #530). Next: profile the other long Python driver tests |
| Portable device primitive boundary (#558, #433) | In progress: the inventory of NVVM, PTX, and GPU operations with their emitters (D340, [device-primitives.md](device-primitives.md#6-portability-one-target-contract-several-implementations)); the build of the groups is written by a C++ emitter in place of four generated templates (D404, #856); the collection algorithms that the templates and the groups build called by name are typed ops of `md_alg` with a serial definition (D406, #861, step 1); the stages of the builds that several sites wrote by hand, the counting sort with a key region, the append with a capacity, and the plan of a grid, are `md_alg` ops, and the groups build, the spatial order, and the ragged rows are written with them (D407, #864, step 2); the ops of the neighbor builds lowered by a pass of their own after an empty place for collection-level transformations, with determinism requirements and the recorded policy (D408, #866, part 1); the shared collection analysis at that place: the order each consumer requires, propagated to its producer, with a reader of bins that states its order, `md_alg.bin_members`; no sort of `main` is redundant (D409, #866, part 2); the first experiment on the groups build, key fusion, the key buffer, and sort elision, measured with no gain and not merged (D410, #869); the always-legal transformations at that place fire almost nowhere (a census and the peak device memory by owner, D411, #876); the layout contract of a neighbor structure in its type, checked against the requirement of each consumer (D413, #881, step 1 of #877); the loop over pairs over groups as a target-neutral traversal op, `md_alg.traverse_pairs`, with a serial oracle, its schedule called in place (D415, #886, step 2 of #877); the thresholds and launch parameters of the device lowering as tables of tuning policies keyed by the architecture and a device class, with no value changed (D420, #433, step 1). Next: freeing that op from the in-place lowering before any fusion (#888), the staged pattern-set lowering (#866), then the histogram and selection; one operation group per PR behind emitters, one capability and measured-policy record, then the runtime's device calls behind an interface; NVIDIA output stays identical |
| Declared semantic attributes (#607) | In progress: differentiation uses the typed accessors of tuple coordinate kinds and member places (D343), the storage-form module marker has one checked helper (D349, #636), batched stage rows use a checked function attribute (D351, #642), and outlined stage bodies use a checked marker (D353, #647). Next: the remaining stage, storage, transfer, and attribute families, and the ops without a verifier, each a slice of its own |
| Kernels named after their op and their ordinal (D354; before, their line) | Done |
| Device-resident semantic FFT (#580) | Opt-in same-block packed composition with private backward inputs and D358-checked scoped completion (D360, [fft-device-resident.md](fft-device-resident.md)). Host remains the default; native complex views and routing PME through semantic FFTs remain later work |
| Neighbor coverage across IR boundaries (#572) | Implemented for recognized `scf.for` and closed private-function calls, with unresolved boundaries refused (D357, [neighbor-groups.md](neighbor-groups.md)). Current-state freshness is not part of it, and no open issue tracks a proof of it |

| Builder structure (#568) | Complete (D359, D361, D362, D363, D365). Responsibility files and registered term adapters construct every declaration, potential, entry and schedule in one owned native module, with user-input parsing and one serialized consumer handoff. Corpus, order matrix, five bitwise checkpoints, both D309 shards and the model-term tier passed for #719. Next: bonded-term tunables (#730), then the Python term front end (#725); higher-level coupling-op adoption remains #541 ([driver.md](driver.md), Section 2.12) |
| Reports of defects that can be reproduced | Done: `mdir bug-report`, crash reproducers of the passes, versions, an issue template ([debugging.md](debugging.md)) |
| The set of each buffer in the type of the storage form; memory planning as a pass of its own | In progress: field, scratch, tuple-member, and incidence buffers carry their set (D337, #565); the liveness of the storage within the loop over steps, an analysis printed by a test pass: every buffer the loop touches is live through the step, so reuse by lifetime saves only the buffers the loop never touches, 2.64% of STMV's peak (a census, D412, #880); those buffers are now released after the setup, which lowers the peak in use by that bound and the peak with the pool by 0.56% at STMV, since the pool then reused a block only for a request of its size (D414, #885); the pool now serves a request from a larger idle piece and coalesces, deferred (D416, #890), which takes STMV's peak with the pool 5.2% lower and leaves 0.97% of it as slack. Next: set types for the other structural buffers |
| A summary of the effects of each loop op, from which fusion decides | In progress: the loop effect interface (D342, #566). Next: checked summaries shared by fusion, streams, and distribution |
| Copies between host and device ordered by async tokens in the IR (#567) | In progress: the read-only completion and lifetime checker retains immediate waits and deferred readback groups (D358, #579; [runtime.md](runtime.md), Section 5.3). Next: separately measured wait scheduling and scoped runtime synchronization |
| A debug lowering that checks bounds and the residuals of iterative solvers | With the storage types |
| The barostat with positional restraints: a defect | Fixed 2026-10-02 (D124; `reference_scaling`, [validation.md](validation.md#the-barostat-with-positional-restraints-d124)) |
| The conserved energy of the Trotter count under a fast compression | Closed 2026-10-02, not a defect (D92); a run that changes its volume fast is checked with `work = "EXACT"` |
| A build of the driver and runtime under AddressSanitizer and UndefinedBehaviorSanitizer | Done (`scripts/build-sanitized.sh`) |
| The declared external-input set boundary (#607, #625) | The unit marker on `memref.cast` has a named writer and reader; the dialect checks its placement, value, and set provenance (D345). Other semantic attribute families remain in #607. |
| Bonded work units | Experimental in mixed GPU dynamics. Q18 forces and Q32 energies have [scoped, checked int64 sums](decisions/D437.md). Separate and [fused exclusion kernels](decisions/D438.md) reached whole-step parity on JAC and Cellulose in paired measurements. [Decision](decisions/D436.md) |

## 2. The rest of the first milestone

| Stage | State and next |
|---|---|
| M1e | Done (2026-10-02): the readers and renumbering, Amber's formats and conventions (D133), flexible water against sander ([validation.md](validation.md), Section 1) |
| M1f | Done: the terms and dynamics against AmberTools, GROMACS, and CHARMM (white paper, Section 9) |
| M1k | Done (2026-10-03): the Amber suite term by term against pmemd 26 and sander (D133), conservation, volumes at constant pressure, and rates as one model (D134; white paper, Sections 9 and 10) |
| Integrators | Done: leapfrog with everything velocity Verlet has (D76) |
| Comparison on a protein | Done (2026-10-02, `scripts/validation/protein`): ubiquitin in OPC against GROMACS 2026.3 (white paper, Section 10.6) |
| The rest of the step against GROMACS | In part (D118). Recorded spans can replay repeated work between host boundaries as CUDA graphs (D448, #60); `step_graph = "AUTO"` keeps them where GRAPH is not eligible (D466, #1082). The kinetic energy and the factor of a coupling step are decided on the device (D452). Next: the sizes of a build and the cell of a scaling decided on the device, the fused integration kernel, and the kernel of the tuples across warps (with Nsight Compute counters). For eligible runs, AUTO skips graph timing at 408,609 particles or more |
| The CPU target against GROMACS (D267, #359) | In part: the host code at O3 (D269), PME on the host in parallel (D271), a recorded baseline (D333, #552, #549), profiles whose parts come from the compiler's profile map (D398, #840), and the host pair rows in lanes, `lanes(W)` (D402, #554, D267 step 4). Next: `cluster(M, N)` (#549), then the builds of the list and the rest of the step |
| Performance | Done: D78, D79, D80, D81, D83, D87, D429 (#911, reciprocal and direct sums), D449 (#935, the tuples on a third stream, `term_streams`), D262, D283, D285 (#416, #415), D291, D296 (#432), D301 (#422) ([device-primitives.md](device-primitives.md)), D366 (#731, the divisions of f64 pair kernels). Next: one kernel for the kick, drift, and constraints of each group; host synchronization on the device; CUDA graphs; the tile structure (D82, [neighbor-tiles.md](neighbor-tiles.md), stages T1 to T4) |
| Device scan strategies (#420) | In part: the single-pass scan (D321) is opt-in; the three-launch scan stays the default. Next: further sites only with a measured critical path ([device-primitives.md](device-primitives.md)) |
| Device gather strategies (#419) | In part: shared gather emitters (D325, #539). Next: vectorized or transposed loads where measured; tiled gathering at orders 6 and 8 (#411) |
| Barostat integrators | Done: the exact work (D77), the Trotter integrator (D92), the virial of the groups (D116), the ensemble test of two pressures (white paper, Section 9.5), and `work = "AUTO"`, which takes the exact closing steps where the gain of the bonds that are not constrained exceeds the Trotter limit (D469, #1084); intervals of the barostat and of the removal of the motion of the center of mass of their own (D479, #1075). Next: a Trotter step that takes the pressure at the point of the scaling (#1092), and the effective energy of [[Bernetti2020]](references.md#bernetti2020), eq. S11, as a diagnostic |
| CHARMM force fields | Done (D121, D122, [charmm.md](charmm.md)). Next: CHARMM-GUI's triclinic cells and cell files, VSWITCH (done since as D175, F3), the lone pairs of CGenFF, and a bilayer at constant pressure against GROMACS and CHARMM |
| PME stage emitters | Implemented in D427 (#908). The C² splitting and four-point window of #466 build on these stages. |
| Force-only Gaussian PME product (#959) | Implemented for eligible mixed-precision GPU transforms (D433). |
| Prolate PME convolution | D445 applies the selected radial influence in the X transform for either assignment window. |
| Gaussian PME convolution (#961, #1029) | D435 generates five device passes and reduces reciprocal observables in the fused X transform. D451 selects mixed-precision axis FFT on `sm_89` across the measured Gaussian range, including the D435 folding meshes, and allows explicit double-precision evaluation. See [PME](pme.md#five-pass-gaussian-convolution-on-a-device). |
| PME grid axes | TODO: the longest edge as the contiguous axis of the grid, with the tables of D104 and the other stages on the permuted axes ([pme.md](pme.md#the-axes-of-the-grid)) |
| Ewald summation with prolates | Done (D266, #334; measured again with tiles, D282, #336; the direct sum as a table, D280, #380; [pme.md](pme.md#7-the-prolate-kernel-d266), Section 7) |
| Influence functions of P3M (#468) | In part: step 1, `[pme] influence = "P3M"` (D304; a triclinic cell is #475), on a device in the generated transform (D[p3m-fused-fft]). Next: the self-force subtraction, the a priori error estimate and a choice of $(\beta, K, P)$, interlacing, and the prolate kernel with an optimal $G$ (#467) |
| Dual pair lists | Done (D114; the default since D261; D268, #357; skins by measurement, D281, #406; fused pruning, D284, #362; the outer skin of short runs, D467, #1082) |
| Device memory on large systems (#471) | In part: D311, D312, D314, D315, D316, D320 (#517), D330, D331, D364 (#711: the partial sums of the reductions, 24 MiB at 196,608 TIP3P atoms); STMV ×15 (16.01 M atoms) runs on one RTX 4090. Next: ×16, which runs out of memory after step 0 |
| Large-system startup (#520) | In part: D316 and D323 (#525). Next: topology reading, validation, and the rest of the setup (#520) |
| Physical validity ([[Merz2018]](references.md#merz2018)) | Done: the kinetic energy and the ensembles at two temperatures and two pressures, isotropic and semi-isotropic ([validation.md](validation.md#physical-validity), white paper, Section 9.5). Next, in order: two tensions on a bilayer; equipartition between solute and solvent and among motions; $\sigma_E \propto \Delta t^2$ at constant energy |
| Periodic reordering of the state | TODO: the loops over pairs read the order of the last build (D86), the gathers and scatters that of the state; measure the loss over 10 ns of a large system first ([neighbors.md](neighbors.md#the-order-of-the-state)); reorder every N builds if it exceeds about 1% |
| Pairs and lists, next | The direct flush skips zero receipts (D425). Following the compaction measurements (#917), compare the reduction counts of #919 and #913 against this path ([neighbor-groups.md](neighbor-groups.md#next)) |
| Other engines on MDBench | Preliminary (2026-10-02, [validation.md](validation.md#other-engines-on-mdbench)). Next: three repeats on GPU 0 alone, 9naw, runs with other seeds |
| Semi-isotropic barostat | Done (D119). Next: the area per lipid, which needs runs of 100 ns or more |
| Leapfrog stored NPT velocities (#801) | In progress: project the backward half-kick through the constraints before H5MD/checkpoint storage (D393); preserve coupled full-step velocities and trajectories to rounding |

The goal of the first milestone, its history, and the rates of the first
comparison are in [validation.md](validation.md#the-goal-of-the-first-milestone)
(D114, D118, D133, D134).

## Documentation

| Item | State |
|---|---|
| Equations in the Markdown documents written in TeX (`$...$`, `$$...$$`) instead of Unicode text | Done (2026-10-02) |
| A guide for contributors | Done: Appendix B of the white paper, and `CONTRIBUTING.md` |

## 3. White paper, after the first milestone

Written 2026-10-02 ([docs/paper/](paper/README.md)), built as a PDF with
pandoc and tectonic (`scripts/paper/build-pdf.sh`); a change to a method,
an algorithm, or an implementation updates it. The performance of the
suite is measured against pmemd.cuda (the user, 2026-10-01), and the
comparison on a protein (Section 10.6) against GROMACS. Every citation is
checked against its source (docs/references.md), and the figures are
generated from the logs by scripts in the repository.

| Part | State |
|---|---|
| Notation (Section 2) | Done |
| Every method as implemented | TODO: keep the design documents complete in TeX as features land |
| Usage (Appendix C, [C-usage.md](paper/C-usage.md)) | Done (2026-10-03); its section on outputs follows U12 |
| The design, the neighbor algorithms (Section 4: D80, D82, and D89 to D106, among them D95, D97, D99, D100, D105), correctness (the target of D65), performance, precision (Section 7, D75) | Done |
| Related work (Section 11) | Done, every source read on 2026-10-02 ([paper/README.md](paper/README.md#related-work)) |
| The principles of development; limitations and the next milestones | Done |
| A manual of the control file (Appendix A) | Done, checked by `scripts/paper/check-appendix.sh` |
| How to take part (Appendix B) | Done |

## 4. Usability (after the first milestone)

From a review of how a researcher meets MDIR (2026-10-02). The order is
that of the work; P0 is what a production run on a cluster needs.

| # | Item | Priority | State |
|---|---|---|---|
| U1 | `steps` as the total of a run, and `mdir run --continue` | P0 | Done (D129, D172; [driver.md](driver.md), Section 2.7) |
| U2 | Output that continues with the run | P0 | Done (D130, D149) |
| U3 | A stop on SIGTERM, SIGINT, or `--max-walltime` | P0 | Done (D131; exit status 75) |
| U4 | Keep the previous checkpoint | P0 | Done (D132, D173: `<checkpoint>.prev`, `fsync`, SHA-256) |
| U5 | A directory for a run: the log in a file, protection against overwriting, a manifest | P1 | Done (D149, D168; [driver.md](driver.md), Section 2.8) |
| U6 | `mdir check` as a preflight | P1 | Done (2026-10-03, D151) |
| U7 | Errors that say what to do | P1 | Done (2026-10-03, D146; the constraints' step and set, D278, #349) |
| U8 | A quickstart first in the README, and `mdir doctor` | P1 | Done (D155) |
| U9 | Control files of the standard pipeline from `mdir template` | P2 | Done (2026-10-03, D147) |
| U10 | Distribution | P2 | Done in part: the container recipes in `packaging/`, whose kernels are cubins (a driver older than the toolkit cannot compile PTX; D214). 0.2.0 is source only |
| U11 | Many runs of one plan (as GROMACS's `-multidir`) | Later | With `ensemble` |
| U12 | Outputs as one system | P1 | Done (2026-10-03, D149, D151). Not taken: intervals of their own for the files of columns |
| U13 | The cost of a checkpoint on a large system | P1 | Done (#548, D335, D336); the frames are staged and written on a thread of their own (#113, D400). Next: the order of a checkpoint on the device with a copy into pinned memory (#567), and the waits of a row of energies (the readbacks and the D113 overlap on energy steps) |
| U14 | `mdir explain`: one report of the plan, memory, and time of a run (#727) | P1 | Planned |
| U15 | MDIR as a module in other programs: an ASE calculator first, then an external driver (#588) | P1 | Planned |

Not taken: `target = "AUTO"` (a check would pass on one machine and fail
on another, and a large run could fall back to the CPU without a word),
runs without a number of steps (the counts of the schedule are constants of
the program), and checkpoints by the clock (they would break the exact
continuation).

## 5. Features for the purpose of MDIR

MDIR is for general MD, all-atom and coarse-grained, on workstations and
clusters ([decisions.md](decisions.md), Section 1, C1 and C2). What runs of
that kind still lack, in the order of how often they are needed:

| # | Feature | State and next |
|---|---|---|
| F1 | Langevin dynamics (BAOAB) | Done (D135; g-BAOAB with constraints, D265, #268; D263, D264). Next: a thermostat consistent with the shadow Hamiltonian (#118), and the energy exchanged with the bath for a conserved energy |
| F2 | Triclinic cells | Done but the rates (D123, D125 to D127, D241, D242, #258, #263; [triclinic.md](triclinic.md)). Next: P5, pmemd.cuda and GROMACS on the same systems |
| F3 | CHARMM force fields | In part (D121, D122, D127, LJ-PME D162, VSWITCH D175). Missing: lone pairs, the Drude model |
| F4 | Outputs for analysis | In part: XTC (D141), the cell area (D170), H5MD frames (D239, [python-h5md.md](python-h5md.md)). Missing: velocities in the frames of `mdir run`, and the pressure tensor |
| F5 | Restraints beyond positions | Done (D136, D74, D139, D145, D148) |
| F6 | Coarse-grained models: tabulated potentials, Martini from GROMACS topologies, DPD | Missing; part of the purpose from the start |
| F7 | Free energy and enhanced sampling | In part: decoupling with $\partial U/\partial\lambda$ and MBAR (D161, D2), and `observe` (D189, #16). Next: relative transformations, annihilation, Coulomb soft-core, $\lambda(t)$, replica exchange (P4), one pass over the selection's pairs; for #16 profiles, RDF, RMSD, adaptive biases, and a bridge to PLUMED |
| F8 | Learned potentials | Section 7 |
| F9 | The custom forces of OpenMM beyond tuples | In progress (D137, D138, D139, D140, D142, D143, D144, D150, D152, D160, D165, D178, D188, #67). Next: the triplets' GPU kernel, selections, topology, and bond order (D160); the first reduction inside the loop of the sums (D150); GROMACS's seven-column tables for F6; a Python front end that produces the same term IR (#725, after #568; Section 6.1) |
| F10 | Thermostats, integrators, and barostats beyond M1 | In progress (D163; D163a with D206, D163b, D163c). Next, as designs: multiple time steps ([[Tuckerman1992]](references.md#tuckerman1992), [dynamics.md](dynamics.md#multiple-time-steps)), a flexible cell with the pressure tensor (F4), and the couplings as ops of `dyn` (#541, D326, [dynamics.md](dynamics.md), Section 2.2) for M2b and the fusion of #356, whose ops of the thermostats, of the removal of the motion of the center of mass, and of the barostat exist (steps 2a and 2b) |
| F11 | The modifiers of the Lennard-Jones of systems prepared for GROMACS | In part: `POTENTIAL_SHIFT`, `FORCE_SWITCH`, and the potential switch `POTENTIAL_SWITCH` (D478, #1073), against a rerun of GROMACS 2026.3. Open: whether to read them from an mdp file, which the control file states instead ([driver.md](driver.md); a question on the PR of #1073) |

## 6. Python API (M2a)

D195 splits M2 in two: M2a is this section, the Python API as planned in
[python.md](python.md) (D187, with the maintainer's rulings of 2026-10-04);
M2b is Section 6.1. M2a is done; each part is a decision and a document:

| Part | Decisions and documents |
|---|---|
| Preparation, loading, compiling, host arrays | D191 ([python-model.md](python-model.md)), D192 ([python-compile.md](python-compile.md)), D193 (#78, [python-arrays.md](python-arrays.md)) |
| Persistent simulations and their ownership | D196 (#85, [python-segments.md](python-segments.md)), D199 (#89, [jit-invariants.md](jit-invariants.md)), D211 (#147), D215 (#135) |
| Velocities, restraints, units, minimization | D198 (#92, [python-velocities-restraints.md](python-velocities-restraints.md)), D200 (#95, [python-units.md](python-units.md)), D202 (#91, [python-minimize.md](python-minimize.md)), D219 (#106), D274 (#369) |
| Reporters and the example | D207 (#109, [python-reporters.md](python-reporters.md)); `examples/ala3/run.py` (#82) |
| Compile reuse for run arguments (#810, step G) | Dynamics entries take the outer loop count and random seed at run time. Compiled intervals remain part of the program (D464, [compile-cache.md](compile-cache.md#run-length-and-random-seed)) |
| The compile cache | D212 (#142, [compile-cache.md](compile-cache.md)), D214 (#148), D217 (#163), D227 (#162), D234 (#196), D236 (#236); on by default, keyed by the build (D397, #826); `mdir run` uses the owned JIT and caches host code (D462, #99) |
| Tunable parameters | D213 (#130, [python-tunable.md](python-tunable.md)), D226 (#160) |
| The model's terms and settings | D222 (#161), D232 and D233 (#188, [python-observe.md](python-observe.md)), D245 (#270; the default `AUTO` since D261, #350), D246 (#279), D247 (#275), D248 (#281), D249 (#278) |
| Views, borrows, topology, checkpoints, the package | D220 (#131, [python-dlpack.md](python-dlpack.md)), D229 (#136), D238 (#206), D244 (#254), D221 (#120, [python-topology.md](python-topology.md)), D223 (#132, [python-checkpoints.md](python-checkpoints.md)), D228 (#133, [python-package.md](python-package.md)) |

M2 covers a documented classical subset; conda follows later. The design
follows a reading of OpenMM's Python layer
([python.md](python.md#a-reading-of-openmms-python-layer)): both front ends,
the control file and Python, produce the same IR and share one validation.

| Item | Design |
|---|---|
| Loading | `mdir.load_amber`, `mdir.load_gromacs`: topology, parameters, positions, cell; nothing about the run. Later an import of an OpenMM `System` for the supported subset |
| Topology | `loaded.topology`, `system.topology`, `program.topology`: read-only copies, `select(mask)`, `to_openmm()` (done, D221) |
| Physics apart from execution | `System`, the integrator and the ensemble, and `Execution` as typed objects, not strings |
| An explicit compile | `mdir.compile(...)` returns an immutable program and its plan; a change afterwards marks it stale. Tunable parameters do not recompile |
| Runs and reporters | `sim.run(n)` runs segments to the next report of any reporter, with the writers of the driver in C++ and the GIL released |
| State | `state()` (host copies in the order of the input), `view()` (DLPack, leases, P16), and `borrow()` with `commit()` (D229) |
| Errors | Typed: input, compile, unsupported, simulation |
| Checkpoints | The H5MD checkpoint of the driver, with the hashes of the model and the plan; one format |

Future MLIP work integrates PyTorch/JAX automatic differentiation
(maintainer, 2026-10-04): evaluation and parameters stay apart from the
ownership of a simulation, and framework adapters need explicit derivative
rules and validated derivatives. This does not claim training or
trajectory differentiation in the initial M3 inference deliverable.

### 6.1 Differentiable simulation (M2b)

Fitting the parameters of a potential to measured averages, as Differentiable
Trajectory Reweighting does [[ThalerZavadlav2021]](references.md#thalerzavadlav2021),
needs no derivative through the trajectory. Frames $S_i$ sampled at
$\hat\theta$ are reweighted to $\theta$ by
$w_i = \mathrm{softmax}_i[-\beta(U_\theta(S_i) - U_{\hat\theta}(S_i))]$,
and $\langle O\rangle_\theta = \sum_i w_i O_i$. Automatic differentiation of
that expression in the framework gives the gradient,
$\langle\partial O/\partial\theta\rangle - \beta(\langle O\,\partial U/\partial\theta\rangle - \langle O\rangle\langle\partial U/\partial\theta\rangle)$,
so MDIR need provide only two things: a sampler, which is not
differentiated, and an evaluator of $U_\theta$, the virial, and observables
at stored frames, with a derivative rule in $\theta$.

| Item | State and next |
|---|---|
| Tunable parameters | Done in M2a (D213, D226); their derivatives in M2b (D230, #203, [python-gradient.md](python-gradient.md); the tails' derivatives D209; the charges under PME, D231): the host applies the chain rule, not an IR of the derived quantities (maintainer, PR #205) |
| Frame evaluator | Done ([python-frames.md](python-frames.md)): D240 (#249, the multi-point evaluation of #87, with D161 and D230), D238, D239, D243 (#264), D251 (#291), D252 (#313); its starts made cheap by D253 (#294), D255 (#316), D254 (#324), D256 (#328), D257 (#295), D258 (#326) ([python-segments.md](python-segments.md), [device-tuples.md](device-tuples.md)). Next: the metatomic shape of #138 |
| Device batch entry of #138 PR 1 | Internal builder mode and `deviceBatch` configuration reserved (D378), host form by default; scoped caller, private DLPack entry, mapped and derived parameter updates, LJ/PME and custom pair-tail corrections, device energy/gradient/strain/row/auxiliary writes and contractions implemented in D386; derivative-output preconditions, caller input errors, locked statistics and side-stream readback lifetimes checked; focused batching, theta-update, correction, independent finite-difference and zero numerical host-transfer checks passed; final-head gates precede readiness in #765 |
| Frames on disk | Done (D239, #251, [python-h5md.md](python-h5md.md)); XTC frames for reweighting: #264 |
| Adapters | PyTorch done: `mdir.torch.evaluate`, a `torch.library.custom_op` with `register_autograd` (maintainer, PR #250; first written here as `torch.autograd.Function`). JAX, part 1 of 6 done (D371, #138 Ruling 20): `mdir.jax.energy_fn(program)(params, positions, cell)`, a `jax.custom_jvp` (not `custom_vjp`, so that forward mode and #726 work) over one primitive lowered through `jax.ffi`, on the CPU on the existing loop of frames; part 3 done (D373): the target `"CUDA"`, on the same loop, staged through the host on XLA's stream; part 4 done (D375): `jacobian="recompute"`, a second pass that keeps no Jacobian in the tunables. Next: the batch boundary on the device (which removes the staging and moves the accumulation of the second pass there), `aux`, and `mdir.jax.jax_md`; one framework-neutral contract with DLPack buffers (maintainer, 2026-10-05) |
| Reweighting | The flagship example of M2b-1 (the maintainer, 2026-11-04): [examples/kcl-osmotic](../examples/kcl-osmotic/README.md) (#140) fits the K–Cl σ' of the Joung–Cheatham ions in TIP3P to the osmotic pressure of KCl(aq) at about 2 m and holds 1 m out, reweighting exactly from two columns of `observe` per row (the correction is linear in $C_{12}$ and $C_6$), with the effective sample size limiting each step. Next: the same loop in the framework through the frame evaluator; the fit of the radial distribution function and the density of water stays as a check of that machinery |
| Force matching (#726) | Design accepted (Ruling 21): the gradient of a loss on the forces is the derivative in the tunables of $\sum_i \dot{\mathbf x}_i\cdot\partial U/\partial\mathbf x_i$, by the path of D230, reverse mode first. Part A done: `md-differentiate` builds that tangent of a potential in the positions from its sums, with the requests `tangent` and `tangent_derivative(n)` of `md.evaluate` (D376, [ops.md](ops.md) Section 5.3.2); pairs, tuples, and terms of the absolute positions. Part C(i) done: the reciprocal sum, whose tangent differentiates in a number that the charges depend on from two reciprocal sums per number, its derivative in the charge of each particle refused (D379). Part B done: the product program of the evaluator (D380's configuration) and `FrameEnergies.vjp(positions=)`, the product of a cotangent on $\partial U/\partial\mathbf x$ with the mixed derivative, the host applying the cotangent of the energy with D230's chain rule (D381); virtual sites and the charges as a field with PME refused. Part E done: in `mdir.torch` the gradient in the positions, an output or taken with `create_graph=True`, is differentiable in `theta` by that product; the derivative in the cell is refused where a backward needs it (D382). The derivative in the positions (#771), part 1 done: `vjp(..., gradients=("tunables", "positions"))` gives $g\,\nabla U + \mathsf H\bar{\mathbf G}$ for pair terms, tuples, and terms of the positions, from a variant of the product program; the reciprocal sum and virtual sites are refused by name (D383). Part 2 done: virtual sites in the product in $\boldsymbol\theta$ (linear ones and the extra points of Amber, by the tangent of their placement) and linear ones in the derivative in the positions, the forces spread; the extra points of Amber are refused there until the curvature of their placement is formed (D384). That curvature done: the extra points of Amber take the derivative in the positions, through `vjp` and `mdir.torch`, by the derivative of their spread along the cotangent (D387). Part 4 done: in `mdir.torch` the positions and the cell are nodes of the graph of their own, so `grad(loss, x)` and a `backward()` that reaches the positions take that derivative, refused by the name of a term without it only where a backward takes the positions, and the private question of D382 to the engine of autograd goes (D385). Part F done: forward mode in the tunables of the gradient in the positions, `FrameEnergies.jvp(tangent)`, the gradient of the derivative of `@tunable` along directions of its values from a third program of frames, with the charges under PME by two sums for all entries (D389). Next: the reciprocal sum (#771), and the JAX rules (D, with #138's second pass), which refuse every second derivative until then. Forward mode through `mdir.torch` raises `UnsupportedError` by name, where it gave a silent zero tangent (D391, #777). |
| A Python front end for energy terms (#725) | Design: pair, tuple, and field terms written in Python produce the same term IR as the control file's custom terms, with one validation; after #568 |
| Tunable force-field bonded coefficients (#730) | Proper periodic-dihedral coefficients, updates and derivatives use explicit topology-row maps (D372); impropers, angles, bonds and CMAP need their own later designs. The Python term front end (#725) follows this work |
| Further targets | Free energies through `[free_energy]` ($\partial\Delta G/\partial\theta$ from $\langle\partial U/\partial\theta\rangle$ or MBAR weights), the pressure through the derivative of the virial, the relative entropy of coarse-grained models |

Learned potentials (M3) keep their parameters in the framework: MDIR
samples, and the framework model evaluates $U_\theta$ at the frames. M2b
depends on M2a's segments, device views, and tunable parameters (D213),
and on buffers that stay on the device (D215).

## 7. Learned potentials (M3) and distributed execution (M4)

D169 splits this section between two milestones, as D287 (the rulings on
#377 of 2026-10-16 and 2026-10-17) sets them: ML1 steps 1 to 3, the IR of
ML4, PaiNN in stages, and MACE in stages close M3 (MACE is required); ML2,
ML3, PaiNN and MACE on two GPUs, ML5, and distributed particle mesh Ewald
close M4. A milestone orders completion, not the start of work: ML2 runs
in parallel with M3. The direction is D166 and D167 (2026-10-03);
[the architecture plan](future-architecture-plan.md#adopted-scope-and-first-deliverable)
holds the contracts, the sequence (Allegro, then PaiNN, then MACE), the
scope of the first deliverable (one local MLIP on one GPU, then on two GPUs
sharing one system), and the [layers and external AD](future-architecture-plan.md#external-ad-and-execution-layers).
Classical MD keeps its features, validation, and baselines, with no MLIP
backend required.

| Milestone | Work | Completion evidence |
|---|---|---|
| ML1 | One compatible Allegro artifact through the optional metatomic adapter and versioned potential/neighbor contract; retain external AD and tensor backend | On one GPU, energy, per-particle forces, and stress/virial agree with the original backend under declared tolerances; coordinate/cell finite differences and short NVE run; record artifact/backend identity, units, species, precision, copies, and synchronization; unsupported outputs rejected; classical builds still work without the adapter |
| ML2 | Dependency graph, ownership and periodic images, coverage and freshness; fixed two-domain LJ, then EAM and reverse contribution routing; CPU ranks before GPUs | Energy, forces, and virial agree with one domain; migration, rebuilds, boundaries, uneven/empty domains, and exactly-once accumulation tested; inspectable schedules and negative tests for missing transfers, stale intermediates, and invalid completion |
| ML3 | The ML1 local model on two GPUs using the ML2 ownership and transfer contract | Same artifact, weights, precision, and outputs as ML1; one/two-GPU agreement against the original backend including migration and short-run conservation; peak memory and full-step time recorded, without requiring a speedup; completes the first deliverable |
| Prolate cutoff continuity | Configurable endpoint constraints and assignment, with cutoff-factored evaluation for eight terms (D440, [PME](pme.md#cutoff-continuity-of-the-prolate-splitting)); the automatic grid of the B-spline window by its mesh error estimate (D444, #985, [PME](pme.md#the-grid-of-the-b-spline-window)). |
| ML4 | PaiNN with an opaque path and declared stages/differentiable communication, then MACE using the same contracts; external AD generates backward; semantic import is optional | Communication adjoint checks and same-model comparison of enlarged coordinate halos and per-layer feature exchange, including reverse derivatives and saved-value lifetimes; energy/force/virial agreement and measurements of bytes, messages, redundant work, memory, and full-step time; for PaiNN and MACE in stages, peak memory and the largest system that fits on one GPU, for the same model, each against the original backend |
| ML5 | Bounded legal-plan selection and measured overlap | Fixed-plan baselines and tuning cost reported; one/two/four-GPU strong and weak scaling; multiple nodes before a cluster claim; checked preconditions and an off switch for each optimization |

| Track | State and next |
|---|---|
| ML1 | Done: the TorchScript backend with chunks (D270, [metatomic-ml1.md](metatomic-ml1.md#9-what-the-first-pr-built-d270)), minimization and constant pressure (D272), the AOTInductor backend (D273), the pair list from MDIR's structures (D277). Next: the CPU target |
| ML4 | In progress: the baselines (D286, [ml4-baselines.md](ml4-baselines.md)), the IR (D288, D289, [ml4-ir.md](ml4-ir.md)), PaiNN in stages, step 4a (D294, D293), and step 4b's fusion, cuBLAS products, row sums, short reductions, and f64 fields (D299, D302, D303, D318, D329). Next: AOTInductor bodies, store against recompute, and the two-ended scatter (#462); MACE in stages (#377) |
| ML2 | In progress ([distributed-ml2.md](distributed-ml2.md)): the dialect and the in-process oracle (D275), the program from the global potential (D276), EAM (D279), loops through `md_exec` (D290), the factor grid (D307, #476), the schedule proof (D308, #483), halo events (D310, #490), migration primitives (D313, #494), center partitions and filters (D317, #496, #535, #499), the collective skin predicate (D332, #542), and the step state `md_dist.state` with the witness of coverage, migration of every carried field, and a trajectory on domains (D399, #38). D447 connects that state to CPU velocity Verlet, interval telemetry and particle-order checkpoints. Deterministic CPU pair reductions use checked integer words across grids. Next: interior work before the wait (#536); asynchronous transport (#481); the transports of #828, several GPUs, then the classical track of #31 with bonded terms across domains (#41, #831) |
| Distributed PME (#452) | In progress: the execution-level transform (D306, #480), the semantic transform (D319, #502), and its storage (D341, #526). The [reciprocal composition design](reciprocal-primitives.md), D388, is approved with spread/gather transposes, nonlinear rules for C(ii)/HVP-3, per-slice precision tables, and #778's tangent retained pending slice 3. Implementation, reciprocal routing, and distributed grid transfer remain open (#452). Slice 1 provides [structured stencils](reciprocal-stencils.md), D390, a shared window body, linear transposes/JVPs and explicit continuous-operand refusals. Slice 2's [grid composition](reciprocal-grid.md), D392, adds structured grid maps, paired reductions and their JVP/VJP expansion; the opt-in Gaussian chain and its admission gates are in progress. Composed continuous derivatives and transfer of grids follow. Ordinary reciprocal execution remains unchanged |
| ML3, ML5 | Planned. A four-GPU measurement follows ML3's gate. Distributed PME, global attention or charge solvers, constraints across domains, training, arbitrary PyTorch/JAX import, and trajectory differentiation remain outside ML5 |
| Companion work | A persistent kernel cache and runnable compiled artifacts, with keys of the model, the backend, and the plan choices that change code; same-plan continuation first |
| NEP and qNEP (#583) | Designed ([nep.md](nep.md), D356): NEP4 from GPUMD's `nep.txt` as one gather of moments and a neural stage of each atom, no triplets. Next: NEP4 against GPUMD and calorine after step 3 of #568 (#584), then qNEP's charges through `md.reciprocal` (#585) |

To bring into line with the detailed plan: [decisions.md](decisions.md),
Section 7 still tags the dependency interface M2b, which A14 moved into M1.
(The first design's description of the plan as an ordered list of stages,
and of `mlff`'s op families, was removed from
[architecture.md](architecture.md) by #587.)

## 8. Analysis

Simple observables run at the speed of reading a file; what went wrong in
the comparisons of this work was never the arithmetic, but images,
frame indices, column orders, and definitions
([validation.md](validation.md#analysis-tools-on-mdbench)).

| # | Item | State |
|---|---|---|
| A1 | Frames correct by construction: molecules whole and the solute in one image, from the graph of bonds and constraints that MDIR holds; the step, the time, and the cell in each frame; the count of images of each molecule for an exact unwrapping (mean square displacements); velocities on request (F4) | Missing; with U2 |
| A2 | Observables of the run, compiled into the program and sharing its loops: radial distributions from the pair list, density profiles along an axis, the pressure tensor and the lateral pressure profile, order parameters, the interaction energy between two selections (protein and RNA), the distribution of the kinetic energy for the tests of [[Merz2018]](references.md#merz2018); summed in `f64`, with block averages and their errors | Missing. The interaction energy and the lateral pressure need the forces of the run, which a program of analysis has only through a rerun |
| A3 | `mdir analyze`: the same kernels over frames read from files: the energies of frames term by term (a rerun), observables of pairs on the device, the matrix of RMSDs between frames by QCP [[Theobald2005]](references.md#theobald2005) on the device | Missing |
| A4 | Exchange rather than reimplementation: frames to MDTraj, MDAnalysis, and PyTorch through the DLPack views of the Python API (Section 6); each observable of A2 and A3 validated against cpptraj and GROMACS as the terms are, its definition written down | Missing |

Not taken: reimplementing the actions of cpptraj. A device pays where pairs
are involved, where all pairs of frames are (clustering), or where the
frames never reach a file.

The first runtime-interface slice of #558 stage 2 is #623: a shared, versioned neighbor-group slot contract, with descriptor-driven extents and range checks (D350).
