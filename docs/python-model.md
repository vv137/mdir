# Shared model for M2 (D191)

Native implementation of the first item of `python.md` (#74, PR #75).
This PR provides the native C++ model layer for subsequent Python bindings.
It does not provide an importable Python package. The optional bindings and
lowering contribution is [python-compile.md](python-compile.md)
(D192).

## Contract

Owned `LoadedData` captures Amber, GROMACS, or CHARMM topology, coordinates, optional
velocities, cell, and source contents. Loading neither draws velocities nor
initializes CUDA. Physics (`model::System`) and `InitialState` are separate
values, copied from loaded data. Public quantities use nm, ps, kJ/mol, bar,
amu, K, e, and radians. Cells use the driver's reduced lower-triangular convention.
No mutable arrays are shared between loaded data, physics, or prepared runs.

Typed `Integrator`, `Ensemble`, and `Execution` select a fixed CLI-compatible
schedule for parity testing. Persistent arbitrary segments follow in the
third implementation PR. Execution retains a nonnegative logical device under `CUDA_VISIBLE_DEVICES`.
Device resolution follows in the compilation PR; this layer never changes
the process's CUDA device.

The initial subset is imported classical topology terms (Lennard-Jones,
cutoff Coulomb and PME, harmonic bonds/angles, periodic dihedrals, harmonic
impropers, Urey-Bradley, CMAP, special 1-4 pairs, exclusions, SHAKE/SETTLE,
and the two supported three-parent virtual-site kinds). Velocity Verlet,
leapfrog, minimization, NVE, stochastic velocity rescaling NVT, and isotropic
stochastic cell rescaling NPT are included, on CPU/GPU, mixed/double (the
semi-isotropic and the anisotropic coupling and the works of the barostat
since D247, [python-segments.md](python-segments.md); Langevin dynamics, a
Nosé–Hoover chain, and Brownian dynamics since D249,
[below](#the-thermostats-and-brownian-dynamics)).
Basic custom pair and tuple expressions are included with MD-unit coordinate
and energy adaptation at the boundary. Other expression families, implicit
solvent, free energy, LJPME, other barostats, and single precision
are deferred and refused. Existing CLI support stays available.

Shared validation checks loaded array shapes, finite values, type and
particle identities before any preparation indexes them. Prepared object
models use the same constraint resolution, cell checks, and IR builder as
file models. Input and unsupported errors carry distinct native error kinds;
the binding PR maps them to Python exceptions.

No control-file keys, checkpoint formats, output formats, or overwrite
behavior change. Model preparation and IR construction create no reports.

## Future MLIP differentiation

The maintainer requested future PyTorch/JAX automatic differentiation on
2026-10-04. Sampling and differentiable energy/observable evaluation have
separate contracts; this is an extension requirement, not an implementation.
Physics, parameters and initial state remain explicit values apart from
execution ownership. Backend adapters must retain parameter identity and
provide energy/force/virial evaluation with explicit derivative contracts
(VJP/JVP and any required higher derivatives). Do not silently coerce framework
tensors to host arrays in those adapters. Current native vectors are owned
classical input values; future framework tensor and parameter-tree adapters
belong at a separate evaluation boundary.

DLPack carries storage and stream synchronization, not an autograd graph.
Framework integrations require explicit PyTorch autograd or JAX derivative
rules, differentiated arguments, units, dtype/device and lifetime contracts.
Gradient evaluation on a fixed state, parameter differentiation (including
force-matching derivatives), ensemble reweighting, and differentiation through
a trajectory are distinct capabilities to validate separately. The initial
M2 model provides no framework import, gradients or trajectory differentiation;
no PyTorch/JAX dependency is added to classical builds.

CHARMM loading accepts XPLOR PSF, CRD, and ordered RTF/PRM/stream parameter
files. Since CRD contains no cell, periodic loading takes an explicit reduced
cell in nm and rotates symmetric-frame positions through the same helper as
the CLI. A zero cell permits nonperiodic loading. Water recognition defaults
to TIP3 for CHARMM and WAT for Amber; GROMACS preserves its SETTLE records.

## Native signatures and limits

The declarations are in `include/mdir/Driver/Model.h`. `loadAmber`,
`loadGromacs` (with includes/defines), and `loadCharmm` return `LoadedData`.
`makeSystem` strips coordinates/cell from copied topology; `makeState`
returns positions, optional velocities, and the reduced cell. Positions and
velocities are flattened `(N, 3)` f64 host arrays in input order. Topology
contains zero-based particle/type identities. The native values are mutable;
`prepare` deep-copies them. Structural version/stale tracking is required
before the compilation service exposes reusable programs to Python.

Custom pairs initially accept constants and optional two selection masks,
without type mixing; their tails enter the correction for the dispersion as
in the control file (D209), and a term can leave it
([below](#the-correction-for-the-dispersion)). Tuple expressions have
arity two, three or four and one value of each parameter per tuple. Pair and
bond `r` is nm, angle/dihedral `theta` is radians, energy is kJ/mol. At the
legacy builder boundary, coordinate variables and the energy expression are
converted; numerical parameter values retain their stated MD meaning.
PME uses spline order four (six and eight since D246) and
automatic or explicit grids (at least eight points on each axis). The object model's defaults are stated in the header;
file defaults remain unchanged. Bath pressures use bar and compressibility
uses inverse bar. The temporary fixed schedule obeys the CLI's coupling
multiples; arbitrary counts belong to the segment PR.

Validation: native CPU/GPU-target mixed/double tests compare semantic IR,
fields, tables, tuple members/parameters, constraints and initial state
against file input. Ownership and malformed input are checked on both paths.
A custom spring at 0.3 nm with rest length 0.2 nm and coefficient
100 kJ/mol/nm² gives 1 kJ/mol (tolerance 1e-13), and its central-difference
derivative gives 20 kJ/mol/nm (tolerance 1e-7). These are analytic checks of
the unit boundary, not a claim of Python runtime execution. The unchanged
numerical builder retains the existing independent term-oracle suite.


Drawn velocities and typed positional restraints extend this model
(D198,
[python-velocities-restraints.md](python-velocities-restraints.md)):
`drawVelocities` prepares the system as `prepare` does and calls the CLI's
`assignVelocities`, and `System::restraints` with `restraintReference`
become the control's `[[restraints]]`.

## Terms of the positions and `observe`

`System.external_terms` holds `mdir.ExternalTerm` values, the control
file's `[[energy.external]]` (D148, D233): an expression in
`x`, `y`, `z` (nm) and the charge `q`, in kJ/mol, over the particles of a
mask or of an array of indices, with constants, and `scaling` under a
barostat (D154). Pair, tuple, and external terms take `observe`, the control
file's key (D189, D232): `None`, or a list of constants whose
derivatives are observed with the term's energy. See
[python-observe.md](python-observe.md).

## The correction for the dispersion

D222 (#161) gives the Python model the two parts of the
control file's `dispersion_correction` that it lacked (D209, D210).

| Python | Control file | Meaning |
|---|---|---|
| `System.dispersion` not set (`dispersion_given` is `False`) | no `dispersion_correction` in `[energy]` | `EnergyPressure`; a pair term whose tail diverges or that reads `t` is left out with the warning `pair_tail_left_out`; off without a periodic cell; off with a switch, with the warning `dispersion_switched` |
| `System.dispersion = DispersionCorrection.EnergyPressure` | `dispersion_correction = "ENERGY_PRESSURE"` | on; such a term is an `InputError` naming it; refused without a periodic cell and with a switch |
| `System.dispersion = DispersionCorrection.None_` | `"NONE"` | off |
| `PairTerm.dispersion = None` (default) | no key in `[[energy.pair]]` | the term follows the system |
| `PairTerm.dispersion = DispersionCorrection.None_` | `dispersion_correction = "NONE"` in the term | the term's tail is left out, silently |
| `PairTerm.dispersion = DispersionCorrection.EnergyPressure` | `"ENERGY_PRESSURE"` in the term | the term asks for its tail: a divergent tail is an error, and so is the system's correction off |

Python's `None` and `DispersionCorrection.None_` differ as an absent key
and `"NONE"` do. Setting `System.dispersion` to `None` restores the default;
reading it gives the value, `EnergyPressure` by default. Leaving a term out
omits only its long-range estimate; its energy, forces, and virial within
the cutoff are unchanged. `mdir.compile` raises `pair_tail_left_out` and
`dispersion_switched` as `UserWarning`s, whose messages, like those of a
refused tail, name `PairTerm.dispersion` rather than the control-file key;
a value other than a `DispersionCorrection` or `None` is a `TypeError`; and `Program.plan["dispersion"]` is
`{"correction", "given", "pair_terms"}`, the last a dict from each pair
term's name to whether its tail is in the correction. A tunable
(D213) of a term left out may take any value; for a term in the
correction, an update that would make its tail diverge is refused, as
before.

The numbers are the builder's: the model hands it the control structure of
the control file. With a switch (`Truncation.Switch`, `ForceSwitch`, ...),
which takes part of the potential below the cutoff that the correction
would leave out, the control file refuses the correction even by default.
The Python model refuses it when it is set and, by default, turns it off
with the warning `dispersion_switched`, so that the default `System`, whose
truncation was `Switch` then, still compiled (the maintainer's choice on PR
#187; since D248 the default is a plain cutoff, with the
correction on). Before, it kept the correction under a switch.

Validation (`python-dispersion.test`, `-gpu.test`, `Inputs/python_dispersion.py`),
on the 60 A + 60 B mixture of `pair-dispersion.test` with the term
$-c_8/r^8 - a e^{-r/l}/r^4$ over A-A and A-B, $r_c$ = 12 Å, under a plain
cutoff and `Truncation.Shift`, CPU and GPU, double and mixed:

| Check | Reference | Result | Tolerance |
|---|---|---|---|
| Potential, trace of the virial, and pressure at step 0, with the default, an explicit correction, the term's request, its opt-out, and the correction off | `mdir run` on the same input, its energy file (6 decimals of kcal/mol and atm) | equal to the printed digits | 1.5e-6 relative |
| Explicit correction and term's request against the default | the default | equal to the bit | 0 |
| Default less opt-out: the term's tail, $\nu(4\pi/V)N_\text{pairs}\int_{r_c}^\infty r^2u\,dr$ (and under the shift $+\nu(4\pi/3V)N_\text{pairs}f r_c^3u(r_c)$) | Simpson's rule in $\ln r$ of `check_pair_tail.py` | energy −0.033825540 kcal/mol (cutoff), −0.088177850 (shift), within 3.4e-13 relative | 1e-9 (double), 1e-5 (mixed) |
| Its trace of the virial, $-\nu(4\pi/V)N_\text{pairs}\int r^3u'\,dr$, the same under the shift | the same | −0.270926137 kcal/mol, within 3.5e-13 | the same |
| Its pressure, $\mathrm{tr}\,\mathsf W/3V$ | the same | −0.191478708 bar, within 2.0e-12 | the same |
| $-c_8/(l^5r^3)$, a divergent tail | `mdir check` refuses it under `ENERGY_PRESSURE` in `[energy]` or in the term | `InputError` naming the term in both; by default one warning, energies equal to the opt-out and to `mdir run` | |
| No cell; a switch | the control file | default off without a cell, explicit refused; explicit with a switch refused; by default with a switch off, one warning, energies equal to those with the correction set off | |
| Messages and types | | a refused tail and the warning name `PairTerm.dispersion`; a string or an integer is a `TypeError` | |
| Tunable exponent $p$ of $-c_8/r^p$ updated from 8 to 3 | | taken by a term left out; refused by a term in the correction | |

The differences of the default and the opt-out agree in mixed precision as
in double: the tails are host constants in double, and the two runs
evaluate the same pairs within the cutoff.

## The groups and the dual list

D245 (#270) gives the Python model the two keys of the control
file that select the neighbor structure of the loops over pairs: the
groups of 16 particles that share a list (D89,
[neighbor-groups.md](neighbor-groups.md)) and the dual list (D114). Until then a
Python simulation had the neighbor matrix alone, and the rates of
`mdir run` with the groups could not be had from Python.

| Python | Control file | Values |
|---|---|---|
| `Execution.term_streams` | `[execution] term_streams` | `"SINGLE"` (default), `"RECIPROCAL"`, or `"TERMS"` (D449). `Program.plan` records the resolved value as `term_streams` and the request as `term_streams_requested`. |
| `Execution.step_graph` | `[execution] step_graph` | `"LAUNCH"` (default), `"GRAPH"`, or `"AUTO"`; `"SPANS"`, the default of `mdir run`, is refused (D448). Segmented simulations resolve AUTO to LAUNCH and refuse GRAPH. `Program.plan` records the resolved value and the reason for AUTO. |
| `Execution.neighbor_structure` | `[execution] neighbor_structure` | `mdir.NeighborStructure.Auto` (the default, D261), `mdir.NeighborStructure.Matrix`, `mdir.NeighborStructure.Groups`, or `mdir.NeighborStructure.Towers` (periodic GPU mixed precision with deterministic mode off, D468) |
| `Execution.towers_shape` | `[execution] towers_shape` | `mdir.Auto` (default), or a dict of optional pins with the same keys and values as the inline table. Reading it back preserves the given keys and values. |
| `System.pruned_distance` | `[energy] pruned_distance` | a length in nm or a unit quantity (D200), between `System.cutoff` and `System.pairlist_distance`; `0`, the default, keeps one list, and under `Auto` is the key not given: groups that `Auto` takes have the inner reach of the control file; or `mdir.Auto`, as `"AUTO"` (D281) |
| `System.pairlist_distance` | `[energy] pairlist_distance` | a length in nm or a unit quantity; `None`, the default, follows the cutoff; or `mdir.Auto`, as `"AUTO"` of the control file (D281): the reaches that an earlier `mdir run` of the same key cached, else the defaults. A Python simulation measures no candidates |

Each is where the control file has it: `neighbor_structure` is a key of
`[execution]`, and `pruned_distance` a key of `[energy]` beside
`pairlist_distance`, with which it is checked and which is
`System.pairlist_distance`. Both are entries of the group `execution` of a
checkpoint's fingerprint, as `mdir run` files them (D172): they decide how
the forces are found, not what they are. `InitialState.draw_velocities`,
which prepares the system for the default execution, leaves the dual list
out: the draw does not read the lists.

`mdir.compile` refuses what `mdir check` refuses, with its words and
`model` for the path of the file, as `InputError`:

| Case | Message |
|---|---|
| `Groups` with `Target.CPU`, or with `Execution.deterministic` | `model: 'neighbor_structure = "GROUPS"' needs 'target = "GPU"' and not 'deterministic'` |
| `Towers` with a CPU target or a precision other than mixed | `TOWERS requires the GPU target and mixed precision` |
| `pruned_distance` with `Matrix`, or with `Auto` on the CPU or in the deterministic mode | `model: 'pruned_distance' keeps a dual list, which needs 'neighbor_structure = "GROUPS"', or "AUTO" on a GPU and not 'deterministic'` |
| `pruned_distance` not between the cutoff and the pairlist distance | `model: 'pruned_distance' is not between 'cutoff' and 'pairlist_distance'` |
| a negative or non-finite `pruned_distance` | `System.pruned_distance must be positive, or 0 for one list` |
| a pairlist distance above 0.999 of the least edge of the cell, the least of $a_x, b_y, c_z$ of a triclinic one (D242) | the builder's, with the distances in Å: `'pairlist_distance', 26 Å, exceeds 0.999 of the least edge of the cell, 25.3716 Å, the most that the groups take` |

Which loops take the groups is the choice of `md-exec-choose-neighbors`,
as under `mdir run`: those whose values all have an exchange contract
(D89). The others keep the matrix, and the program then builds both; the
loops of the derivative in the tunables (`System.tunable_gradient`, D230)
are such loops. A structure that stays a matrix keeps one list under a
dual list: only the groups have an inner list to prune. Before, the
refresh of such a matrix kept the test of an inner list that it does not
have, and the lowering refused the program (`'md_exec.reference_positions'
op takes the configuration of the pruning of a dual list, which only a
structure of groups keeps`); `md-exec-choose-neighbors` now takes the
reach and the test of the inner list from the refreshes of the structures
that it leaves as matrices
(`test/Dialect/MDExec/Transforms/choose-neighbors.mlir`).

`Program.plan["neighbor_structure"]` is `"matrix"`, `"groups"`, or `"towers"`, the
structure that the program builds (`Auto` resolved for the system;
D261), `Program.plan["neighbor_structure_requested"]` what was
asked (`"auto"`, `"matrix"`, `"groups"`, or `"towers"`, the
`neighbor_structure_requested` of a manifest of `mdir run`),
`Program.plan["neighbor_structure_reason"]` why (`"given"`, or the words of
the log of `mdir run`), `Program.plan["rigid_units"]` the route of the rigid units, `"units"` or `"general"`,
with `["rigid_units_requested"]` (`"AUTO"`, `"ON"`, `"OFF"`),
`["rigid_units_reason"]`, and `["rigid_units_kinds"]` the numbers of the kinds
taken (D424), `Program.plan["pairlist_distance"]` the reach of the
lists in nm, and `Program.plan["pruned_distance"]` the reach of the inner
list in nm, `0.0` without one; `Program.plan["pairlist_distance_source"]`
and `["pruned_distance_source"]` where each came from (`"given"`,
`"default"`, `"rule"`, or `"cached"`; `"rule"` is the outer reach of the
rule of short runs where `NeighborStructure.Auto` chose the groups,
D467), and `["skin_reason"]` why (D281), and
`["skin_cache_key"]` the key of the cache of the skins where a run reads
that cache (`mdir.Auto` reaches, the groups on a GPU outside the
deterministic mode), else `None` with the reason in
`["skin_cache_key_reason"]`. The key names the build (D401): a
clean build by its commit, LLVM, and the LLVM options of the command line,
so the extension takes the choice that `mdir run` of the same clean build
cached; a dirty build (or one whose state is unknown) by the build ID of
its image as well, and the extension is an image of its own, so it does
not take the choice of the `mdir` of a dirty build. `Program.pipeline` has
`md-exec-choose-neighbors{kind=groups}` and the `prune-skin` of
`md-exec-reuse-neighbors`, so the key of the code that a `Program` keeps
(D236), which holds the pipeline and the module, tells the structures
apart.

For a TOWERS program, `Program.plan["towers_shape"]` holds the same setup
report as `effective.towers_shape` in the run manifest, and
`Program.plan["towers_cell_height"]` holds the resolved `"FULL"` or
`"HALF"`. These keys appear only on TOWERS programs. The requested
`[execution] towers_shape` is an execution entry of the checkpoint
fingerprint when given.

**What follows the structure.**

- *A writable borrow.* A commit of a cell asks, for a program with the
  groups, that the pairlist distance be at most 0.999 of the least edge of
  the committed cell (D242, [python-dlpack.md](python-dlpack.md)). The
  check stood after a return for orthorhombic cells and so held for
  triclinic cells alone; no Python program had the groups, so nothing
  reached it. It now holds for both kinds of cell, as D242 states.
- *A barostat.* The runtime fails the part in which the barostat takes an
  edge below the pairlist distance over 0.999, with the message of
  `mdir run` (`SimulationError`; the cell of before the part is restored,
  D225).
- *The frame evaluator* (D240). A frame begins an activation, whose
  structures are built for its positions and its cell: frames far from
  each other and in other cells are evaluated as with the matrix. The
  energy of a frame is that of the potential `@tunable`, whose loops
  keep the matrix (above), so it is the number of the program with the
  matrix; the virial is of the loops of the forces, over the groups.
- *Tunables.* An update and `gradient()` are those of the matrix; the
  loops of the derivative keep the matrix (above).
- *Checkpoints.* The fingerprint has `[execution] neighbor_structure` when
  the field was set and `[energy] pruned_distance` when there is a dual
  list, so `mdir run --continue` takes a checkpoint of a Python simulation
  with the same keys and a Python simulation one of `mdir run` without a
  note; a continuation with another structure or reach is the same run
  with other execution, with a note that names the keys (D223).
- *The deterministic mode* refuses the groups (D89): their atomic
  additions have no fixed order. Nothing with the groups is equal to the
  bit, in either front end.

**The order of the particles.** A Python simulation puts its particles
in the order of their positions where an activation begins
(`Execution.reorder`, [python-segments.md](python-segments.md)) and not
again; `mdir run` does so at its start and at each of its checkpoints
(#125). The measurement of #270 finds no rate in the order: `mdir run`
with `spatial_order = false`, which keeps the order of the input
throughout, is as fast as with it, within 0.004 ms a step, with the
matrix, the groups, and the dual list on the three systems below, because
every build sorts the particles into its own order of places (D86), which
is what the loops over pairs read. Sorting again in the course of a
Python simulation, outside the deterministic mode, is therefore not
added; #125 stays a question of the deterministic mode.

**Validation** (`python-groups*.test`, `Inputs/python_groups.py`; the
dipeptide in 382 waters, 1,168 particles, PME on $32^3$, SHAKE and SETTLE,
velocity Verlet at 1 fs; GPU; the largest difference seen and the
tolerance of the test, relative to the larger magnitude of each number
unless a unit is given):

| Check | Reference | Double | Tolerance | Mixed | Tolerance |
|---|---|---|---|---|---|
| Energies at the start: the groups, the groups with `neighbor_capacity = 1`, the dual list (11 Å, pruned at 9.3 Å) | a Python simulation with the matrix | 0 | 1e-10 | 1.3e-7 | 2e-5 |
| Forces at the start, kJ/mol/nm (largest force 1737) | the same | 1.1e-12 | 1e-7 | 5.8e-4 | 0.5 |
| Energies at 5 rows over 100 steps | the same | 4.5e-12 | 1e-7 | 3.9e-5 | 5e-3 |
| Rows of the energy file over 100 steps, Python with the groups and with the dual list | `mdir run` of the same control | 0 (equal to the 6 decimals of the file) | 1e-7 | 1.1e-4 | 5e-3 |
| The same, `mdir run` against a second run of itself | | 0 | 1e-7 | 7.7e-5 | 5e-3 |
| Positions after 100 steps, nm | `mdir run`, its checkpoint | 2.2e-13 | 1e-8 | 6.2e-7 | 1e-3 |
| Two simulations of one `Program`, the second with the code of the first (`program_reused`), energies after 20 steps | each other | 1.9e-13 | 1e-7 | 2.3e-6 | 5e-3 |
| A commit of the cell and the positions scaled by 1.01 through a borrow, energies; forces in kJ/mol/nm | a simulation compiled at that state | 0; 4.6e-13 | 1e-10; 1e-7 | 7.3e-9; 2.4e-4 | 2e-5; 0.5 |
| A commit of a cell of 0.75 of the first (least edge 1.905 nm, reach 2 nm) | | `InputError`, the state unchanged; the matrix takes it | | the same | |
| After an update of the tunables (22 charges times 1.05, $\epsilon$ of the pair OW-OW times 0.9): energies; `gradient()`, relative to its largest entry | a Python simulation with the matrix | 0; 2.8e-16 | 1e-10; 1e-9 | 2.9e-7; 2.2e-7 | 2e-5; 1e-3 |
| The frame evaluator over 5 frames (the start, the state 200 steps later, the start, the later state in a cell 2% wider, the start): energy; virial; `vjp` | the evaluator of the program with the matrix | 0; 3.5e-16; 2.9e-16 | 1e-10; 1e-8; 1e-9 | 6.2e-9; 1.4e-7; 1.2e-7 | 2e-5; 1e-3; 1e-3 |
| The same frame again, after frames far from it | its first evaluation | 0 | 1e-10 | 0 | 2e-5 |
| NPT with the dual list, a checkpoint at step 20 of 40: Python to `mdir run --continue`; `mdir run` to Python, without a note; Python with the dual list to Python with one list and with the matrix, with a note that names the keys. Positions at step 40, nm | the Python run that did not stop | 3.1e-14 | 1e-8 | 8.8e-8 | 1e-3 |
| The potential of every frame of 216 argon atoms under a barostat that shrinks the cell, reach 1.7 nm (0.77 to 0.89 of the edge), cube and tilted, one list and dual (`python-groups-reach-gpu.test`) | the sum in NumPy over every image of every pair within the cutoff | 0 of 79 frames differ by more than 1e-5 kcal/mol | | | |
| The same with a reach of 2.0 nm; of 2.3 nm in the tilted cell | | the part fails with the runtime's message; `compile` refuses with the builder's | | | |

In mixed precision the forces are f32 and two runs part as two runs of
`mdir run` do: a Python simulation follows `mdir run` as closely as
`mdir run` follows itself. Not to the bit: see above.

**Rates** (#270; one RTX 3090, GPU 0 alone, mixed precision, the settings
of the Amber suite's script that the Python model can state, the second
half of one run of 200,000, 60,000, and 20,000 steps; ms per step):

| System | Ensemble | `mdir run`, matrix | Python, matrix | `mdir run`, groups | Python, groups | `mdir run`, dual list | Python, dual list |
|---|---|---|---|---|---|---|---|
| Dipeptide (1,168) | NVE | 0.075 | 0.074 | 0.112 | 0.111 | 0.100 | 0.100 |
| | NPT | 0.087 | 0.087 | 0.112 | 0.114 | 0.106 | 0.107 |
| JAC (23,558) | NVE | 0.258 | 0.259 | 0.218 | 0.218 | 0.205 | 0.206 |
| | NPT | 0.276 | 0.276 | 0.234 | 0.234 | 0.223 | 0.224 |
| Factor IX (90,906) | NVE | 0.853 | 0.855 | 0.650 | 0.650 | 0.598 | 0.600 |
| | NPT | 0.890 | 0.888 | 0.682 | 0.681 | 0.631 | 0.631 |

The matrix and the groups have a pairlist distance of 10 Å; the dual list
11 Å with the inner list at 8.6 Å, as the suite's script sets it. With one
structure the two front ends run at one rate, within 1%; what a Python
simulation lacked was the structure. Parts of 100 steps cost nothing that
the timing resolves, and a step of energy every 100 steps 0.002 to 0.005
ms a step in either front end. The default stayed the matrix here: on the
dipeptide the groups are the slower structure. The choice by the size of
the system (G3 of the roadmap) is `NeighborStructure.Auto`, the default
since D261, which `prepare` resolves with the function of `mdir
run`.
## The influence function and the order of PME, and the analytic bonds

D246 (#279, from the inventory of #270). Two settings of
the Amber suite's script had no field in the Python model, so a Python run
could not compute the suite's model exactly, and `System.pme_order` took 4
alone.

| Python | Control file | Values |
|---|---|---|
| `System.pme_influence` | `[pme] influence` | `mdir.PMEInfluence.SPME` (the default), `mdir.PMEInfluence.Optimal` (D134), `mdir.PMEInfluence.P3M` (D304; a rectangular cell only) |
| `System.analytic_bonds` | `[constraints] analytic_bonds` | `False` (the default), `True`: a group of SHAKE of one bond is projected in closed form |
| `System.pme_order` | `[pme] order` | 4 (the default), 6, or 8; before, 4 alone |
| `System.pme_kernel` | `[pme] kernel` | `mdir.PMEKernel.Gaussian` (the default), `mdir.PMEKernel.Prolate` (D266); with a prolate window, `pme_order` takes 5 to 8 and defaults to 6, and `pme_spacing` follows the bandwidth unless set, as the control file |
| `System.pme_continuity` | `[pme] continuity` | Prolate cutoff continuity, 0 (default) through 3 |
| `System.pme_basis_terms` | `[pme] basis_terms` | Even Legendre terms from $k+2$ to 40. Omitting it uses the original density at zero continuity and eight terms otherwise. |
| `System.pme_window` | `[pme] window` | `"PROLATE"` (default at zero continuity) or `"BSPLINE"` (default otherwise, order 4) |
| `System.pme_bandwidth` | `[pme] bandwidth` | 0 (from `pme_tolerance`); prolate only |
| `System.pme_window_bandwidth` | `[pme] window_bandwidth` | 0 ($c(\varepsilon/2)$); prolate only |

Another order is an `InputError` with the words of the control file,
`model: expected 4, 6, or 8 for 'order'`; a value of `pme_influence` that
is not of the enumeration is a `TypeError`. The fingerprint of a checkpoint
has `[pme] influence` and `[constraints] analytic_bonds` when the field
was set, as it has `[pme] order`. The model hands the builder the control
structure of the control file: no program or kernel is new.

**Validation** (`python-pme-fields.test`, `-gpu.test`,
`Inputs/python_pme_fields.py`): the dipeptide in 382 waters, PME on
$32^3$, SHAKE and SETTLE, velocity Verlet at 2 fs, NVE from drawn
velocities, in the deterministic mode, on the CPU and a GPU, in double and
in mixed precision; five cases: the optimal influence function, the
analytic bonds, the orders 6 and 8, and the suite's two settings together.

| Check | Reference | Result | Tolerance |
|---|---|---|---|
| The potential at step 0 | the row of the energy file of `mdir run` with the keys (6 decimals of kcal/mol) | within 4.7e-7 kcal/mol | 1e-6 |
| Positions, velocities, and forces after 20 steps | the checkpoint of `mdir run` | equal to the bit, each case | 0 |
| The fingerprint of the checkpoint | that of `mdir run` | equal | equal |
| The potential at step 0 or the positions after 20 steps | the run without the setting | differ, each case: the field acts | more than 0 |
## Learned potentials

D270 (#137, [metatomic-ml1.md](metatomic-ml1.md)). A
learned potential is a term of the Python model as it is of the control
file, through the same plugin and its C boundary:

| Python | Control file | Values |
|---|---|---|
| `System.models` | `[[energy.model]]` | a list of `mdir.ModelTerm(name, path, backend="METATOMIC", centers_per_call=0, stage_field_precision="")` |
| `ModelTerm.path` | `path` | the artifact; a relative path is taken relative to the working directory when the program is compiled |
| `ModelTerm.backend` | `backend` | `"METATOMIC"`, a TorchScript artifact of metatomic; `"AOTI"`, an AOTInductor package of the `nequip` package (D273, [metatomic-ml1.md](metatomic-ml1.md#11-the-aotinductor-backend-d273)); `"STAGES"`, an MLIR staged model (D294) |
| `ModelTerm.centers_per_call` | `centers_per_call` | 0 (the whole system in one call), or the centers of one call, for a model that declares that it is local |
| `ModelTerm.stage_field_precision` | `stage_field_precision` | Empty (default f32 storage for staged features in mixed mode) or `"DOUBLE"` (f64 feature and adjoint field storage, D329); only for `backend="STAGES"` |

A `Simulation` of a program with a model term imports `torch` before the
plugin is loaded, so that the plugin takes the libtorch of the imported
module, and refuses a plugin that was built against another version of torch
(`mdir.UnsupportedError`): a process never holds two libtorch.
`Simulation.model_energies()` gives the energy (kJ/mol) and the virial
tensor $\mathsf W = -\partial E/\partial\boldsymbol\varepsilon$ (kJ/mol, a
3 × 3 array) of the last evaluation of the models, those of the last step;
the energy and the trace of the virial are in `State.energies` as well.
A minimization and a barostat take the model (D272). The
refusals are those of the control file (the deterministic mode, free
energy, `observe`, tunables, the CPU target,
constraints, virtual sites, more than one model), checked by the same
`validateControl` and builder. The fingerprint has `[python] models`.

## The defaults are those of the control file

D248 (#281; the maintainer's decision on the inventory of
#270). Where the Python model and the control file had different defaults
for one setting, the Python model takes the control file's: a system given
to both front ends with nothing beyond its inputs is one model. Before, it
was two.

| Setting | Before | Now, as the control file without the key | To get the old model |
|---|---|---|---|
| `System.truncation` | `Truncation.Switch` | `Truncation.None_`, a plain cutoff | `system.truncation = mdir.Truncation.Switch` |
| `System.switch_distance` | 1.0 nm | the cutoff (no switch); it follows `System.cutoff` until it is set | `system.switch_distance = 1.0` |
| The correction for the dispersion, in effect | off, with the warning `dispersion_switched` (the default switch turned it off) | on (`EnergyPressure`), without a warning | follows from the switch; or `system.dispersion = mdir.DispersionCorrection.None_` |
| `System.pairlist_distance` | 1.35 nm | 0.15 nm beyond the cutoff; it follows `System.cutoff` until it is set (equal at the default cutoff) | `system.pairlist_distance = 1.35` |
| `Ensemble.com_period` | 0: the motion of the center of mass is never removed | `None`: with a thermostat every `coupling_period`, without one never | `ensemble.com_period = 0` |
| `Ensemble.coupling_period` (since D249) | 10 | `None`: every 10 steps, or `com_period` where given; under Langevin dynamics 10 with a barostat and no period without one | `ensemble.coupling_period = 10` |
| A state without velocities | begins at rest | takes the velocities that `mdir run` draws: at `Ensemble.temperature`, with `Ensemble.seed` | `state.velocities = numpy.zeros((N, 3))` |

- *The truncation.* The control file without `lennard_jones_modifier` and
  `switch_distance` has a plain cutoff. The old default, the generic
  switch from 1.0 nm, was a model that `mdir run` cannot state with a
  topology (it refuses the generic switch there). `Truncation.Switch`
  stays available when set, a model of Python alone.
- *`switch_distance` and `pairlist_distance`.* Not set, they follow
  `System.cutoff` as absent keys do; reading gives the value in effect and
  `None` restores the default. The pairlist distance is computed as the
  control file computes it, in Å, so that both front ends hold the same
  double. With `ForceSwitch` and the other switches `switch_distance` must
  be set below the cutoff, as in the control file.
- *The correction for the dispersion* was on by default and turned off by
  the default switch ([above](#the-correction-for-the-dispersion)); with a
  plain cutoff it is on, as under `mdir run`, and the default model
  compiles without a warning.
- *`com_period`.* `None` hands the control the absent key, which it
  resolves: under a thermostat the motion is removed when the thermostat
  acts, without one never. `0` says never; a number under a thermostat
  must equal `coupling_period`, as `center_of_mass_interval` must equal
  `interval`.
- *Velocities.* `mdir run` draws velocities when its coordinates give none
  (not for a minimization, which begins at rest): from the
  Maxwell-Boltzmann distribution at `[ensemble] temperature` with
  `[dynamics] seed`, which is the seed of the coupling too. `mdir.compile`
  does the same for an `InitialState` without velocities, with
  `Ensemble.temperature` and `Ensemble.seed`: the numbers of `mdir run`,
  and of `state.draw_velocities(system, ensemble.temperature,
  ensemble.seed)`. Velocities that are given are kept, zeros among them:
  `state.velocities = numpy.zeros((N, 3))` begins at rest.
  `InitialState.from_state(state, velocities=False)` gives a state
  without velocities, which is then drawn.

The fingerprint of a checkpoint writes an entry for a setting that was
given, as the control file writes a key
([python-checkpoints.md](python-checkpoints.md)). The fingerprint took the
default cutoff, 1.2 nm, for different from the 12 Å of an absent key (two
doubles compared in nm) and recorded `[energy] cutoff` for every default
model; it compares in Å now.

**Validation** (`python-defaults*.test`, `Inputs/python_defaults.py`): the
dipeptide in 382 waters given to both front ends with nothing beyond the
files, the ensemble, the periodic boundary, and the deterministic mode: no
cutoff, no reach, no truncation, no velocities, no periods.

| Check | Reference | Result | Tolerance |
|---|---|---|---|
| Potential, kinetic, and total energy at step 0, NVE, NVT, and NPT | the row of the energy file of `mdir run` (6 decimals of kcal/mol) | within 4.7e-7 kcal/mol | 1e-6 |
| Positions, velocities, forces, and the cell after 20 steps, the three ensembles, CPU and GPU, double and mixed | the checkpoint of `mdir run` | equal to the bit | 0 |
| The fingerprint of the checkpoint | that of `mdir run` | equal | equal |
| The fields: the defaults, that the two distances follow the cutoff until set, `None` | | as stated above | |
| The model of before, stated with the last column of the table | | compiles with the one warning `dispersion_switched`, begins at rest, and its potential differs from the default model's by 61.6 kJ/mol | |

## The thermostats and Brownian dynamics

D249 (#278; from the inventory of #270). The Python model
had stochastic velocity rescaling alone, implied by `Ensemble.kind`. It
takes the thermostats of the control file and Brownian dynamics now, with
the names, the values, and the refusals of the control file:

| Python | Control file | Values |
|---|---|---|
| `Ensemble.thermostat` | `[thermostat] method` | `mdir.ThermostatMethod.VRescale` (the default, stochastic velocity rescaling), `Langevin` (Langevin dynamics by the middle scheme, with constraints g-BAOAB, D135, D265), `NoseHoover` (a Nosé–Hoover chain, D163a) |
| `Ensemble.friction` | `[thermostat] friction` | 1/ps, or a unit quantity; `None` by default. Langevin dynamics needs it; the other two refuse it |
| `Ensemble.chain_length` | `[thermostat] chain_length` | the thermostats of a Nosé–Hoover chain: 3 by default, at least 1 |
| `Ensemble.tau_t` | `[thermostat] time_constant` | ps, for `VRescale` and `NoseHoover` (the period of the chain); Langevin dynamics refuses it |
| `Ensemble.coupling_period` | `[thermostat] interval` | steps; `None` by default, the control file without the key (below) |
| `Integrator.method` | `[dynamics] integrator` | `mdir.IntegratorMethod.Brownian` is accepted (D163b) |
| `Integrator.friction` | `[dynamics] friction` | 1/ps, or a unit quantity; `None` by default. Brownian dynamics needs it; the other integrators refuse it |

- *The default method.* The control file has none: `method` must be
  written. The model keeps stochastic velocity rescaling, which
  `EnsembleKind.NVT` and `NPT` implied before the field, so no program of
  before changes.
- *Without a thermostat* (`EnsembleKind.NVE`) the fields of the thermostat
  are not read, as `tau_t` is not, and as those of the barostat are not
  without one (D247).
- *Brownian dynamics* is stated as in the control file:
  `Integrator.method = IntegratorMethod.Brownian` with
  `Integrator.friction`, and `Ensemble.kind = EnsembleKind.NVT`, whose
  `temperature` is that of the bath. It has no thermostat, no barostat, and
  no momentum whose removal `com_period` could ask for. Its velocities are
  the displacements of a step over the time step, and its energies have no
  kinetic energy, temperature, total, or conserved energy
  ([driver.md](driver.md)).
- *The two frictions* are two keys in the control file, of `[dynamics]`
  and of `[thermostat]`, and two fields here, so that one given for the
  other is refused as the file refuses it.
- *`coupling_period`* read 10 until it was set; it reads `None` now and
  hands the control the absent key, which it resolves as for the control
  file: every 10 steps, or `com_period` where that is given and not 0.
  Under Langevin dynamics, which acts in every step, the period paces only
  the barostat and the removal of the motion of the center of mass: 10
  with a barostat, and none (0) without one, so that a part of a run may
  end at any step. A number is the key `interval`; 0 is accepted where the
  file accepts it, under Langevin dynamics at constant volume. For
  stochastic velocity rescaling an ensemble that does not set the field
  is the program of before. This follows D248: a setting left out is the
  control file without its key.
- *Velocities.* A state without velocities takes those that `mdir run`
  draws (D248), scaled to the temperature for the degrees of freedom of
  the ensemble: Langevin dynamics without a removal of the motion of the
  center of mass, and Brownian dynamics, do not keep the momentum and
  have three more than the other ensembles. `State.draw_velocities` draws
  for a system that keeps its momentum, so under these two it gives
  velocities scaled by another factor than those that `mdir.compile`
  draws; leave the state without velocities to get the run of `mdir run`.

**Refusals**, as `InputError` of `mdir.compile`, with the words of the
reader of the control file and `model` for its path:

| Case | Message |
|---|---|
| `Langevin` without `friction` | `model: expected 'friction' in [thermostat], in 1/ps` |
| `friction` with `VRescale` or `NoseHoover` | `model: 'friction' is for "LANGEVIN"; this thermostat takes 'time_constant', in ps` |
| `tau_t` with `Langevin` | `model: 'time_constant' is for "V-RESCALE" and "NOSE-HOOVER"; Langevin dynamics takes 'friction', in 1/ps` |
| `chain_length` without `NoseHoover` | `model: 'chain_length' is for "NOSE-HOOVER"` |
| a friction that is not positive; a chain shorter than 1 | `model: expected a positive number for 'friction'`; `model: expected at least 1 for 'chain_length'` |
| `coupling_period = 0` with `VRescale` or `NoseHoover`, or under Langevin dynamics with a barostat | `model: 'interval' in [thermostat] is 0` |
| `Brownian` without `Integrator.friction` | `model: expected 'friction' in [dynamics], in 1/ps, with 'integrator = "BROWNIAN"'` |
| `Integrator.friction` with another integrator | `model: 'friction' in [dynamics] is for 'integrator = "BROWNIAN"'; Langevin dynamics takes 'friction' in [thermostat]` |
| `Brownian` with a field of the thermostat | `model: 'integrator = "BROWNIAN"' takes no [thermostat]: Brownian dynamics is coupled to the bath by its 'friction' in [dynamics]` |
| `Brownian` with `EnsembleKind.NPT`; with `NVE` | `model: Brownian dynamics has no barostat`; `model: 'integrator = "BROWNIAN"' needs 'ensemble = "NVT"' in [ensemble], whose 'temperature' is that of the bath` |
| `Brownian` with `com_period` | `model: Brownian dynamics has no momentum to remove: 'center_of_mass_interval' is not for 'integrator = "BROWNIAN"'` |

The control file refuses a key by its presence, and the model sees values.
`friction`, `coupling_period`, and `com_period` are `None` until they are
set and are refused as the file refuses them. `tau_t` and `chain_length`
are refused where they are not their defaults (1.0 ps and 3): an explicit
`tau_t = 1.0` under Langevin dynamics passes, where the file would refuse
the key. A field of the thermostat under Brownian dynamics is one of
`thermostat`, `friction`, `chain_length`, `tau_t`, and `coupling_period`
that is not as a new ensemble has it.

**The plan, the fingerprint, and checkpoints.**
`Program.plan["thermostat"]` is `{"method": ThermostatMethod}`, with
`"friction"` in 1/ps for Langevin dynamics or `"chain_length"` for a
Nosé–Hoover chain, and `None` without a thermostat, which Brownian
dynamics is; `Program.plan["integrator"]` is `{"method":
IntegratorMethod}`, with `"friction"` for Brownian dynamics. The
fingerprint has the entries that the control file writes
([python-checkpoints.md](python-checkpoints.md)). A checkpoint of a Python
simulation holds the state of the chain (the positions of its thermostats,
then their velocities; `Checkpoint.thermostat_state`), and a simulation
takes that of a checkpoint, its own or of `mdir run`; a stage from a
checkpoint whose `[thermostat]` or `[ensemble]` entries differ begins its
chain at rest and warns so, as `mdir run` notes it. The noise of Langevin
and of Brownian dynamics is keyed by the seed, the number of the step, and
the number of the particle, so a continuation draws the numbers of the run
that did not stop. A part that fails leaves the chain as it was before
the part, with the state.

No program, kernel, or step changes: `prepare` fills the control structure
that the reader of the control file fills, and the builder is the same.
The set-up of the chain (its masses and the parts of its action, D163a)
is `Output::setChain`, which `mdir run` and a simulation both call. What
each thermostat controls at a finite time step is the subject of #268 and
is not touched here.

**Validation** (`python-thermostats*.test`,
`Inputs/python_thermostats.py`). The oracle is `mdir run` of a control
file with the same settings, whose thermostats are validated against their
own references (D135, D163a, D163b); this adds the way to them from
Python. The dipeptide in 382 waters (1,168 particles, PME on 32³, SHAKE
and SETTLE), 40 steps with a row of energies and a frame every 10 and a
checkpoint at step 20, in the deterministic mode, on the CPU and on a GPU,
in double and in mixed precision: 7 cases, 28 runs. Everything is to the
bit: difference 0, tolerance 0.

| Case | Settings |
|---|---|
| `langevin-nvt` | Langevin dynamics, 1/ps, 2 fs, constant volume, no period |
| `langevin-npt` | the same with stochastic cell rescaling at 2000 atm, every 10 steps |
| `langevin-com` | 2.5/ps, the motion of the center of mass removed every 10 steps |
| `nose-hoover-nvt` | a chain of 3, period 0.5 ps, every 10 steps |
| `nose-hoover-npt` | a chain of 5 with stochastic cell rescaling, `interval = 10` written |
| `langevin-leapfrog` | Langevin dynamics with leapfrog, `interval = 0` written |
| `brownian` | Brownian dynamics, 50/ps, 0.1 fs |

| Quantity | Reference | Result |
|---|---|---|
| Positions, velocities, forces, and the cell after 40 steps in parts of 10 and 30 | the checkpoint of `mdir run` of the same control | equal to the bit in each of the 28 |
| The energy file (5 rows) and the DCD trajectory (4 frames) | the files of `mdir run` | equal byte for byte |
| The fingerprint of the checkpoint | that of `mdir run` | equal |
| The state of the chain at steps 20 and 40 (6 and 10 numbers; at step 40 at constant volume $\xi$ = 0.0469, 1.72, 0.820 and $v_\xi$ = 0.509, 27.7, 47.7 /ps) | that of the checkpoints of `mdir run` | equal to the bit |
| `mdir run` to step 20, a Python simulation from its checkpoint to step 40: the state, the cell, the files, the chain | `mdir run` of 40 steps | equal to the bit, byte for byte |
| A Python simulation to step 20, `mdir run --continue` from its checkpoint | the same | the same |
| Without a period (`langevin-nvt`, `langevin-leapfrog`, `brownian`): parts of 7, 13, and 20 steps | the checkpoint of `mdir run` | equal to the bit |
| The checkpoint of the chain of 3 continued with Langevin dynamics, and with a chain of 4 | | refused by `mdir.Simulation` and (the first) by `mdir run --continue`, naming `[thermostat] method` or `[thermostat] chain_length`; as a stage, the chain of 4 begins at rest, with the warning |

Under leapfrog too the parts need not follow the rows of `mdir run`:
every program of a leapfrog step leaves the same state to the bit (#285;
dynamics.md, Section 6).
`python-thermostats.test` checks the fields, their defaults and types, the
refusals above with their messages, and the plan, and needs no device.

## Python host array boundary

D193 (#78) exposes the native vectors as independent read-only
NumPy arrays: positions/velocities $(N, 3)$ float64 (absent velocities
$(0, 3)$), reduced cell vectors $(3, 3)$ float64, tuple particles
$(n, \mathrm{arity})$ int64 and parameters as 1-D float64 arrays. Native
C++ storage remains unchanged. Strict buffer/CPU DLPack assignment validates
shape, dtype, contiguity, finite values and particle count, copies values and
advances the binding version. There is no list path. NumPy >=1.23 is required
only for the enabled Python interface. See [python-arrays.md](python-arrays.md).

Setters whose value has a unit also take OpenMM unit quantities, converted
at the boundary (D200, [python-units.md](python-units.md)).

`System.coulomb_modifier` (D205, #127) is the
control file's `[energy] coulomb_modifier`: `CoulombModifier.None_` (the
default, as in the control file) or `CoulombModifier.PotentialShift`, the
real-space Coulomb term of PME shifted to zero at the cutoff
(`Control::pmeShift`). As in the control file it is for PME only; a model
with cutoff electrostatics and the shift raises `InputError` at
`compile`. `System.truncation` remains the Lennard-Jones modifier;
`Truncation.PotentialSwitch` is `lennard_jones_modifier =
"POTENTIAL_SWITCH"` (D478), the potential switch of
GROMACS, for a topology, with `System.switch_distance` below the cutoff.

`System.coulomb_cutoff` (D[coulomb-cutoff], #1170) is the control file's
`[energy] coulomb_cutoff`, in nm: the cutoff of the direct sum of PME,
below which the Lennard-Jones keeps `System.cutoff`. As
`System.switch_distance`, it reads the cutoff until it is set, and `None`
makes it follow the cutoff again. `compile` raises `InputError` for a value
above the cutoff or not positive, without `Electrostatics.PME`, and for
the combinations the control file refuses ([pme.md](pme.md), Section 4). It
is not a speed option (at matched force error at most about 1% faster); it is for comparisons
and studies of accuracy.

`System.coulomb_constant` (D472, #1047) is the control
file's `[energy] coulomb_constant`: a preset name, `"MDIR"` (the default),
`"CHARMM"`, or `"AMBER"`, read without regard to case and returned in upper
case, or a positive finite number in kJ nm mol⁻¹ e⁻² (a quantity of
`openmm.unit` is converted), returned as a float. Unknown names, zero,
negative and non-finite numbers, and booleans raise `InputError` or
`TypeError` at assignment. One value enters every electrostatic term, as
in the control file.
