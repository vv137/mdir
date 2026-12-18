# Appendix A. The control file

D435 and D451 use the Gaussian PME mesh selected by
`[pme]`, and D445 uses the prolate PME mesh. The setup log and manifest
report the device convolution backend and the reason for its selection.
Gaussian AUTO qualifies supported meshes on mixed-precision `sm_89`
with 18–224 points per axis and 7,200–2,612,736 points in total.
See the PME reference for [Gaussian](../pme.md#five-pass-gaussian-convolution-on-a-device)
and [prolate](../pme.md#cutoff-continuity-of-the-prolate-splitting) choices.

D380 reserves internal configuration for the separate
frame product program. No control-file key sets it, and no default, file
format, checkpoint or overwrite behavior changes.

D357 rejects compiler IR whose neighbor coverage cannot be
proved across a boundary. It changes no control key, neighbor strategy,
default, format, checkpoint, or overwrite behavior.

D358 checks compiler-IR copy completion and buffer
lifetimes without moving waits. It adds no control key and changes no
default, file format, checkpoint, or overwrite behavior.

D359 moves external-term emission into an internal adapter.
It adds no key and changes no default, format, checkpoint, or overwrite
behavior; `[[energy.external]]` keeps its existing meaning.

D378 reserves an internal mode for the device batch frame
entry. No control-file key sets it. The host form remains the default, with
no change of a file format, checkpoint or overwrite behavior.

D386 develops the entry that consumes this mode, without
adding a control-file key. Its stream and device-buffer compiler components
are implemented; the batch caller is not yet available.

D343 changes how differentiation accesses declared
tuple-coordinate attributes inside the compiler. It adds no key and changes
no default, format, checkpoint, or overwrite behavior.

D342 adds a compiler inspection interface for loop
accesses. It adds no control-file or Python key and changes no default,
input or output format, checkpoint, or overwrite behavior.

D313 adds execution-level ownership-epoch migration and field
redistribution to `md_dist`. D332 adds an execution-level
collective halo skin predicate. D399 adds the step state
`md_dist.state`. None of them adds a `[distribute]` table, Python
option, checkpoint or output format, or overwrite behavior. The approved
`[distribute]` keys arrive with the driver's run on domains (#832).

D306 adds the execution-level linear FFT transform used for
future reciprocal-sum composition. It introduces no control-file key,
checkpoint or output format, or overwrite behavior change; the existing
`[pme]` and `[lj_pme]` entries below remain the user interface.
D319 adds its pure `md` value-level form and declared
transpose. It also adds no control-file key, checkpoint or output format,
or overwrite behavior change. The composed reciprocal potential remains
future work.
D341 bridges that value form to explicit execution buffers
in matching f32 or f64 precision. The backward transform may overwrite its
private packed input copy; the semantic tensor operand remains unchanged.
It adds no control-file key, checkpoint or output format, or overwrite
behavior change.

The opt-in resident FFT strategy (D360, #580) is a
compiler storage choice. It adds no control-file or Python key, checkpoint
or output format, or overwrite behavior.

D308 adds `mdir-opt --md-dist-print-schedule`, a compiler
inspection pass over distributed halo dependencies. It adds no control-file
key and changes no output file or overwrite behavior. Distributed execution
continues to use the synchronous in-process transport.

D310 adds the opt-in compiler pass option
`halo-events=true` to `--convert-md-dist-to-loops` and
`--convert-md-dist-to-md-exec`; `--lower-mdrt-halo-events` then uses the
same synchronous halo transport as the default. There is no control-file
key, Python option, output format, checkpoint change, or overwrite change.

D317 adds a compiler-level partition of owned centers
for a distributed neighborhood relation. It introduces no control-file or
Python key, and changes no output format or overwrite behavior. The
synchronous transfer schedule remains the default.

D328 adds an IR-level selection of a proved
interior or boundary center set for distributed pair work. It introduces
no control-file or Python key, output format, or overwrite change. The
immediate-wait transfer schedule remains the default.

M2 Python API preparation (D187) is described in
[python.md](../python.md). It introduces no control-file keys or
changes to the checkpoint and output contracts listed here.

The optional Python lowering interface (D192,
[contract](../python-compile.md)) uses the same compiler pipeline and adds
no control keys, format changes or output side effects.

The optional two-shard validation workflow (D309) changes only
how the test suite is scheduled; it adds no control keys or changes to file
formats and overwrite behavior.

D193 changes the optional Python host-data boundary and
requires NumPy >=1.23 when enabled. It adds no control keys and changes
no checkpoint/output formats or overwrite behavior.

Persistent Python simulations (D196,
[contract](../python-segments.md)) build their programs from the same
model and builder with the counts of the loops as arguments of the entry;
they add no control keys and write no files. A segment continues as
`mdir run --continue` continues a checkpoint. Runtime failure cleanup and
host JIT exception-frame ownership are internal to the simulation; they add
no control keys or changes to output formats or overwrite behavior.
D199 checks final allocated host code and relocated unwind ranges
before frame registration; an unsupported layout fails compilation with an
ownership diagnostic. See [JIT ownership](../jit-invariants.md).
D211 compiles one program of segments, whose entry
does the work of the start only on its first call; it adds no control keys
and changes no output formats or overwrite behavior. D215
runs every part of a simulation in one activation of that entry, which
takes the step and counts of each part at the end of the one before; it
adds no control keys and changes no output formats or overwrite behavior.

Tunable parameters of a Python model (D213,
[contract](../python-tunable.md)) add no control keys; a Python
simulation's energy file takes a last column `tunables_version` when its
model declares tunables, and is unchanged otherwise.

Typed Python restraints (D198,
[contract](../python-velocities-restraints.md)) are one `[[restraints]]`
table each, with the force constant in kJ/mol/nm² and the reference
positions of the compiled state unless given; drawn velocities are those of
`mdir run` for the same `[ensemble] temperature` and `[dynamics] seed`.

Topology views of the Python model (D221,
[contract](../python-topology.md)) add no control keys. `Topology.select`
evaluates a mask of Amber by the parser of `selection` in
`[[restraints]]` and `[[energy.external]]` and of `couple` in
`[free_energy]`, and returns the particles from 0.

A run is described by a control file in TOML. `mdir check FILE` reads it
and reports the system, planned run, outputs, and warnings (A.5);
`mdir run FILE` compiles and runs it, and
`mdir run --continue FILE` continues it from its checkpoint, over as many
jobs as it takes (A.3);
`mdir emit FILE` prints the program, as built or as lowered;
`mdir template amber` and `mdir template md` print a commented file to
start from. The table below lists every keyword; the example after it is
the output of `mdir template amber` at the commit of this paper.

The research pass `md-distribute` may select a static Cartesian grid from
`domains=N box=Lx,Ly,Lz` or take `grid=gx,gy,gz` explicitly
(D307, #476). These are compiler-pass options and add no
control-file keyword. A distributed run through the control file remains
planned (Section 13 of the paper).

## A.1 Keywords

An unknown keyword reports the file, line, and table, lists the table's
valid keywords, and points to the templates. A unique nearest spelling
within two character insertions, deletions, or replacements is suggested
as a correction; the input is never corrected automatically. These checks
also apply to table names. User-defined numeric parameters in tables of
terms and types remain valid. A parameter of a term cannot use a name
supplied by that term, a declared per-particle parameter (including its
place suffix where applicable), a built-in or tabulated function, or a
declared `lambda_<name>` component, even when the expression does not use
that name (D188). Rename a colliding parameter and its
uses in the expression. This check does not change keys or file formats.

| Table | Keyword | Meaning |
|---|---|---|
| `[input]` | `topology` | The topology: of Amber (`.prmtop`, `.parm7`), GROMACS (`.top`), or CHARMM (`.psf`, of the XPLOR kind, with the names of the types). Absent for a run from a PDB file, whose terms are in `[energy]`. |
| | `coordinates` | The positions and the cell: of Amber (`.inpcrd`, `.rst7`), GROMACS (`.gro`), CHARMM (`.crd`, standard or extended; it has no cell), or a PDB file, in which the name of an atom selects its type. The reference of restraints. The five-column residue and atom identifiers of `.gro` wrap modulo 100,000; `scripts/mlip/water-box.py` writes both that way (D339). |
| | `format` | `AUTO` (the default: from the names of the files), `AMBER`, `GROMACS`, `CHARMM`, or `PDB`. A CHARMM force field runs from its own files (D122) or from a topology of GROMACS (D121). |
| | `parameters` | With a PSF: the files of topology (`.rtf`), parameters (`.prm`), and streams (`.str`), in the order that CHARMM reads them; a later file replaces what an earlier one defines. |
| | `include_paths`, `defines` | With a GROMACS topology: the directories of `#include` and the names that `#define` gives. |
| | `checkpoint` | The checkpoint of an earlier run, whose state the run begins from, at its step and time (D129), taking its cell (and warning on the standard error if the input has another); the input's cell still sets the grid of PME and the reference of restraints. It takes the forces, the barostat state, and the thermostat chain of the checkpoint only where the physics and the coupling of the two runs are the same; otherwise it notes each difference and evaluates them at its first step (D172). One of a minimization gives the positions only, and the run begins at step 0. |
| `[output]` | `log` | The log in a file as well as on the standard output: every line that the run prints there, from its start; a continued run appends to it (D149). |
| | `manifest` | Optional execution history in version-1 JSON Lines (D168): build and input hashes, resolved settings, device, warnings, and start/end events. Disabled if omitted; fresh runs back up an existing file, continuations append history, and `--no-append` uses the part filename. |
| | `profile_map` | The profile map of the compiled program in JSON, written once before the steps: for each parallel region of the host, the function it is outlined into, the op of the lowering it comes from, its set, its potentials and terms, and its precision (D398, [profile-map.md](../profile-map.md)). Disabled if omitted; a fresh run backs up an existing file. |
| | `energy` | The rows of the log as a file of columns: a line of names, a line of units, and a row for each output (D149). With a barostat, `volume` (Å³) and `area_xy` (Å²), the xy face spanned by the first two cell vectors, follow the energy columns (D170); this is membrane area only when the membrane normal is along z, and is not area per lipid. |
| | `trajectory` | Positions, in DCD (`.dcd`, Å in f32), in the compressed XTC of GROMACS (`.xtc`, nm to a thousandth), or without loss in H5MD (`.h5md`, the positions of the state in nm with the cell of every frame, D239), by the extension of the name (D141). |
| | `trajectory_format` | `AUTO` (the default, from the extension), `DCD`, `XTC`, or `H5MD`. A trajectory in H5MD under another extension, such as `.h5`, needs the name of the format: `.h5` is not taken for it, being the extension of checkpoints. |
| | `trajectory_precision` | Of a trajectory in H5MD: `DOUBLE` (the default), positions in f64, the type of the state in the mixed and the double mode, so nothing is rounded, or `SINGLE`, positions in f32, the state rounded to the nearest f32, in half the space. An error with DCD and XTC. |
| | `trajectory_strings` | Of a trajectory in H5MD: `FIXED` (the default), the `unit` attributes as strings of fixed length, the form of the units module of H5MD, or `VARIABLE`, as strings of variable length; the datasets are the same. `/parameters/mdir/strings` records the form, and a continued run that asks for the other is refused. [python-h5md.md](../python-h5md.md#strings) lists which readers were found to read which form. An error with DCD and XTC. |
| | `pull` | A file of columns of the terms over the centers of groups at every energy of the log: the step, the time, and for each term its coordinates (`r`, `dx`, `dy`, `dz` in Å, or `theta`), its energy (kcal/mol), and its force, along the distance and on the second center, or $-\partial E/\partial\theta$; continued with the run (D145, D149). |
| | `free_energy` | A file of columns of `[free_energy]` at every energy of the log: the step, the time, $\partial U/\partial\lambda_m$ of each component (`dHdl.<name>`), and $U(\boldsymbol\lambda^{(k)}) - U(\boldsymbol\lambda)$ for every state $k$ (`dU.<k>`), left out with one state, where they are identically 0 (D190), in kcal/mol, the input of thermodynamic integration and of MBAR (`scripts/free-energy.py`); continued with the run (D161). Its energies and derivatives are those of the potential that the forces sample: under a plain cutoff (`lennard_jones_modifier = "NONE"`, a Coulomb cutoff, the direct sum of PME without `coulomb_modifier`), each pair within the cutoff less its energy at the cutoff, as under `POTENTIAL_SHIFT`; with the correction for the dispersion, plus its tail and the estimate of the shift. The log and the energy file keep the energy as the modifiers define it (D210). Against an engine that differentiates the cut potential with its tail, as pmemd does, $\langle\partial U/\partial\lambda\rangle$ of a decoupled particle then differs by $(\langle N_\text{in}\rangle - N_\text{uniform})\,\partial_\lambda u(r_c)$, with $N_\text{in}$ its neighbors within $r_c$ and $N_\text{uniform} = \rho\tfrac{4\pi}{3}r_c^3 - 1$ (+0.0003 kcal/mol for one Lennard-Jones particle in 500 at 12 Å). |
| | `observables` | A file of columns at every energy of a run of dynamics: the step, the time, and for each term that gives `observe`, in the order of the file, its energy (`<term>.energy`, kcal/mol) and its derivative in each constant it lists (`<term>.d_<constant>`, kcal/mol per unit of the constant); needs a term that observes, and a term that observes needs it (D189). Its energies and derivatives are those of the potential that the forces sample: under a plain cutoff (`lennard_jones_modifier = "NONE"`, a Coulomb cutoff, the direct sum of PME without `coulomb_modifier`), each pair within the cutoff less its energy at the cutoff, as under `POTENTIAL_SHIFT`; with the correction for the dispersion, plus its tail and the estimate of the shift. The log and the energy file keep the energy as the modifiers define it (D210). |
| | `checkpoint` | The checkpoint (D26), written every `checkpoint_interval` steps in place of the one before, which stays as `<checkpoint>.prev` (D132), and at the end of a minimization. `mdir run --continue` continues the run from it (A.3). |
| | `energy_interval`, `trajectory_interval`, `checkpoint_interval` | Steps between the rows of the log, the frames, and the checkpoints. The intervals nest, either way for energies and frames. |
| `[energy]` | `cutoff` | The cutoff of `md.neighborhood` (Å). |
| | `pairlist_distance` | The reach of the matrix and group neighbor lists. The skin is `pairlist_distance − cutoff`. A number fixes it. `"AUTO"`, and a key not given, let the run choose it (D281): it begins at the default, `cutoff` + 1.5 Å, and `cutoff` + 3 Å where `neighbor_structure = "AUTO"` takes the groups (D261); a run of `mdir run` with the groups on a GPU, outside the deterministic mode, of at least $5 \times 10^{12}$ particles times steps (`MDIR_SKIN_SEARCH`), takes the reaches that an earlier run of the same key cached, or measures candidates and keeps the fastest; a shorter run of the groups that `neighbor_structure = "AUTO"` chose takes an outer reach of `cutoff` + 4 Å, the rule of short runs, unless the cache has a choice for its key or `MDIR_SKIN_SEARCH=never` (D467). The structures are rebuilt exactly whatever the skin, so the choice changes the speed, not the pairs within the cutoff. The log, the manifest (`pairlist_distance_source`), and `mdir check` say where the reach came from: `given`, `default`, `rule`, `cached`, or `measured` ([neighbors.md](../neighbors.md#6-the-choice-of-the-skins)). In Python, `System.pairlist_distance` in nm, or `mdir.Auto`, which takes the cache or the default and measures nothing. |
| | `pruned_distance` | A dual list (D114): the loops over pairs take an inner list, pruned from the structure of `pairlist_distance` with this reach, between `cutoff` and `pairlist_distance`, whenever a particle has moved too far for it. Needs `neighbor_structure = "GROUPS"`, or `"AUTO"` on a GPU and not `deterministic`; refused with `MATRIX` and `TOWERS` (D460); not with `rebuild_interval`. The default, none, keeps one list, except where `AUTO` takes the groups: there `cutoff` + 0.6 Å × max(1, Δt / 2 fs), one list if that is not below `pairlist_distance`. Given under `AUTO` where the size takes the matrix, it is not used, and `mdir check` and the log say so. `"AUTO"`, and a key not given, let the run choose it with `pairlist_distance` (D281); a measured choice is always a dual list. In Python, `System.pruned_distance` in nm (D245), or `mdir.Auto`. |
| | `rebuild_interval` | For matrix and group lists. **Opt-in, not a default.** 0 (the default): a structure is rebuilt when a particle has moved half the skin, tested at every step. `n`: rebuilt every `n` steps and not tested in between, so it may miss pairs within the cutoff (D88). The run warns at the start, on the standard error and in the log, and reports at the end how many rebuilds found a structure no longer valid, with a warning if any did. `TOWERS` rebuilds at each force evaluation and takes no interval: there the key has no effect, and `mdir check` and the run warn so (`rebuild_interval_unused`, D460). |
| | `switch_distance` | For terms in the control file, `truncation(switch, from = ...)`; equal to `cutoff`: no switching. With a topology, where the selected force or potential switch begins. |
| | `lennard_jones_modifier` | `NONE`, `POTENTIAL_SHIFT` (`truncation(shift)`), `FORCE_SWITCH` (`truncation(force_switch, from = switch_distance)`), or, with a topology only, `POWER_FORCE_SWITCH`, the force switch of Steinbach and Brooks that CHARMM force fields take. With a topology the modifier applies to the Lennard-Jones only (D121); a switch needs `dispersion_correction = "NONE"`, and `POTENTIAL_SHIFT` takes the correction, which then adds the estimate of the shift (D210). Under `NONE` the free-energy and observables files take the potential shifted to 0 at the cutoff, as under `POTENTIAL_SHIFT` (D210). `SQUARED_DISTANCE_SWITCH` (topology only, D175) selects the cubic potential switch in squared distance of CHARMM VSWITCH [[Brooks1983]](references.md#brooks1983), including 1-4 pairs; it requires `0 < switch_distance < cutoff` and refuses custom pair additions and LJPME. `POTENTIAL_SWITCH` (topology only, D478) selects the quintic potential switch of GROMACS [[GromacsManual2025]](references.md#gromacsmanual2025) (`vdw-modifier = Potential-switch`, or `vdw-type = switch`; Section 3.3), on the ordinary pairs only, as GROMACS leaves its 1-4 pairs; it requires `0 < switch_distance < cutoff`, refuses LJPME and `[free_energy]` decoupling, and gives pair terms of the control file `truncation(switch)`, the same quintic. The plain-cutoff dispersion correction is refused because it omits the contribution removed inside the switching interval; use `dispersion_correction = "NONE"`. |
| | `implicit_solvent` | `NONE`, `HCT`, `OBC1`, or `OBC2`: generalized Born from the radii and the screening of a topology of Amber, or with `born_radii = "MBONDI2"` those of mbondi2 by element for any topology, with `solvent_dielectric` (78.5), `solute_dielectric` (1), `surface_area_energy` (kcal/mol/Å², 0 for no nonpolar term), `salt_concentration` (mol/L of a 1:1 salt at the temperature of [ensemble], 0 for none), and `born_radius_cutoff` (Å, the integral of the descreening cut there; 0, the default, takes every pair within the cutoff); with `electrostatics = "CUTOFF"` (D144, D152). |
| | `electrostatics` | With a topology: `CUTOFF`, `PME`, or `REACTION_FIELD`, the field of a dielectric beyond the cutoff acting on every pair of charges within it and on the excluded pairs as well, with `reaction_field_dielectric`, its relative permittivity, or 0 for a conductor (D140). |
| | `coulomb_modifier` | With PME: `NONE`, or `POTENTIAL_SHIFT`, the direct sum shifted to zero at the cutoff. **At a tolerance looser than the default, take `POTENTIAL_SHIFT` for a run at constant energy or one whose conserved energy is watched** (#346): unshifted, each pair that crosses the cutoff changes the energy by $fq_iq_j\,\mathrm{erfc}(\beta r_c)/r_c$, and the total energy of JAC (NVE, mixed precision, 2 fs, 2 ns) drifts by 281 kcal/mol/ns at `tolerance = 1e-3` (the slopes of the two halves 247 and 288) and 2.9 at `1e-4` (1.7 and 6.0); at the default $10^{-5}$ it is −0.01 (0.13 and 0.86), within the scatter of a slope. The shift changes the energy the log reports, not the forces. `NONE` stays the default, as in Amber, so that energies compare with sander's and pmemd's. The prolate kernel (`kernel = "PROLATE"`) needs no shift: its direct term $1 - \Phi(r/r_c)$ is 0 at the cutoff, and the modifier changes nothing there. In Python, `System.coulomb_modifier` (`CoulombModifier.None_`, `PotentialShift`; D205). |
| | `coulomb_cutoff` | With PME and the Gaussian kernel: the cutoff $R_Q$ of the direct sum (Å), $0 < R_Q \le$ `cutoff`; by default `cutoff`. Below `cutoff`, the Lennard-Jones and the neighbor structures keep `cutoff`, $\beta$ comes from `tolerance` at $R_Q$, and `coulomb_modifier` shifts at $R_Q$. At matched force error it makes a step at most about 1% faster (D[coulomb-cutoff]): it is for comparisons and studies of accuracy. Refused with `kernel = "PROLATE"`, `lennard_jones = "PME"`, `[free_energy]`, and `rigid_units = "ON"`. `mdir check` warns with `coulomb_cutoff_error` when the predicted Coulomb force error is larger than without it. In Python, `System.coulomb_cutoff` (nm). |
| | `lennard_jones` | With a topology and a periodic cell: `CUTOFF` (default), or `PME`, the dispersion $-c_ic_j/r^6$ of every pair and image summed on a grid of `[lj_pme]`, with $c_i = 2\sqrt{\varepsilon_i}\sigma_i^3$ of the type, and each pair within the cutoff given its own Lennard-Jones (D162). It takes `lennard_jones_modifier` `NONE` or `POTENTIAL_SHIFT`, which shifts its whole direct term, and no correction for the dispersion. |
| | `dispersion_correction` | `NONE` or `ENERGY_PRESSURE`. With a topology (default `ENERGY_PRESSURE`), it covers the topology's Lennard-Jones, whose $r^{-6}$ part it takes (the repulsion left out), and the whole tail of every `[[energy.pair]]` term over the pairs its `groups` select, in the energy, the pressure, the λ-state energies, `dH/dλ`, and `observe` (D209). A pair term follows it unless the term gives `dispersion_correction = "NONE"`, which leaves it out. A term whose tail diverges (its energy must decay faster than $1/r^3$) or that reads `t` is left out with the warning `pair_tail_left_out` under the default, and is an error when `[energy]` or the term gives `ENERGY_PRESSURE`. Leaving a term out omits only its long-range estimate: its energy, forces, and virial within the cutoff are computed as before. A term that decays as $1/r^3$ or more slowly, such as a Coulomb-like $1/r$, has no finite tail at a uniform density; its long-range part needs a lattice sum such as Ewald, not this correction. Giving `dispersion_correction = "NONE"` in the term says so and silences the warning. It takes `lennard_jones_modifier` `NONE` or `POTENTIAL_SHIFT`. The quantities of the shifted potential (the free-energy and observables files under either, and the energy of the log under `POTENTIAL_SHIFT`) add the estimate of what the shift takes within the cutoff at a uniform density, $\nu\frac{4\pi r_c^3}{3V}\sum_{\{i,j\}}u_{ij}(r_c)$ (the $r^{-6}$ part for the topology, equal to its tail), which changes no virial (D210). Without a topology, it is a key of each `[[energy.pair]]`, which must decay as $r^{-6}$. Off with `lennard_jones = "PME"`, which refuses `ENERGY_PRESSURE`. In Python, `System.dispersion` (`DispersionCorrection.None_`, `EnergyPressure`), which is given once set (`dispersion_given`; `None` restores the default), and `PairTerm.dispersion`, `None` to follow it; with a switch the default is off, with the warning `dispersion_switched` (D222). |
| | `[[energy.pair]]` | A pair term, given by an expression (D16, D22). With a topology, over its pairs that are not excluded, in `r` (Å), `q1`, `q2`, `sigma`, `epsilon` of the pair, `sigma1`, `sigma2`, `epsilon1`, `epsilon2` of each particle (Å, kcal/mol), `coulomb`, the time `t` (ps, D145), the components of `[free_energy]` as `lambda_<name>` (D161), constants, and the parameters of each particle as `w1` and `w2` (D165), truncated as the Lennard-Jones; `groups = [mask, mask]` keeps the pairs between two masks of Amber (D137). `observe`, a list of constants of the term given as one number (`[]` for none), writes its energy and its derivatives in them to `[output] observables` (D189). With a topology, `dispersion_correction = "NONE"` in the term leaves it out of the correction for the dispersion of `[energy]` (D209); in Python, `PairTerm.dispersion = DispersionCorrection.None_` (D222). |
| | `[[energy.triplet]]` | Without a topology: a term over the triplets centered on each particle (D160), each center with each unordered pair of its neighbors within `cutoff` (Å, required, at most that of [energy]), given by an expression in `r12`, `r13` (the legs from the center, particle 1, to the ends 2 and 3, Å), `r23` (the far leg, not cut), `theta` (the angle at the center), the time `t` (ps), numbers of the term, and parameters of every `[[energy.type]]` by the suffix of the place (`sigma1` of the center); the energy must not change when 2 and 3 are exchanged. The term must vanish at its cutoff, as the three-body term of Stillinger and Weber does. CPU only. |
| | `[[energy.bond]]`, `[[energy.angle]]`, `[[energy.dihedral]]` | With a topology: a term over tuples of 2, 3, or 4 of its particles, given by an expression in `r` (Å) or `theta` (radians), with `name`, `expression`, `particles` (lists of particle numbers, from 1), and parameters, a number for all tuples or a list of one for each (D136), and those of each particle by its place, `w1` to `wN` (D165). With `groups` in place of `particles`, 2, 3, or 4 masks of Amber, a term over the centers of the groups, weighted by mass or, with `weighting = "NONE"`, alike; a bond takes `dx`, `dy`, `dz` as well (D139). The time `t` in ps may enter the expression: a reference that moves at a rate (D145); so may the components of `[free_energy]`, `lambda_<name>`, whose derivatives `[output] free_energy` writes (D161). `observe`, a list of constants of the term given as one number (`[]` for none), writes its energy and its derivatives in them to `[output] observables` (D189). |
| | `[[energy.compound]]` | With a topology: a term over tuples of 2 to 9 of its particles (D165), as the custom compound bond force of OpenMM, given by an expression in `distance(pa, pb)` (Å), `angle(pa, pb, pc)`, and `dihedral(pa, pb, pc, pd)` (radians) of any of the places `p1` to `pN` of a tuple, the time `t` (ps), declared components `lambda_<name>` of `[free_energy]` (D188), parameters, a number for all tuples or a list of one for each, and the parameters of each particle by place, `w1` to `wN`; with `name`, `expression`, and `particles`, lists of N particle numbers from 1, all of one length. A name with two underscores is reserved. `observe`, a list of constants of the term given as one number (`[]` for none), writes its energy and its derivatives in them to `[output] observables` (D189). |
| | `[[energy.external]]` | With a topology: a term of the absolute positions of single particles, given by an expression in `x`, `y`, `z` (Å), the charge `q` (e), the time `t` (ps), the components `lambda_<name>` of `[free_energy]` (D161), the parameters of each particle by their names (D165), and parameters, a number for every particle or a list of one for each, over the particles of `selection`, a mask of Amber, or of `particles`, their numbers from 1 (D148): walls, fields, restraints of any shape. `scaling = "NONE"` keeps it fixed in space, its virial $\sum_i \mathbf x_i \otimes \mathbf F_i$; `"CELL"` takes its positions in the frame of the cell, scaled to the cell of the input, without a virial; a run at constant pressure must give it (D154). `observe`, a list of constants of the term given as one number (`[]` for none), writes its energy and its derivatives in them to `[output] observables` (D189). |
| | `[[energy.model]]` | With a topology whose particles all have an element and a mass: a learned potential evaluated by an external framework through the optional plugin of D270 ([metatomic-ml1.md](../metatomic-ml1.md); `-DMDIR_ENABLE_METATOMIC=ON`), its energy, forces, and virial the model's own derivatives. `name`; `backend = "METATOMIC"`, a TorchScript artifact of metatomic (the default), `"AOTI"`, an AOTInductor package of the `nequip` package's target `ase` (`.nequip.pt2`, made by `scripts/mlip/nequip-to-aoti.py` or `nequip-compile`; D273), refused where it has no kernels for the device and taken as Å and eV without MDIR's unit keys, or `"STAGES"`, a model in stages (D294): one MLIR module of neural stages, their batched bodies of `linalg`, and the potential of the positions, the cell, and the atomic numbers (`scripts/mlip/painn-stages.py export`), which the program adds to its energy and differentiates, on a GPU in a periodic cell over a neighbor matrix, without `centers_per_call`, `[free_energy]`, tunables, or a model of the plugin beside it; `path`, the artifact, relative to the control file; `centers_per_call`, the centers of one call of the model, 0 (the default) for the whole system, honored only for a model whose metadata declares `mdir::local_centers`. ML1 takes one model, on a GPU, in `mixed` or `double`, in a periodic cell, without constraints or virtual sites, under `[minimize]`, NVE, NVT, or NPT with stochastic cell rescaling (its virial in the pressure; D272); the deterministic mode, `[free_energy]`, `observe`, and tunables refuse it. The log names it `MODEL <name>` among the terms at the start. Its pair list is built by MDIR from a neighbor matrix at the model's cutoff with the skin of `pairlist_distance` (D277); `MDIR_MLIP_PAIRS` chooses how the model takes it. |
| | `[[energy.function]]` | A function that every expression may call by its `name`: of one argument, `values` at evenly spaced points from `min` to `max`, a natural cubic spline between them and zero outside, or with `periodic = true` a periodic spline, the first and last value equal and the argument taken modulo `max - min` (D138). Of two or three arguments (D165), `values` as nested lists, `values[i][j]` the value at the i-th point of the first argument and the j-th of the second, and `min` and `max` as lists of one number for each argument: in each cell the bicubic or tricubic patch that matches the values and the derivatives at its corners, the derivatives taken from splines along the axes as OpenMM takes them, and zero outside; with `periodic = true` periodic along every argument, at least four points along each and the last equal to the first. With `discrete = true` and no `min`, `max`, or `periodic`: the value at the nearest point, the arguments rounded to whole numbers from 0 and clamped to the table, whose derivative is 0, as the discrete functions of OpenMM. `values_file` with `shape = [nx]`, `[nx, ny]`, or `[nx, ny, nz]` reads a whitespace-separated grid in place of `values`, the last argument varying fastest, with `#` comments and exactly the product of the sizes in finite decimal numbers; paths are relative to the control file (D178). |
| | `[[energy.parameter]]` | With a topology: a parameter of each particle (D165), as the per-particle parameters of the custom forces of OpenMM, with `name` (letters, digits, and `_`, not ending in a digit, and none of the names that the terms give) and `value` for the particles of `selection`, a mask of Amber, or of `particles`, their numbers from 1, or for every particle without either; or `values`, one for each particle of the topology. The entries of one name apply in the order of the file, a later one over an earlier one on its particles, and every particle must have a value. A pair term takes the parameter `w` as `w1` and `w2`, a term over tuples as `w1` to `wN` by the place of the particle, and a term of the positions as `w`. Without a topology, the parameters of `[[energy.type]]` give values by type. |
| | `[[energy.type]]` | A type of particle: its mass and its parameters. |
| | `[[energy.pair_override]]` | Parameters of a term for one pair of types. |
| | `coulomb_constant` | The Coulomb constant $f$ of every electrostatic term (D472): not given or `"MDIR"`, MDIR's own, $N_A e^2/(4\pi\varepsilon_0)$ from the SI definitions and CODATA 2022, 332.06371307417066 kcal Å mol⁻¹ e⁻² ([conventions.md](../conventions.md), Section 1); `"CHARMM"`, 332.0716, `CCELEC_charmm` of CHARMM 51b1 (`source/ltm/consta_ltm.F90`); `"AMBER"`, $18.2223^2$ = 332.05221729, the square of `AMBER_ELECTROSTATIC` of Amber 26 (`constants.F90`), by which a `prmtop` stores its charges; or a positive finite number in kcal Å mol⁻¹ e⁻². Names are read without regard to case; zero, negative and non-finite numbers, other names, and other types are refused. The default does not follow the format of the input. One value enters the direct sum (cutoff, PME, reaction field) on every neighbor structure, the reciprocal sum, the self, background, and excluded-pair terms, the pairs three bonds apart, generalized Born and its Debye screening ($\kappa \propto \sqrt f$, so `"CHARMM"` changes $\kappa$ by $1.2\times10^{-5}$), the name `coulomb` of the expressions, and so the forces and the virial; Lennard-Jones and LJPME do not take it. Without the key the programs are those of before, bit for bit. The log names a given constant (`MDIR: Coulomb constant 332.0716 kcal Ang/mol/e^2 (CHARMM)`), and the manifest's `effective` records `coulomb_constant` (kcal Å mol⁻¹ e⁻²) and `coulomb_constant_source` (`MDIR`, `CHARMM`, `AMBER`, or `NUMBER`) for every run. The checkpoint fingerprint holds the resolved constant: `"MDIR"` continues a run without the key, a preset continues its number, and another value is refused without `--force`. In Python, `System.coulomb_constant`, a preset name or a number in kJ nm mol⁻¹ e⁻². |
| `[free_energy]` | `couple` | A mask of Amber of whole molecules that the components `coulomb` and `vdw` decouple from the rest, the interactions within the selection kept at full strength (D161). Not with implicit solvent or `lennard_jones = "PME"`; the Lennard-Jones has a plain cutoff or `lennard_jones_modifier = "POTENTIAL_SHIFT"`, not a switch. |
| | `state` | The state that the run samples, from 0. |
| | `soft_core_alpha`, `soft_core_power` | $\alpha_\text{sc}$ (0.5) and $p$ (1 or 2) of the soft-core of the Lennard-Jones of the decoupled pairs, $r_A^6 = \alpha_\text{sc}\,\sigma^6\lambda_\text{V}^p + r^6$ (Beutler et al.); `soft_core_alpha` must be positive. |
| | `[free_energy.lambdas]` | The components of $\boldsymbol\lambda$, each a list of one value for every state: `coulomb` and `vdw` from 0, the system of the topology, to 1, the selection decoupled (missing ones are 0); any other `name` is the parameter `lambda_name` of the expressions of `[energy]`, as `lambda_coulomb` and `lambda_vdw` are. A state with `vdw > 0` and `coulomb < 1` warns (`charged_soft_core`). |
| `[pme]` | `kernel`, `tolerance`, `beta`, `max_spacing`, `grid`, `order`, `influence`, `bandwidth`, `window_bandwidth`, `continuity`, `basis_terms`, `window` | Particle mesh Ewald (D71, D427): β from `erfc(β r_c) = tolerance` or given (looser than the default $10^{-5}$, take `coulomb_modifier = "POTENTIAL_SHIFT"` for a run at constant energy, #346); the grid from the largest spacing or given as three numbers of points; the order of the B-splines, 4, 6, or 8; the influence function, `SPME`, `OPTIMAL`, or `P3M` (eq. 2.28 of [[Ballenegger2012]](references.md#ballenegger2012), optimal for the forces; a rectangular cell only, Section 5.2; D304). `kernel = "PROLATE"` (default `"GAUSSIAN"`) takes the prolate spheroidal wave function as the splitting and the window (D266, Section 5.6): `tolerance` is then $\eta = \psi_0^c(1)$ (default $10^{-5}$, a relative force error of 1.0 to 1.2 × 10⁻⁵ where the Gaussian's $10^{-5}$ gives 1.4 × 10⁻³), `bandwidth` and `window_bandwidth` give $c$ and $c_1$ (default $c(\eta/2)$), `order` the points of the window, 5 to 8 (default 6), and the grid follows from eq. 15 of its paper refined until the aliasing estimate is at most $\eta/2$, refused with what to do where twice that grid does not reach it; `beta` and `influence` are refused with it, Gaussian kernels refuse `bandwidth` and `window_bandwidth`. The prolate split accepts `continuity` from 0 to 3 and optional `basis_terms` from $k+2$ to 40. Positive continuity defaults to eight terms and a four-point `"BSPLINE"` window. With that window the automatic grid is refined from eq. 15 until its mesh error estimate is at most `tolerance` (half of it for the original density, zero continuity without `basis_terms`), up to eight times finer, and refused beyond (D444). The `"PROLATE"` window takes 5–8 points and its own bandwidth. Zero continuity defaults to the original spheroidal density and six-point prolate window. In Python, `System.pme_tolerance`, `pme_alpha`, `pme_spacing`, `pme_grid`, `pme_order`, and `pme_influence` (`PMEInfluence.SPME`, `Optimal`, `P3M`; D246), and `pme_kernel` (`PMEKernel.Gaussian`, `Prolate`), `pme_bandwidth`, `pme_window_bandwidth`, `pme_continuity`, `pme_basis_terms`, and `pme_window`. The force-only convolution schedule is an internal rule (D433). |
| `[lj_pme]` | `tolerance`, `beta`, `max_spacing`, `grid`, `order` | Particle mesh Ewald for the dispersion, with `lennard_jones = "PME"` (D162): β from $g(\beta r_c)$ = `tolerance` (default $10^{-3}$), $g(x) = e^{-x^2}(1 + x^2 + x^4/2)$, or given; the grid from the largest spacing (1.2 Å) or given; the order, 4, 6, or 8. |
| `[dynamics]` | `integrator` | `VELOCITY_VERLET`, `LEAPFROG`, or `BROWNIAN`: the `dyn.program` (D76). `BROWNIAN` is overdamped Langevin dynamics, the positions only, with `friction` and the temperature of `ensemble = "NVT"`, without a `[thermostat]` (D163b). Its log and file of energies have no total, kinetic energy, temperature, or conserved energy (the velocities are displacements over a step), and its pressure takes the kinetic energy of the bath, $\tfrac12N_fk_BT$. **With constraints, the step must be short:** the mobility $1/(m\gamma)$ moves hydrogens furthest, and a step that moves the lightest atom more than 0.005 nm at random, $\sqrt{2k_BT\Delta t/(m\gamma)}$, is warned of (`brownian_step`); a dipeptide in water at $\gamma$ = 50/ps needs about 0.1 fs, where 2 fs breaks the constraints. In Python, `Integrator.method = IntegratorMethod.Brownian` with `Integrator.friction` and `EnsembleKind.NVT` (D249). |
| | `friction` | With `BROWNIAN` only: the friction $\gamma$ in 1/ps; the mobility of a particle is $1/(m\gamma)$. |
| | `time_step`, `steps` | In ps, and the number of steps of the run, counted from the step it begins at: 0, or the step of the checkpoint of `[input]`. `mdir run --continue` continues the run until it has taken them (D129). |
| | `seed` | Of the initial velocities and of the coupling. |
| | `center_of_mass_interval` | Steps between removals of the motion of the center of mass; with a thermostat, that of the thermostat by default. It may differ from the intervals of the thermostat and the barostat (D479): the schedule then closes a period every $N_g$ steps, the greatest common divisor of the intervals, and at each closing step the couplings whose interval divides the steps taken since the start of the run act, the removal first, then the thermostat, then the barostat; `steps` and the intervals of `[output]` are multiples of $N_g$, `checkpoint_interval` of their least common multiple $N_L$ as well, so that a continued run couples on the same steps. Not under `LANGEVIN`, and not in a Python simulation. |
| `[minimize]` | `method`, `steps`, `initial_step`, `force_tolerance` | `STEEPEST_DESCENT`, the number of steps (positive; 100 by default), the first step (Å) (D73), after which the step grows to at most 0.1 Å (D260), and the largest force at which it stops, in kcal/mol/Å: at the first row of the energies whose largest force is below it, or after `steps` (D219; none by default). It also stops at the first row whose step has shrunk below 10⁻⁷ Å below double precision and 10⁻¹¹ Å in double (D274). Instead of `[dynamics]`. |
| `[ensemble]` | `ensemble` | `NVE`, `NVT` (with `[thermostat]`), or `NPT` (with `[thermostat]` and `[barostat]`). |
| | `temperature`, `pressure` | K, of the initial velocities and the bath; atm, with `NPT`. |
| `[thermostat]` | `method`, `time_constant`, `friction`, `chain_length`, `interval` | `V-RESCALE`, stochastic velocity rescaling, with `time_constant` in ps; `NOSE-HOOVER`, a Nosé–Hoover chain of `chain_length` thermostats (3 by default) with the period `time_constant` in ps, whose state the checkpoints keep (D163a); both control the optimal temperature of the log, and the conserved energy counts what their scaling takes from the particles (D263); a chain driven so far from equilibrium that the factorization of its action no longer follows it stops the run with an error (D206); a `time_constant` below 20 periods of `interval` is warned of (`short_thermostat_period`); or `LANGEVIN`, Langevin dynamics by the middle scheme in every step, with constraints by g-BAOAB (D265), with `friction` in 1/ps (D135), either key in the other an error; steps between its actions (10 by default), under `LANGEVIN` those of the removal of the motion of the center of mass and of the barostat (10 by default with a barostat, otherwise none). Langevin dynamics keeps no momentum, so its degrees of freedom have no three for the center of mass unless `center_of_mass_interval` removes it, and its log has no conserved energy. In Python, `Ensemble.thermostat` (`ThermostatMethod.VRescale`, `Langevin`, `NoseHoover`), `Ensemble.tau_t`, `Ensemble.friction`, `Ensemble.chain_length`, and `Ensemble.coupling_period` (D249). |
| `[barostat]` | `method`, `time_constant`, `compressibility`, `coupling`, `work`, `interval`, `compressibility_z`, `surface_tension`, `surfaces` | `C-RESCALE`, stochastic cell rescaling (D72, D77); ps; 1/atm; `ISOTROPIC`, `SEMI_ISOTROPIC` (x and y scale together from the mean of their pressures, z on its own, D119), or `ANISOTROPIC` (each axis from its own pressure and noise, with `compressibility` one number or three, those of x, y, and z, 0 keeping an edge; the pressures of the axes at the end of the log; a liquid has no stiffness of shape and its edges wander, so this is for solids and cells under unequal stresses, D163c); `AUTO` (the default), `TROTTER` (D92), `TROTTER_FIRST_ORDER` (its energy from the virial before the scaling only, a virial less a period), `EXACT`, or `FIRST_ORDER` (not with `SEMI_ISOTROPIC` or `ANISOTROPIC`), which choose the closing steps of a period as well as the count of the work of the barostat in the conserved energy: `TROTTER` and `TROTTER_FIRST_ORDER` scale in the drift of the step after the one whose pressure gives the strain, half a step after the measurement, `EXACT` scales at the point of the measurement and evaluates again. Without constraints the stiff bonds make the Trotter steps sample too warm and at too large a volume: the gain $G_P$ of one scaling on the pressure of the bonds that are not constrained, $\beta_T c\sum_ik_ir_{0,i}^2N_P\Delta t/(9V\tau_P)$ for isotropic coupling, must stay below 0.5 for `TROTTER` and 1.0 for `EXACT`; `AUTO` takes `TROTTER` at $G_P \le 0.5$ and `EXACT` above, `mdir check` and the log give $G_P$ and warn above a limit, and the choice is recorded in the manifest's `resolved_choices.barostat_work`, which `mdir pin` writes, and in the checkpoint's fingerprint as resolved, so that a continuation that would take other closing steps is another run (D469, Section 6.4). (The Trotter count approximates the work from the virials before and after the step; its error in the conserved energy grows as $1/\tau_P$ and at least as $\Delta t^2$, hardly with the interval, about +1.9 kcal/mol/ps on a 34,779-atom protein–DNA system at $\tau_P$ = 1 ps, 2 fs, and interval 50, and, with constraints, samples the same ensemble within errors; `EXACT` has no such error, at 2.6 to 7.0% of the rate there, and is the count for a run whose conserved energy is the diagnostic, Section 6.4); the steps between its actions, those of the thermostat by default, or an interval of its own (D479, with `center_of_mass_interval`): `TROTTER` and `TROTTER_FIRST_ORDER` then need the barostat at every closing step, its interval dividing the others and above 1, and `AUTO` takes `EXACT` where it does not; with `SEMI_ISOTROPIC`, the compressibility of z in 1/atm (0 keeps the height; that of x and y by default), the tension of each surface normal to z in dyn/cm (0 by default), and their number (2). In Python, `Ensemble.barostat_coupling` (`BarostatCoupling.Isotropic`, `SemiIsotropic`, `Anisotropic`) and `Ensemble.barostat_work` (`BarostatWork.Auto`, `Trotter`, `TrotterFirstOrder`, `Exact`, `FirstOrder`; `Program.plan["barostat"]` gives the resolved `work`, `work_requested`, `work_reason`, and `gain`), `Ensemble.compressibility` (one number or three, 1/bar), `compressibility_z`, `surface_tension` (bar nm), and `surfaces` (D247). |
| `[constraints]` | `hydrogen_bonds`, `rigid_water`, `water_residues`, `analytic_bonds` | SHAKE and RATTLE on the bonds of hydrogen; SETTLE on the waters in double precision, M-SHAKE on their three bonds below it (D112); the names of the residues of water (by default WAT for Amber, TIP3 for CHARMM); without `rigid_water` the waters of an Amber or CHARMM topology run flexible, with a warning (D153). `analytic_bonds = true` enables the checked quadratic one-bond projection (D128); the default is `false`. In Python, `System.analytic_bonds` for the last (D246). |
| `[[restraints]]` | `selection`, `force_constant`, `reference_scaling` | A mask of Amber, and kcal/mol/Å² (D74); under a barostat, `"CENTER"` (the default) scales the center of the references with the cell and keeps their shape, `"ALL"` scales each reference with the cell (D124). |
| `[boundary]` | `type`, `box` | `PERIODIC`, or `NONE`, a run without a periodic cell, which places a cell around the particles that keeps every image beyond the reach of the neighbor structures and stops if they spread too far, and refuses PME, a barostat, the correction for the dispersion, and `box` (D142); the edges of the cell (Å), without a topology or with one of CHARMM, whose coordinates have no cell; for CHARMM also its angles α, β, γ (degrees), the cell taken from CHARMM's symmetric frame into MDIR's lower-triangular one (docs/triclinic.md). |
| `[execution]` | `target`, `threads`, `precision` | `CPU` or `GPU`; the threads of the CPU; `SINGLE`, `MIXED`, or `DOUBLE`. In `SINGLE` and `MIXED`, the step cell is rounded in nm from the binary64 master cell (Section 7.2). In `MIXED`, fields read by a staged neural model and their adjoints use f32 storage by default; `[[energy.model]] stage_field_precision = "DOUBLE"` selects f64 storage (D329). Exported stage bodies keep their declared arithmetic type. Mixed GPU dynamics can request checked bonded force and energy sums through `MDIR_TUPLE_SUMS=workunits`. The compiler selects the scope of each integer add. [Precision and derivative contract](../decisions/D436.md) |
| | `neighbor_capacity` | Neighbors that a neighbor matrix holds per particle at first; a build that finds more makes room, so the value does not change the results. Absent: estimated from the configuration, half as many again as the most neighbors of a particle at the start plus 16, rounded up to four significant bits (D227). The lists of groups do not take their room from it: their first build sizes them (D331). TOWERS sizes its own cell allocations from the setup frame. In Python, `Execution.neighbor_capacity`. |
| | `fast_math` | Whether kernels are rewritten in ways that change rounding: the distance in powers of its square, fused multiply-adds, and in f32 approximate divisions and an approximation of erfc within 3.3e-7 (D90). The default is `true`. |
| | `spatial_order` | Whether the run keeps the particles in the order of their positions (D44). The default is `true`. The files of the run are in the order of the input either way. A particle takes the cell of its anchor, the oxygen of its water or the center of its group of SHAKE (D110), and a cell is ordered by `unit_order`. TOWERS keeps no order by cells and sorts within its packed cell spans. |
| | `unit_order` | `"AUTO"` (default), `"ON"` or `"OFF"`. With `"ON"` the members of each unit (a group of SHAKE, a rigid water, a virtual site with its anchor) follow one another in the state: an order by cells orders each cell by the order of the units, the order of the input with each unit moved to the place of its first member; without one (TOWERS, or `spatial_order = false`) the run takes that order once at the start. `"OFF"` orders a cell by number, or keeps the order of the input. `AUTO` is `"ON"` unless `spatial_order = false`. A minimization, a program of frames, and a distributed run keep their orders: `"ON"` is refused there. The files of the run are in the order of the input either way; the order changes the rounding of the sums only. The log, `mdir check`, and the manifest record the choice as a rule with the counts of the units. D483. |
| | `neighbor_structure` | `AUTO` (the default): the groups with a dual list on a GPU, outside the deterministic mode, for a system of at least 23,000 particles (virtual sites counted) whose loops over pairs all take each pair once (not with implicit solvent or the derivative in the tunables), without `rebuild_interval`, and whose cell is wider than the reach of the groups over 0.999; the matrix otherwise (D261). The log, `mdir check`, and the manifest state the choice and why. `MATRIX`: a row of neighbors for each particle, each pair computed for both. `GROUPS`: groups of 16 particles that share a list, each pair computed once (zero receipts skip the entry's global additions, D425), for the loops whose values all have an exchange contract (D89); on a device, not in the deterministic mode; one list and the reach of 1.5 Å beyond the cutoff unless the keys say otherwise. `TOWERS` (D428): explicitly request a certified periodic traversal on a GPU in mixed precision with deterministic mode off. It rebuilds at each direct evaluation without a neighbor-list skin. The optional reciprocal-stream schedule applies to all three traversals when their buffers are proven independent (D429). In Python, `Execution.neighbor_structure` (`NeighborStructure.Auto`, the default, `Matrix`, `Groups`, or `Towers`; D245, D468). |
| | `towers_shape` | D428 launch preflight. Accepts `"AUTO"` (default) or a table of optional pins. The numeric pins `threads`, `blocks_per_sm`, `stripe`, `panel`, `records`, and `split` take positive integers. Omitted pins are selected automatically. The `cell_height` field accepts `"FULL"`, `"HALF"`, or `"AUTO"` (default). The optional `screen` field accepts `"AUTO"` (default), `"MMA"`, or `"SCALAR"`. AUTO selects MMA for compute capability 7.5 or newer and SCALAR below it. Forcing MMA on an older device fails preflight. The log and manifest record the effective screen and selection reason (D442). The optional `pair_roles` field accepts `"AUTO"` (default), `"ON"`, or `"OFF"`. With the roles, the screen drops candidates whose two particles share no role that the pair region's IR proves (a nonzero charge, a type with a nonzero row of the Lennard-Jones table); such pairs contribute exactly zero, and forces, energy and virial are unchanged bit for bit. AUTO takes the roles when two particles of the setup frame share none, unless a fully pinned launch would lose resident blocks to their shared memory. ON is refused for a pair region that the analysis does not prove, and for a build in which any TOWERS kernel (force, force with virial, energy, virial) goes without the roles; `pair_roles_choice.kernels` gives each kernel's value and reason. A region takes at most four roles, and a table role at most 32 types. The log and manifest give `effective.pair_roles` and `pair_roles_choice` (D480). Threads, panel and stripe are multiples of 32. Threads are at most 1024. The panel is at most 512 and at most twice the thread count. The stripe is at most the thread count. Their product is below $2^{18}$. Records range from panel/32 through stripe times panel/32 and use eight bytes each. The `blocks_per_sm` pin ranges from 1 through 4. Device resource and compiled occupancy limits apply. A split of 1 or 2 partitions the source column; part $p$ takes every `split`-th chunk of 32 sources from $p$ (D454). Large exclusion lists use up to four pairs per lane in blocks inserted among the tower splits (D431). AUTO selects the supported height using the atom count, cutoff and perpendicular face heights (D428). When both heights fit, let $M$ be the number of FULL-grid towers and $p=N/M$ their mean population. AUTO selects HALF when $M/p^2 \le 1/4$ and FULL above that threshold. At that height the setup trial times the per-step rebuild, direct force and cooperative finish for feasible launches. It repeats up to five fastest candidates five times, adding the best candidate of an unrepresented feasible split, and chooses by median combined time (D432). A single candidate skips timing. Under pressure coupling, the trial prefers the plain force-only region when available and falls back to the fused force and virial region only when every step evaluates the virial (D470). Under a barostat, a rectangular (D456) or triclinic (D465) grid with at most one fine-grid cell per particle and a bin to spare on at least one axis uses the fine count on each axis while its current perpendicular bin width covers the stencil. On contraction it uses one fewer bin on an axis where the stencil still fits. Other pressure-coupled grids reserve that bin at setup where possible. A control pin fixes its field. On continuation, a saved TOWERS height fixes the height. Setup reuses a cached choice when the compiled specialization (grid, height, cell capacity, and pair IR), device model, SM count and driver, cutoff, and candidate shapes match, recording the source device and box in `cache_source` (D474); it compiles the shared rebuild kernels once per pack mode, fingerprints the specialized pair IR before compiling force kernels, and lowers candidate force and stripe-retry GPU modules in parallel across `MDIR_COMPILE_THREADS` (D471). Programs without an eligible direct pair region use the derived launch. The setup log and manifest give pair and rebuild times for each timed launch and cell, rank by their sum, and report stripe retries, the winner, margin, below-noise flag and trial cost. The optional `pack` field accepts `"AUTO"` (default), `"COMPACT"`, or `"WIDE"`. AUTO selects WIDE when the maximum initial cell population at the chosen height exceeds 128. Setup records the maximum, mean, population source and rule and compiles the chosen pack for the run (D434). At fixed height, all launch parameters must preserve force, energy, and fused direct virial words (D457). The virial uses Q28 slot forces and the dynamics use the original Q18 words. Cell-relative binary32 displacement can change pair membership at the strict cutoff across heights. With a visible device and toolkit, preflight compiles an eligible force specialization and checks its resident blocks against the requested count. Without a visible device and toolkit, `mdir check` defers the register check to setup, which requires a visible device. Explicit TOWERS runs use the resolved shape for moving-step force, energy, and diagonal or tensor virial evaluations. Python takes the same pins in `Execution.towers_shape` and reports the resolved setup in `Program.plan` (D468). |
| | `deterministic` | Whether every sum is added in an order that the threads do not decide, so that a run gives the same bits from run to run on the same binary and hardware (D84). A step that writes energies then moves the particles as one that does not, and in mixed precision the forces that the steps carry, and those of the checkpoints, are stored in f64; on a device a sum with a product as an operand is a fused multiply-add by the formula alone, and on the CPU a sine and a cosine of one argument are two calls of the C library, not one of `sincos` (D201, D204). The default is `false`: a device then adds the charges of PME with floating-point atomics. On the CPU every sum has a fixed order in either mode, independent of `threads` (D171). |
| | `step_graph` | `"SPANS"` (default), `"LAUNCH"`, `"GRAPH"` or `"AUTO"`. `SPANS` records the work that the host issues between two host boundaries (a wait, a copy, a change of stream) and issues a sequence that repeats, kernels, arguments and all, as a CUDA graph; the device runs the same kernels in the same order, so the results are bitwise those of `LAUNCH` (D448). Without the key on the CPU target it resolves to `LAUNCH`; given there, it is refused. `LAUNCH` submits each kernel individually. `GRAPH` replays ordinary TOWERS steps as CUDA graphs and enables spans for the other steps by default. Eligible `AUTO` inputs below the size threshold time four order-balanced pairs of LAUNCH and GRAPH at setup. For eligible inputs at 408,609 particles or more, AUTO selects LAUNCH without timing and records the particle count and threshold. For smaller eligible inputs AUTO selects GRAPH when its mean saving exceeds twice the sample standard deviation of the paired differences. A tie keeps LAUNCH. The log and manifest include the differences and elapsed setup time in milliseconds. Graph replay requires constrained TOWERS dynamics with mixed precision, Gaussian PME, velocity Verlet and V-rescale, at a fixed cell or under `C-RESCALE` (D450). The schedule must have at least two ordinary steps between boundaries. Dispersion PME, segments, external terms, models, tunables, time-dependent and free-energy programs are refused. An unsupported graph request gives a reason. Where GRAPH is not eligible, AUTO resolves as the key not given, to `SPANS` (`LAUNCH` on the CPU target), and records the refusal in `graph_refusal` (D466). D439. |
| | `term_streams` | `"SINGLE"` (default), `"RECIPROCAL"` or `"TERMS"`. The device streams of the force terms: one; the reciprocal sums of PME on a second (D87, D429); and the loops over tuples on a third, with a force destination of their own, which changes the rounding of the sum of the forces. `TERMS` resolves to `RECIPROCAL` in the deterministic mode, and every value to `SINGLE` on the CPU. The log and the manifest record the resolved value as a rule. D449. |
| | `coupling_step` | `"DEVICE"` (default) or `"HOST"`. Where the arithmetic of the coupling step on the sums of the step runs: on the device, by one thread, so that a V-rescale step that writes no output reads nothing on the host and a C-rescale step reads only its pressures; or on the host, after a copy of the sums. The device takes the host's draws and order of operations, so the trajectory is the same. Resolves to `"HOST"` on the CPU, in a simulation of the Python interface, under a Nose–Hoover chain and under Langevin dynamics, with the reason in the log and the manifest (a rule). D452. |
| `[performance]` | `rigid_units` | Whether the pairs of the rigid kinds of D403 (`mdir check`'s rigid groups) are evaluated by units over segmented lists, an execution choice of the same accuracy (D417, D424). `ON` takes the two most numerous kinds of two or more particles whose molecules exclude all their own pairs and no pair outside them and are of consecutive particles in the input (D446; a kind that is not runs in the rest, with the warning `rigid_units_scattered`, and where no kind is taken and a kind is passed over for this alone `ON` takes the general route with that reason; a refusal depends only on the other reasons), the others reported with the reason; it refuses, with the reason, TOWERS, the CPU target, a precision other than `MIXED`, the deterministic mode, a minimization, a cell that is not periodic, `[free_energy]`, `lennard_jones = "PME"`, a kernel of PME other than `GAUSSIAN`, tunables and `observe`, a system without a topology or without a kind it takes, a covering reach (the pair list distance plus twice the largest covering radius) beyond half the least face width of the cell, and, in Python, frames that write their forces where a taken kind has a site (#916). A covering radius is widened to the positions the run begins with where they lie beyond it, and a warning names a taken kind whose sites the topology defines otherwise than by weights (Amber's extra point) where those positions lie off its constraints, since its first evaluation then differs from the general route's. `OFF` is the general route. `AUTO`, the default, takes the general route until its rule is measured. `mdir check`, the log, and the manifest state the route and, for each kind, whether it is taken and why. In Python, `Execution.rigid_units` (`RigidUnits.Auto`, `On`, `Off`). |

The PME spreading strategy does not add a control-file key: tiled
spreading omits unused bricks while keeping the order-4 f32 gathering
unchanged (D320, Section 8).
The shared scalar grid gather of D325 changes no key, file
format, or overwrite behavior.
The group build's integer bin offsets can use the single-pass device scan
of D321 through an internal compiler pass option.
The three-launch scan stays the default. This changes no `[execution]`
key, precision choice, output format, or overwrite behavior.

**File-backed grids (D178).** The last argument varies
fastest, exactly as in inline nested lists. For a 2×3 grid,
`values_file = "surface.dat"` and `shape = [2, 3]` read this file:

```text
# Values at the three points of the second argument, for each first point.
11 12 13
21 22 23
```

This is equivalent to `values = [[11, 12, 13], [21, 22, 23]]`:
`f(0, 0) = 11`, `f(0, 2) = 13`, and `f(1, 2) = 23` for a discrete
function; a continuous function gives the same values at the corresponding
grid points of `min` and `max`. Line breaks do not set the dimensions.
The reader converts to the internal table order before interpolation.
The same rule extends to three arguments. Relative paths resolve against
the control file. Only finite decimal numbers are accepted, with whitespace
separators and `#` comments; count, shape, periodic endpoints, and output
collisions are checked before compilation. Resolved part output names and
the previous-checkpoint path are protected as well. The manifest hashes the file,
and continuation compares the loaded grid rather than its filename.

## A.2 A run from an Amber topology

```toml
[input]
topology    = "system.prmtop"   # of Amber (tleap, ParmEd)
coordinates = "system.inpcrd"   # and the box; the reference of restraints
# format    = "AUTO"            # AUTO (from the names), AMBER, GROMACS, PDB
# checkpoint = "earlier.h5"     # the state that the run begins from, at its
#                               # step; one of a minimization gives only
#                               # positions

[output]
# manifest = "run.jsonl"        # execution provenance and continuation history
log                 = "run.log" # the log as well as on the standard output
energy              = "run.energy"  # the rows of the log as columns
trajectory          = "run.dcd" # positions, in DCD, XTC (.xtc), or H5MD (.h5md)
checkpoint          = "run.h5"  # the state; mdir run --continue goes on
#                               # from it, and the one before is run.h5.prev
# pull              = "run.pull"    # terms over the centers of groups
# free_energy       = "run.dhdl"    # dH/dλ and the energies of the states
#                                   # of [free_energy] at every energy
energy_interval     = 5000      # steps between energies in the log
trajectory_interval = 5000      # steps between frames
checkpoint_interval = 50000     # steps between checkpoints

[energy]
cutoff            = 9.0         # of the direct terms (Å)
# pairlist_distance = "AUTO"    # reach of the neighbor structures (Å);
                                # AUTO: the cutoff + 1.5, + 3 for the
                                # groups, or measured on a long run
# pruned_distance = "AUTO"      # reach of the inner list of a dual list,
                                # pruned from the structure; needs GROUPS
                                # or AUTO (Å)
# rebuild_interval = 0          # 0: rebuild when a particle has moved half
                                # the skin (default); N: every N steps, not
                                # tested between; may miss pairs (opt-in)
electrostatics    = "PME"       # PME, CUTOFF
coulomb_modifier  = "POTENTIAL_SHIFT"  # NONE, POTENTIAL_SHIFT: the direct
                                       # sum shifted to zero at the cutoff
# coulomb_cutoff  = 9.0         # cutoff of the direct sum of PME (Å), at
                                # most cutoff; not a speed option (D[coulomb-cutoff])
# dispersion_correction = "ENERGY_PRESSURE"  # NONE, ENERGY_PRESSURE
# lennard_jones   = "CUTOFF"    # CUTOFF, PME: the dispersion beyond the
                                # cutoff on a grid, with no correction

# Particle mesh Ewald; every entry has a default.
# [pme]
# kernel      = "GAUSSIAN"      # GAUSSIAN, PROLATE (ESP; fewer grid
                                # points, slower on one GPU at the usual
                                # force errors)
# tolerance   = 1.0e-5          # erfc(β r_c), which gives β; PROLATE:
                                # ψ(1), which gives c (force error ~1e-5,
                                # where the Gaussian default gives ~1e-3)
# beta        = 0.35            # β (1/Å), instead (GAUSSIAN)
# bandwidth   = 14.47           # c, instead (PROLATE)
# window_bandwidth = 15.2       # c1 of the window (PROLATE; from ε/2)
# max_spacing = 1.2             # largest spacing of the grid (Å);
                                # PROLATE: by its aliasing estimate
# grid        = [48, 48, 48]    # the grid, instead
# order       = 4               # of the B-splines: 4, 6, 8; PROLATE:
                                # points of the window, 5 to 8 (6)
# influence   = "SPME"          # SPME, OPTIMAL (as sander), P3M
                                # (optimal for the forces); GAUSSIAN

# Particle mesh Ewald of the dispersion, with lennard_jones = "PME";
# every entry has a default.
# [lj_pme]
# tolerance   = 1.0e-3          # g(β r_c) = exp(−x²)(1 + x² + x⁴/2), x = β r_c
# beta        = 0.33            # β (1/Å), instead
# max_spacing = 1.2             # largest spacing of the grid (Å)
# grid        = [48, 48, 48]    # the grid, instead
# order       = 4               # of the B-splines: 4, 6, 8

# Alchemical states: a selection decoupled from the rest (D161).
# [free_energy]
# couple = ":LIG"               # a mask of Amber of whole molecules
# state  = 0                    # the state of this run, from 0
# soft_core_alpha = 0.5         # of the Lennard-Jones of decoupled pairs
# [free_energy.lambdas]         # a value for each state; 0 is the topology
# coulomb = [0.0, 0.5, 1.0, 1.0, 1.0]
# vdw     = [0.0, 0.0, 0.0, 0.5, 1.0]

[dynamics]
integrator = "VELOCITY_VERLET"  # VELOCITY_VERLET, LEAPFROG (velocities
                                # half a step behind), BROWNIAN (with
                                # friction, 1/ps, and no [thermostat])
time_step  = 0.002              # ps
steps      = 500000             # of the run; --continue runs to them
seed       = 314159             # of the velocities and the coupling
# center_of_mass_interval = 10  # steps between removals of the motion of
#                               # the center of mass: with a thermostat,
#                               # when it acts

[ensemble]
ensemble    = "NPT"             # NVE, NVT (with [thermostat]), NPT (with
                                # [thermostat] and [barostat])
temperature = 300.0             # of the velocities and the bath (K)
pressure    = 1.0               # atm, with NPT

[thermostat]
method        = "V-RESCALE"     # stochastic velocity rescaling,
                                # "LANGEVIN", Langevin dynamics, or
                                # "NOSE-HOOVER", a Nose-Hoover chain
time_constant = 0.5             # ps, with V-RESCALE or NOSE-HOOVER
# friction    = 1.0             # 1/ps, with LANGEVIN
# chain_length = 3              # thermostats, with NOSE-HOOVER
interval      = 10              # steps between its actions

[barostat]
method        = "C-RESCALE"     # stochastic cell rescaling
time_constant = 2.0             # ps
# compressibility = 4.56e-5     # 1/atm (4.5e-5 /bar)
# coupling = "ISOTROPIC"        # ISOTROPIC; SEMI_ISOTROPIC: x and y
#                               # together, z on its own; ANISOTROPIC:
#                               # each axis on its own, with a number or
#                               # three for compressibility
# compressibility_z = 4.56e-5   # 1/atm, of z with SEMI_ISOTROPIC (0 keeps
#                               # the height); compressibility by default
# surface_tension = 0.0         # dyn/cm, of each surface normal to z,
# surfaces        = 2           # with SEMI_ISOTROPIC
# work     = "AUTO"             # the closing steps and the count of the
#                               # work: AUTO: TROTTER below the limit of
#                               # the gain G of the bonds that are not
#                               # constrained, EXACT above it;
#                               # TROTTER: the scaling within the drift of
#                               # a step, its energy from the virials before
#                               # and after; TROTTER_FIRST_ORDER: from the
#                               # one before, a virial less; EXACT: the energy of each
#                               # scaling from the scaled positions, whose
#                               # forces the next step takes; FIRST_ORDER:
#                               # from the virial, as GROMACS does
# interval = 10                 # steps between its actions: those of the
#                               # thermostat

[constraints]
hydrogen_bonds = true           # SHAKE and RATTLE on the bonds of hydrogen
analytic_bonds = false          # checked quadratic solve for one-bond groups
rigid_water    = true           # rigid waters: SETTLE in DOUBLE,
                                # M-SHAKE on their three distances below
# water_residues = ["WAT"]      # names of the residues of rigid water

[boundary]
type = "PERIODIC"               # the box is that of the coordinates;
                                # NONE: no periodic cell

[execution]
target    = "GPU"               # CPU, GPU
precision = "MIXED"             # SINGLE, MIXED, DOUBLE
# threads = 1                   # for the target CPU
# neighbor_structure = "AUTO"   # AUTO: the groups on a GPU for large
                                # systems, else the matrix; MATRIX;
                                # GROUPS: groups of 16 that share a
                                # list, each pair once

# Execution choices of the same accuracy.
# [performance]
# rigid_units = "AUTO"          # ON: the pairs of the rigid kinds by
                                # units on a GPU in MIXED, refused where
                                # they cannot apply; OFF; AUTO: as OFF
                                # until its rule is measured

# A minimization instead of dynamics: steepest descent.
# [minimize]
# method       = "STEEPEST_DESCENT"
# steps        = 2000
# initial_step = 0.1            # Å
# force_tolerance = 1.0         # kcal/mol/Å: ends at the first row of the
                                # energies whose largest force is below it

# Restraints to the positions of 'coordinates', any number of them.
# [[restraints]]
# selection         = "!:WAT & !@H*"  # a mask of Amber
# force_constant    = 10.0            # kcal/mol/Å²
# reference_scaling = "CENTER"        # or "ALL", under a barostat
```

## A.3 Runs over more than one job

`mdir run` takes three options for a run that outlasts a job on a
cluster (docs/driver.md, Section 2.7). Without `--continue`, a run
keeps each output of an earlier run that has its name as `#<name>.<n>#`
before it writes, at most 99 of each (D149):

| Option | Meaning |
|---|---|
| `--continue` | Continues the run from the checkpoint of `[output]` until it has taken its `steps`, counted from the step it began at; without a checkpoint the run begins, and a complete run exits with 0 (D129). It refuses a checkpoint of other physics or coupling, naming each change (D172). What may change: `[execution]` and `pairlist_distance`, `pruned_distance`, and `rebuild_interval` of `[energy]`, with a note in the log; `[output]`, within the rules of its intervals; and a larger `steps`, which extends the run. A change of anything else is a new run, which begins from the checkpoint as `checkpoint` of `[input]`. |
| `--no-append` | With `--continue`, writes the outputs that follow (the log, manifest, files of columns, and frames) to `<name>.partNNNN<ext>` rather than appending them to the files of the run, which are first cut to the checkpoint (D130, D149). |
| `--max-walltime <time>` | Stops at the last checkpoint that leaves time for one more interval between checkpoints, in hours or as `H:MM[:SS]` (D131). |

SIGTERM and SIGINT stop a run at its next checkpoint, and a second signal
stops it at once. A run that stops at a checkpoint exits with 75
(`EX_TEMPFAIL`), from which `--continue` goes on exactly; 0 is a run that
is complete, and 1 an error.

## A.4 Templates of the standard pipeline

`mdir template minimize`, `nvt`, `npt`, and `production` print the stages
of `examples/ala3` with placeholder paths `system.prmtop` and
`system.inpcrd` (D147). They supply restrained minimization (2000 steps),
50 ps at constant volume and 300 K, 100 ps at 1 atm with weaker
restraints, and 1 ns at 1 atm without restraints. The checkpoint chain is
`min.h5`, `nvt.h5`, `npt.h5`, and `md.h5`; production writes `md.dcd`
every 1 ps. Dynamics uses a step of 2 fs, and all stages use PME and
constraints on hydrogen bonds and water. The settings are embedded from
the examples when MDIR is built.

Save each printed control file, edit the input paths, restraint selection,
run length, and execution settings, then execute the files in order with
`mdir run --continue FILE` (A.3). The defaults select a GPU in mixed
precision and need HDF5 checkpoints; `target = "CPU"` uses the host.
The selection `!:WAT & !@H*` and water constraints assume a solute in
water named `WAT`; other systems need their selections and residue names
adapted. The files retain the input coordinates as the restraint reference.
`mdir template md` and `amber` continue to provide the reference files.

## A.5 Preflight

`mdir check FILE` reports the ensemble, configured length in steps and ns,
time step in ps, PME, constraints, target, and precision for every input
format, beside the topology or particle summary (D151). It lists energies,
trajectory, checkpoint, and pulling-coordinate outputs with their paths,
formats, intervals, and whether they are enabled and already exist.
Minimization has an iteration count and a checkpoint at the end, with no
physical duration; a nonperiodic system has no physical cell or density.

Warnings flag existing enabled output files, fixed neighbor-rebuild
intervals, absent energy reports or checkpoints, a missing input checkpoint,
and missing HDF5 or CUDA build support. They include a way to address the
condition and keep exit status 0; invalid input returns 1. The command
does not write files, compile, probe a device, or load a checkpoint. It
describes the stage's configured length, not the work remaining after a
checkpoint, and keeps automatic PME grid and beta settings explicit.

`mdir check FILE --json` writes one JSON object, including on input errors.
`schema_version` is 1; `ok` distinguishes successful input validation from
errors. The report has `system`, `run`, `outputs`, `warnings`, and `errors`;
the first three are absent on failure. Warning entries have `code` and
`message`, while errors are strings. Numeric fields name their units,
such as `duration_ns` and `pressure_atm`; unavailable values are null.
Warnings in this mode are in the report, not on standard error. The full
schema is in [driver.md](../driver.md), Section 1.4.

## A.6 The checkpoint file

A checkpoint is an H5MD 1.1 file [[deBuyl2014]](references.md#debuyl2014)
in the units inside MDIR (nm, ps, u, kJ/mol), every number in 64 bits.
Format 1, below, is the contract of release 0.1.0 (D173):
a reader refuses a newer format and a file of a development build before
the release, and a later format comes with a conversion from the one
before it.

| Path | Holds |
|---|---|
| `/h5md` | `version` [1, 1]; `author/name`; `creator/name` "MDIR" and `creator/version`, MDIR's version and commit |
| `/particles/all/box` | `dimension` 3, `boundary` "periodic" or "none", `edges`: three, or the 3×3 matrix of a triclinic cell, a row per cell vector |
| `/particles/all/{position,velocity,force}` | `step`, `time`, and `value` of shape (1, N, 3); the forces are those the next step begins with |
| `/particles/all/{id,species,mass}` | The numbers of the particles from 0, their types, their masses |
| `/parameters/mdir` | Attributes `format` (1), `state_sha256`, `integrator`, `velocity_offset` (−0.5 with leapfrog), `precision`, `timestep`, `seed`, `first_step`, `part`, `outputs_part`, `trajectory`, `frames`, `bath`, `periodic`, and optionally `minimization_stop` (`"converged"` or `"stalled"`, D476) |
| `/parameters/mdir/barostat_state` | With a barostat that scales every step, nine numbers (D92, D119) |
| `/parameters/mdir/thermostat_state` | With a Nose–Hoover chain, its positions and then its velocities (D163a) |
| `/parameters/mdir/fingerprint/{physics,coupling,execution}` | What defined the run, a line per entry, its name and value separated by a tab (D172) |

`state_sha256` covers the state and the fingerprint, and is checked on
every read; a file changed after it was written is refused, with a pointer
to `<checkpoint>.prev`. The file is flushed to stable storage before it
takes its name, and its directory after. `mdir checkpoint
--print=fingerprint` lists the fingerprint, and docs/driver.md, Section
2.6, says what a run that takes a checkpoint compares.

A trajectory in H5MD (`trajectory = "run.h5md"`, D239) is a
file of the same specification with the units module (version 1.0, `SI`),
the numbers of the state in nm, ps, and kJ/mol, the rows of a value in the
order of the input, and one row per frame:

| Path | Holds |
|---|---|
| `/h5md` | As in a checkpoint, and `modules/units` |
| `/particles/all/position` | `step` (i64), `time` (f64, ps), `value` (f64, or f32 with `trajectory_precision = "SINGLE"`) of shape (K, N, 3), nm |
| `/particles/all/box` | `dimension`, `boundary`; `edges/value` of shape (K, 3), or (K, 3, 3) with the cell vectors of a triclinic cell in rows, its `step` and `time` hard links to those of `position`; no `edges` without a periodic cell |
| `/particles/all/{velocity,force}` | From a Python simulation that asks for them: `value` (K, N, 3) in nm/ps and kJ/mol/nm; the time of leapfrog's velocities is their own |
| `/particles/all/{mass,species}` | The masses (g/mol) and the types; no `id`, the rows being in the order of the input |
| `/observables/potential_energy` | The potential energy of the row of the log at the step of each frame, kJ/mol, where every frame is a step of energy (`trajectory_interval` a multiple of `energy_interval`) |
| `/observables/tunables_version` | From a Python simulation with tunable parameters, the version of their values at each frame |
| `/parameters/mdir` | Attributes `trajectory_format` (1), `period`, `timestep`, `velocity_offset`, `strings`, `precision`, `front_end` |

The `unit` attributes are strings of fixed length, as the units module
gives them, or of variable length with `trajectory_strings = "VARIABLE"`;
`strings` records which. A chunk holds whole frames (one, or as many as fill 64 KiB), nothing is
compressed, and every frame is flushed to the operating system, so a run
that is killed leaves a file that opens with the frames written; a
continued run cuts the file to the frames that its checkpoint counts and
appends, as it does a DCD (A.3). `docs/python-h5md.md` has the reader,
`mdir.read_h5md`, and the measurements.

The native object-model boundary (D191) is described in
[the model contract](../python-model.md). It adds no control-file keys:
object lengths and energies use nm and kJ/mol, whereas this reference keeps
Å and kcal/mol. Both input paths share topology validation, constraint
preparation and semantic IR construction. CHARMM loading retains its explicit
cell and symmetric-frame rotation. No Python bindings are provided yet.

For `[[energy.model]]` with `backend = "STAGES"`, the staged feature and
adjoint fields use f32 storage in mixed precision
by default. `stage_field_precision = "DOUBLE"` selects f64 storage for
them (D329); no other value is accepted. It is refused
for other backends and with single precision. All staged models of a run
must use the same choice, which is recorded in the checkpoint fingerprint.

For `[[energy.model]]` with `backend = "STAGES"`, short sums inside
the model's exported bodies can use a register-held accumulator and fuse
eligible pointwise work on a GPU (D318); the body remains
the same MLIR artifact named
by `path`. No key of this control file selects that opt-in lowering. The
strategy switch is `MDIR_STAGE_SHORT_REDUCTIONS`, documented in
[environment.md](../environment.md).

D350 formalizes the internal neighbor-group buffer ABI and adds no control-file key or input behavior.

### CPU decomposition (D447)

Within `[distribute]`, `domains` accepts a positive count or three positive
axis counts and defaults to 1. A count chooses the factorization with the
smallest domain surface area for the input cell. The traversal is
`"directed"` (default) or `"unique"`, and the in-process transport is
`"local"`. Without the table the ordinary single-domain pipeline runs.

The run log reports the selected factors, domain bounds, imports and
interval traffic. Set `MDIR_DIST_STEP_TRACE` to a fresh prefix for
rank-local per-step files. The checkpoint and continuation keys also
apply to distributed runs. A continuation may change `domains`;
the manifest records both layouts. The deterministic distributed CPU path
uses checked fixed-point words across grids and restarts, and its
`--continue` refuses a control file that adds or drops `[distribute]`
unless `mdir run --continue --force` overrides it, which the log, the
manifest, and the checkpoints record; the checkpoint's fingerprint records
the traversal, the transport, and the grid, whose change is a note
(D447).
