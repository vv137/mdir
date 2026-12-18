# Checkpoints of a Python simulation (D223)

Issue #132, M2a item 5 ([python.md](python.md), Sections 3–5).
Status: implemented (PR #186). The maintainer chose option 1 of the
question below on PR #186.

A Python simulation writes the checkpoint of `mdir run` (H5MD format 1,
D173) and continues from one, written by either front end. The two ways a
run takes a checkpoint keep D172's distinction: continuing the same run
(`mdir run --continue`) and beginning a new stage from another run's
checkpoint (`[input] checkpoint`).

## Interface

```python
sim = mdir.Simulation(program)
sim.reporters.append(mdir.EnergyReporter("prod.dat", 1000))
sim.reporters.append(mdir.CheckpointReporter("prod.h5", 10_000))
sim.run(50_000)
sim.save_checkpoint("prod.h5")            # at any step, between runs

# Later, in another process: the same run goes on.
sim = mdir.Simulation(program, checkpoint="prod.h5")
sim.reporters.append(mdir.EnergyReporter("prod.dat", 1000))   # appended
sim.run(50_000)

# A new stage from the checkpoint of another run (equilibration with
# restraints, then production without them).
sim = mdir.Simulation(production, checkpoint="npt.h5", stage=True)

mdir.read_checkpoint("prod.h5")           # a read-only view of a checkpoint
```

- `Simulation.save_checkpoint(path)` writes the state after the last run:
  step, time, positions, velocities, the forces the next step begins with,
  the cell, the energy the coupling has taken (`bath`), the state of a
  Nosé–Hoover chain (`thermostat_state`, D249), the
  fingerprint, and the entries below. The file appears under its name only when it is
  complete and on stable storage; the one it replaces stays as
  `path + ".prev"` (D132, D173). It is the writer of `mdir run`, called on
  the host, not through the compiled code, and it writes in the call:
  the thread that writes the checkpoints of `mdir run` beside its steps
  (D336) is not used here. A step begins with forces, so a
  simulation that has not run evaluates its start first (`run(0,
  energy=True)`'s evaluation, D213). The next part begins from the state
  written, with new neighbor structures, as `mdir run` builds them anew at
  each checkpoint: a simulation that goes on after `save_checkpoint` and
  one that continues the file take the same steps to the bit in the
  deterministic mode. This ends the activation of the entry (D215), which
  costs a part boundary and a copy of the state per checkpoint. Since it
  frees the buffers of the activation, `save_checkpoint` raises
  `SimulationError` while a view of the simulation or a tensor taken from
  one is alive (a lease, [python-dlpack.md](python-dlpack.md#leases)), as a
  run does: release the view and delete the tensors first.
  After a checkpoint, until the next run or evaluation, the state is on
  the host only: `state()` copies it, and `view()` and `borrow()` raise
  `SimulationError` saying that a checkpoint ended the activation and what
  brings the buffers back (a run, or `run(0, energy=True)` where the
  simulation takes it); a read does not evaluate (#220).
- `CheckpointReporter(file, period)` calls `save_checkpoint(file)` at every
  step that is a multiple of `period`; like a callback, its step ends a part.
  The checkpoint of a step is written before the callbacks of that step
  are called, so a `CallbackReporter` due at the same step takes no view
  there.
  A simulation takes one.
- `Simulation(program, checkpoint=path)` continues the same run, as
  `mdir run --continue` does. It refuses a checkpoint whose physics or
  coupling fingerprint differs from the program's and names each entry with
  its old and new value; another integrator, particle count, or particle
  type is refused as well. A change of the execution (target, precision,
  threads, deterministic mode) is a `UserWarning`, and the bits then follow
  the new mode. The simulation takes the step, the time, the positions,
  velocities and forces, the cell, the bath, and the values of the
  tunables, and its first step takes the forces of the checkpoint, as a
  later part of one simulation does (D215).
- `Simulation(program, checkpoint=path, stage=True)` begins a new stage at
  the checkpoint, as `[input] checkpoint` does: the step and the time
  continue (the random streams are keyed by the absolute step), the bath
  starts at 0, and the forces are taken only if physics and coupling match;
  otherwise a `UserWarning` names what differs and the first part begins
  with an evaluation of the forces of the new physics (`%first_call = 2`,
  as after an update of tunables, D213). Leapfrog's velocities are half a
  step behind already, so that evaluation takes no half kick back; the
  program of segments now selects the kick on `%first_call` for every
  leapfrog program, not only for one with tunables. Unlike `mdir run` from
  `[input] checkpoint`, the evaluation projects the positions onto the
  constraints once more, which they satisfy already. A minimization's
  checkpoint, or a minimizing program, takes the positions and the cell
  only and begins at step 0 (as in `mdir run`).
- The time continues from that of the checkpoint, whose run may have had
  another time step; the step keys the random numbers (A13), so a stage at
  the step of the checkpoint does not repeat the numbers of the run before
  it.
- `read_checkpoint(path)` returns a read-only `Checkpoint` with the step,
  time, positions, velocities, forces, cell, integrator, precision,
  fingerprint as `(group, name, value)` tuples, the tunables, and the
  provenance entries.

For TOWERS, Python writes the resolved height to the checkpoint's
`/parameters/mdir/towers_cell_height` attribute (D468).
`mdir.read_checkpoint(path).towers_cell_height` returns `"FULL"` or `"HALF"`,
or `None` when the attribute is absent. As with `mdir run --continue`,
`Simulation(program, checkpoint=path)` uses the saved height when present,
including with an AUTO shape or a conflicting `Execution.towers_shape`
pin. If the heights differ, the simulation resolves the shape again at
the saved height before building its engine. `Program.plan` still describes
the original compilation. A checkpoint from the continued simulation
records the height it used.

### Errors

- A build without HDF5: `UnsupportedError`.
- A file that is not a checkpoint, of a newer format, of a development build
  before 0.1.0, or whose state does not match its hash: `InputError`, with
  the pointer to `.prev` that `mdir run` gives.
- A refused continuation (above): `InputError`. A write that fails:
  `SimulationError`; the simulation is unchanged.
- `checkpoint=` with a program that minimizes, or `save_checkpoint` on a
  simulation that failed: `InputError` and `SimulationError` respectively.

### Threads

The HDF5 library is thread-safe only if it was built so, and MDIR does not
ask that of a build: the library of the reference build (1.14.6) reports
that it is not (`H5is_library_threadsafe`). `save_checkpoint` and a
`CheckpointReporter` write after the mutex of the runs is released and
without the GIL, so in a script with threads a checkpoint of one simulation
could be written while another simulation writes a frame in H5MD or a
checkpoint of its own, or while a thread reads a file (#262). Every use of
the library in MDIR therefore holds one mutex of the process
(`getHDF5Mutex`, `include/mdir/Driver/HDF5.h`):

| Use of the library | Where it holds the mutex |
|---|---|
| `save_checkpoint`, `CheckpointReporter`, the checkpoints of `mdir run` (`writeCheckpoint`) | from the creation of the file to its close; the `fsync` and the renames that follow are outside it |
| `mdir.read_checkpoint`, `Simulation(program, checkpoint=)`, `mdir run --continue` and the restart input, `mdir checkpoint` (`readCheckpoint`) | the whole read |
| `H5MDReporter` and `[output] trajectory = "x.h5md"` (`H5MDWriter`: open, append, each frame, close) | each call ([python-h5md.md](python-h5md.md)) |
| `mdir.read_h5md` and its frames (`H5MDReader`: open, each frame, close) | each call |

These are all the calls of the library in MDIR. `read_checkpoint`,
`Simulation(program, checkpoint=)`, and `read_h5md` release the GIL while
they read, so a thread that waits for the mutex does not hold the other
threads of Python. Code that holds the mutex takes neither the mutex of
the runs nor the GIL (a frame is written inside a part, which holds the
mutex of the runs first), so the order of the locks is one.

What the mutex does not cover: h5py, PyTables, or another module that
brings a copy of the library into the process is another library with a
state of its own when it is another shared object, and the same library
outside the mutex when it is the same one; do not read a file with such a
module in one thread while MDIR writes in another, unless that library is
thread-safe. Worker processes are not affected: each has its own library;
open a file in the worker, not before the fork. Two simulations that write
one path race for the names of the file system, whatever the library does.

*Evidence.* `python-hdf5-threads.test` and its GPU twin: four threads at
once write 120 checkpoints of each of two simulations (one of which also
writes 6 frames in H5MD inside its runs), read a checkpoint 120 times, and
read a trajectory of 4 frames 120 times; every file read holds what was
written, and the files written hold the states to the bit (480 operations
in about 3 s on the CPU). The test cannot prove that two threads are never
inside the library; it exercises the paths. With the mutex taken out of
the checkpoint code alone, 30 of 30 runs of it failed: 26 ended with a
segmentation fault, and 4 with errors of the readers and of the writer
("has no group 'particles'", "cannot write") on files that are sound. With
it, 30 of 30 passed.

### Reporters across a continuation

As `mdir run --continue` (D129, D130, D149): with `append=True` (the
default) an energy file that exists keeps its rows up to the checkpoint's
step and is appended to; a trajectory whose name the checkpoint records is
cut to the frames the checkpoint counts and appended to. A trajectory of
another name is refused, as `mdir run` refuses it. With `append=False` the
files of the reporters are those of the part, `<name>.partNNNN<ext>`. A
checkpoint written by a Python simulation records the name of its
trajectory reporter's file and its number of frames, so `mdir run
--continue` appends to it in turn. Without a continuation the files are
backed up as before (D207).

## Fingerprint of a Python model

D172's fingerprint lists what defined a run in three groups: physics,
coupling, and execution. A Python model has no control file, so its
fingerprint is built in memory from the model, with the entries that the
control file of the same model writes: the same names (`[energy] cutoff`,
`[[restraints]]`, `[thermostat] interval`, ...), values in the units of the
control file (Å, kcal/mol/Å², atm), and the same canonical text. A setting
is recorded when it was given explicitly (assigned on the Python object),
as D172 records written keys (maintainer ruling 6 of
[python.md](python.md)). The topology files are hashed by their
contents as `mdir run` hashes them (the coordinates file is not one of
them), and so are the masses and the reference of the restraints. A Python
script and a control file that set the same options of the same files have
the same fingerprint, and either continues the other's run.

An integer of the fingerprint is written exactly, by one function that the
control file and the model share (D347, #620): below
$2^{53}$ in magnitude as the text of its double, as every integer was
written before, and from $2^{53}$ on with all its digits. Before #620 an
integer went through a double, so from $2^{53}$ on distinct values had one
text, and a seed of $2^{53}+1$ continued the run of $2^{53}$. A checkpoint
whose integers are all below $2^{53}$ (seeds, intervals, grids, counts)
continues as before. One written before #620 with a larger integer, which
in practice is a seed, records the rounded text (for example
`9.223372036854776e+18`) and is refused by `--continue` and by a Python
continuation as a change of the coupling: such a run begins anew from the
checkpoint, as `checkpoint` of `[input]` in a control file or as the state
of a new Python simulation.

`Execution.neighbor_capacity`, when given and not 0, is the entry
`[execution] neighbor_capacity` that the control file's key writes
(D227). A run that gives the same capacity to both
front ends continues without a warning; a capacity in one of them only is
a change of the execution, with the warning of one. The estimate, 0 or
the key absent, has no entry.

`Execution.neighbor_structure` and `System.pruned_distance`
(D245) are the entries `[execution] neighbor_structure` and
`[energy] pruned_distance` of the group `execution`, the first when the
field was set and the second when there is a dual list: a continuation
with another structure is the same run with other execution, with a note.

`Ensemble.barostat_coupling` (D247) is the entry `[barostat] coupling` of
the group `coupling`, when the field was set or is not the default of an
absent key. `Ensemble.barostat_work` is the entry `[barostat] work`,
always under a barostat, as resolved: `BarostatWork.Auto` is recorded as
the closing steps it took, as the control file's fingerprint records them
(D469).

`Ensemble.thermostat` (D249) is the entry
`[thermostat] method` of the group `coupling`, always written under a
thermostat, as the control file must write the key: `"V-RESCALE"`,
`"LANGEVIN"`, or `"NOSE-HOOVER"`. With it, `[thermostat] friction` under
Langevin dynamics, `[thermostat] chain_length` when the field was set or
is not 3 under a Nosé–Hoover chain, `[thermostat] time_constant` when
`tau_t` was set (not under Langevin dynamics), and `[thermostat] interval`
when `coupling_period` was set. Brownian dynamics has `[dynamics]
integrator`, `[dynamics] friction`, and `[ensemble] ensemble = "NVT"`, and
no entry of `[thermostat]`. A checkpoint holds the state of a Nosé–Hoover
chain, which a continuation takes in either front end
([python-model.md](python-model.md#the-thermostats-and-brownian-dynamics)).

Settings without a control-file key (custom terms in Python's units,
tunables) have entries of their own: a CLI run never has them, so a
checkpoint with them is a new stage for `mdir run`, never `--continue`.

**Decided (option 1, maintainer on PR #186).** Some Python defaults
differed from what the control file takes when its key is absent. Since
D248 (#281) the first three are the control file's, and a
model that leaves them out writes no entry for them, as a control file
without the keys writes none; the rule below still writes the methods:

| Setting | Python default until D248 | Control file without the key, and Python now |
|---|---|---|
| `switch_distance` | 1.0 nm (switch on) | equal to `cutoff` (no switch) |
| `pairlist_distance` (execution group) | 1.35 nm | `cutoff` + 1.5 Å |
| `center_of_mass_interval` under NVT/NPT | 0 (no removal) | the thermostat interval |
| thermostat and barostat methods | implied by `Ensemble.kind` | must be written (Python: `Ensemble.thermostat`, stochastic velocity rescaling by default, since D249; the barostat still implied) |

Recording only given settings would let a Python model and a control file
that both leave out `switch_distance` look identical with different
physics. A setting is therefore recorded when it was given *or* when the
value the Python model resolves differs from the control file's value for
an absent key, and the methods that `Ensemble.kind` implies are written.
The truncation is written as the control file writes it: a switch by its
`switch_distance` (no entry when it equals the cutoff, which is no
switch), the other modifiers by `lennard_jones_modifier`, and none by no
entry. `coulomb_cutoff` is written in Å only when it is below the cutoff
(D[coulomb-cutoff]); equal to the cutoff it is the run without it, and the
control file's fingerprint drops the key then as well. A restraint writes `selection` and `force_constant` (kcal/mol/Å²),
and `reference_scaling` only when it is `"ALL"`. The code is
`lib/Driver/ModelFingerprint.cpp`.

## Additional entries of format 1

Format 1 stays: the new entries are datasets that a reader of release 0.1.0
ignores, outside `state_sha256` (which every reader recomputes), with a hash
of their own that a reader of this release checks when present. No
migration is needed and no changelog entry under Changed.

- `/parameters/mdir/front_end`: `python` (absent: the control file).
- `/parameters/mdir/model_sha256`: SHA-256 of the physics and coupling
  groups of the fingerprint and of the tunable declarations.
- `/parameters/mdir/plan_sha256`: SHA-256 of the canonical text of the
  program's plan (target, precision, deterministic, order, dtypes, PME
  grid, entry) and of its semantic IR.

They are provenance: a continuation decides by the fingerprint, which a
reader of release 0.1.0 compares as well.
- `/parameters/mdir/tunables`: the declarations as text, one dataset of
  values per tunable, the version and the history (D213).
- `/parameters/mdir/extras_sha256`: SHA-256 of the entries above.

`mdir checkpoint FILE` prints them when present.

## Evidence

`test/Driver/python-checkpoints-*.test` (`Inputs/python_checkpoints.py`)
on the dipeptide in water (1168 particles), deterministic mode, on the CPU
and on one RTX 3090, in double and mixed precision. Every comparison below
is of the bits of the positions, velocities, and forces at step 20 (zero
differing values in each of the eight combinations of target, precision,
and direction):

| Case | Reference | Result |
|---|---|---|
| `mdir run` stops at step 10, Python continues to 20 (NVE, NVT; NPT with PME, SHAKE and SETTLE) | `mdir run` of 20 steps | equal to the bit; energy file and DCD byte for byte; same fingerprint and bath |
| Python writes step 10, `mdir run --continue` to 20 (same three) | a Python continuation of the same file, and `mdir run` of 20 steps | equal to the bit; files byte for byte |
| Python with tunable charges updated at step 10, checkpoint at 15, continued | the same simulation going on after `save_checkpoint` | equal to the bit; values, version 1, history `[(0, 0), (10, 1)]`, energy rows with `tunables_version` |
| Stages of other physics from step 10 (restraints added, 310 K, NPT, and leapfrog at 310 K) | `mdir run` from `[input] checkpoint` | equal to the bit |
| A stage of the same physics | `mdir run` of 20 steps | equal to the bit |

Before #121 was fixed (PR #173) the Python and CLI programs built their
neighbor structures at different steps. With that difference, Python ->
`mdir run` and the stages agreed within $2.2\times10^{-16}$ nm in double
precision, and the continuation in each direction from one file was
already exact. A simulation that ran on after `save_checkpoint` without
starting a new activation differed from the continued file by
$1.1\times10^{-16}$ nm. This is why the next part now begins from the
state written.

Refusals of the same run name each entry: `[[restraints]]` and "the
reference of the restraints", `[ensemble] temperature`, `[ensemble]
ensemble` and `[barostat] method`, `[energy] electrostatics`, and "the
masses" and "the files of the topology" for a topology whose first mass was
changed. Another integrator is refused in both modes. Another precision is
a warning naming `[execution] precision`. `mdir run --continue` refuses a
Python checkpoint with tunables (`[python] tunables`) and begins a stage
from it.

Corrupted files are refused by the bindings (with the pointer to `.prev`),
by `read_checkpoint`, and by `mdir checkpoint` (exit status 2). The cases
are a flipped bit in the positions (the state hash), a changed character
of `model_sha256` (the hash of the additional entries), a truncated file,
and a file that is not HDF5. The error without HDF5
(`python-checkpoints-no-hdf5.test`) runs only in a build without HDF5,
which the standard build does not make.

The GPU scenarios take about 10 minutes together on one RTX 3090, most
of it compiling the programs.
