# Appendix B. Taking part

## B.1 Building and testing

MDIR needs a C++17 compiler, CMake 3.20 or later, Ninja, LLVM and MLIR
23.1.2 (`scripts/build-llvm.sh` builds them with the X86, NVPTX, and AMDGPU
targets and the OpenMP runtime), `lit`, and, for NVIDIA GPUs, the driver
and a CUDA toolkit for its headers and device math library. HDF5
(`scripts/build-hdf5.sh`) enables checkpoints.

```sh
cmake -G Ninja -S . -B build -DCMAKE_BUILD_TYPE=Release \
    -DLLVM_ENABLE_ASSERTIONS=ON \
    -DMLIR_DIR=$LLVM_PREFIX/lib/cmake/mlir -DLLVM_DIR=$LLVM_PREFIX/lib/cmake/llvm \
    -DLLVM_EXTERNAL_LIT=$(command -v lit) -DHDF5_ROOT=$HDF5_PREFIX
cmake --build build --target check-mdir
cmake --install build --prefix $PREFIX
```

The installation is `$PREFIX/bin/mdir` with its runtime, the GPU runtime,
and the OpenMP runtime of the LLVM build in `$PREFIX/lib`; its RPATH holds
`$ORIGIN/../lib` and the directories of the libraries it linked, such as
HDF5, so it runs without the build trees of MDIR and LLVM.
`packaging/` builds the same installation in a Docker or an Apptainer
image, on CUDA's runtime image with libdevice from the toolkit.

*Table B.1. Tiers of tests.*

| Tier | How | What |
|---|---|---|
| Default | `lit test` | Dialects and passes (`test/Dialect`), lowerings (`test/Conversion`), templates (`test/Runtime`), generated code run on the host (`test/Integration`), and runs of the driver on the CPU and the GPU (`test/Driver`) |
| Sanitizer | `lit -Dsanitize=1 test` | The GPU tests under compute-sanitizer |
| Release | `lit -Drelease=1 test` | The whole matrix of the tests that run a part of their cases by default (`*-release.test`, `*-release-gpu.test`); the suite of `scripts/release/publish.sh` |
| Scale | `MDIR_BENCH_DIR=<dir> lit test/Scale` | Short runs of the Amber benchmark suite: a part by default, every system with `-Drelease=1`; nothing is timed |
| Host sanitizers | `scripts/build-sanitized.sh <dir>` | All tests with the driver and runtimes under AddressSanitizer and UndefinedBehaviorSanitizer |

The tiers check correctness and time nothing: they share one device among
many tests at once. Throughput is measured by
`scripts/benchmarks/throughput/job.sh`, in a job that has the GPU to
itself.

The Python `observe` tests use Double with cutoff and Mixed with shift
for the dipeptide and Double with shift and Mixed with cutoff for the
mixture in the default CPU and GPU tier. Their release twins test the
full precision and modifier matrix with the same independent CLI file
oracles and closed-form dispersion checks (D324, #530). Both
tiers keep the NPT checks in Double and Mixed precision.

Where two GPU allocations are available, the default tier can run as two
lit shards on independent build trees of one commit (D309), in the
lexical order of the tests (D344). Both
shards must pass; their disjoint selections together contain every default
test. This changes elapsed validation time and uses two allocations, not the
tests or the numerical oracle.

A test that writes outputs puts them under its own `%t` and removes it
first, `rm -rf %t && mkdir -p %t` on its first line: `mdir` keeps an output
that exists as a numbered backup and stops after 99 of them, so a test that
wrote at fixed paths failed after 99 runs of the suite in one build tree
(#423). `test/Lit/test-outputs.test` lists the tests that do not.

## B.2 Where a change goes

The design patterns of the code, and which to use when adding a term, a
pass, a kernel, a strategy, or a target, are summarized in
[internals.md](../internals.md).

Every directory of the repository, what it holds, when to edit it, and
the document that describes it are in
[internals.md, Section 5](../internals.md#5-where-things-are).

**A new term of the potential** implements `TermBuilder` in its own translation
unit and has an explicit factory in `lib/Driver/TermBuilders.cpp`. It builds
native operations in the shared potential over a relation, with parameters as
tuple fields; forces and virial follow by differentiation. Keep contribution
and parameter ranks explicit, and check printed module/lowered equivalence.
See [driver Section 2.12](../driver.md#212-the-files-of-the-builder) for the hook
inventory and bounded typed interfaces.

**A new pass** has its description and options in
`include/mdir/Dialect/MDExec/Transforms/Passes.td`, its code in
`lib/Dialect/MDExec/Transforms`, a test of its IR in
`test/Dialect/MDExec/Transforms`, and a place in the pipeline that
`getPipeline` in `lib/Compiler/Compile.cpp` builds (`mdir emit --stage=pipeline` prints it).

**A new kernel, or device code in a lowering or a template,** starts from
the part's row of [primitives-map.md](../primitives-map.md) and calls the
shared primitives of [device-primitives.md](../device-primitives.md)
within their preconditions (its Section 1.1 gathers them, with where each
is checked); a new hand-written copy where a shared primitive exists
states its reason in the PR, and the row is updated with the change
([workflow.md](../workflow.md#a-piece-of-work)).

**A new optimization** has a switch, a test that compares the results with
and without it, and, if it reorders or overlaps work, an argument in its
decision (Section 12).

## B.3 Tools of diagnosis

| Tool | What it does |
|---|---|
| `mdir doctor [--target=all\|cpu\|gpu] [--timeout=<seconds>]` | Reports the build, probes the CUDA driver and visible devices, and compiles and runs a small system on the requested targets, each run within the limit (120 s by default; D155, #663) |
| `mdir check FILE [--json]` | Validates the input and reports the system, planned run, outputs, and warnings, without compiling or writing files (D151) |
| `mdir template amber`, `mdir template md` | Prints a control file with every keyword and its default |
| `mdir template minimize`, `nvt`, `npt`, `production` | Prints a stage of the standard pipeline, embedded at build time from `examples/ala3` (D147) |
| `mdir emit FILE --stage=STAGE` | Prints the program of a run as the driver built it (`module`), as lowered (`lowered`), or the passes (`pipeline`) |
| `MDIR_PRINT_AFTER=<pass>` | Prints the module after each run of that pass |
| `MDIR_PIPELINE=<passes>` | Replaces the pipeline, for example to turn one option off |
| `mdir-opt --run-reproducer mdir-reproducer.mlir` | Repeats a failure of a pass from the file that `mdir run` writes |
| `MDRT_WAIT=1`, `MDRT_TRACE=1`, `MDRT_PROFILE=1` | Waits after every launch and names the kernel that fails; prints modules, kernels, and launches; times each kernel |
| `mdir bug-report FILE -o DIR [--run]` | Collects the build, the machine, the inputs with their hashes, and every stage of the compilation into one directory for a report |

Kernels are named `<function>_<op>[_<kind>]_<n>`, where `<n>` is the
ordinal of the kernel in the lowering, so a profile or a report of the
sanitizer points at the IR (`MDIR_PRINT_AFTER=gpu-kernel-outlining` prints
the kernels in that order), and a name does not change with the text the
program was built from (D354).

## B.4 How a change is recorded and reviewed

A choice that changes a method, a structure, or a default is recorded as a
decision in `docs/decisions.md`: what was decided, why, and the
measurement before and after. The documents of the design
(`docs/*.md`) describe what is implemented and are updated with the code,
and so is this paper: a change to a method, an algorithm, or an
implementation updates the sections that describe it, their equations,
numbers, and tables, in the same piece of work.
Comments cite methods by the keys of `docs/references.md`, whose entries
are checked against their DOIs (`scripts/paper/verify-references.py`).
A review asks the questions of the checklist of `docs/principles.md`: what
the change assumes about its input and whether the IR states it; whether it
reuses, aliases, or reorders buffers, under what condition, checked where;
whether it can be turned off and is compared both ways; whether it depends
on sizes that the small tests do not vary; and whether a numerical method
is tested on its hard case.

The process around a change is described in `docs/workflow.md`. A change
lives on a branch of its own and opens a draft pull request as soon as its
user-visible design is decided, so that the design can be redirected
early. Its decision carries a label until the merge gives it a number in
the order of the merges. A reviewer runs the full suite on a GPU and
reports the result on the pull request before the maintainer approves the
merge. Before a push, `scripts/check-before-push.sh` runs the cheap checks
of continuous integration (links, decision numbers, changelog fragments, the
list of expected unsupported tests, the release path, control characters in
text files and tabs in Markdown) on the local files, and `git config core.hooksPath
scripts/hooks` makes git run it as a pre-push hook.

D359's explicit term registry and the bounded interfaces of D361 now cover
all kinds of #683: externals, pulls, restraints, generalized Born together
with surface, custom tuple/centroid/compound terms, custom pairs, triplets,
staged/opaque models, every bonded family, and nonbonded terms. The bonded
families are bonds, angles, dihedrals, Urey–Bradley, harmonic impropers,
special 1–4 pairs, and CMAP. Nonbonded owns primary, excluded, reciprocal,
and within-selection LJ/Coulomb contributions and mesh/correction preparation.

Each build owns the adapter instances returned by the explicit factory list
(D362). The list retains static-link reachability. Adapters
borrow physical inputs, named parameter collections and typed construction
services; none receives the complete builder/program or scheduling
state. Born radii stay private to the combined Born/surface adapter. Imported
model bodies, typed results, and cutoff metadata stay private to the model
adapter. The nonbonded role receives an explicit projection of mesh and
correction data, excluding entry and scheduling state.

The hook inventory and implementers are listed in driver Section 2.12.
Generic behavioral hooks have multiple active implementers. Separate table
and tuple refill hooks are folded into one shared array hook; independent
potential declarations and energy columns use one ordered definition record.
Restraint corrections, coordinate reporting, and custom-pair scalar operations
use narrow roles. Dispersion and gradient-shift hooks serve both custom pairs
and built-in nonbonded terms. The shared centroid emitter remains available
to pulls, and ordinary/special 1–4 LJ pairs share a scalar emitter.

Explicit ranks retain field, table, tuple, contribution, declaration, and
output order. Every term remains at the same shared/inlined potential site,
so kernel fusion and SSA names stay unchanged. The migration changes no
control key, numerical method, or format. Each kind commit compares its
printed module/lowered corpus and combined-kind order matrix with one fixed
archived PR base; the final head also compares five checkpoints bitwise and
runs two full-suite shards.

Step 4 (#708, D363) converted term bodies and shared expression scalars to
typed IR. Stage C (#719, D365) removed the remaining generated assembly and its
transitional connections, completing #568. The corpus, order matrix and five
bitwise checkpoints passed; both D309 shards and the model-term tier passed on
the merged head. The validation counts are recorded in D365.

Stage C (#718, D365) constructs the complete program in
one owned native module. `TermIRPlan` owns its context and module; adapters and
parsed model input share that context and remain alive for the full build.
Factories insert declarations, potentials, dynamics programs and entry functions
directly in their original order. `serializeNativeProgram` prints the completed
module once for the existing `Program.module` consumer handoff. Construction
never parses generated operation or type syntax, serializes temporary
connections, rewrites SSA tokens, or repairs loop operands after construction.
The default printer supplies SSA names without builder name hints.

Only user-written custom expressions and staged `ModelTerm` input are parsed
at their boundaries. `StagedModelIR` checks signatures, region shape, block
arguments and returns before typed access, then clones declarations and bodies
with `IRMapping`. Owned buffers preserve resource lifetimes. User string
attributes and diagnostic locations are retained, and duplicate declarations
are not silently renamed. Consumer parsing for display, verification and
lowering remains at its existing boundary. Construction and consumers share
`insertProgramDialects`, including tensor/linalg stage dialects.

All term kinds are native: externals, pulls, restraints, Born with surface,
custom tuples/centroids/compound terms, custom pairs, triplets, staged/opaque
models, every bonded family, and nonbonded LJ/Coulomb including reciprocal,
excluded and within-selection contributions. Shared potential sites, explicit
contribution ranks, field/potential/output order, inlining and fusion remain
unchanged. Narrow hooks receive actual typed operands and return actual typed
results; adapters do not retain names of intermediate SSA values.

Native entry factories cover minimization, dynamics, frames and programs of
parts, including orthorhombic/triclinic cells, supported integrators, virtual
sites, SETTLE/SHAKE, restraint and hosted-model completion, timed terms,
checkpoint restart, observables, free energy, gradients and pull output.
`EntryLoopIR` carries actual block arguments and yielded values; the host
boundary remains in place and loads the original part counts. Minimization
retains accepted/rejected controller state and first-call projection. Frame
checks inspect actual evaluation operations and operand provenance.

The frame product configuration (D380, #726 PR 0) is
internal and off by default. It reserves the energy-cotangent request slot
and the position-gradient-cotangent buffer returned by the frame boundary.
The buffer belongs to each frame, not to the topology parameters. The
separate product entry and its derivative construction follow in later
parts of #726; ordinary generated programs remain byte-identical.

Built-in proper-dihedral coefficient tunables (D372, #730)
remain in the dihedral adapter and share the native tuple-gradient seed
construction with custom tuples. Each Fourier row retains its identity and
order; explicit maps tie coefficient values and accumulate their derivatives.
The Python reference and decision state the complete site order, units and
update contract. Untuned construction keeps the same operations and fields.

The device batch frame configuration (D378, #138 PR 1)
keeps the host form as the default. An internal mode supplies the native
entry's `deviceBatch` flag without changing the existing frames selector or
caller. This reserves plumbing only; the device batch entry, chain rule and
stream handling follow separately. Existing programs remain byte-identical.

The implementation of that entry (D386) now has scoped
caller streams, borrowed device field/table inputs and result views, and f64
scalar expressions evaluated by each consuming kernel rather than the
host. Focused compiler checks include side-stream consumption and rejection
of an escaping device view or a host consumer of a device parameter. The
batch entry also constructs one native loop over contiguous position
views and cell rows, with one descriptor handoff per batch, including device
theta. Immutable maps upload at activation start; mapped updates return fresh
field/table descriptors before evaluation. Ordered CSR contraction and LJ
constant constructors supply the next components. The C++ caller and a
private DLPack exercise entry now write device energy, position gradients,
strain and parameter rows. A two-frame torsion check matches 46 host values
bitwise in each of three calls, with repeated deterministic results and a
theta update that does not restart the activation. Combining rules, PME
corrections, general pair-tail quadrature and Richardson derivatives,
auxiliary outputs, contractions and device input checks are implemented;
their focused checks pass. Measured transfers distinguish integer/status
metadata from numerical results, with zero numerical host transfers.
PME sums are snapshotted on the device before scratch reuse. The
side-stream readback consumers join both queues before a subsequent
release, protecting sources whose lifetime storage assignment fixed
before consumer relocation. All derivative outputs require compilation
with `tunable_gradient`. Caller tangent/cotangent faults are input errors,
and private statistics readers share the batch mutex.
Independent NumPy finite differences check CPU/GPU, Double/Mixed and f32 inputs;
corpus, order, checkpoints, suite and sanitizer gates precede readiness.
The independently implemented host and device dispersion/shift correction
is compared at relative error at most 1e-14, while repeated deterministic
device results and quantities from the same compiled program retain their
bitwise requirements. Device integer powers use multiplication. This
exception changes neither the host implementation nor existing lowering.

COM and thermostat coupling, FIRST_ORDER/EXACT barostat coupling and both
Trotter work modes share typed physical cores. Multistep Trotter periods retain
both closing steps. Leapfrog coupling uses full-time velocities and restores
the stored half step. Period-one Trotter keeps nine pressure-state values and
separate fresh, stored-state and missing-state restart paths. Missing-state
initialization retains atomic kinetic energy without COM removal; fresh
initialization retains group kinetic energy. Existing unsupported period-one
programs of parts retain their diagnostic.

Exact trial virtual-site placement and force spreading deliberately retain the
archived entry cell (#722); trial energy evaluation and other gathers retain
their original cells. Plain energy rows construct no unused virial diagonal;
construction tests check their result-producing operations directly, without a
cleanup pass. Native tests also check operation identity, actual arguments,
serialization ownership and staged-input boundaries.

Static checkpoint restart controls for programs of parts are rejected before
IR construction (ruling 10, #721):
`a program of segments takes restart state through its activation, not a static restart control`.
This is the sole approved diagnostic change: eight exact old/new output pairs
are checked separately, with no exception matching the original corpus or
matrix. Continuation through activation between parts is unchanged.

Every implementation tree compares printed module/lowered outputs against one
archived base, including the combined CPU/GPU, mixed/double order matrix.
Final validation additionally requires five bitwise checkpoint comparisons and
two clean D309 shards. No numerical method, control key, precision mode, file
format or overwrite behavior changes.
