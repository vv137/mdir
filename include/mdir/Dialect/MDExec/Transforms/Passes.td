// Passes of the md_exec dialect.

#ifndef MDIR_DIALECT_MDEXEC_TRANSFORMS_PASSES_TD
#define MDIR_DIALECT_MDEXEC_TRANSFORMS_PASSES_TD

include "mlir/Pass/PassBase.td"

def CheckTransfers : Pass<"md-exec-check-transfers", "::mlir::ModuleOp"> {
  let summary = "Checks copy completion and buffer lifetimes without moving waits";
  let description = [{
    Checks gpu.memcpy source and destination borrows until a recognized
    same-block blocking gpu.wait completes the copy. A token definition or
    an asynchronous wait alone is not host completion. Refuses conflicting
    accesses, frees, and unsupported required alias or effect contracts.
    The analysis changes no operation or attribute (D358).
  }];
}

def ReuseNeighbors : Pass<"md-exec-reuse-neighbors", "::mlir::ModuleOp"> {
  let summary = "Reuses neighbor structures across the iterations of a loop";
  let description = [{
    A neighbor structure that is built in the body of a loop is built in
    every iteration. The pass makes the structure a value that the loop
    carries, and replaces the build with a refresh, which builds only when
    the structure is no longer valid.

    Before:

    ```mlir
    scf.for ... {
      %cells = md_exec.build_cells %x, %cell ...
      %nl    = md_exec.build_neighbors %cells, %x, %cell ...
      ...
    }
    ```

    After:

    ```mlir
    %nl0 = md_exec.empty_neighbors ...
    scf.for ... iter_args(%nl = %nl0) {
      %nl1 = md_exec.refresh_neighbors %nl, %x, %cell ... policy(check)
      ...
      scf.yield %nl1
    }
    ```

    The structure is empty when the loop begins, so the first iteration
    builds it.

    A refresh that repeats the last refresh of its structure (the same
    positions and cell, as values, and the same parameters) is removed,
    also where a loop carries the structure and only repeats that refresh:
    the potential of an output at the state of a step reads the structure
    of the step and does not act on it (D237).

    With `prune-skin` above zero, each refresh with the policy `check`
    keeps a dual list (D114): the inner list, which the loops over pairs
    take, is pruned from the outer one with the reach `cutoff +
    prune-skin` (`prune_skin` of `md_exec.refresh_neighbors`).
  }];
  let options = [
    Option<"pruneSkin", "prune-skin", "double", /*default=*/"0.0",
           "The skin of the inner list of a dual list, in the units of "
           "the cutoff; 0 keeps one list">
  ];
  let dependentDialects = ["::mdir::md_exec::MDExecDialect",
                           "::mdir::mdrt::MDRTDialect"];
}

def RebuildAtInterval
    : Pass<"md-exec-rebuild-at-interval", "::mlir::ModuleOp"> {
  let summary = "Rebuilds neighbor structures at a fixed interval, whether "
                "they are valid or not (opt-in; may miss pairs)";
  let description = [{
    NOT A DEFAULT. A run takes this pass only when its control file sets
    `rebuild_interval`, and the driver then warns at the start of the run.

    Gives every refresh with the policy `check` the policy `interval`: the
    structure is built at the first refresh and at every `interval`-th
    refresh since the last build, and is not tested for validity at the
    refreshes between. A particle that moves more than half the skin in
    fewer refreshes than that leaves pairs out of the structure while they
    are within the cutoff, and the forces between them are not computed.
    The run saves the test at each step, and on a device the wait of the
    host for its result.

    The structure is still tested at each build, before it, and a build
    that finds it no longer valid is counted: the driver reports how many
    were late. A particle that went too far and came back within the
    interval is not seen. See D88.

    ```mlir
    %nl1 = md_exec.refresh_neighbors %nl, %x, %cell ... policy(check)
    ```

    ```mlir
    %nl1 = md_exec.refresh_neighbors %nl, %x, %cell ... interval(10)
             policy(interval)
    ```

    Runs before `md-exec-expose-validity`, which then leaves the refresh
    alone.
  }];
  let options = [
    Option<"interval", "interval", "int64_t", /*default=*/"0",
           "The number of refreshes after a build at which the structure "
           "is built again">
  ];
}

def ChooseScatter
    : Pass<"md-exec-choose-scatter", "::mlir::ModuleOp"> {
  let summary = "Chooses the strategy of each scatter-accumulate on a device";
  let description = [{
    Sets `scatter(...)` (`#md_exec.scatter`) on each op whose lowering for
    a device adds values into a field at indices that its threads share,
    where the strategy's preconditions hold (D285,
    docs/device-primitives.md). The preconditions are the functions of
    include/mdir/Dialect/MDExec/Scatter.h, which the lowering calls as
    well. Runs on programs for a device, after the precision and the
    algebra of the sums are assigned (`md-exec-assign-algebra`), and before
    the storage, which sizes the bins of the tiles from it. A strategy that
    adds in another order needs the algebra of the sums to allow it: a sum
    whose algebra is `fixed_order` (the deterministic mode), or that states
    none, is refused (D301).

    - `md_exec.reciprocal`: `tile(E)`, the charges spread through tiles of
      block memory, one for each bin of $E^3$ points of the grid (D282).
      It can be tiled where the spreading allows reordering, the grid is
      in f32 or f64, the template has kernels of bins of $E$
      points (4, 8, 16), a tile of $(E + n - 1)^3$ values (order $n$) with the
      particles of a round fits 48 KiB of block memory, and every edge of
      the grid has at least $E + n - 1$ points, so that a point of a tile
      wraps around the grid once at most. With `tile=auto`, the default,
      a sum is tiled where its grid is in f32 and has at least
      `tile-min-points` points: a smaller grid has too few bins to occupy a
      device, and a grid in f64 spreads faster as before. `tile=on` tiles
      every sum that can be tiled, `tile=off` none.
    - `md_exec.tuple_for`: `hash(S, P, L)`, the values of the tuples of a
      block added in a table of the block's particles in block memory
      first (D283), with `S` the slots for `block-size` threads of `arity`
      members, rounded up to a power of two, `P` = `hash-probes` slots
      tried before a direct atomic, and `L` = `hash-least` the fewest
      tuples of a launch that take the table, chosen on the host by the
      count. A loop takes it where its destinations allow reordering, it
      may share particles (not `disjoint`), has no global sums,
      adds to its destinations (none overwritten), each a number or a row
      of a static length of f32 or f64, and the table fits 48 KiB. The
      lowering applies it where it evaluates each tuple once, to a run of
      loops in one kernel if each of them takes it and their joint table
      fits. `hash=on` takes the table at any count (`L` = 0), `hash=off`
      never.
    - `md_exec.pair_for`: `hash(S, P, L)` on a loop whose conflict is
      `atomic`, which adds the value of a pair at both of its particles:
      the loops over groups, each pair once, and the two-ended loops over
      the rows of a matrix, `(directed, atomic)` (D291). `S` is the
      slots for `block-size` threads that each add to 3 particles a unit
      of work (one of the group, two of the entries), `L` =
      `pair-hash-least` the fewest units of work of a launch over groups
      that take the table (a loop over a matrix takes it at any count). A
      loop takes it where its destinations allow reordering, it has
      destinations, each a number or a row of a static length
      of f32 or f64, and the table fits 48 KiB. `pair-hash=on` takes the
      table where it applies, `pair-hash=off` (the default) and
      `pair-hash=auto` never.
      Measured on an RTX 4090, the table made these loops slower (the
      entries of a block are distinct particles; docs/device-primitives.md,
      Section 2.7).
    - `md_exec.scatter_add`: `hash(S, P, L)` with `S` the slots for
      `block-size` threads of one value each and `L` = `hash-least`, where
      the destination allows reordering, the destination is a number
      or a row of a static length of f32 or f64, and the table fits 48 KiB.
      `scatter-hash=on` takes the table at any count, `scatter-hash=off`
      never.

    The thresholds, the edge, the probes, the block size, and the 48 KiB
    of block memory are the entries of the tuning policies for `arch`
    (include/mdir/Dialect/MDExec/DevicePolicy.h,
    D420); an option other than -1 overrides its entry.

    With `explain`, each choice and each refusal is a remark on its op; a
    choice by a threshold of a default entry that was not measured on
    `arch` says so.

    ```mlir
    %u, %w, %f = md_exec.reciprocal %x, %q, %cell, %moduli
                   grid([64, 64, 64]) order(4) beta(3.12) coulomb(138.935)
                   scatter(tile(8)) : ...
    ```
  }];
  let options = [
    Option<"tile", "tile", "std::string", /*default=*/"\"auto\"",
           "The tiles of PME: auto, on, or off">,
    Option<"arch", "arch", "std::string", /*default=*/"\"\"",
           "The architecture that the kernels are compiled for (sm_89), "
           "whose entry of the tuning policies gives each value of -1; "
           "none takes the default entry">,
    Option<"deviceClass", "device-class", "std::string",
           /*default=*/"\"\"",
           "The model of the device (RTX4090), whose entry of the tuning "
           "policies for the architecture and model wins over that of the "
           "architecture; none takes the entry of the architecture">,
    Option<"tileEdge", "tile-edge", "int64_t", /*default=*/"-1",
           "The points of an edge of a bin of the tiles: 4, 8, or 16; -1 "
           "the policy's (8)">,
    Option<"tileMinPoints", "tile-min-points", "int64_t",
           /*default=*/"-1",
           "With tile=auto, the least number of points of a grid that is "
           "tiled; -1 the policy's (500000; 300000 for the class RTX4090 "
           "of sm_89)">,
    Option<"hash", "hash", "std::string", /*default=*/"\"auto\"",
           "The tables of the tuples: auto, on (at any count), or off">,
    Option<"hashLeast", "hash-least", "int64_t", /*default=*/"-1",
           "With hash=auto, the fewest tuples of a launch that take the "
           "table; a launch of fewer keeps the atomics; -1 the policy's "
           "(100000)">,
    Option<"pairHash", "pair-hash", "std::string", /*default=*/"\"off\"",
           "The tables of the loops over pairs that add at both ends: "
           "auto (the atomics, as measured faster), on, or off">,
    Option<"pairHashLeast", "pair-hash-least", "int64_t", /*default=*/"-1",
           "The fewest units of work of a launch of a loop over pairs that "
           "take the table; a launch of fewer keeps the atomics; -1 the "
           "policy's (0)">,
    Option<"scatterHash", "scatter-hash", "std::string",
           /*default=*/"\"auto\"",
           "The tables of md_exec.scatter_add: auto (from hash-least "
           "values), on (at any count), or off">,
    Option<"hashProbes", "hash-probes", "int64_t", /*default=*/"-1",
           "The slots that a search of the table tries before the value "
           "goes to the destination with an atomic; -1 the policy's (8)">,
    Option<"blockSize", "block-size", "int64_t", /*default=*/"-1",
           "The threads of a block of the tuples, as convert-md-exec-to-gpu "
           "launches them; -1 the launch policy's (128)">,
    Option<"explain", "explain", "bool", /*default=*/"false",
           "A remark on each op for its choice or the reason of a refusal">
  ];
}

def ChooseHostPairs
    : Pass<"md-exec-choose-host-pairs", "::mlir::ModuleOp"> {
  let summary = "Chooses the lanes of the rows of the loops over pairs on "
                "the host";
  let description = [{
    Sets `host(lanes(W))` on each `md_exec.pair_for` of a program for the
    CPU where the precondition of include/mdir/Dialect/MDExec/HostPairs.h
    holds and the mode selects it (D402). The host lowering
    then runs each row `W` candidates at a time in registers of the
    `vector` dialect, lane `l` summing the candidates `k = l (mod W)` and
    the lanes combined by halving. Runs after `md-exec-assign-algebra`
    and before `md-exec-assign-storage`, which carries the attribute; the
    lowering checks the precondition again.

    - `W`: `width` where it is not 0. Otherwise, in the deterministic mode
      (`md_exec.deterministic` on the module), 8 in f32 and 4 in f64
      whatever the host, so that the bits do not depend on its vector
      width; otherwise the host's register (`vector-bits`) over the bits
      of the type that the kernel computes in.
    - `mode=auto` (the default): the lanes where the policy of the host
      `cpu` (HostPairs.h, `findPolicy`) makes them the default; a host
      that was not measured keeps the scalar row; in the deterministic
      mode every loop that the precondition admits, on every host.
      `mode=lanes`: every loop
      where the precondition holds. `mode=scalar`: none.

    With `explain`, each choice and each refusal is a remark on its op.

    ```mlir
    %e = md_exec.pair_for %nl, %x, %cell ins(...) reduce(...) cutoff(0.9)
           policy(directed, owner_only) host(lanes(8)) { ... } : ...
    ```
  }];
  let options = [
    Option<"mode", "mode", "std::string", /*default=*/"\"auto\"",
           "auto (the host's measured policy), lanes, or scalar">,
    Option<"width", "width", "int64_t", /*default=*/"0",
           "The lanes of a row, a power of two from 1 to 64; 0 takes them "
           "from the mode and the host">,
    Option<"cpu", "cpu", "std::string", /*default=*/"\"\"",
           "The CPU of the host as LLVM names it (znver3), the key of its "
           "policy">,
    Option<"vectorBits", "vector-bits", "int64_t", /*default=*/"128",
           "The width of the host's vector registers in bits">,
    Option<"explain", "explain", "bool", /*default=*/"false",
           "A remark on each op for its choice or the reason of a refusal">
  ];
}

def AssignAlgebra
    : Pass<"md-exec-assign-algebra", "::mlir::ModuleOp"> {
  let summary = "States the algebra of each value that an op reduces";
  let description = [{
    Sets `md_exec.algebra` (`#md_exec.algebra`) on every op that reduces
    values, one entry for each value in the order of
    `md_exec::algebra::getReducedTypes` (D301,
    include/mdir/Dialect/MDExec/Algebra.h): `any_order_exact` for an
    integer or an
    `or`, and for a floating-point number `any_order` (any order; its
    rounding then depends on the order), or `fixed_order` with
    `deterministic` (the result must not depend on the threads). The
    strategies of `md-exec-choose-scatter` and the lowerings read the
    algebra, not the mode; both refuse an op that states none.

    Runs after the passes that rebuild loops (fusion, the accumulation of
    destinations, the narrowing of sums) and after the precision, which
    fixes the types, and before `md-exec-choose-scatter` and
    `md-exec-assign-storage`, which carries the attribute onto the storage
    form. It replaces an algebra already stated.

    A sum across domains (`md_dist.all_reduce`, `md_dist.halo_sum`) is
    `fixed_order` in every mode: its lowering adds the domains in their
    order, so the result has the same bits on every run for the same
    decomposition and build, not for another decomposition (#409).
    This pass is the only one that states an algebra (the maintainer's
    guard on #470): every other pass carries it unchanged, and a sum that a
    pass creates states none until this pass runs.

    With `deterministic`, the module takes the unit attribute
    `md_exec.deterministic`, whose verifier refuses `any_order` on a
    floating-point value anywhere in the program.

    ```mlir
    %u, %bad = md_exec.particle_for ins(%v : !md.field<@atoms, 3 x f64>)
                 reduce(%z, %false : f64, i1) { ... }
                 {md_exec.algebra = #md_exec.algebra<any_order, any_order_exact>}
    ```
  }];
  // The attribute is of md_exec, which a module of md_dist alone has not
  // loaded (#835).
  let dependentDialects = ["::mdir::md_exec::MDExecDialect"];
  let options = [
    Option<"deterministic", "deterministic", "bool", /*default=*/"false",
           "The deterministic mode (D84): floating-point sums are fixed_order">
  ];
}

def CheckAlgebra
    : Pass<"md-exec-check-algebra", "::mlir::ModuleOp"> {
  let summary = "Refuses an op that reduces values without a stated algebra";
  let description = [{
    Every op that reduces values (`md_exec::algebra::reduces`: the loops
    over particles, pairs, and tuples, `md_exec.scatter_add`, and
    `md_exec.reciprocal`; `md_dist.all_reduce` and `md_dist.halo_sum`)
    must state the algebra of each, as
    `md_exec.algebra` (D301); the verifier of the
    attribute checks its count and its entries. Like
    `--md-check-transposes` (D295), the check fails at each op that states
    none, naming it.
  }];
}

def ChooseNeighbors
    : Pass<"md-exec-choose-neighbors", "::mlir::ModuleOp"> {
  let summary = "Chooses the kind of each neighbor structure and the policy "
                "of the loops over it";
  let description = [{
    With `kind=groups`, a neighbor structure becomes a structure of groups
    of 16 particles that share a list of neighbors (D89,
    docs/neighbor-groups.md), and every loop over it takes the policy
    `(unique, atomic)`: each pair once, the value of the kernel added to
    both particles. It does so only when every loop over pairs over the
    structure has an exchange contract for each destination, symmetric or
    antisymmetric, and for each sum, symmetric: the value of the kernel for
    (j, i) follows from that for (i, j). Otherwise the structure stays a
    matrix. The weight of a sum stays that of the sum over both orders of
    each pair; the lowering doubles it.

    A structure is found through the refreshes and the loops that carry it
    to where it begins (`md_exec.build_neighbors` or
    `md_exec.empty_neighbors`); a loop over a structure whose beginnings
    cannot be found keeps the matrix, and so do those beginnings.

    The values of a structure that becomes groups take the type of groups
    (D413): the beginnings, the refreshes, the values that
    an `scf.for` carries, and the results of an `scf.if` that chooses it. A
    structure that reaches a call, a return, or another op whose types the
    pass does not follow keeps the matrix, with all its beginnings.

    Structures of groups are built on a device only: the pass runs on
    programs for a device.

    ```mlir
    %nl = md_exec.empty_neighbors kind(matrix) width(96) ...
    %f, %e = md_exec.pair_for %nl1, ... exchange [antisymmetric, symmetric]
               policy(directed, owner_only) { ... }
    ```

    ```mlir
    %nl = md_exec.empty_neighbors kind(groups) width(96) ...
    %f, %e = md_exec.pair_for %nl1, ... exchange [antisymmetric, symmetric]
               policy(unique, atomic) { ... }
    ```

    Only a structure of groups keeps a dual list (D114). The refreshes of a
    structure that stays a matrix lose `prune_skin` and `stale`, and the
    `md_exec.reference_positions` and `md_exec.reference_cell` of such a
    structure lose `pruned`: a test of the inner list that a fused loop
    still computes reads the build, and its result is not used.
  }];
  let options = [
    Option<"kind", "kind", "std::string", /*default=*/"\"groups\"",
           "The kind of structure to choose where the loops allow it: "
           "groups or matrix">
  ];
}

def ExposeValidity
    : Pass<"md-exec-expose-validity", "::mlir::ModuleOp"> {
  let summary = "Makes the test of validity of a neighbor structure a loop";
  let description = [{
    A refresh with the policy `check` tests whether a particle has moved
    more than half the skin since the structure was built. The pass makes
    the test a loop over particles and hands its result to the refresh:

    ```mlir
    %nl1 = md_exec.refresh_neighbors %nl, %x, %cell ... policy(check)
    ```

    ```mlir
    %ref   = md_exec.reference_positions %nl
    %moved = md_exec.particle_for ins(%x, %ref) reduce(%false : i1) {
    ^bb0(%x_i: vector<3xf64>, %ref_i: vector<3xf64>):
      ...   // |x_i − ref_i|² > (skin / 2)²
    }
    %nl1 = md_exec.refresh_neighbors %nl, %x, %cell moved(%moved) ...
             policy(check)
    ```

    `md-exec-fuse-loops`, run afterward, fuses the loop with the loop that
    writes the positions: the thread that moves a particle tests it as
    well. The test is not a global maximum any more, which on a device
    takes three kernels. No thread computes more than the displacement of
    its own particle, and a thread writes only if its particle has moved
    too far.

    The structure is rebuilt in the same steps as before.

    A refresh of an empty structure builds it whatever has moved. The pass
    gives it the policy `always`.
  }];
  let dependentDialects = ["::mlir::arith::ArithDialect",
                           "::mlir::vector::VectorDialect"];
}

def FuseLoops : Pass<"md-exec-fuse-loops", "::mlir::ModuleOp"> {
  let summary = "Fuses loops over pairs, and loops over particles";
  let description = [{
    Two `md_exec.pair_for` ops are fused into one when they run over the
    same neighbor structure, positions, and cell, with the same cutoff and
    policy, and the second does not use a result of the first.

    The fused loop has the fields, destinations, and global sums of both,
    and its kernel is the first kernel followed by the second. Common
    subexpression elimination, run afterward, removes what the two kernels
    compute twice.

    The results are the same as before, bit for bit: every sum receives the
    same contributions in the same order.

    Two `md_exec.particle_for` ops on the particles of one set are fused as
    well. The second may read a field that the first writes: a loop over
    particles computes the value of a particle from the values of that
    particle, so the second kernel reads what the first has yielded. A kick
    and the drift that follows it become one loop:

    ```mlir
    %v1 = md_exec.particle_for ins(%v, %f, %m) outs(%e0) { ... }
    %x1 = md_exec.particle_for ins(%x, %v1) outs(%e1) { ... }
    ```

    ```mlir
    %v1, %x1 = md_exec.particle_for ins(%v, %f, %m, %x) outs(%e0, %e1) {
      ...   // the kick, then the drift with the velocity of the kick
    }
    ```

    A field that only the second loop reads is not stored at all.

    Two `md_exec.tuple_for` ops over the same incidence, positions, cell,
    and arity are fused as well when the second does not use a result of
    the first (D139): the kernel takes each displacement once. If an op
    between them uses a result of the first, the second moves up after the
    first when everything it uses is defined before; otherwise the ops
    between them that use the first, if they are pure and the second uses
    none of them, move after the second (D150), as the sum of the virials
    of the sums over the centers of groups does while the weight of each
    next loop is computed between them.

    With `integration-runs`, a loop over particles that closes a run of
    loops over the tuples of a disjoint set is not fused with a later one
    that opens the next run. A device joins a loop over particles, the
    loops over disjoint tuples that read it, and the loop over particles
    that reads them into one kernel (D110), and a loop is the loop after of
    one run or the loop before of the next, not both: the projection of the
    velocities of a leapfrog step under Langevin dynamics and the
    constraints of the positions that follow its drift are then one kernel
    each. A loop closes a run if the loops over tuples that it reads are
    all over disjoint sets and without global sums, their destinations are
    read by loops over particles alone, and one of them reads a
    destination of a loop over particles as a field of its members. A loop
    opens a run if it has no global sums, such a loop over tuples reads a
    destination of it as a field of its members, and the destinations of
    that loop are read by loops over particles alone, none of which feeds
    loops over disjoint tuples in its turn (a third run).
    Neither holds for a loop over particles that a loop over disjoint
    tuples with global sums reads, as the projection that sums the virial:
    its run is no kernel.
  }];
  let options = [
    Option<"integrationRuns", "integration-runs", "bool", /*default=*/"false",
           "Leave apart the loop over particles that closes a run of loops "
           "over disjoint tuples and the one that opens the next">
  ];
  let dependentDialects = ["::mdir::md_exec::MDExecDialect"];
}

def SimplifyDistance
    : Pass<"md-exec-simplify-distance", "::mlir::ModuleOp"> {
  let summary = "Rewrites pair kernels in powers of the squared distance";
  let description = [{
    A pair kernel receives the squared distance `r2`. A kernel that was
    written in terms of the distance starts by taking the square root. The
    pass writes every value of the kernel as a sum of terms

    ```text
    c · r^p
    ```

    with `c` free of explicit powers of `r`, carries that form through
    sums, products, quotients, and integer powers, and emits code only
    where a value is needed. An even power of `r` is computed from `r2`
    and from `1 / r2`; only an odd power needs the square root.

    A kernel whose results contain only even powers of the distance, such
    as the Lennard-Jones energy and force, ends up with no square root.

    A product of two sums is not multiplied out: the terms of the expanded
    product can be much larger than the product, and their sum then loses
    digits.

    A term with an inverse power of `r` is 0 where its factor `c` is 0:
    the term selects 0 there. Where two particles all but meet, the power
    can leave the range of its type (in f32, `r^-14` once `r` is below
    about 0.002 nm), and `c · r^p` would be 0 · ∞ = NaN for a pair with no
    interaction, such as a Lennard-Jones pair of ε = 0.

    The pass reassociates floating-point arithmetic, so results change in
    their last bits against the kernel as written. It rewrites the program
    once, at compilation, so two runs of the same program still give the
    same bits, and the deterministic mode (D84) keeps it; `fast_math =
    false` leaves it out.

    With `radial`, the terms of a value that share their factors that do
    not depend on the distance, and whose part that does includes a
    function other than a root or a power (an exponential, erfc), become
    one term: those factors times `md_exec.radial` of a function of the
    squared distance, which the module gains, `(f64) -> f64`. The screened
    Coulomb force of Ewald summation becomes q_i q_j times one function of
    r², which `md-exec-expand-radial` tabulates (D94).
  }];
  let options = [
    Option<"radial", "radial", "bool", /*default=*/"false",
           "Separate the functions of the distance alone into "
           "md_exec.radial">
  ];
  let dependentDialects = ["::mlir::arith::ArithDialect",
                           "::mlir::func::FuncDialect",
                           "::mlir::math::MathDialect"];
}

def NarrowSums
    : Pass<"md-exec-narrow-sums", "::mlir::ModuleOp"> {
  let summary = "Sums only the elements of a vector sum that are used";
  let description = [{
    A loop that sums a vector over particles, pairs, or tuples sums every
    element, but its users may take only some: the pressure of an isotropic
    barostat and of the log takes the trace of the virial, three of its
    nine elements. The pass follows each vector back from its users,
    through elementwise arithmetic and `vector.extract`, to the sums of the
    loops, and makes each loop sum only the elements used: its initial
    value, the value its kernel yields, and its result shrink to them, and
    a vector of the old type with zeros elsewhere replaces the result. A
    user that the pass does not know uses every element.

    The elements kept are summed as before, to the bit; the kernel no
    longer computes the others, which canonicalization removes.

    ```mlir
    %w = md_exec.pair_for ... reduce(%w0 : vector<9xf64>) { ... }
    %t0 = vector.extract %w[0] : f64 from vector<9xf64>
    %t4 = vector.extract %w[4] : f64 from vector<9xf64>
    %t8 = vector.extract %w[8] : f64 from vector<9xf64>
    ```

    ```mlir
    %d = md_exec.pair_for ... reduce(%d0 : vector<3xf64>) { ... }
    %w = vector.from_elements %d[0], %z, %z, %z, %d[1], %z, %z, %z, %d[2]
    ```
  }];
  let dependentDialects = ["::mlir::vector::VectorDialect"];
}

def FoldTables
    : Pass<"md-exec-fold-tables", "::mlir::ModuleOp"> {
  let summary = "Computes what a kernel derives from tables once per entry "
                "of the tables";
  let description = [{
    A value of the kernel of a loop that depends only on tables, looked up
    at the same indices, and on constants, such as 4 ε σ¹² of Lennard-Jones
    from the tables of σ and ε of the pair of types, is the same for every
    pair of particles of those types. The pass computes it once per entry,
    into a new table (`md_exec.tabulate`), and the kernel looks it up
    there: a load for the arithmetic of each pair of particles. The new
    table is computed in f64, before `md-exec-assign-precision`, so a kernel
    in f32 reads the value rounded once.

    Only the values that the rest of the kernel uses are tabulated; a table
    that serves two loops is made once. The tables that a kernel reads at
    the same indices become one table of vectors, read with one lookup and
    taken apart with `vector.extract`: one load of 8 bytes for the two
    coefficients of Lennard-Jones, not two of 4. The pass runs on kernels in
    f64, before the precision is assigned.

    ```mlir
    %s = md.lookup %sigma[%ti, %tj] : ... -> f64
    %e = md.lookup %epsilon[%ti, %tj] : ... -> f64
    %s2 = arith.mulf %s, %s : f64
    ...
    %a = arith.mulf %e, %s12 : f64
    %force = arith.mulf %a, %r14 : f64
    ```

    ```mlir
    %t = md_exec.tabulate (%sigma, %epsilon : ...) { ... } -> ...
    ...
    %a = md.lookup %t[%ti, %tj] : ... -> f64
    %force = arith.mulf %a, %r14 : f64
    ```
  }];
}

def ExpandRadial
    : Pass<"md-exec-expand-radial", "::mlir::ModuleOp"> {
  let summary = "Makes each md_exec.radial a table in f32, or its function "
                "in f64";
  let description = [{
    In a kernel that computes in f32, `md_exec.radial` becomes a lookup in a
    table of its function of the squared distance s: the intervals of s
    that the bits of s as an f32 number name, with `bits` bits of its
    significand (2^bits intervals for each power of two), from the cutoff
    squared down to 2^-10 of it, and in each a polynomial of degree 3 in
    u = s − (the start of the interval), fitted at four Chebyshev nodes in
    f64. The index of an interval is the bits of s shifted, clamped to the
    table; the start of the interval is exact in f32, and so is u. The pass
    takes the fewest bits, from 4 to 12, whose polynomials are within a
    tenth of `tolerance` of the function in f64, relative to the largest
    value of the function on each interval, at 17 points of each, and fails
    if those in f32, as a kernel evaluates them, are not within
    `tolerance`.
    The table, four f32 numbers for each interval, is a constant of the
    module (`memref.global`), which a device reads with one load of 16
    bytes.

    The search for a table depends on the function (its ops and constants
    in order), the cutoff, and the tolerance alone. Its result is kept for
    the process under those three, behind a mutex, so that the test of
    `md-exec-simplify-distance` (whether a table holds the function, D159),
    this pass, and the later lowerings of the process search once; a
    function that no table holds keeps its answer without coefficients. The
    oldest tables leave once those kept pass 16 MiB (a table of 12 bits is
    0.6 MiB). The kept tables change no result: a lowering gives the same
    module with them and without.

    In a kernel that computes in f64 the function is inlined.
  }];
  let options = [
    Option<"tolerance", "tolerance", "double", /*default=*/"3.0e-7",
           "The largest relative error of a table">
  ];
  let dependentDialects = ["::mlir::arith::ArithDialect",
                           "::mlir::math::MathDialect",
                           "::mlir::memref::MemRefDialect",
                           "::mlir::vector::VectorDialect"];
}

def Approximate
    : Pass<"md-exec-approximate", "::mlir::ModuleOp"> {
  let summary = "Approximates divisions and erfc in the f32 kernels of "
                "loops (fast_math)";
  let description = [{
    The control keyword `fast_math` runs the pass, after
    `md-exec-assign-precision`. In the kernels of `md_exec.pair_for` and
    of `md_exec.tuple_for` over tuples that are not disjoint, the terms of
    the potential, in f32:

    - A division may be approximate (`afn`): on a device it becomes
      `div.approx.f32` or `rcp.approx.f32`, within 2 ulp, instead of the
      correctly rounded sequence.
    - An exponential may be approximate (`afn`): on a device `ex2.approx`
      of the argument times log2(e), within 2 + 1.2 |x| ulp (about 1.5e-6
      at the cutoff of the direct sum of Ewald, x = -(β rc)² ≈ -10),
      instead of the reduction of the argument that `expf` makes.
    - `math.erfc(sqrt(y) * c)`, with `c` a positive constant, becomes

      ```text
      exp(-c² y) · P(t),   t = 1 / (1 + x / 2),   x = sqrt(y) · c,
      ```

      with P a polynomial of degree 9 fitted to erfc(x) exp(x²) on
      [0, 6] (`scripts/fit-erfc.py`): the relative error of P in f32 is
      below 3.3e-7 there, that of `erfcf` a few ulp. The argument of the
      exponential rounds to f32 as it does in the exponential of the
      derivative of erfc, which the kernel of a force has already:
      `exp(y * k)` with `k` within 4 ulp of `-c²` is taken as it is, so the
      two share it. Beyond 6, erfc(x) < 2.2e-17 and the term does not
      count. A negative argument cannot match, so the rewrite never sees
      one.

    The kernels of loops over particles and of loops over disjoint tuples,
    the integrators and the constraints, keep their arithmetic: the
    constraints divide by the masses and solve for their multipliers, and
    an inverse mass within 2 ulp weighs the members of a group otherwise
    than the masses that the kicks divide by, which heated JAC by 7 K in
    2 ns (D112).

    In a force of the direct sum of Ewald, the erfc term is a share
    1 / (1 + 2 x²) of the force factor, so the relative error of the force
    that the approximation adds is at most that of erfc over 1 + 2 x².

    ```mlir
    %s = math.sqrt %r2 : f32
    %x = arith.mulf %s, %beta : f32
    %e = math.erfc %x : f32
    ```

    ```mlir
    %k = arith.mulf %r2, %minus_beta2 : f32
    %g = math.exp %k : f32
    %t = arith.divf %one, %d fastmath<afn> : f32   // %d = 1 + x / 2
    %p = math.fma ...                               // P(t), Horner
    %e = arith.mulf %g, %p : f32
    ```
  }];
  let dependentDialects = ["::mlir::arith::ArithDialect",
                           "::mlir::math::MathDialect"];
}

def ShareDivisions
    : Pass<"md-exec-share-divisions", "::mlir::ModuleOp"> {
  let summary = "Shares the divisions of the f64 kernels of loops over pairs "
                "(fast_math)";
  let description = [{
    The control keyword `fast_math` runs the pass, after
    `md-exec-assign-precision` (and `md-exec-approximate`) and before
    `md-exec-assign-algebra`, where the types are fixed and `cse` has made
    each value one SSA value (D366, #731). In each block of
    the kernel of an `md_exec.pair_for`, the scalar `arith.divf` in f64:

    - With `rsqrt`, a division by `math.sqrt(x)` becomes a product by
      `math.rsqrt(x)`, one for all the divisions by that root, after it;
      `1 / sqrt(x)` becomes the `rsqrt` itself, and a root that nothing
      else takes is removed.
    - A division by any other SSA value `y` becomes a product by one
      reciprocal of `y` that all the divisions by `y` share: `1 / y` once,
      after the definition of `y` (at the start of the block when `y` is
      defined outside it, as `r2` is), and `a / y` becomes `a · (1/y)`; a
      division `1 / y` becomes the reciprocal itself. Without `rsqrt` a
      root is such a value.

    Every such division is rewritten, a lone one too: the rounding of a
    quotient then follows from its formula alone, not from how many other
    divisions by its divisor the kernel has. A step that writes energies,
    whose kernels divide more, so gives the forces of a step that does not
    (#97), and a run in parts those of a run in one piece. The kernels of
    `md_exec.tuple_for` and of `md_exec.particle_for`, f32 kernels, and
    vector divisions are left as they are: an f32 kernel under `fast_math`
    takes approximate divisions already (D90), and the other kernels have
    not been measured.

    The pipeline sets `rsqrt` for a device and not for the host. On a
    device `math.rsqrt` in f64 lowers to libdevice's `__nv_rsqrt`, PTX's
    `rsqrt.approx.f64`, which ptxas expands into an estimate and its
    refinement: measured on an RTX 5090 (sm_120), within 0.51 ulp of
    1/√x, against 1.5 ulp for `1 / sqrt(x)`, and `a · rsqrt(x)` within
    1.48 ulp of a/√x, as `a / sqrt(x)` is. On the host `math.rsqrt` lowers
    to `1 / sqrt(x)`, the reciprocal of the root that the divisions share
    without `rsqrt` anyway.

    Rounding. `a · (1/y)` rounds twice, so it is within 2u + u² of a/y
    (u = 2^-53), against u for `a / y`. Neither overflows nor underflows
    where `a / y` does not as long as `1/y` is a normal number, which holds
    for the squared distances of a pair kernel, r² in (0, r_c²]. The
    rewrite is made once, at compilation, so a program gives the same bits
    from run to run, and the deterministic mode (D84) keeps it; its bits
    differ from those of the kernel as written.

    ```mlir
    %inv = arith.divf %one, %r2 : f64
    %r = math.sqrt %r2 : f64
    %t = arith.divf %a, %r : f64
    %u = arith.divf %b, %r2 : f64
    ```

    ```mlir
    %one = arith.constant 1.0 : f64
    %inv = arith.divf %one, %r2 : f64     // at the start of the block
    %r = math.sqrt %r2 : f64
    %root = math.rsqrt %r2 : f64          // with rsqrt
    %t = arith.mulf %a, %root : f64
    %u = arith.mulf %b, %inv : f64
    ```
  }];
  let options = [
    Option<"rsqrt", "rsqrt", "bool", /*default=*/"false",
           "Divide by a root as a product by math.rsqrt">
  ];
  let dependentDialects = ["::mlir::arith::ArithDialect",
                           "::mlir::math::MathDialect"];
}

def AssignPrecision
    : Pass<"md-exec-assign-precision", "::mlir::ModuleOp"> {
  let summary = "Assigns floating-point types to fields and kernels";
  let description = [{
    Before the pass, every field and every kernel has the reference
    precision, `f64`. The pass gives each field the type it is stored in
    and each kernel the type it computes in, according to the precision
    policy.

    A mode assigns a type to each role:

    | Mode | `position` | `force` | `kernel` | `integrator` | `accumulator` |
    |---|---|---|---|---|---|
    | `single` | `f32` | `f32` | `f32` | `f32` | `f64` |
    | `mixed` | `f64` | `f32` | `f32` | `f64` | `f64` |
    | `double` | `f64` | `f64` | `f64` | `f64` | `f64` |

    An option that is named after a role replaces the type of that role.

    Fields that must have one type are stored together: a loop-carried
    field with the fields it is initialized and updated with, and the field
    that a loop accumulates into with the result of the loop. The type that
    fields are stored in is, in this order:

    1. the element type of a buffer that holds one of them, as
       `mdrt.from_buffer` and `mdrt.to_buffer` state it;
    2. the type of `position`, if one of them is used as positions;
    3. the type of `position` for a field read by a neural stage, if
       `stage-fields-f64` is selected and positions are f64;
    4. the type of `force`, if a loop over pairs writes one of them;
    5. the type of `integrator`, if a loop over particles writes one of
       them.

    A loop over pairs computes in the type of `kernel` and a loop over
    particles in the type of `integrator`. Where `kernel` is narrower than
    the positions, a loop over particles converts the positions to it once,
    and the loops over pairs and over tuples that are not disjoint (the
    terms of the potential, not the constraints) take that field
    (`kernel-positions`; D79); a loop over pairs that takes each pair once
    (over groups) keeps the positions as they are stored, which its
    lowering moves to the frames of the groups before converting them
    (D101). Values are converted where they
    enter and leave a kernel. Global sums are accumulated in the type of
    `accumulator`.

    Scalars outside the loops keep the type `f64`.

    An operation of a kernel with the unit attribute `md.fixed_precision`
    keeps the types that its builder gave it: its operands are not
    converted and its results keep their type (the normal deviates of the
    noise in binary32, D484). A conversion `arith.extf` or
    `arith.truncf` that the types of the kernel make the identity is
    dropped.

    With `deterministic`, a field that a buffer holds (`mdrt.from_buffer`,
    `mdrt.to_buffer`, and the buffers of host calls) reaches the fields of
    the steps through a loop over particles that copies it, converting it
    to the type of the buffer. Otherwise the type of a buffer of the
    boundary, by rule 1, decided that of every field stored together with
    it: the forces that a loop of steps carries took the type of the
    buffer of a host call where the loop's result reached one, which
    depends on the schedule of the energies and on the program, a run of
    `mdir run` or of segments, and the trajectory with them (#102, #105).

    The results agree with those of the reference precision within a
    tolerance only.
  }];
  let options = [
    Option<"mode", "mode", "std::string", /*default=*/"\"double\"",
           "The precision mode: single, mixed, or double">,
    Option<"position", "position", "std::string", /*default=*/"\"\"",
           "The type of positions that no buffer holds: f32 or f64">,
    Option<"force", "force", "std::string", /*default=*/"\"\"",
           "The type of fields that loops over pairs write: f32 or f64">,
    Option<"kernel", "kernel", "std::string", /*default=*/"\"\"",
           "The type that loops over pairs compute in: f32 or f64">,
    Option<"integrator", "integrator", "std::string", /*default=*/"\"\"",
           "The type that loops over particles compute in: f32 or f64">,
    Option<"accumulator", "accumulator", "std::string",
           /*default=*/"\"\"",
           "The type that global sums are accumulated in: f32 or f64">,
    Option<"stageFieldsF64", "stage-fields-f64", "bool", /*default=*/"false",
           "Store fields read by neural stages, including adjoints, in f64 "
           "when positions are f64 (opt-in in mixed mode)">,
    Option<"kernelPositions", "kernel-positions", "bool",
           /*default=*/"true",
           "Whether loops over pairs, and over tuples that are not "
           "disjoint, take the positions converted once to the type of "
           "the kernel, where that is narrower than the positions">,
    Option<"deterministic", "deterministic", "bool", /*default=*/"false",
           "Whether a buffer at the boundary of the program reaches the "
           "fields through a copy, so that the type of a buffer does not "
           "decide that of the fields of the steps (#102)">
  ];
  let dependentDialects = ["::mdir::md_exec::MDExecDialect",
                           "::mlir::arith::ArithDialect"];
}

def AccumulateDestinations
    : Pass<"md-exec-accumulate-destinations", "::mlir::ModuleOp"> {
  let summary = "Lets loops that a loop over particles adds up accumulate "
                "into one destination";
  let description = [{
    A loop over particles that adds the fields of several loops over pairs
    or tuples, as the forces of the terms of a potential are added, reads
    them all and each is stored:

    ```mlir
    %f1 = md_exec.pair_for ... outs(%z1 : !vec) { ... }
    %f2 = md_exec.tuple_for ... outs(%z2 : !vec) { ... }
    %v = md_exec.particle_for ins(%f1, %f2, ...) {
    ^bb0(%a: vector<3xf64>, %b: vector<3xf64>, ...):
      %s = arith.addf %a, %b : vector<3xf64>
      ...
    }
    ```

    Where each field is the destination of a loop that accumulates from
    zeros (`md_exec.zeros`), used by the loop over particles alone, and the
    loops come in the order of the sum, each loop accumulates onto what the
    loop before it gave, and the loop over particles reads the last:

    ```mlir
    %f1 = md_exec.pair_for ... outs(%z1 : !vec) { ... }
    %f2 = md_exec.tuple_for ... outs(%f1 : !vec) { ... }
    %v = md_exec.particle_for ins(%f2, ...) { ... }
    ```

    A loop that stands before the loop of the term that the sum adds before
    it moves down to follow that loop, with the pure ops between the two
    that read its results (the sums of the energies and of the virials of
    the terms), where the other loop reads none of them. A loop that gives
    the energy of its term with its forces stands where the energy is added
    (`md-exec-fuse-loops`), which is before the forces of a term whose
    forces need a number computed from its own sums, as a term over the
    centers of groups does (D139); in a step without energies the loops
    stand in the order of the sum. Moved, the loop accumulates onto the
    terms before it in both kinds of step, so that the forces are added in
    one order and one type whatever else the step computes (#240): left
    where it stood, it kept its own field, which the loop over particles
    added in `f64` to the `f32` sum of the terms before it.

    A loop computes `a0 + Σ`, so the sums are those of the loop over
    particles, in the same order, in the type of the destination: to the
    bit where that is the type in which the loop over particles added
    (double precision); in the mixed mode the forces are added in `f32`
    where they were added in `f64` after being stored in `f32`, as GROMACS
    adds them. A run of such loops in one kernel adds to one buffer and
    stores it once (`convert-md-exec-to-gpu`).

    Before, two destinations of one loop over tuples that the chain adds
    one after the other become one (D150): the kernel yields the sum of the
    two contributions of each member into the first, and the chain adds it
    once. The forces of the sums over the centers of groups, which one
    fused loop gives (D139), become one field that accumulates onto the
    terms before it, so that the loop is evaluated once for each tuple
    with atomics. The sums are those of the loop over particles in another
    order: equal, not to the bit.

    With `separate-tuples`, a chain whose loops over pairs come first and
    whose loops over tuples follow becomes two chains (D449):
    the loops over pairs accumulate into one destination and the loops over
    tuples into another, from zeros, and the loop over particles adds the
    second to the first, `a + (b0 + b1 + ...)` in place of
    `((a + b0) + b1) + ...`. The two chains then write disjoint memory, so
    the tuples may run beside the pairs on a second stream
    (`md-exec-assign-streams{tuples=true}`). The order of each sum is fixed
    by the program, not by the streams; it differs from the single chain in
    the last bits.
  }];
  let options = [
    Option<"separateTuples", "separate-tuples", "bool", /*default=*/"false",
           "Accumulate the loops over tuples into a destination of their "
           "own, apart from the loops over pairs before them">
  ];
  let dependentDialects = ["::mlir::arith::ArithDialect"];
}

def AssignStreams : Pass<"md-exec-assign-streams", "::mlir::ModuleOp"> {
  let summary = "Runs ops on a second stream beside those they are "
                "independent of";
  let description = [{
    Belongs to the storage form. Marks the ops that the options name
    `md_exec.side`, so that they run on a second stream, and puts an
    `md_exec.join` after each where the first stream waits for it. Each
    marked op first moves up its block past the ops that it is independent
    of and whose results it does not take; the join goes before the first
    op after it that is not independent of it, or before the terminator of
    the block. A marked op after it does not end its window.

    The ops between a marked op and its join run in another order than the
    program gives, or at once. That leaves memory and every value as the
    program does because each is independent of the marked op: see D87 in
    docs/decisions.md for the argument, and `Independence.h` for what
    independent means. `convert-md-exec-to-gpu` checks it again, so that
    it holds of any program that it lowers.

    Nothing runs beside by default: measured, the sums gained nothing
    beside the refresh of the neighbor structure, and slowed the loops over
    pairs beside them (D81).

    With `tuples`, a loop over tuples also goes to the second stream if it
    can move up past a loop over pairs before it in its block, so that it
    runs beside the pairs (D449). It can where it writes a
    destination of its own (`md-exec-accumulate-destinations{separate-tuples=true}`).
    A loop over particles that stops it, writing what it reads (the
    positions in f32 that the tuples take), moves up first, as far as it is
    independent of the ops above it. A loop that would not pass a loop over
    pairs stays where it stood, unmarked. Marked ops that follow each other
    share a window: they run on the second stream in the order of the
    program, and the first stream waits once, before the first op that is
    not independent of one of them.
  }];
  let options = [
    Option<"reciprocal", "reciprocal", "bool", /*default=*/"false",
           "Run the reciprocal sums of particle mesh Ewald on a second "
           "stream">,
    Option<"tuples", "tuples", "bool", /*default=*/"false",
           "Run the loops over tuples that can move up past a loop over "
           "pairs on the second stream">
  ];
}

def AssignStorage : Pass<"md-exec-assign-storage", "::mlir::ModuleOp"> {
  let summary = "Gives every field a buffer";
  let description = [{
    Converts the ops of `md_exec` from the value form to the storage form.
    Before the pass, a loop takes fields and returns fields. After it, a
    loop takes the buffers that hold the fields and updates them where they
    are.

    Before:

    ```mlir
    %v0 = md_exec.empty : !md.field<@atoms, 3 x f64>
    %v1 = md_exec.particle_for ins(%v, %f, %m : ...) outs(%v0 : ...) { ... }
            -> !md.field<@atoms, 3 x f64>
    ```

    After, if `%v` is not used afterward:

    ```mlir
    md_exec.particle_for
        ins(%v, %f, %m : memref<?x3xf64>, memref<?x3xf64>, memref<?xf64>)
        outs(%v : memref<?x3xf64>) { ... }
    ```

    The pass decides which buffer holds which field, which loops write to
    the buffer of a field that they read, and which buffers a loop carries.
    It never copies a field: where a field needs a buffer of its own and
    none is free, the pass fails and names the reason.

    A neighbor structure gets storage, which is refreshed where it is.

    With `memory=device` the buffers are on a device, and their types have
    a memory space. `mdrt.from_buffer` copies a field to the device and
    `mdrt.to_buffer` copies it back. Loops with global sums, and refreshes
    that test validity, get the buffers they need for themselves from the
    pool, as `scratch`; the lowering to a device does not allocate.

    Everything else that depends on where a field is stored, such as its
    layout, is decided on the result of this pass.
  }];
  let options = [
    Option<"axisFFT", "pme-axis-fft", "std::string", "\"off\"",
           "Prepare PME axis transforms: auto, on, off, or auto-cufft for an unqualified target">,
    Option<"memory", "memory", "std::string", /*default=*/"\"host\"",
           "Where the buffers are: host or device">,
    Option<"tables", "tables", "std::string", /*default=*/"\"f64\"",
           "The type in which tables are copied to a device: f64, or f32 "
           "where the kernels compute in f32 and would convert every "
           "value they look up">
  ];
  let dependentDialects = ["::mdir::md_exec::MDExecDialect",
                           "::mlir::arith::ArithDialect",
                           "::mlir::gpu::GPUDialect",
                           "::mlir::memref::MemRefDialect",
                           "::mlir::vector::VectorDialect"];
}

def ReleaseDeadStorage
    : Pass<"md-exec-release-dead-storage", "::mlir::ModuleOp"> {
  let summary = "Releases, before the loop over steps, the device buffers "
                "that the rest of the function never uses";
  let description = [{
    Runs on the host code as `convert-md-exec-to-gpu` and
    `convert-md-alg-to-gpu` leave it. For each function with a loop over
    steps, it reads the liveness of the storage (`StorageLiveness`, D412) in
    the mode `kills=proven` and releases each `gpu.alloc` before the loop
    whose buffer no point after a place before the loop occupies: none
    touches it, none has it live, and no wait or join completes work on it.
    The `gpu.dealloc` goes after the op of the function's body that holds
    the buffer's last occupied point. A buffer that is pinned (a raw
    pointer, a return, a token never waited for, an external function that
    may keep it), carried by the loop, read after it, already released, or
    not used at all keeps its storage to the end, as before.

    Before:

    ```mlir
    %a = gpu.alloc (%n) : memref<?xf64, 1>
    gpu.launch ... { ... %a ... }
    scf.for %i = %c0 to %steps step %c1 { ... }
    ```

    After, if the loop and the code after it never use `%a`:

    ```mlir
    %a = gpu.alloc (%n) : memref<?xf64, 1>
    gpu.launch ... { ... %a ... }
    %p = memref.memory_space_cast %a : memref<?xf64, 1> to memref<?xf64>
    gpu.dealloc %p : memref<?xf64>
    scf.for %i = %c0 to %steps step %c1 { ... }
    ```

    No kernel changes; the host frees the buffer, and the runtime's pool
    takes the block back (D414).
  }];
  let dependentDialects = ["::mlir::gpu::GPUDialect",
                           "::mlir::memref::MemRefDialect"];
}

#endif // MDIR_DIALECT_MDEXEC_TRANSFORMS_PASSES_TD
