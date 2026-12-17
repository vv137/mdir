# The primitives of the device lowering

This document describes the parallel primitives that the lowering for a
device composes kernels from, in the form they take today: what each does,
what must hold for it, where that is checked, how to turn it off, which
kernels use it, what it gains, and where the idea comes from. MDIR
generates its device code through MLIR and does not link CUB. It reads
CUB's block and warp algorithms (part of CCCL, which ships with CUDA) and
implements them as lowering strategies with stated preconditions and
switches ([principles.md](principles.md), principles 2 and 3; issue #415).
Which part of MDIR uses which primitive, with the primitive's transpose
and the properties the part relies on, is in
[primitives-map.md](primitives-map.md) (D292); this document
describes how a device implements a primitive.

Tuple coordinates remain declared and verified on the tuple operations
(D343); this compiler attribute cleanup leaves every
device primitive and its generated code unchanged.

The shared [execution contract](execution-contracts.md) (#574) establishes
legality before a device strategy is chosen by cost. Its provenance, effect,
validity, and witness rules apply to the chooser and the lowering alike;
this document gives the preconditions of individual device strategies.
The [boundary and acceptance rules](execution-contracts.md#14-acceptance-and-closure-of-the-design)
also require an explicit completion dependency before a device consumer
reads a copied buffer; an available token is insufficient. Physical plans
retain their numerical order and target preconditions before measurement.

The storage-form operands of these primitives carry their row set in
`#md_exec.set_layout<@set, rank>` (D337, #565). The
identity layout leaves the numeric GPU memory space and addressing alone.
This invariant set is the buffer-provenance case of the
[execution contract](execution-contracts.md) (D334); changing validity
state remains in SSA values.
The external-input cast that first asserts a storage set carries the unit
marker `md_exec.input_set_boundary` (D345, #625).
Dialect verification restricts the marker to `memref.cast`, checks its value
and set provenance, and rejects a cast that retags an already known set.
The unit module marker `md_exec.typed_storage` declares this checked storage
form (D349, #636). Storage assignment marks it through
the shared helper; loop verifiers query the same helper, and the conversion
boundary clears it after checking set casts.
The loop verifier checks each operand against the primitive's particle or
tuple domain before a strategy is chosen. The common CPU/GPU conversion
boundary rejects a cast from one set to another, then removes the layout;
the existing emitters receive the same plain memrefs and produce the same
device code. Dynamic row counts remain checked by the input and set size
map. The lifetime-based planner is a separate follow-up.

The derived loop effect interface (D342, #566) names each
access's SSA operand, row scope, and set, and records reduction algebra.
Unknown declarations and opaque body effects make the summary incomplete.
This first interface slice does not change strategy selection, fusion,
stream assignment, or device code; moving their checks to a shared rule is
follow-up work.

The planned [transfer-readiness implementation](runtime.md#53-transfer-readiness-and-lifetime-design-for-567)
of #567 checks completion and buffer borrows while retaining current waits.

## 1. Status

| Primitive | CUB's counterpart | Issue | Status | Decision |
|---|---|---|---|---|
| Privatized scatter-accumulate: `tile`, `hash` (Section 2) | `BlockHistogram`, atomic specialization | #416 | Built. One attribute, one pass, and one set of preconditions (step 1). The table `hash` is one emitter that every site calls (`ScatterEmitter.h`, step 3). Its sites are the tuples, the op `md_exec.scatter_add`, and the loops over pairs that add at both ends (over groups, and `(directed, atomic)` over a matrix), where it was measured slower and is off by default (Section 2.7). The PME spreading stage emits the tile update. Fixed point in the deterministic mode (step 2) is planned | D282 (`tile`), D283 (`hash`), D285 (the attribute and the pass), D291 (the op, the emitter, the groups) |
| Sorted scatter: runs reduced without atomics | `BlockHistogram`, sort specialization; `BlockDiscontinuity` | #417 | Planned. `sorted` is reserved in the attribute and refused | — |
| Warp-aggregated atomics | `WarpReduce`, matching by key | #418 | Planned | — |
| Grid gathers; vectorized and transposed strategies to measure | `BlockLoad`, `WarpLoad`, `BlockExchange` for future strategies | #539, #419 | The wrapped z coordinate and scalar grid read are shared by the Gaussian and prolate PME gathers. The existing scalar strategy and lane mapping remain; vectorized and transposed strategies are #419, tiled gathering at orders 6 and 8 is #411 | D325 |
| Single-pass prefix sums | `BlockScan`; device scan with decoupled look-back | #420, #524 | In part: opt-in group scan | [Section 4.8](#48-single-pass-scan-strategy-d321) |
| Radix sorts: tuples by first member, binning by key | `BlockRadixSort`; device radix sort (onesweep) | #421 | Next | — |
| Reductions chosen by the algebra of the operator (Section 5) | `BlockReduce` (raking, commutative only) | #422 | Step 1 built, behavior-neutral: the algebra of every sum stated in the IR (`any_order_exact`, `any_order`, `fixed_order`), read by the chooser and the lowerings instead of the mode, with the same PTX; the warp and block reductions one emitter. The strategies it licenses follow only where measured | D301 |
| Compaction, scans, and counting sorts as shared emitters (Section 4) | `WarpScan` over flags (a ballot), `WarpScanShfl`, `BlockScan` (`BLOCK_SCAN_WARP_SCANS`); the scans of counting sorts | #432, #861 | Built, behavior-neutral: one emitter for each, which the lowering calls; the templates and the groups build write the collection algorithms as typed `md_alg` ops with a serial definition (Section 4.2), with the same PTX | D296, D406 |
| Ragged rows: a relation in compressed rows, its accessor, and its build from the row of each item (Section 4.7) | none (a CSR matrix [[Saad2003]](references.md#saad2003), built with the counting sort above) | #471 | Built; its first user is the incidence structure of the tuples | D314 |
| L2 access policy window: persisting lines for the buffers a step reads again (Section 3) | none: the CUDA programming guide's L2 cache control [[CUDAGuideL2]](references.md#cudaguidel2) | #434 | Measured, not adopted: no gain on either device, up to 14% slower on the RTX 4090 | — |
| Target boundary and portability inventory (Section 6) | target dispatch policies and backend-specific implementations | #558, #433, #444 | Inventory and contract recorded; emitter migration and target record are pending | D340 |
| Tuning policies: the thresholds and launch parameters of the device lowering, one table a strategy (Section 8) | the dispatch policies (`Policy800`, `Policy900`, ...) | #433 | Step 1 built, behavior-preserving: the pruning in the loop, the scatter-accumulates, and the launches read their entries for the architecture; no value changed. The entries for the RTX PRO 6000 by measurement are the next steps | D420 |

The order follows #415: #421 first, then #419 on the gathering of PME,
then #417 and #422 for the deterministic mode, and #418 and #420 where
the profile points.

### 1.1 Preconditions at a glance

The preconditions of the sections below, gathered in one table for a
contributor who is about to call a primitive or write its like
([workflow.md](workflow.md#a-piece-of-work)). The sections remain the
statement; this table only points to them. "Not checked" means that
nothing in the compiler or the runtime refuses a call that breaks the
precondition: it holds because the caller sizes its inputs for it. An
`md_alg` op is checked by its verifier for its operands, its execution
parameters, and the buffers it must not share (Section 4.2), not for these
preconditions.

| Primitive | Emitter | Precondition | Where checked |
|---|---|---|---|
| Privatized scatter-accumulate, `tile` and `hash` (Section 2.3) | `ScatterEmitter.h` | The values may be added in another order (the algebra, Section 5) | `checkReorder` (`Scatter.h`): `md-exec-choose-scatter` refuses, the lowering fails |
| `tile` | the PME tile emitter | The footprint of a tile wraps the grid once at most: every edge has at least $E + P - 1$ points | `checkTile`: the pass refuses, the lowering fails |
| `tile`, `hash` | as above | The copy fits 48 KiB of block memory | `getTileBytes`, `getHashBytes`: the pass refuses; a tile fails in the lowering, a run of loops keeps the atomics |
| `hash` | `BlockHashTable` | A fallback exists: every destination has an atomic of the device | `getHashDestination`: the pass refuses, the lowering fails |
| `hash` | `BlockHashTable` | The site scatters | the verifier, the pass |
| Warp compaction (Section 4.1) | `emitLanesBelow`, `emitWarpBallot`, `emitWarpRank`, `emitWarpCount` | Every lane of the warp reaches the ballot; warps of 32 | not checked |
| Warp scan | `emitWarpScan` | Every lane reaches it | not checked |
| Block scan | `emitBlockScan` | A buffer of one i32 a warp and one for the total in block memory; every thread reaches its two barriers | not checked |
| Device scan | `emitDeviceScan` | The caller gives the buffer of the sums of the blocks, $\max(\lceil n/1024 \rceil, 1)$ of them | not checked |
| Single-pass scan (Section 4.8) | `emitSinglePassScan` | An i64 buffer of $\max(\lceil n/1024 \rceil, 1) + 1$ words; every count and total fits i32 | not checked |
| Chunked and serial scans | `emitChunkedScan`, `emitSerialScan` | none stated; they are for a few thousand counts | not checked |
| Scatter of a counting sort | `emitCursorScatter` | The cursor holds the offsets of the keys | not checked |
| Order within bins, by insertion | `emitSortBins` | **Bins of a few items**; a thread sorts a bin. Bins of many take `emitRankInBins` (#231) | **not checked**: nothing bounds the items of a bin or warns. The grid that sets the size of the bins is chosen by each caller; a shared plan and a size contract are #817, items 1 and 2 |
| Order within bins, the stable rank | `emitRankInBins` | The items of a bin are distinct | not checked |
| Ragged rows, a row (Section 4.7) | `emitRaggedRow` | Unchecked form: $i < N$ | the checked form gives no row past $N$ |
| Ragged rows, an entry | `emitRaggedEntry` | $k$ below the row's count | not checked |
| Ragged rows, the build | `emitDeviceRaggedRows` | Blocks of 256 threads; the caller's scratch; at most $2^{31} - 1$ entries | the count of entries: the runtime refuses more (`mdrtTuplesSize`); the rest not checked |
| Reductions (Section 5) | `ReductionEmitter.h` | Every reduced value states its algebra, and the order the lowering takes is one its algebra allows | the verifier of `md_exec.algebra`, `--md-exec-check-algebra`, and the lowerings, which refuse an op without one (Section 5.2) |

## 2. The privatized scatter-accumulate

### 2.1 What it does

A scatter-accumulate adds values $v_k$ into a field at indices $i_k$ that
the threads share, $a_i \leftarrow a_i + \sum_{k : i_k = i} v_k$. The
plain form gives each value an atomic addition of the device. The
privatized form gives each block of threads a copy of the part of the
field that its values touch, in block memory. The block adds its values
there, with atomics of block memory, and then adds each touched index to
the field once, with one atomic of the device. The atomics of the device
fall from one a value to one a distinct index a block. This is the atomic
specialization of CUB's `BlockHistogram` [[CUB]](references.md#cub), the
privatized histogram whose cost [[GomezLuna2013]](references.md#gomezluna2013)
models, with a value in place of a count.

Two strategies differ in how a block finds its copy of an index. Here $P$
is the order of the stencil of PME, and the slots that a search of a
table tries are written `P`, as in the attribute:

| Strategy | The copy of a block | For a footprint that |
|---|---|---|
| `tile(E)` | A dense tile: the bin of $E^3$ points of the grid and the $P - 1$ points of the stencil past it on each axis, $(E + P - 1)^3$ values | the IR bounds (the stencil of order $P$ and the bin) |
| `hash(S, P, L)` | A table of $S$ slots keyed by the index, found by a multiplicative hash and the next slots in turn [[Knuth1998]](references.md#knuth1998), claimed by a compare-and-swap. A search gives up after `P` slots, and the value goes to the field with an atomic of its own. The host takes the table from $L$ items of a launch on | has no bound (the members of tuples) |
| `atomic` | None: an atomic of the device for each value | — |

`sorted` (#417) is reserved.

### 2.2 In the IR

The strategy is the attribute `#md_exec.scatter`, written `scatter(...)` on
the ops whose lowering scatters (`include/mdir/Dialect/MDExec/MDExecAttrs.td`):

```mlir
%u, %w, %f = md_exec.reciprocal %x, %q, %cell, %moduli
               grid([256, 128, 128]) order(4) beta(0.39) coulomb(332.06)
               scatter(tile(8)) : ...
%f1 = md_exec.tuple_for %inc, %x, %cell coordinates(displacement(0, 1))
        outs(%f0 : !md.field<@atoms, 3 x f32>) arity(2)
        scatter(hash(256, 8, 100000)) { ... }
%f2 = md_exec.pair_for %nl, %x, %cell outs(%f1 : !md.field<@atoms, 3 x f32>)
        cutoff(8.0) exchange [antisymmetric] policy(unique, atomic)
        scatter(hash(512, 8, 0)) { ... }
%a1 = md_exec.scatter_add %v at %idx into %a0 scatter(hash(128, 8, 100000))
        : !md.field<@ghosts, 3 x f64>, !md.field<@ghosts, i32>
          -> !md.field<@atoms, 3 x f64>
```

`md_exec.scatter_add` is the scatter-accumulate on its own (D291,
ruled on #445). It computes $a'_i = a_i + \sum_{k : \mathrm{idx}_k = i} v_k$
over the rows $k$ of the values and the indices:
- The values and the indices are fields of one set, the indices of `i32`.
- The destination has the components and the type of the values.
- In the storage form the op updates the destination where it is, and
  `overwrite(true)` starts it from zeros.

The op is for values that no loop computes in registers. Its first site
is the sum of the ghost rows into their owners ($G^\mathsf T$,
`halo_sum`, #443), then a stored sum from edges to nodes (#377, step 4).
Where a loop computes the values, the loop's destinations take the
strategy instead (`tuple_for`, `pair_for`): a buffer of one value a pair
would add a write and a read of every value.

On the CPU the op is a loop with plain additions on one thread, or a
parallel loop with atomic ones (`convert-md-exec-to-loops{atomic-grid}`).
A combiner other than addition is to come as `combine(...)`. The op
states the algebra of its sum (`md_exec.algebra`, Section 5): the device
and the host add with atomics only where it is `any_order`.
`md-exec-assign-precision` does not take the op yet. A program in mixed
precision keeps it out of the fields it narrows; #443's transport stays in
f64.

Without the attribute, or with `scatter(atomic)`, a site lowers as it does
without privatization. The verifiers refuse a strategy that the op's
lowering does not have:
- `tile` on `md_exec.tuple_for`, `md_exec.pair_for`, and
  `md_exec.scatter_add`: the members of a tuple, the entries of a list,
  and the indices may be anywhere, so no footprint is bounded;
- `hash` on `md_exec.reciprocal`: the spreading emitter supports the
  kernels of tiles alone;
- `hash` on a `pair_for` whose conflict is not `atomic`: a loop that
  writes only at its centers scatters nothing. Both `(unique, atomic)`
  and `(directed, atomic)` (D290) take it, over groups and over the rows
  of a matrix.

The pass `md-exec-choose-scatter` sets the attribute on programs for a
device, after the precision is assigned and before the storage, which
sizes the bins of the tiles from it. `md-exec-assign-storage` carries the
attribute onto the storage form. A loop that the storage makes overwrite a
destination writes the rows of its particles and loses it.

PME spreading computes each stencil weight and immediately adds its charge
to the grid or tile. A standalone `scatter_add` would need a value for
each point of every particle stencil. The tiled stage emits its own
block-scoped atomic addition (D427).

The FFT is an independent `md_exec.linear_transform` primitive
(D306, #480), with `kind("fft3d")`, `direction`, the opposite
`adjoint`, and `pairing("real_hermitian_half")` visible in the IR. The
lowering calls cuFFT on the current stream; the host calls the existing
pocketfft line routines. Neither call waits for the whole step. The op
names its input and output buffers, with a write effect on the backward
input because cuFFT may overwrite it. A later distributed PME lowering can
schedule grid transfer and local work around those buffer dependencies.
The backward input must be a valid half-spectrum of a real grid, with
Hermitian symmetry across the first two axes on the last-axis zero and,
for even lengths, Nyquist planes. The declared adjoint identity is on
this subspace; the lowering does not project an arbitrary complex buffer
onto it.
At the semantic level, `md.linear_transform` (D319,
#502) has the same direction, adjoint, and pairing contract over pure
static three-dimensional tensor values. D341 supports matching
f32/complex<f32> and f64/complex<f64> values and bridges them to owned
execution buffers. The half-spectrum's last extent is $K_3/2+1$.
Its declared transpose creates the opposite transform.
The current `md_exec.reciprocal` template remains in use until #452
decomposes its semantic `md` counterpart.

The first semantic bridge (PR #563, part of #526) stages device transforms
through host buffers. Although its IR copies carry dependencies, each staged
host-device copy currently calls `finish()` and synchronizes both runtime
streams. Device-resident composition and scoped transfer waits are #580
under #567. This synchronization is distinct from the FFT call's stream
ordering and is not reported as overlap.

The [resident FFT strategy](fft-device-resident.md) (#580,
D360) uses explicit scalar packing as the portable
recovery and shares only already packed buffers between connected transforms.
Native complex byte sharing is not selected; a future typed view still needs
a proved layout or sound guard. D358 checks every copy/completion pair before
selecting the scoped backend adapter. The host bridge remains the default.

### 2.3 Preconditions, and where they are checked

Each precondition is one function of `include/mdir/Dialect/MDExec/Scatter.h`.
The pass calls it to choose, and the lowering calls it again to apply.

| Precondition | Strategies | Function | The pass | The lowering |
|---|---|---|---|---|
| The values may be added in another order: integers in any order, floating-point numbers outside the deterministic mode only, since a sum of a block first rounds otherwise. Fixed point is not privatized yet (step 2), so only f32 and f64 are | `tile`, `hash` | `checkReorder` | refuses | fails, naming the reason |
| The footprint of a tile is bounded and wraps around the grid once at most: every edge of the grid has at least $E + P - 1$ points. The template has kernels of $E$ = 4, 8, and 16 | `tile` | `checkTile` | refuses | fails |
| The copy fits 48 KiB of block memory, the static limit of a block from compute capability 7.0 on, which neither kernel exceeds: $(s^3 + 4T)\,b + 12T$ bytes for a tile ($s = E + P - 1$, $T$ = 128 threads, or 512 for $E$ = 16, $b$ the bytes of a value, with the particles of a round); $4S + \sum_d S\,c_d\,b_d$ for a table of $S$ slots and destinations of $c_d$ components | `tile`, `hash` | `getTileBytes`, `getHashBytes` | refuses | a tile fails. The table of a *run* of loops, launched as one kernel with the union of their destinations, is checked with the same function and keeps the atomics where it does not fit: runs are formed in the lowering, after the pass |
| A fallback exists: every destination of a table is a number or a row of a static length of f32 or f64, which have an atomic of the device | `hash` | `getHashDestination` | refuses | fails |
| The site scatters: a `pair_for` whose conflict is `atomic`; a `scatter_add` always | `hash` | the verifier, the pass | refuses, with the reason | — |
| Occupancy: bounded by the 48 KiB above. Neither strategy asks for dynamic block memory, and the measurements below were taken at that bound | `tile`, `hash` | — | — | — |

The strategy applies only where the lowering scatters at all. A loop over
tuples takes its table only where it evaluates each tuple once: not in the
deterministic mode (where the rows of the particles take the tuples), not
for a disjoint set, not with global sums (whose kernel takes several
tuples a thread for the rows of its sums, D103), and not in a run that
holds the forces of a term over centers (D194). The pass leaves the
attribute off the first three, and the lowering keeps the atomics in the
last.

### 2.4 The choice

Where the preconditions hold, the pass chooses by cost. The thresholds,
the edge, the probes, and the block below are the entries of the scatter
and launch policies for the target's architecture and device model
(Section 8); the RTX 4090 has an entry of its own for the tiles
(D[pme-tile-points-rtx4090]).

- **`tile`** for a sum in f32 whose grid has at least 500,000 points
  (`tile-min-points`). A smaller grid has too few bins to occupy a device:
  at 512 bins (JAC, 64³ points) the tiles took 1.004 to 1.008 times the
  step of the bricks of D108 at order 4 on an RTX 4090 and 1.05 on an RTX
  PRO 6000; at 27 to 112 bins (the prolate kernel at ε = 10⁻³ on JAC and
  Factor IX), 1.98 and 1.17. From 1,008 bins up they were faster on both
  devices. A grid in f64 spreads faster without tiles on the devices
  measured, whose f64 is slow and whose atomics of 64 bits in block memory
  are a loop of compare-and-swap. On an RTX 4090 the threshold is
  300,000 points (D[pme-tile-points-rtx4090]): the spreading kernels a step (weights,
  binning, and tiles or bricks), TOWERS NVT at 2 fs in mixed precision,
  bricks against tiles of 8 points, were 14.3 to 14.7 µs against 16.2 to
  17.5 on JAC and DHFR ($54^3$ = 157,464 points), 23.9 to 24.1 against
  24.5 to 24.6 on TYK2 at $60^3$ = 216,000 points, 24.0 to 24.3 against
  22.8 to 22.9 at $64^3$ = 262,144, 24.5 to 24.7 against 22.1 to 22.4 at
  its own $70^3$ = 343,000, and 33.4 to 33.8 against 27.9 to 28.3 on BACE
  ($80^3$ = 512,000). At the default spacing, 0.14 to 0.15 atoms a point,
  the tiles gain from about 250,000 points, and 300,000 leaves a margin. A
  much sparser grid gains later: JAC at $64^3$ and $72^3$ kept the bricks
  faster by 1.5 µs, so JAC at $72^3$ (373,248 points) now spreads 1.5 µs
  slower.
  On an RTX PRO 6000 Blackwell Max-Q the threshold is 600,000 points
  (D[pme-tile-points-rtx6000]): with the same measurement, the bricks were
  faster on every grid of JAC, DHFR, TYK2, and BACE, up to 1,404,928
  points (TYK2 at its own $70^3$ 14.0 to 14.4 µs against 16.2 to 16.8;
  BACE at its own $80^3$ = 512,000 points 18.1 to 18.6 against 19.7 to
  20.2), and ApoA1 (92,224 atoms) at its own $96^3$ = 884,736 points
  spread in 23.6 to 24.4 µs with the tiles against 24.3 to 24.9. There the
  crossing follows the atoms (about 90,000) rather than the points; 600,000
  points keeps BACE on the bricks and gives ApoA1 the tiles.
  Every other device keeps 500,000.
- **`hash`** for every loop that can take it, with $S$ = 128 × the arity
  rounded up to a power of two (room for every member of a block's
  tuples; 512 slots and 8 KB for a run with dihedrals and forces in f32),
  `P` = 8 slots tried, and $L$ = 100,000. Below 100,000 tuples the device holds every
  block at once, and the table lengthens each one: with the table JAC
  (55,000 tuples) ran 1.5% slower on an RTX 4090 and 3% slower on an RTX
  PRO 6000, Factor IX (165,000) 2.3% and 1% faster. The count is known on
  the host only, so the lowering emits both kernels and the host compares.
  Without the bound of 8 slots a block whose tuples share few particles
  fills its table: one block of JAC with 494 particles in 512 slots took
  the kernel from 12 to 42 µs; with the bound, 13.2.

- **`hash` on `scatter_add`**: $S$ = 128 slots (one value a thread) and
  $L$ = 100,000 (`hash-least`), the threshold of the tuples, since no site
  of the op has been measured yet; below $L$ values a launch keeps the
  atomics.
- **`hash` on the loops over pairs that add at both ends** (over groups, and
  `(directed, atomic)` over a matrix): off (`pair-hash=off`), and `auto`
  chooses the atomics too, measured faster on every system (Section 2.7). The slots would be
  $\mathrm{PowerOf2Ceil}(3T)$: one particle of the group and two entries
  a thread for each unit of work.

With `explain`, the pass puts a remark on each op that states the choice
or the reason for a refusal.

### 2.5 Switches

| Switch | Effect |
|---|---|
| `md-exec-choose-scatter{tile=auto\|on\|off}` | `auto` the rule above; `on` every sum that can be tiled; `off` none |
| `arch` | The architecture whose entries of the policies give every option left at -1, the default of each below (Section 8) |
| `tile-edge`, `tile-min-points` | The points of an edge of a bin (4, 8, 16; 8 by default) and the threshold of `auto` |
| `hash=auto\|on\|off` | `on` takes the table at any count ($L$ = 0) |
| `hash-least`, `hash-probes`, `block-size` | $L$, the slots tried `P`, and the threads of a block, as `convert-md-exec-to-gpu` launches them |
| `pair-hash=auto\|on\|off`, `pair-hash-least` | The table of the loops over pairs that add at both ends: `off` by default. `auto` chooses the atomics at every such loop, with a remark that cites the measurement (Section 2.7), so that `auto` and the default agree; `on` takes the table for comparison. $L$ counts units of work |
| `scatter-hash=auto\|on\|off` | The table of `md_exec.scatter_add`. `auto`, the default, sets `hash(128, 8, L)` with $L$ = `hash-least` (100,000): a launch of fewer values keeps the atomics, chosen on the host by the count. No site of the op has been measured yet, so $L$ is the threshold of the tuples (D283), whose values per index are similar for `halo_sum`; it is to be measured with #443's site. `on` takes the table at any count, `off` never |
| `deterministic`, `explain` | The mode, which privatizes no floating-point sum; the remarks |
| `MDIR_PME_SPREAD` | `global` is `tile=off`; `tiles` is `tile=on`; `tiles4`, `tiles8`, `tiles16` set the edge as well; `auto` is the default ([environment.md](environment.md)) |
| `MDIR_TUPLE_SUMS` | `atomics` is `hash=off`; `blocks` is `hash=on`, which the tests of small systems use |
| `MDIR_PAIR_SUMS` | `atomics` is `pair-hash=off`; `blocks` is `pair-hash=on` |

The tests compare each strategy with the atomics:
`pme-tiles-gpu.test` (every edge, orders 4, 6, and 8, the prolate kernel,
a triclinic cell, a slab whose bins overflow, LJ-PME, mixed and double)
and `tuple-block-sums-gpu.test` (mixed against atomics and against
double), both also under compute-sanitizer. `choose-scatter.mlir` checks
each choice and refusal of the pass, `Dialect/MDExec/scatter-invalid.mlir`
the verifiers, and `Conversion/MDExecToGPU/scatter-invalid.mlir` the
lowering's refusals. The tests of D291:
- `choose-scatter-pairs.mlir` and `choose-scatter-add.mlir` check the
  pass on the new sites.
- `Conversion/MDExecToGPU/group-scatter.mlir` and `scatter-add.mlir`
  check the emitter's output: the attributions of the table, the
  clearing, the compare-and-swap, the additions in block memory, the
  fallback, the barriers, the flush, and the host's choice by the count.
- `Integration/eam.mlir` (CPU) and `eam-groups-gpu.test` run EAM over
  groups with each strategy, in double and mixed precision, against
  `Inputs/eam_reference.py`.
- `Integration/dist-exec-scatter-gpu.test` runs the EAM of
  `dist-eam-exec.mlir` on 3x2x1 domains with the table in its two-ended
  loops over a matrix, in double and mixed precision, against the
  references of that test.
- `Integration/scatter-add.mlir` and `scatter-add-gpu.test` run the op
  sequentially, under OpenMP, and on a device with each strategy. They
  compare exactly against the sum written out.
- `Sanitizer/group-scatter-gpu.test` runs the groups' table under
  memcheck, initcheck, and racecheck. `scatter-add-gpu.test` runs the
  op's table under memcheck and racecheck (with `-Dsanitize=1`).

### 2.6 Sites

| Site | Strategy | Kernel | Described in |
|---|---|---|---|
| The spreading of PME on a device: the charges, the coefficients of LJ-PME (D162), the prolate kernel (D266), orthorhombic and triclinic cells | `tile(8)` | `mdrt_gpu_pme_bin<E>`, `mdrt_gpu_pme_spread_tiles<E>` from the binning and tiled spreading emitters; the addition to the tile is a relaxed `atomicrmw fadd` at block scope | [pme.md](pme.md#33-spreading-through-tiles), Section 3.3 |
| The kernel of the tuples evaluated once: the bonded terms, the 1-4 pairs, the excluded pairs of the reciprocal sum | `hash(512, 8, 100000)` for a run with dihedrals | `launchTupleBlocks` in `MDExecToGPU.cpp`, through the emitter | [device-tuples.md](device-tuples.md), Section 11 |
| `md_exec.scatter_add`: no site on `main` yet; `halo_sum` of #443 is the first | `hash(128, 8, 100000)` | `lowerScatterAdd` in `MDExecToGPU.cpp`, through the emitter | Section 2.2 |
| The loops over groups, each pair once (D89): the nonbonded forces, EAM's density and its forces | none by default; `hash(512, 8, 0)` with `pair-hash=on` | `lowerGroupPairFor` and `emitGroupPairKernel`, through the emitter | [neighbor-groups.md](neighbor-groups.md) |
| The two-ended loops over the rows of a matrix, `(directed, atomic)` (D290): the domains of `md_dist`, the edge scatter of #377 step 4 | none by default; `hash(512, 8, 0)` with `pair-hash=on` | `lowerPairFor`, `launchRows`, and `emitPairKernel`, through the emitter | [distributed-ml2.md](distributed-ml2.md), Section 7.2 |

**The emitter** (D291). The table is one class,
`kernels::BlockHashTable` (`include/mdir/Conversion/ScatterEmitter.h`, in
the library of the kernels). It comes with the helpers of block memory
that it uses: `getSharedAddress`, `emitSharedAdd` (`red.shared.add.f32`
and `.f64`), and `emitSharedCompareSwap` (`atom.shared.cas.b32`). A site
uses it in four steps:
1. It constructs the table in its launch, with the workgroup attributions
   that `getHashAttributions` gives.
2. It calls `emitClear`, which ends with a barrier.
3. It calls `add(out, index, value)` for each value. The slot is found
   once for an index in a block of the IR, and the value goes to the
   device atomic where the search fails.
4. It calls `emitFlush`: a barrier, then one device atomic for each index
   that the table holds.

The site keeps what is its own: how its threads take their items, and the
host's choice by $L$.

Moving the tuples onto the emitter changed no generated code. Two outputs
are byte-identical to those of `main` (1690b051) on JAC NVE, JAC NPT,
Factor IX NVE, and Cellulose NVE: the module after
`convert-md-exec-to-gpu`, and the program as executed with the PTX of
every kernel (`mdir emit --stage=lowered`, `MDIR_GPU_BINARY=ptx`). The
tile of PME keeps its own addition in its emitter, a relaxed `atomicrmw
fadd` at the scope of the block.

### 2.7 Measured effect

The step with the strategy against without, mixed precision, the settings
of the Amber suite, alternated within one job on one node (details and
spreads in the documents of the sites):

| System | `tile(8)`, order 4: RTX 4090 | RTX PRO 6000 | `hash`: RTX 4090 | RTX PRO 6000 |
|---|---:|---:|---:|---:|
| JAC (not chosen: below both thresholds) | 1.007 | 1.050 | 1.000 | 0.998 |
| Factor IX NVE | 0.960 | 0.995 | 0.974 | 0.989 |
| Cellulose NVE | 0.947 | 0.983 | 0.907 | 0.964 |
| STMV NPT 4 fs | 0.943 | 0.970 | 0.973 | 0.980 |

These are ratios of time a step: below 1 is faster. The `tile` column is
from the timings of D282 (µs a step). The `hash` column is the inverse of
the ns/day ratios of D283. At orders 6 and 8 and with the prolate kernel
the tiles take 0.77 to 0.87 times the step on the RTX 4090 and 0.91 to
0.97 on the RTX PRO 6000. The atomics of the device fall, on Cellulose,
from 24 million a step to at most 11 million for the spreading, and from
three a member to about a quarter of that for the tuples (a block of 128
tuples touches 0.24 distinct particles a member).

**One attribute and one pass (D285).** Moving both sites
onto the attribute changed no kernel. The module after
`convert-md-exec-to-gpu` is identical to that of `main` on JAC NVE and
NPT, Factor IX NVE, Cellulose NVE, and STMV NPT 4 fs, apart from the line
that prints the options of the pass, and the PTX of JAC NVE and NPT (245
and 326 kernels) is identical. The Amber suite, alternated against `main`
in one job on an RTX 4090, three rounds, the median ns/day ratio:

| System | Ratio | System | Ratio |
|---|---:|---|---:|
| JAC NVE | 0.997 | Factor IX NVE | 1.001 |
| JAC NVE 4 fs | 1.000 | Factor IX NPT | 1.001 |
| JAC NPT | 0.997 | Cellulose NVE | 0.999 |
| JAC NPT 4 fs | 1.002 | Cellulose NPT | 1.000 |
| STMV NPT 4 fs | 1.001 | | |

JAC NVE and NPT, again in five rounds on another node, gave 1.001 and
0.999.

**The loops over groups (D291).** The table at the $i$ and $j$
ends of the loops over groups was measured on an RTX 4090 at 450 W,
in one job, with the variants alternated. The ratio is the
time of a step or of an evaluation with the table, divided by the time
with the atomics; above 1 is slower.

| System | Atomics | Table | Ratio |
|---|---:|---:|---:|
| JAC NVE, mixed (ns/day, 2 rounds) | 1308 | 1113 | 1.18 |
| Factor IX NVE, mixed | 586 | 473 | 1.24 |
| Cellulose NVE, mixed | 151.0 | 116.6 | 1.30 |
| JAC NVE, every pruning in the loop (`MDIR_FUSED_PRUNE=always`, a warp a group) | 1266 | 1032 | 1.23 |
| Cellulose NVE, the same | 149.4 | 113.3 | 1.32 |
| EAM, 262,144 particles, mixed (ms an evaluation, 3 rounds) | 0.415 | 0.616 | 1.49 |
| EAM, the same, double | 6.19 | 6.49 | 1.05 |
| EAM, mixed, blocks of 512 threads (2048 slots) | 0.586 | 0.931 | 1.59 |
| EAM on one domain through `md_dist` (D290), 110,592 particles: the two loops `(directed, atomic)` over the rows of a matrix, mixed (µs a call, the two kernels, Nsight Systems, 11 calls) | 423 | 873 | 2.06 |
| The same, double | 908 | 1522 | 1.68 |

EAM is the potential of `Integration/eam.mlir` on $64^3$ sites of a
lattice of spacing 1.0, each moved by up to 0.1 along each axis, which
gives about 33 neighbors a particle. Its density and its forces are loops
over groups. With the table, the energy, the virial, and the sum of the
squared forces agree with those of the atomics to $10^{-10}$ relative in
mixed precision, which is the spread between two runs with atomics, and
to $3\times10^{-16}$ in double.

The table gains nothing at this site because a block's values have
almost no index in common:
- The four warps of a block of 128 threads take consecutive units of
  work. These are blocks of 64 entries of one group's list, and a list
  holds each particle once, so the $j$ values of a block are 128 distinct
  particles a round.
- The $i$ values are already summed over the half-warps before their one
  atomic a unit.

With nothing to merge, the table only adds its compare-and-swap. The
compare-and-swap returns a value that the thread waits for, while the
device's `red` would have been issued without waiting. Blocks of 512
threads, which span more groups, were slower still.

The two-ended loop over the rows of a matrix (#443's `(directed,
atomic)`, the form of #377 step 4's two-ended scatter) does merge: the 8
rows of a block are neighbors in the order of the cells and share most of
their entries. It was slower all the same, 2.06 times in mixed precision
and 1.68 times in double. Reuse alone does not make a table pay. The
measurements point to contention as the condition: the entries of the
rows send the atomics of a warp to different addresses, which the device
handles cheaply, and the table's lookup is paid on every value. The
tuples, where the table pays, have the members of a block's tuples
named by several threads at once (above). Contention itself was not
measured: Nsight Compute's counters are refused on the cluster's nodes.
The switch stays for comparison and is off by default at both loops over
pairs.

**The emitter and the op against `main` (D291).** By default
the branch generates the code of `main`. The Amber suite was run with
`main` (0f6da67d) and the branch alternated in one job on an RTX 4090,
three rounds. The table gives the median ns/day of the second half of
each run, and the ratio of the time a step to that of `main`:

| System | `main` | Branch | Ratio |
|---|---:|---:|---:|
| JAC NVE | 1310.1 | 1310.2 | 1.000 |
| Factor IX NVE | 586.7 | 586.5 | 1.000 |
| Cellulose NVE | 152.0 | 152.0 | 1.000 |
| STMV NPT 4 fs | 89.2 | 89.3 | 0.999 |

### 2.8 Results and the deterministic mode

A privatized sum adds the same values in another order. In the default
mode the results agree with the atomics to the rounding of the sums, as
two runs with atomics agree with each other: $10^{-7}$ to $10^{-6}$ of the
RMS force in mixed precision, $10^{-16}$ to $10^{-15}$ in double (the
tables of D282 and D283). The deterministic mode privatizes nothing and
gives the same bits as before. Its grid of PME and its forces are in fixed
point, added by a thread for each particle (D70, D84), and its tuples are
taken by the rows of their particles. Fixed-point additions are exact in
any order, so a privatized fixed-point sum would keep the mode bitwise;
that is step 2 of #416.

## 3. The L2 access policy window (measured, not adopted)

### 3.1 What was tried

From compute capability 8.0 on, a part of the L2 cache can be set aside for
lines marked *persisting*. A stream can carry one window of addresses. A
fraction of the accesses in the window, the hit ratio, is marked
persisting, and the rest is marked *streaming*, which is evicted first
[[CUDAGuideL2]](references.md#cudaguidel2). Step 1 of #434 asked whether
keeping one buffer that a step reads many times in L2 speeds up the step.
It changed no kernel.

For the measurement, the runtime set a window on its two streams over one
buffer that an environment variable chose:

- the call `cuStreamSetAttribute` with
  `CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW`, with persisting hits and
  streaming misses;
- the set-aside `CU_LIMIT_PERSISTING_L2_CACHE_SIZE`, equal to the window
  and at most the device's `MAX_PERSISTING_L2_CACHE_SIZE`;
- the window, at most `MAX_ACCESS_POLICY_WINDOW_SIZE`, optionally capped to
  the first megabytes of the buffer;
- the hit ratio, the set-aside divided by the window.

The buffers windowed:

| Choice | Buffer |
|---|---|
| `outer` | The entries of the outer list of the groups (D114) |
| `outer@32`, `inner@32` | The first 32 MB of the entries of the outer or of the inner list |
| `placed` | The positions of the places in the frames of their groups in f32, which a loop over pairs after a pruning reads (D268) |
| `hot` | The block of the runtime's pool that the most launches took, counted from the launches' arguments over the first 2000 launches: on every system one of the blocks of $3N$ numbers in f64 |

The switch is not kept. The code is described on #434.

### 3.2 Measured effect

The settings:

- the Amber suite in mixed precision, the dual list of groups of 3 / 0.6 Å
  beyond the cutoff at 2 fs (in proportion to the step), and twice the
  suite's steps;
- the rate of the second half of each run;
- the six variants rotated over 5 rounds, the first round dropped;
- one frozen binary, with only the variable differing;
- one job on one node for each device, on 2026-10-18:
  - an RTX 4090 at 450 W: 72 MB of L2, at most 49.5 MB set
    aside, a window of at most 128 MB;
  - an RTX PRO 6000 Blackwell Max-Q at 300 W: 128 MB of L2, at
    most 80 MB set aside, a window of at most 128 MB.

The tables give the time of a step with the window divided by the time
without it; below 1 is faster.

**RTX 4090.**

| System | No window (µs/step) | `hot` | `placed` | `outer` | `outer@32` | `inner@32` |
|---|---:|---:|---:|---:|---:|---:|
| JAC NVE | 139.6 ± 0.5 | 0.998 | 0.999 | 0.999 | 0.998 | 1.000 |
| Factor IX NVE | 310.2 ± 0.2 | 0.999 | 1.003 | 1.001 | 0.999 | 1.005 |
| Cellulose NVE | 1178.1 ± 1.4 | 0.995 | 1.011 | 1.077 | 1.064 | 1.057 |
| STMV NPT 4 fs | 3997.7 ± 2.7 | 1.014 | 1.019 | 1.139 | 1.076 | 1.059 |

**RTX PRO 6000.**

| System | No window (µs/step) | `hot` | `placed` | `outer` | `outer@32` | `inner@32` |
|---|---:|---:|---:|---:|---:|---:|
| JAC NVE | 116.7 ± 0.1 | 0.999 | 0.999 | 0.999 | 1.000 | 0.999 |
| Factor IX NVE | 238.3 ± 0.2 | 0.999 | 1.001 | 0.999 | 0.999 | 0.998 |
| Cellulose NVE | 1033.6 ± 1.6 | 1.000 | 1.000 | 1.001 | 1.002 | 0.997 |
| STMV NPT 4 fs | 3311.1 ± 3.0 | 1.002 | 1.003 | 1.015 | 1.007 | 1.004 |

The windows covered the following:

| Buffer | Size on JAC and Factor IX | Window on Cellulose and STMV |
|---|---|---|
| The outer list | 5.75 and 23.6 MB, whole | 118 MB at a hit ratio of 0.42 on the RTX 4090 and 0.68 on the RTX PRO 6000; 128 MB of the 277 MB buffer at 0.39 and 0.63 |
| `placed` | 0.34 and 1.30 MB | 5.85 and 15.3 MB |
| `hot` | 0.54 and 2.08 MB | 9.35 and 24.4 MB |

On Cellulose, a build uses about half of the outer list's buffer, from its
start.

The 0.995 of `hot` on Cellulose on the RTX 4090 is within noise: in another
job, the step took 1.143 and 1.145 ms with the window and 1.140 and 1.143
without it.

### 3.3 Why it loses on the RTX 4090 and is neutral on the RTX PRO 6000

Nsight Systems timed the kernels of Cellulose on the RTX 4090: 600 steps,
two alternated rounds, µs a call.

| Kernel | No window | `outer@32` | `outer` |
|---|---:|---:|---:|
| The loop over pairs that prunes (D284), which reads the outer list | 563.5 | 556.1 | 559.7 |
| The loop over pairs | 534.6 | 536.5 | 535.0 |
| An integration kernel (`particle_for ... integration3`) | 70.3 | 125.4 | 120.5 |
| The gathering of PME | 43.3 | 46.3 | 46.0 |
| All kernels, 600 steps (ms) | 682.8 | 735.3 | 741.9 |

The window gains about 1% where it is read. The set-aside, though, takes L2
from the memory-bound kernels of the rest of the step, which on Cellulose
and STMV use all 72 MB of the RTX 4090. The integration kernel takes 70
→ 120–125 µs, and the step loses more than the reader gains. The RTX PRO
6000's 128 MB of L2 still hold the working set beside a set-aside of 80
MB, and the windows change its step by at most 0.3% on Cellulose and 1.5%
on STMV.

### 3.4 Limits of the measurement

- **The positions.** The runtime cannot follow them. Compiled code
  allocates them as any other buffer. Also, at each build, `md_exec.permute`
  writes the fields of the particles into new buffers, and the runtime's
  pool hands the freed blocks to the next permutation of the same size. The
  positions, the velocities, and the target of a permutation therefore
  take turns in three or four blocks that lie far apart: four blocks of 9.8
  MB span 2.3 GB on Cellulose. `hot` thus holds the positions for part of
  the run only. A window that follows them needs a mark from the compiler
  on the field where it is allocated.
- **Kernel-side hints were not measured.** Streaming loads of data that is
  read once, PTX's `createpolicy` with `ld.global.L2::cache_hint`, and
  `discard.global.L2` on scratch at the end of its life (the later part of
  #434) set no part of L2 aside and are a different mechanism.
- **No hit rates.** Nsight Compute's counters are refused on the cluster's
  nodes (`ERR_NVGPUCTRPERM`; the driver's `RmProfilingAdminOnly` is 1),
  so the measurement has kernel times, not L2 hit rates.

## 4. Compaction, scans, and counting sorts

### 4.1 What they are, and why they are shared

The builds of the neighbor structures and the pruning of the dual list
pack items, sum counts, and sort items by keys, each with code written for
its site. Issue #432 counted these sites and measured them: none reaches 3%
of a step, and they already use the cheapest form at the level of a warp,
so no faster strategy was found. The primitives are shared all the same, for
reuse (the maintainer, 2026-10-19; #444's rule of two sites): the code of a
primitive is written once, tested on its own, and taken by the sites to
come, the migration of a device (#38) and the groups on domains first.
Moving the sites changed no kernel (Section 4.5).

The emitters are in `include/mdir/Conversion/CompactionEmitter.h`
(`kernels::`, in the library of the kernels, beside `ScatterEmitter.h`):

| Emitter | What it emits | Preconditions | CUB's counterpart |
|---|---|---|---|
| `emitLanesBelow`, `emitWarpBallot`, `emitWarpRank`, `emitWarpCount` | The warp compaction: the vote of the warp on a predicate, $b = \mathrm{ballot}(p)$; the rank of lane $\ell$ among the lanes that keep, $r_\ell = \mathrm{popc}(b \wedge (2^\ell - 1))$; the count, $\mathrm{popc}(b)$. A kept lane writes its item at the count of the round plus $r_\ell$, so the items keep the order of the lanes | Every lane of the warp reaches the ballot; warps of 32 | a `WarpScan` over flags, done in the bits of one vote [[CUB]](references.md#cub) |
| `emitWarpScan` | The inclusive sum over segments of 2 to 32 lanes, in $\log_2$ rounds of `shuffle up` by $1, 2, 4, \ldots$ [[HillisSteele1986]](references.md#hillissteele1986) | Every lane reaches it. The lane is compared with the offset as a signed or an unsigned number, as the site has it | `WarpScanShfl` |
| `emitBlockScan` | The exclusive sum over a block, and its total in every thread: a warp scan in each warp, the sums of the warps through block memory, a warp scan of those by the first warp | A buffer of one i32 a warp and one for the total in block memory (`memref<9xi32>` for 256 threads); every thread reaches its two barriers | `BlockScan`, `BLOCK_SCAN_WARP_SCANS` |
| `emitDeviceScan` | The exclusive sums of $n$ counts into `start` ($n + 1$, the total last) and a cursor: blocks of 256 threads with 4 counts a thread sum their 1024 counts; one block scans the sums of the blocks; each block scans its counts from its offset. Three launches | The caller gives the buffer of the sums of the blocks, $\max(\lceil n/1024 \rceil, 1)$ of them | The reduce-then-scan form remains the default; `emitSinglePassScan` is the opt-in group strategy (#524) |
| `emitSinglePassScan` | The same offsets and optional cursor: one initialization launch, then one launch whose blocks claim tiles and use decoupled look-back to find their prefix (Section 4.8) | The caller gives an i64 buffer of $\max(\lceil n/1024 \rceil, 1) + 1$ words; every count and total fits the existing i32 offset type | `DeviceScan` with decoupled look-back [[MerrillGarland2016]](references.md#merrillgarland2016) |
| `emitChunkedScan`, `emitSerialScan` | The same sums for a few thousand counts: a thread sums each chunk of 256, one thread scans the sums of the chunks (`emitSerialScan`), a thread writes the offsets of each chunk | — | — |
| `emitCursorScatter` | The scatter of a counting sort: each item takes the next slot of its key from the cursor with a device atomic and writes its number there; an item with a negative key has no bin, unless every key is one | The cursor holds the offsets of the keys (a scan above) | `BlockHistogram`'s atomic histogram, by key |
| `emitSortBins` | The items of each bin sorted by insertion, by the item or by a value of the item; a thread a bin | Bins of a few items | — |
| `emitRankInBins` | The stable rank: a thread for each item counts the smaller items of its bin and writes its item at that place | The items of a bin are distinct | — |
| `emitDeviceAtomicAdd` | A relaxed atomic addition of an i32 at the scope of the device, with its old value | — | — |

A counting sort is a histogram (one device atomic for each item where its
key is computed), a scan of the counts, the scatter, and an order within
each bin, since the order of the atomics is not fixed: the insertion sort
for bins of a few items, the rank for bins of many (#231) and for the
partitions to come (#38, with the ghost flag in the key). It is the op
`md_alg.sort_by_key` (D407), whose key a region computes
(Section 4.2).

### 4.2 How the sites call them

The lowering calls the emitters where it builds its kernels. The build of
the groups (the emitter of `GroupsBuild.cpp`, D404), the matrix emitter
`MatrixBuild.cpp`, and the PME stage emitters write the collection
algorithms as ops of the dialect `md_alg`
(D406, #861; [dialects/md_alg.md](dialects/md_alg.md)), and the warp's votes
as the upstream ops that the emitters give:

```mlir
%ballot = gpu.ballot %neighbor : i32
%before_and = arith.andi %ballot, %below_mask : i32
%before = math.ctpop %before_and : i32
...
md_alg.scan %held[%cells] into %start cursor %cursor
    strategy chunked scratch %cell_sums : memref<?xi32, 1>
    launch(%cell_chunks, %chunk, %grid_cell_chunks, %block, %c1)
    : memref<?xi32, 1>, memref<?xi32, 1>, memref<?xi32, 1>
md_alg.scatter_to_bins %key[%n] cursor %cursor into %order
    launch(%grid_n, %block, %c1) {every_key}
    : memref<?xi32, 1>, memref<?xi32, 1>, memref<?xi32, 1>
md_alg.sort_bins %start[%cells] items %order by %ids
    strategy insertion launch(%grid_cells, %block, %c1)
    : memref<?xi32, 1>, memref<?xi32, 1> by memref<?xi32, 1>
```

An op states what is computed and the contract of its result; its meaning
names no warp, lane, or block. The strategy, the scratch buffer, and the
launch values are its execution parameters: the result does not depend on
them, and until a policy pass fills them from the target (#433, #558) the
caller gives them, as it gave them to the emitters.

| Op | Computes | Contract | Strategies (SIMT) |
|---|---|---|---|
| `md_alg.scan` | $s_i = \sum_{k < i} c_k$ for $i \in [0, n]$ into `start`, and $s_i$ for $i < n$ into the cursor, in i32 (wrapping) | ordered: bitwise | `reduce_then_scan` (`emitDeviceScan`), `single_pass` (`emitSinglePassScan`), `chunked` (`emitChunkedScan`) |
| `md_alg.scatter_to_bins` | item $i$ to a slot of its bin $k_i$ taken from the cursor; a negative key has no bin unless `every_key` | unordered within a bin: the bins as multisets; the cursor afterwards ($+c_k$) and the elements outside the bins bitwise | `emitCursorScatter` |
| `md_alg.sort_bins` | each bin ascending by the item or by `by[item]`, stably; in place, or `into` another buffer | stable sort: bitwise | `insertion` (`emitSortBins`, in place), `stable_rank` (`emitRankInBins`, into `out`, with the key of each item) |
| `md_alg.ragged_row`, `md_alg.ragged_entry` | a row of ragged rows, a value of its entry (Section 4.7) | per item | `emitRaggedRow`, `emitRaggedEntry` |
| `md_alg.wrap` | $(s + o) \bmod N$ for $s, o \in [0, N)$, one subtraction | per item | `emitWrappedGridAxis` |
| `md_alg.grid_read` | `grid[base + z]`; with `active` false, `grid[base]`; the result type is the grid's | per item | `emitGridGather` |
| `md_alg.sort_by_key` | a counting sort of $n$ items into bins: the key of each item by a region (one `md_alg.bin` or `md_alg.no_bin` on every path; side outputs a slot of the item or an addition to a counter, declared) or given; the counts (cleared by the op, or by the caller with `cleared`), their exclusive sums, the scatter, and the order within the bins | `order stable`: ascending by the item or by `by[item]`, bitwise; `order unordered`: the bins as multisets, no sort; the keys, counts, start, cursor, and side outputs bitwise | the key kernel, then the strategies of the scan and of the sort above |
| `md_alg.bin_span`, `md_alg.bin_item` | the run of bins `[from, to)` of a counting sort's start, and an item of its order | per item | loads |
| `md_alg.bin_members` | the items of the bins `[from, to)`, visited in a stated order (`unordered`, `sorted`, `stable` by a key) by a region whose values are combined; under `unordered`, integer combiners, slots of the item, and additions to counters alone (D409) | the results of the serial definition in every order of an `unordered` visit, in the stated order otherwise | the loop through `bin_span` and `bin_item` |
| `md_alg.append` | entries appended to a list held in blocks taken from a pool counter, named by owner and ordinal, below a capacity; a batch (a warp's lanes) as its items one by one | the entries of a list in the order of its appends, the counts and the counter (the full demand) bitwise; the numbers of the blocks free; nothing written at or past the capacity | the warp compaction of the groups build, the blocks taken by the first lane |
| `md_alg.grid_plan` | the counts of cells along edges, $\min(\max(\lfloor L/w \rfloor, \ell), m)$ with `maxnumf` and `minnumf`, the width given or $w = (o\,V/n)^{1/3}$ from an occupancy $o$ | bitwise (one lowering, on the host) | — |

Each op has three parts:
- **a verifier**, which replaced the hand checks of the names: every buffer
  a 1-D memref of i32 (the grid of f32 or f64); a scan's strategy, scratch,
  and launch together, its scratch i64 for `single_pass` and i32
  otherwise, 3 launch values or 5 for `chunked`, which requires the cursor;
  a scatter's 0 or 3 launch values and its output none of the buffers it
  reads; a sort's strategy and launch together, `insertion` without
  `into` or keys, `stable_rank` with both and without `by`, keys only with
  `into`, `into` none of the buffers it reads; `signed` only on an i32
  `wrap`; a grid read's coordinates of one type and its result the grid's
  element type;
- **a serial lowering** (`convert-md-alg-to-scf`), the definition: one
  thread, the sums in order, the items scattered in the order of the
  items, each bin sorted by exchanges with the item before. It is written
  apart from the emitters, so that comparing the two is a test;
- **a SIMT lowering** (`convert-md-alg-to-gpu`): the op's emitter where the
  op stands. It verifies every op, refuses one without its execution
  parameters or with a determinism requirement that its code does not
  meet, and only then lowers them, in the order of a walk and without a
  rewrite driver, so that the module is that of the emitters.

**Pass order (D408, #866).** `convert-md-exec-to-gpu` emits the
matrix and groups builds, specializes the matrix for its position type,
and leaves their ops in the module; `md-alg-transform-collections`, empty,
is the place of the collection-level transformations (fusion, the elision
of a sort that no consumer needs, the removal of intermediate buffers);
`convert-md-alg-to-gpu` then lowers the ops, before
`md-exec-release-dead-storage`, which releases the storage that the loop
over steps never uses (D414), and
`check-read-only-arguments`. Two kinds of op are still lowered where
`convert-md-exec-to-gpu` creates them: the accessors of the templates of
PME, before their loops over the order are unrolled and canonicalized, and
the counting sort of the device's ragged rows, whose launches the
function's lowering names in order (D354). The loop over pairs over
groups, `md_alg.traverse_pairs`, which `convert-md-exec-to-md-alg` makes
before it, is lowered where it stands as well (D415): its
kernels are named in that order, the runtime's getters it calls lie
between its launches in the host code, and the work that the pass does
after the ops reaches its kernels. #888 frees it. Over a list of units
in the segments of rigid kinds, `!mdrt.segmented_pairs`, the op takes one
region for each segment it visits, with a table of the site pairs of its
slices, and forms the sites by the kinds' weights
([D417](decisions/D417.md)). Its serial
definition is in `TraverseSegments.cpp`. `convert-md-exec-to-gpu` lowers
the lists of units, which the groups build of D404 builds over units
([neighbor-groups.md](neighbor-groups.md), Section 5.3), and runs the
serial definition over them with `traverse-oracle=serial`. It refuses the
SIMT schedule until slice S3 lands. The arithmetic that
`convert-md-exec-to-gpu` finishes in its kernels (contraction, explicit
fused multiply-adds, the approximate reciprocal) covers the key regions of
the `sort_by_key` ops too, whose bodies become the key kernels.

**Determinism requirements.** Each collection op and the grid plan take an
optional `determinism`, separate from `order`: `unordered`, `reproducible`
(the same bits under a fixed policy and target), or `bitwise` (those of
the serial definition everywhere). A scan, a sort within bins, a stable
counting sort, and a grid plan admit every tier and are `bitwise` by
default; a scatter, an unordered counting sort, and an append, whose
contracts leave the order within a bin or the numbers of the blocks free,
admit at most `reproducible`, are `unordered` by default, and their SIMT
lowering meets `unordered` alone. The policy each op was lowered with is
recorded in the module (`mdir.alg_policy`), the log
(`MDIR: md_alg policy:`), and the manifest (`effective.md_alg_policy`).

**The shared collection analysis (D409, #866).**
`md-alg-transform-collections` runs one analysis
(`CollectionAnalysis`, `include/mdir/Dialect/MDAlg/CollectionAnalysis.h`),
which every collection-level transformation is to read. It works on the
memrefs, through the effects that the ops declare. For each buffer that
an `md_alg` op writes, it records:

- the order that the producer guarantees;
- the order that each consumer requires;
- the access (streamed, gathered, random);
- the cardinality (exact, bound, run-time);
- the aliases through the followed views (`memory_space_cast`, `cast`,
  `subview`, `reinterpret_cast`) and the reason the buffer escapes;
- the lifetime, in the host's order of the function;
- the producer's determinism requirement.

A requirement is a value of a lattice whose keys are part of it:
`membership` < `grouped_by(G)` < `sorted_within(G, K)` <
`stable(G, K)` < `layout`. `G` is the root of the offsets and `K` the
root of the key buffer or the item, and keys that differ join to
`layout`. Only two kinds of reader require less than the layout:

- `md_alg.bin_members`, a reader that states the order of its visit and
  whose verifier keeps an `unordered` visit to exact combinations;
- a sort within bins, which orders each bin itself.

Every other use (a load, a call, an escape) requires the layout. A sort
is redundant only when the join over its consumers is met without it and
every consumer combines exactly or requires `unordered`. On the programs
of `main` none is: the matrix sort's order is read by index in a kernel,
the spatial order is written into an argument, and the groups build's
orders are read by `md_alg.bin_item`, which hands its user the place. The
decision gives the lattice, the rules, and their tests.

The first experiment of transformations at that place
(D410, #869) has a negative result and is not
merged. In key fusion, the scatter of a counting sort recomputes the key
from the key region in place of a store and a load. It gave the same
output as the removal of the key buffer, but the step was 0.3 to 0.6%
slower on an RTX 5090: one i32 load became three f64 loads and the wrap.
Sort elision is blocked on both of the groups' sorts, whose order their
readers observe, and the sorts within bins take at most 1.5% of a step.
The decision gives the measurements, and commit a8ab5427 of #873 holds
the code.

The warp-level helpers are not ops (#861): the templates write the
upstream ops of the warp compaction; the groups build calls the typed
emitters (`emitWarpBallot`, `emitWarpRank`, `emitWarpCount`,
`emitLanesBelow`, and `emitWarpScan`, for which there is no upstream op).
The block scan, which no site called by name, is an emitter inside the
device scans. The 22 names of D296, D314, and D325 became 7 ops, the upstream
ops and typed calls of the warp, and the one unnamed emitter.

The stage ops (D407, #864) have verifiers of their own,
listed in the decision: a counting sort's execution group whole, its sort
within the bins present exactly under `order stable`, its key region one
block whose every path assigns one bin, and whose every write is a slot of
its item (the first index the item times a nonzero constant plus a
constant, the others constants) in a buffer of `writes` or an addition to
a counter of `adds`; an append's values one for each buffer, its blocks a
power of two, its buffers distinct, and in its SIMT lowering its lanes
given and its blocks of at least 32 entries; a grid plan's operands of one
float type and its bounds whole, $1 \le \ell \le m$. The capacity contract
of `md_alg.append`: the pool counter afterwards holds its value before
plus every block that the appends began, below the capacity or not, and a
list's count every entry, stored or not, so that a caller can size its
buffers and build again (the groups build does); a block at or past the
capacity is neither named nor written, and nothing at or past
`capacity * block` entries is; a caller may read the lists only where the
counter is at most the capacity, since which lists lost blocks depends on
the order of concurrent takes.

The contracts of later ops: a fixed-order reduction (bitwise) and a
reordered floating-point reduction (within
$2\gamma_{n-1}\sum_k \lvert t_k\rvert$) come with the reductions. The
scatter has no capacity: the spans of its bins are a precondition.

### 4.3 Sites

The inventory of #432, by the primitive each site takes:

| Site | Primitives | Where |
|---|---|---|
| The pruning, fused into the loop over pairs and in the refresh (D284, D114) | warp compaction | `emitPruneGroup` (lowering) |
| The active units (D268) | warp compaction | `emitActiveUnits` (lowering) |
| The groups build: the queue of near candidates | warp compaction | `emitLists` (`GroupsBuild.cpp`) |
| The groups build: the kept entries of the lists and of the images | `md_alg.append` | `emitLists`, `addEntries` |
| The groups build: the excluded partners of a group (D106) | warp scan, 16 lanes, unsigned | `emitLists` |
| The groups build: particles by column and z-bin key; places by cell of the search grid; the chunks of the columns | `md_alg.sort_by_key` twice (the device scan, three kernels by default, two with `single-pass-group-scan=true`; the insertion sort), read by `md_alg.bin_span` and `md_alg.bin_item`; the third a scan alone; the columns and the grid by `md_alg.grid_plan` | `emitBuild`, `sortByKey`, `scan` (`GroupsBuild.cpp`) |
| The matrix build: the rows, orthorhombic, triclinic of one pass, and of all images (D241) | warp compaction | `emitSearchRows` and `emitEntryWithExclusions` (`MatrixBuild.cpp`) |
| The matrix build: particles by cell | chunked scan, scatter, stable rank | `mdrt_gpu_matrix_sort` |
| The matrix build: the counts of cells | `md_alg.grid_plan` | `mdrt_gpu_cell_count` |
| The spatial order (D44, D86) | `md_alg.sort_by_key` (chunked scan, scatter with every key a bin, insertion sort by the numbers of the input) | `mdrt_gpu_spatial_order` |
| The listed particles of PME (D262, `md_exec.nonzero`) | the serial scan of the counts of the chunks | `lowerNonzero` (lowering) |
| The incidence structure of the tuples, built on a device (D257, D314) | the ragged rows of Section 4.7: `md_alg.sort_by_key` by the keys given (a count with a device atomic, the device scan, the scatter with every key a bin, the insertion sort) | `buildOnDevice` (lowering), `emitDeviceRaggedRows` |

Left as they are: PME's binning for tiles (`match.any.sync` and a rank by
key, one atomic for a key: a warp-aggregated atomic, #418), the serial
partition within a particle's slots of `lowerBuildEdges` (D277), the host's
scan of `emitEdgeSlots`. The warp sums by `shuffle xor` are the reduction
emitters of Section 5 (D301).

### 4.4 Tests

- `Integration/md-alg-contract-gpu.test` (D406) runs the cases of
  `Integration/Inputs/md-alg/cases.mlir` twice: by the serial definitions
  on the host and by the emitters on a device, and compares the outputs
  by each op's contract (`diff`; the scatter's bins sorted on the host
  first). Every strategy of the scan, with and without the cursor, on no
  counts, one, 255, 257, 1,023, 1,024, 1,025, 5,000, and 131,083 counts
  (129 tiles of the single-pass scan) and on counts whose sum wraps; the
  scatter, the stable rank, and the insertion sort of counting sorts of
  no items, one, 20 in 7 bins, 1,025 in 1,000, 3,000 in 50, all 3,000 in
  one bin, and 129 in 129, a tenth of the keys without a bin, and with
  every key a bin; the insertion sort by the items and by an order with
  ties, which shows whether it is stable. Every output buffer has
  elements past those the op may write, which must stay as they were.
  With `-Dsanitize=1` the device run is under memcheck and racecheck.
  `md-alg-serial.test` runs the serial definitions on the CPU against
  values written out.
- `Integration/md-alg-stages-contract-gpu.test` (D407) does
  the same for the stage ops on the cases of
  `Integration/Inputs/md-alg/stages.mlir`: counting sorts by a key region
  (of i32 and index bins, with a slot of each item and an addition to a
  counter as side outputs, cleared by the op or by the caller, by `by`)
  and by keys given (with and without items that have no bin, by every
  scan and sort strategy, and unordered), on no items, one, 20 in 7 bins,
  1,025 in 1,000, 3,000 in 50, all 3,000 in one bin, 129 in 129, and
  5,000 in 3, compared to the bit (the unordered bins after a canonical
  sort); and appends of a warp per list (drivers in `append-host.mlir` and
  `append-device.mlir`) with no item kept, one, every item of a list of
  640 entries with room for exactly its 10 blocks, one fewer, and many
  more, and 8 and 40 lists at once with room to spare, far too little,
  and none, compared by their counts and counter to the bit and by the
  host's checks against the lists it forms itself. `md-alg-stages-serial.test`
  holds the values of the small cases.
- `Integration/md-alg-accessors.test` runs the accessors (`ragged_row`,
  checked and not, on an empty buffer and past the rows; `ragged_entry`;
  `wrap`, signed and of index; `grid_read`, active and not) and the grid
  plan (lengths and widths that are not numbers, infinite, zero, and
  negative; an occupancy of no items), and the readers of bins
  (`bin_span`, `bin_item`) against values worked out by hand:
  their two lowerings share the code of the emitters, so a comparison of
  the two could not fail. `Integration/md-alg-warp-gpu.test` runs each warp
  helper (`emitLanesBelow`, `emitWarpBallot`, `emitWarpRank`,
  `emitWarpCount`, `emitWarpScan` over 32 lanes, over segments of 16, and
  with a lane compared signed and unsigned) through the test pass
  `test-md-alg-warp-helpers`, against values worked out by hand.
- `Integration/md-alg-members.test` runs `md_alg.bin_members` by its
  serial definition on counting sorts of no items, 20 in 7 bins, 1,025 in
  1,000, and 3,000 in 50. It runs each case once in order and once with
  every `unordered` visit reversed (`reverse-unordered-visits`), and the
  two outputs must be the same, byte for byte. The values of the case of
  20 items are worked out in the test. `Dialect/MDAlg/collections.mlir`
  tests the shared collection analysis, and
  `Driver/md-alg-collections-gpu.test` the analysis on the programs of
  `main` (D409).
- `Integration/md-alg-members-contract-gpu.test` runs `md_alg.bin_members`
  by its SIMT lowering on a device, a thread a bin, against its serial
  definition, to the bit (D410).
- `Dialect/MDAlg/invalid.mlir` holds a case for each rule of the
  verifiers, `Conversion/MDAlg/simt.mlir` and `serial.mlir` the code of
  the two lowerings, and `simt-invalid.mlir` the refusal of an op without
  its execution parameters (and of an append with blocks shorter than a
  warp's batch).
- The sites' own tests run them as before (the builds of groups and of the
  matrix, the dual list, the listed particles of PME).
- The ragged rows (Section 4.7) have no case of their own in the
  contract test. Their build on a device is compared element
  for element with the host's build of the same structure, by its
  definition, under `MDRT_CHECK_KEPT_TUPLES` in `python-kept-tuples-gpu.test`
  and `python-start-arguments-gpu.test`; the host's build is checked
  against a NumPy reference in `python-kept-tuples.test`; the accessor is
  read by every test of the tuples and of the excluded pairs.

### 4.5 The same code

The programs as executed (`mdir emit --stage=lowered` with
`MDIR_GPU_BINARY=ptx`, the PTX of every kernel and the host's code in the
LLVM dialect) are byte-identical to those of `main` (a6fef8b9, and again
at 075b9411 after a rebase) on:
- the nine systems of the Amber suite, each with the pruning fused (the
  default) and in the refresh (`MDIR_FUSED_PRUNE=off`): 245 to 501 kernels
  a program;
- JAC NVE with the matrix (193 kernels, the matrix sort and the spatial
  order among them), the rhombic dodecahedron of `triclinic-gpu.test`
  with the groups and the dual list (133 and 137 kernels), and the OPC
  dipeptide of `pme-skip-zero.test` on a device (457 kernels, with
  `md_exec.nonzero`).

The modules after `convert-md-exec-to-gpu` differ from those of `main` in
the place of one constant at each of three sites, which an emitter creates
in its own order: before or after a load in the scatter of the matrix sort
and of the groups build's grid cells, and in the serial scan of
`lowerNonzero`. The constants leave no trace in the PTX, as the identical
programs show. No kernel changes its name: the expansion puts each
primitive's code where the call stands, in the function of the site.

The step was timed against `main` on an RTX 4090 (Section 4.6).

The move of the named calls to the `md_alg` ops (D406, Section 4.2)
changed no byte. Against its base commit, the lowered programs with the
PTX of every kernel (`MDIR_GPU_ARCH=sm_89`) and the modules after
`convert-md-exec-to-gpu`, in the generic form, are identical on 60
programs: the nine systems of the Amber suite, JAC NVE with the matrix,
the rhombic dodecahedron of `triclinic.test` with the matrix, with the
groups, and with the groups and a dual list, and the prolate kernel of PME
on the three OPC waters of `prolate.test` and on the dodecahedron, each in
mixed and double precision, with the three-launch scan and with
`single-pass-group-scan=true`. Unlike D296's step, not even a constant
moved: each op is lowered by the emitter its call was expanded by, at the
same place.

The shared collection analysis (D409), which the slot
pass now runs, and the expansion of `md_alg.bin_members` in both
lowerings left the lowered programs byte-identical to those of the base
(00712731). The programs were nine: the dodecahedron with groups in
mixed and double precision, each with the three-launch and with the
single-pass scan; the dodecahedron with the matrix in both precisions;
and JAC NVE with groups, with both scans, and with the matrix.

The move of the hand-written stages to the stage ops (D407)
left the 16 programs of those 60 with the matrix or the prolate kernel
byte-identical, the spatial order, the ragged rows, and the count of cells
among them. The 44 with the groups keep every kernel but one: the images
kernel of the groups build masks the place of an entry before the
conditional store of `md_alg.append` rather than inside it (one PTX line
fewer, the same registers and number of SASS instructions), and their
host's code allocates the scratch of a sort's scan before its key kernel
and frees it after its sort, since the op takes the scratch as an operand.
The maintainer accepted both on 2026-11-13, without a timing (the
decision, D407; #865).

The always-legal transformations at the slot (D411,
#876) were not added. On the programs of `main`, no fold has a constant
input, no collection is dead or computed twice, and reuse by lifetime
applies only in the groups build (0.64% of STMV's peak). The decision
breaks down the peak device memory by owner. The largest always-legal
saving in use is placing the groups build's second phase after its first
(2.35% at STMV), in the build's host code.

### 4.6 Measured effect

None is expected, since the programs are the same. The Amber suite was run
with the binaries of `main` (a6fef8b9) and of the branch alternated in one
job on an RTX 4090 at 450 W, three rounds. The table gives the
median ns/day of the second half of each run, and the ratio of the time
of a step to that of `main`:

| System | `main` | Branch | Ratio |
|---|---:|---:|---:|
| JAC NVE | 1264.7 | 1255.3 | 1.007 |
| JAC NPT | 1143.9 | 1142.6 | 1.001 |
| JAC NVE 4 fs | 2356.2 | 2359.0 | 0.999 |
| JAC NPT 4 fs | 2208.0 | 2205.8 | 1.001 |
| Factor IX NVE | 569.0 | 568.0 | 1.002 |
| Factor IX NPT | 530.3 | 529.9 | 1.001 |
| Cellulose NVE | 148.8 | 148.7 | 1.001 |
| Cellulose NPT | 141.0 | 140.6 | 1.003 |
| STMV NPT 4 fs | 87.5 | 87.6 | 0.999 |

No system is slower beyond the spread of the runs: the rounds of JAC NVE
took 1259.7 to 1272.4 ns/day with `main` and 1253.6 to 1260.3 with the
branch, whose program is byte for byte that of `main`.

### 4.7 Ragged rows (D314)

A relation from each of $N$ rows to a varying number of entries of $E$
values is one buffer of i32 in compressed rows (CSR, the compressed sparse
row form of a sparse matrix [[Saad2003]](references.md#saad2003),
Chapter 3), stated in `include/mdir/Conversion/RaggedRows.h`:

| Elements | Hold |
|---|---|
| $[0]$ | $N$ |
| $[1, N + 2)$ | the offsets $o_0 = 0 \le o_1 \le \dots \le o_N = M$, in entries |
| $[N + 2 + E j, N + 2 + E(j + 1))$ | entry $j$ |
| the last $E$ | an entry of zeros |

Row $i$ is the entries $o_i$ to $o_{i+1}$. It replaces a dense
$N \times W$ table whose rows are padded to the longest one. The entry of
zeros keeps a read of the first entry of an empty last row inside the
buffer, for a kernel that reads the first entry of every row and keeps it
only where the row has one (#347). A buffer of no elements has no rows and
stands for an absent relation. The offsets are i32: a relation holds at
most $2^{31} - 1$ entries (the runtime refuses more, `mdrtTuplesSize`).

| Emitter | What it emits | Preconditions |
|---|---|---|
| `emitRaggedRow` | Row $i$: the element where its first entry begins, $N + 2 + E\,o_i$, and its count $o_{i+1} - o_i$ (three loads). Checked, a row past $N$ or of a buffer of no elements has none; unchecked, no test | Unchecked: $i < N$ |
| `emitRaggedEntry` | Value $c$ of entry $k$ of a row: one load at $\mathrm{first} + E k + c$ | $k$ below the row's count |
| `emitRaggedSize` | $N + 2 + E(M + 1)$ | — |
| `emitDeviceRaggedRows` | The rows from the row of each of $M$ items: the counts cleared, a count with a device atomic for each item, `emitDeviceScan` into the offsets and a cursor, `emitCursorScatter` (every key) of the items' numbers, `emitSortBins` of each row. The items of a row end ascending, whatever order the atomics took. Six launches; the caller writes the entries from the items | Blocks of 256 threads (`emitDeviceScan`); scratch for the counts and the cursor ($N$), the offsets ($N + 1$), the items ($M$), the sums of the blocks |

Every reader goes through `emitRaggedRow` and `emitRaggedEntry`: the
loops over tuples (`emitTupleKernel`, the rows of an integration run), the
host's filter of the excluded pairs (`emitExclusionFilter`), and the
neighbor builds, which write them as `md_alg.ragged_row` (checked) and
`md_alg.ragged_entry` for the excluded pairs (Section 4.2).

The first user is the incidence structure of the tuples ($E = a + 2$: the
tuple, the place of the particle, the members). On STMV it took 2,096 MiB
in its dense form, the dihedrals' rows padded to 247 values; see
[device-tuples.md](device-tuples.md), Section 3, for its build, and
D314 for the memory and the rates measured. The neighbor
matrix, the scatter table of D291, and ML2's lists keep their layouts
until a measurement shows a gain (#471).

### 4.8 Single-pass scan strategy (D321)

The three-launch `emitDeviceScan` reads the counts in both its reduction
and output passes. The single-pass strategy reads each count once
and writes its exclusive offset once. Each running block first claims a
tile number from a device counter, scans its 1024 counts locally, and
publishes its aggregate. Its leader looks back over earlier tiles' published
aggregates until it finds a complete prefix, then publishes its own complete
prefix. A block can read an earlier tile's aggregate while that tile is
still finding its prefix. This is the decoupled look-back method of
[[MerrillGarland2016]](references.md#merrillgarland2016), Section 4.

The tile numbers must be claimed by active blocks, rather than taken from
their grid indices: otherwise active blocks could wait for unscheduled
predecessors and deadlock. Each descriptor packs its status and i32 sum in
one atomic i64 word, so that a reader never sees a status paired with an
older sum. A short initialization launch clears the descriptors and the
counter before the scan launch. The three-launch primitive remains the
default. The compiler pass `convert-md-exec-to-gpu` selects the alternate
group build with `single-pass-group-scan=true`; both come from one emitter
(`GroupsBuild.cpp`, its parameter `singlePassScan`, D404),
which emits the `md_alg.scan` of its variant's strategy and no other.
This is an internal compiler strategy, with no control-file
key or output format change.

The inventory for #420 separates scans with different shapes:

| Site | Current scan | Decision |
|---|---|---|
| Group build: column/bin and cell offsets, three scans per build | Up to one count per column/bin or cell; three-launch device scan by default | Offer the shared single-pass strategy through a compiler pass option; its scan kernels and whole-step effect are measured below |
| Matrix build and spatial order | Chunks of 256 cell counts, with one thread scanning the chunk totals | Retain their chunked scan pending a measurement of matrix runs |
| Model pair-list slots (D277) | A partition within each particle's candidate slots, rather than one global prefix | No global scan to replace; measure a changed partition strategy separately |
| Tuple incidence rows (D314) | The shared three-launch device scan over one count per particle, once per tuple set at startup | Retain until its startup time is material; its storage reduction comes from ragged rows, not the scan strategy |
| Listed particles of PME (`md_exec.nonzero`) | One thread scans $\lceil N/256 \rceil$ chunk counts, when the list is built | Retain until a measured system makes this serial portion material |
| PME tile bins (#410) | Fixed-capacity runs with an overflow list; no exact prefix scan | Compare an exact-scan design with the existing bins as separate work in #420 |

On the RTX 4090, `MDRT_PROFILE=1` with `MDRT_WAIT=1` on JAC NVE
(100 mixed-precision steps, seven group builds) measured the three scan
kernel groups at 17.70, 17.19, and 17.76 µs per build with the old
strategy, and 14.12, 11.27, and 13.02 µs with the new one. Their sum is
52.65 → 38.41 µs per build, or 3.69 → 2.69 µs per step at that build
frequency. On STMV NPT (100 mixed-precision steps), the scan kernels are
95.12 → 80.83 µs per build, a 15.0% reduction.

The whole-step Amber comparisons used the same RTX 4090, alternated main
and the single-pass variant, and took the median of two warmed rounds.
The measured variant was built at feature commit `f6775d94`, when the
generator of the time emitted the single-pass group template as the default;
the final branch offered that same template through the compiler pass option.
Times in ms/step were JAC NVE 0.135785 → 0.136091 (+0.23%), Cellulose
NVE 1.136844 → 1.135727 (−0.10%), and STMV NPT 4 fs 3.797802 →
3.818826 (+0.55%). With a valid but short outer and inner skin (0.5 and
0.2 Å beyond JAC's 8 Å cutoff, 4,594 group builds in 10,000 steps), JAC
NVE was 0.188103 → 0.186177 ms/step (−1.02%). The ordinary Amber skins
do not establish a whole-step gain, and STMV slowed in both measured
rounds. The default therefore stays the three-launch strategy; the
single-pass pass option permits further measurements in rebuild-heavy
programs.

### 4.9 Grid gathers (D325)

The gather of a grid value is $\phi_{(aK_2+b)K_3+c}$, with
$c=(c_0+\ell)\bmod K_3$. `emitWrappedGridAxis` computes $c$ once for
each lane where the kernel's row loops permit it. `emitGridGather` adds
the row base and loads one value. The generated Gaussian and prolate
templates write them as `md_alg.wrap` and `md_alg.grid_read`
(Section 4.2), lowered to these emitters when the templates are parsed. Both i32 and index address forms keep the old
arithmetic width; the prolate form also keeps its signed comparison and
an in-bounds read for inactive window points.

This is the existing scalar strategy: one point per active lane in the
Gaussian gather and one row per lane in the prolate gather. The splines,
window weights, forces, and sums remain at their sites. A vectorized or
transposed strategy needs a measured benefit (#419), while a change to
the lanes and tiles at orders 6 and 8 belongs to #411. No control-file
key or allocation is added.

## 5. Reductions by their algebra

### 5.1 What is stated

A reduction or a scatter-accumulate combines values in an order that its
lowering chooses: a tree, the rows of a matrix, the atomics of the
threads, a table in block memory. Whether another order is acceptable is a
property of the sum, not of the lowering, and MDIR states it in the IR for
every value that an op reduces (D301, #422, step 1;
[principles.md](principles.md), principle 1). Each value is a licence to
the lowering about the order of evaluation, in the words of the
maintainer's ruling on #470:

| Algebra | Licence |
|---|---|
| `any_order_exact` | The lowering may evaluate in any order and grouping, and every order gives the same bits (integers, `or`, fixed point). |
| `any_order` | The lowering may evaluate in any order and grouping. For floating-point values the result's rounding then depends on that order. This is the floating-point sums of the default mode. |
| `fixed_order` | The lowering must use the order the IR states, or an exact form of the sum, so that the result is the same on every run of the same build. For `md_dist` this holds for a given decomposition (#409). |

`fixed_order` may be met through an `any_order_exact` form: the
fixed-point spreading of PME in the deterministic mode (D70, D84) is the
case.

**The licence is about order only** (the maintainer's guards on #470).
`any_order` permits any order and grouping. It does not permit changing
the accumulator's precision (an f64 sum taken in f32) or the order of
growth of its rounding error (a tree replaced by a serial chain of
atomics). Such a change is a separate decision, with its own measurement.

The names are licences, not algebraic claims: floating-point
addition is commutative but not associative, and a sum of $m$ terms in
another order and grouping differs from the exact sum by at most
$(m - 1)\,\mathsf u\sum_k\lvert v_k\rvert + O(\mathsf u^2)$
[[Higham2002]](references.md#higham2002), which bounds the difference
between two orders and does not make it zero. Exact, by type, and in any
order:
- a sum of integers, modulo $2^{32}$ or $2^{64}$ (the fixed point of D70
  is a sum of integers);
- a logical or (the flags of D107, D118, D278).

A maximum of floating-point numbers is exact in any order for numbers; the
lowering's form, `select(cmpf ogt)`, is not where one operand is not a
number (NaN), since `ogt` with a NaN selects the second operand. The
maximum of the validity of a structure (D80) is internal to the lowering
and not stated as an attribute; a position that is not a number is
reported by the flags of D107.

### 5.2 In the IR

The algebras are the discardable attribute `md_exec.algebra`, one entry for
each reduced value, in the order of `md_exec::algebra::getReducedTypes`
(`include/mdir/Dialect/MDExec/Algebra.h`):

| Op | Reduced values |
|---|---|
| `md_exec.particle_for` | its `reduce` |
| `md_exec.pair_for`, `md_exec.tuple_for` | its destinations (each a sum over the pairs or tuples of a particle), then its `reduce` |
| `md_exec.scatter_add` | its destination |
| `md_exec.reciprocal` | the spreading into its grid, its energy, its virial |
| `md_dist.all_reduce`, `md_dist.halo_sum` | the sum |

```mlir
%k, %bad = md_exec.particle_for ins(%v : !md.field<@atoms, 3 x f32>)
             reduce(%zero, %no : f64, i1) { ... }
             {md_exec.algebra = #md_exec.algebra<any_order, any_order_exact>}
             -> f64, i1
%u = md_dist.all_reduce %p {md_exec.algebra = #md_exec.algebra<fixed_order>}
       : !md_dist.partial<f64> -> f64
```

- **The verifier** (the dialect's hook for `md_exec.algebra`) refuses an
  attribute on an op that reduces nothing, a count other than that of the
  reduced values, and `any_order_exact` on a floating-point value.
  `fixed_order` on an integer is allowed: a stronger licence than needed.
  A program built for the deterministic mode carries the unit attribute
  `md_exec.deterministic` on its module, whose verifier refuses
  `any_order` on a floating-point value anywhere in it; the lowerings
  remove the mark with the ops it verifies. That verifier walks the module
  at each verification, a pass over its ops, which is cheap beside the
  passes that run between two verifications.
- **`md-exec-assign-algebra{deterministic}`** is the only pass that
  states an algebra; every other pass carries it unchanged. It states it
  on the ops of `md_exec` from the mode and the type: `any_order_exact` for an integer;
  for a floating-point number `fixed_order` in the deterministic mode and
  `any_order` otherwise. The driver runs it after the precision is
  assigned (and after the passes that rebuild loops: fusion, the
  accumulation of destinations, the narrowing of sums), before
  `md-exec-choose-scatter` on a device and before the storage on the CPU
  (`getPipeline`, `lib/Compiler/Compile.cpp`). `md-exec-assign-storage`
  carries it onto the storage form (`algebra::carry`).
- **The sums across domains** are `fixed_order` in every mode: their
  lowering, `lowerAllReduce` and `lowerHaloSum`
  (`lib/Conversion/MDDistToLoops/MDDistToLoops.cpp`), adds the domains,
  then the rows, in their order. That gives the same bits on every run for
  the same decomposition and build, not for another decomposition (#409).
  `md-exec-assign-algebra` states it on every such sum, in either mode
  (`algebra::stateDistributed`); the passes that create them
  (`md-distribute`, `md-differentiate`, the transpose of
  `md_dist.halo_copy`) state nothing.
- **The check.** `--md-exec-check-algebra` refuses an op that reduces
  values without stating their algebra, as `--md-check-transposes` (D295)
  refuses an op without a transpose. `convert-md-exec-to-gpu`,
  `convert-md-exec-to-loops`, and `convert-md-dist-to-loops` refuse such an
  op as well, before they lower anything: a lowering reads the algebra and
  never assumes one.

Why a discardable attribute and not an argument of each op: the ops are
created at about 140 places with their generated builders, which an argument
would change at every one; a pass that rebuilds an op without the
attribute loses the fact, and the lowerings then refuse the op, so a lost
fact is an error and never a silent default. An op interface was not
needed for the list of reduced values: one function,
`algebra::getReducedTypes`, gives it for the seven ops, as
`isOfTheStructure` lists the ops for `--md-check-transposes`.

### 5.3 Where it is read

The chooser and the lowerings read the algebra through the same functions
(`Algebra.h`, and `checkReorder`, `checkTile`, `checkHash` of `Scatter.h`,
which now take the algebras in place of the mode; principle 2). The mode
still decides what is not a sum: the joined integration kernels'
displacements (`integration.storedPositions`, #102), `explicit-fma`, and
`contract=false`.

| Decision | Before | Now | Function |
|---|---|---|---|
| A table or a tile adds a block's values first | refused in the deterministic mode | refused unless every destination allows any order | `checkReorder` (`Scatter.h`), called by `md-exec-choose-scatter` and the lowering |
| A loop over tuples that may share particles evaluates each tuple once, with atomics, or the rows of the particles take its tuples | rows in the deterministic mode | rows unless every value the loop reduces allows any order | `evaluatesOnce` (`MDExecToGPU.cpp`) |
| The renumbered members of the tuples go to the device (for the loops above) | not in the deterministic mode | not where a loop over tuples of the module states `fixed_order` | `tuplesMayReorder` (`MDExecToGPU.cpp`), at three places |
| A loop over pairs that adds at both ends, `(directed, atomic)` | refused in the deterministic mode | refused where a destination is `fixed_order` | `lowerPairFor` |
| A loop over groups, each pair once (D89) | refused in the deterministic mode | refused where any reduced value is `fixed_order` (its global sums come from warps over lists built with atomics) | `lowerGroupPairFor` |
| The spreading of PME in fixed point, added with integer atomics | in the deterministic mode | where the spreading is `fixed_order` | `lowerReciprocal`, `lowerProlate` |
| `md_exec.scatter_add` on a device | atomics in either mode | refused where it is `fixed_order`: no fixed-order form exists on a device yet (fixed point is #416, step 2) | `lowerScatterAdd` (`MDExecToGPU.cpp`) |
| `md_exec.scatter_add` on the host with `atomic-grid` | atomics in either mode | a loop on one thread in the order of the values where it is `fixed_order` | `lowerScatterAdd` (`MDExecToLoops.cpp`) |
| The global sums of the loops | block trees whose order depends on the count alone (D150) | the same: a fixed order meets every algebra | `emitReductions`, `finishSums` |

`md-exec-choose-scatter` lost its option `deterministic`: it reads the
algebra of each op.

**Where the result changed outside the pipelines.** Three rows of the
table decide otherwise than the mode did for an input that no pipeline of
the driver produces, and none of the compared programs (Section 5.6)
reaches them:
- a loop over tuples that may share particles whose only reduced values
  are flags (`any_order_exact`) evaluates each tuple once in the
  deterministic mode too, where it was refused
  (`Conversion/MDExecToGPU/tuple-flags-invalid.mlir` now states
  `fixed_order` on the flag to keep the refusal);
- a deterministic module in which no loop over tuples states `fixed_order`
  copies the members to the device;
- `md_exec.scatter_add` in the deterministic mode is refused on a device
  and runs on one thread on the host (no pipeline creates the op on
  `main`; #443's `halo_sum` is its first site).

### 5.4 The emitters

The reductions of a device are one emitter each,
`include/mdir/Conversion/ReductionEmitter.h` (`kernels::`, beside
`ScatterEmitter.h` and `CompactionEmitter.h`):

| Emitter | What it emits | CUB's counterpart |
|---|---|---|
| `emitShuffleXor` | a value from the lane whose number differs in the bits of `offset`: one `gpu.shuffle xor` for 32 bits, two halves for 64, element by element for a vector | — |
| `emitCombine` | a sum (`addf`, or `addi` for integers) or a maximum (`cmpf ogt` and a select) | the reduction operator |
| `emitOrderedRegisterSum` | an ordered chain of terms in one thread, held in a register; the caller supplies each term at a constant index | a serial reduction |
| `emitWarpReduce` | the butterfly over groups of 2 to 32 lanes: offsets `lanes/2`, ..., 1, every lane with the result | `WarpReduceShfl` [[CUB]](references.md#cub) |
| `emitBlockReduce` | the warps' butterflies, the first lane of each writing to block memory, one barrier, every thread combining the warps in their order (D150) | `BlockReduce` with `BLOCK_REDUCE_WARP_REDUCTIONS` |
| `emitLaneReduce` | on the host, the lanes of a `vector<W x T>` combined by halving: lane $l$ with lane $l + W/2$, then $W/4$, down to one, the order in which lane 0 of `emitWarpReduce` combines a warp (D402, Section 7) | — |

Every one has a fixed order (the lanes and the warps decide it, not the
timing of the threads), and so meets each of the three algebras. Sites:
`reduceInBlock` (the global sums and the maximum of validity of
`emitReductions`), `RowLanes::combine` (the lanes of a row of a matrix),
the warp totals of the global sums of a loop over groups, the counts
of the active units (D268, integers), and the sums of rows of the batched
bodies of neural stages: a warp a row for 32 or more contiguous terms
(D303, `warpRowSums`), or one register-held accumulator per result for
2 to 31 terms (D318, `shortRowSums`). Both use the
same semantic matcher and term emitter in `StageBodies.cpp`, and the
same `emitCombine` in this reduction emitter. Left as it is: the half-warp sum of
`emitGroupPairKernel` (`MDExecKernels.cpp`), which shuffles a 64-bit value
with `gpu.shuffle` itself rather than as two halves, so that moving it would
change the code of double precision.
The batched body's static row count is retained as the verified
`md.stage_rows` function attribute through bufferization
(D351, #642). It does not select a different reduction
strategy or change the tile's numerical order.

The short-row strategy can carry a pure, adjacent pointwise consumer of
the sum in the same launch; it still stores the sum, preserving the
reduction primitive's result and order. A final pointwise map with two
identical results writes directly to both disjoint stage-caller outputs
when their allocation contract is proved. These are fusion choices around
the existing reduction and map primitives, not new semantic operations;
unproved aliases keep the separate copies. The device GEMM calls and their
completion dependencies remain separate.
The verified `md.stage_body` marker identifies an outlined function already
lowered from its batched tensor form (D353, #647); the same
stage caller contract still governs these fusion choices.

### 5.5 Tests

- `Dialect/MDExec/Transforms/assign-algebra.mlir`,
  `assign-algebra-loops.mlir`: the pass on every op, in both modes, carried
  onto the storage form, printed and parsed again.
- `Dialect/MDExec/Transforms/algebra-distributed.mlir`: the sums across
  domains, `fixed_order` in both modes.
- `Dialect/MDExec/algebra-invalid.mlir`: the verifier, with `any_order`
  refused in a program built for the deterministic mode.
- `Dialect/MDExec/Transforms/check-algebra.mlir`: the check, and the
  refusals of `convert-md-exec-to-loops` and `convert-md-exec-to-gpu`.
- The algebra, not the mode, decides: `Conversion/MDExecToGPU/kept-tuples.mlir`
  (the rows with a lowering not in the deterministic mode),
  `Conversion/MDDistToMDExec/deterministic-invalid.mlir` (the two-ended
  loop refused), `Conversion/MDExecToLoops/scatter-add-algebra.mlir` (the
  host's scatter on one thread), and the refusals of
  `Conversion/MDExecToGPU/scatter-invalid.mlir`, `scatter-add.mlir`, and
  `Dialect/MDExec/Transforms/choose-scatter.mlir`.
- `Conversion/MDExecToGPU/reductions.mlir`: the code of the block
  reduction (the butterfly at 16 to 1 in two halves of 32 bits, the
  barrier, the warps in order), the same in both modes.

The lowering tests run `md-exec-assign-algebra` before the chooser or the
lowering, and before `convert-md-dist-to-*` (`test/lit.cfg.py` adds it to
the substitutions of the lowerings). The bitwise tests of the
deterministic mode stay in the suite unchanged.

### 5.6 The same code

The programs as executed (`mdir emit --stage=lowered` with
`MDIR_GPU_BINARY=ptx`: the PTX of every kernel and the host's code in the
LLVM dialect) are byte-identical to those of `main` (24447fb2) for 32
inputs, 32 of 32, at the branch's head after the rebase (f302e2ed). Before
the rebase, against `main` at 0a336ff9, all 32 were identical at 965573ba
and at cfaa839d; at 2ed9f8d7 the 25 inputs of the default mode were, and
the 7 of the deterministic mode differed only in the mark
`md_exec.deterministic` on the module, which the lowerings remove since
cfaa839d:

| Inputs | Kernels a program |
|---|---:|
| The nine systems of the Amber suite (default mode, groups), with the pruning fused and in the refresh (`MDIR_FUSED_PRUNE=off`): 18 programs | 245 to 501 |
| The deterministic mode on a device (the matrix, PME in fixed point, the tuples by rows): JAC NVE, JAC NPT, Factor IX NVE, Cellulose NVE | 211 to 406 |
| JAC NVE on the CPU in double precision, in the default and the deterministic mode | — |
| JAC NVE with the matrix; with the tables of the tuples (`MDIR_TUPLE_SUMS=blocks`) and of the loops over groups (`MDIR_PAIR_SUMS=blocks`); with the tiles of PME (`MDIR_PME_SPREAD=tiles`) | 193 to 260 |
| The prolate kernel (the three OPC waters of `prolate.test`) on a device, default and deterministic | 165, 173 |
| The listed particles of PME (the OPC dipeptide of `pme-skip-zero.test`, LJ-PME, NPT) on a device, default and deterministic | 418, 439 |

The modules after `convert-md-exec-to-gpu` were not compared; the
programs as executed are the criterion of D285, D291, and D296.

### 5.7 Measured effect

None is expected, since the programs are the same. The Amber suite was
run with the binaries of `main` (0a336ff9) and of the branch before the
rebase (965573ba, whose programs were those of that `main`) alternated in one job
on an RTX 4090 at 450 W (`--idle`), three rounds. The table gives
the median ns/day of the second half of each run, and the ratio of the
time of a step to that of `main`:

| System | `main` | Branch | Ratio |
|---|---:|---:|---:|
| JAC NVE | 1274.8 | 1275.2 | 1.000 |
| JAC NPT | 1158.0 | 1154.8 | 1.003 |
| JAC NVE 4 fs | 2378.6 | 2374.5 | 1.002 |
| JAC NPT 4 fs | 2222.4 | 2225.7 | 0.999 |
| Factor IX NVE | 571.1 | 570.3 | 1.001 |
| Factor IX NPT | 532.9 | 531.0 | 1.004 |
| Cellulose NVE | 147.9 | 147.2 | 1.005 |
| Cellulose NPT | 140.3 | 140.1 | 1.001 |
| STMV NPT 4 fs | 87.0 | 86.6 | 1.005 |

No system is slower beyond the spread of the runs: the rounds of STMV
took 86.2 to 87.3 ns/day with `main` and 85.0 to 87.8 with the branch, of
Cellulose NVE 147.7 to 147.9 and 141.9 to 148.1, for programs that are
byte for byte the same.

### 5.8 Next

Strategies that the stated algebra licenses come as later steps of #422,
each only on a measured gain, `main` and the branch in one job:
- `fixed_order` met through `any_order_exact`: fixed-point sums
  privatized in the deterministic mode (#416, step 2), the tuples
  evaluated once in fixed point instead of the rows, the loops over
  groups in fixed point;
- raking (`BlockReduce`'s commutative-only form) for the global sums
  where they are `any_order`.

## 6. Portability: one target contract, several implementations

D340 records the first stage of #558. This is an
inventory and an interface rule, not a new backend or a changed lowering.
It covers explicit NVVM operations and attributes in `lib/` at the current
head. It also records other NVIDIA-specific instructions that an inventory
of the spelling `nvvm.*` alone would miss. The companion map in
[primitives-map.md](primitives-map.md#2-reading-the-map) names the affected
primitives and sites; this section is the canonical source inventory.

### 6.1 Source inventory

| Function | Current source and representation | Boundary today | Migration under #558 |
|---|---|---|---|
| Warp synchronization | `nvvm.bar.warp.sync` occurs 181 times in each of the four variants of the build of the groups. All are emitted from seven sites of `GroupsBuild.cpp` (`warpSync`, D404). `NVVM::SyncWarpOp` occurs once in `MDExecToGPU.cpp`, in fused pruning before the group pair kernel reads another lane's entry | Direct NVVM, outside a primitive emitter | A subgroup barrier emitter with an explicit participating-lane mask and convergence contract; change the sites of `GroupsBuild.cpp`, which every variant shares |
| Approximate reciprocal | `NVVM::RcpApproxFtzF32Op` occurs once in `MDExecToGPU.cpp`, for an f32 division marked `afn`; the quotient is rounded before later arithmetic (D98) | Direct NVVM, outside an emitter | An approximation emitter whose precondition states precision, subnormal handling, and contraction behavior; retain the NVIDIA instruction and results |
| Target and binary attributes | `NVVM::NVVMTargetAttr` is read in `GPUToBinary.cpp`; `buildGpuLowerToNVVM` attaches the NVVM target with chip, triple, features, and optimization level, then lowers the GPU module and invokes NVIDIA binary tools | Backend compilation boundary, rather than a data-parallel primitive | Keep target attachment and binary production inside the NVIDIA backend; another backend supplies its own compiler and target attribute |
| Shared-memory and global atomics | `ScatterEmitter.cpp` emits `red.shared.add.f32/f64` and `atom.shared.cas.b32` through LLVM inline assembly. `MDExecKernels.cpp` emits `red.relaxed.gpu.global.add.f32` through LLVM inline assembly; its other path uses `LLVM::AtomicRMWOp` | The shared-memory operations already have one scatter emitter; the global relaxed add is still in a kernel helper | Put target-specific assembly in the NVIDIA implementation of atomic emitters; express scope, address space, data type, ordering, and required atomic capability in the call contract |
| Shuffles and votes | `gpu.shuffle` and `gpu.ballot` in templates, `MDExecKernels.cpp`, and the reduction/compaction emitters | Generic GPU ops, partly shared by `ReductionEmitter` and `CompactionEmitter` | Keep the generic operation where its semantics suffice; route repeated algorithms through the existing emitters, with subgroup width as a precondition or parameter |
| Workgroup memory and barriers | `#gpu.address_space<workgroup>`, `gpu.barrier`, and launch workgroup attributions in templates and kernels | Generic GPU ops; scatter and scan allocation partly shared | State capacity and synchronization requirements in the primitive; use a backend-specific emitter only for a capability the generic operation cannot express |
| Thread/block indices and launches | `gpu.thread_id`, `gpu.block_id`, `gpu.launch`, and `gpu.launch_func` | Generic GPU ops | Preserve generic forms; the runtime device interface of #558 owns allocation, copies, launches, queues, events, and FFT plans |
| Launch tuning and cache policy | Workgroup sizes and strategy thresholds are selected in lowerings and templates; `Compile.cpp` tests `cubin-chip=sm_12` for the fused-pruning threshold. The L2 access-policy experiment is documented in Section 3 and remains off | Target-specific policy is scattered, even where no NVVM op appears | Read measured thresholds from the target's policy entry (#433); cache hints require an explicit capability and measured benefit |
| Fences and other cache hints | No explicit `nvvm.*` fence or cache-hint op appears in `lib/` in this inventory | Generic synchronization or backend lowering | Keep absent until a site states its memory-order requirement and shows a measured gain |

The four variants of the build of the groups account for the apparent
hundreds of NVVM sites; they come from seven sites of one emitter
(`GroupsBuild.cpp`), which are the source of truth. The `gpu` operations in this table
are *already target-neutral at the IR level*, although an algorithm around
them can still assume NVIDIA's 32-lane subgroup. The PTX inline assembly is
NVIDIA-specific even though it is represented by an LLVM op.

### 6.2 Contract and choice

The eventual target record is a single description of both capabilities
(subgroup width, workgroup memory and maximum block size, f64 arithmetic,
atomics by type and address space, approximation accuracy, load alignment
and vector width) and the measured policy for each strategy (#433). The
capability part answers whether a strategy is legal; the policy part
answers whether a legal strategy should be chosen by default. A strategy
has one precondition read by the chooser and checked again by the
lowering. A failed precondition gives an `explain` reason and selects the
stated fallback; an unmeasured target takes a documented conservative
policy, never a guessed architecture threshold. Measurement overrides
change the policy, not the target's capabilities.

The proposed `CompilationPlan` of #433 records the chosen target, precision
policy, neighbor strategy, scatter strategy, and determinism before the pass
manager is built. Each choice carries its preconditions and the reason it was
selected. A separate builder consumes that record, while `mdir explain-plan`
reports those reasons. The first implementation preserves the existing pass
pipeline string and `mdir emit` output byte for byte; neither the inventory
nor this proposal changes a strategy default. This plan is the input to
lowering, so target selection is not repeated in individual kernels.

Subgroup size is a value of that record, not an implicit 32. The following
existing layouts require audit before a wider subgroup can use them:
`emitShuffleXor` and its full-lane masks, matrix `row-lanes`, group and
tuple-table warp layouts, the 4-by-32 PME gathering layout, and the
half-warp group sums. A layout that truly needs 32 lanes declares that
precondition and is refused elsewhere. This is distinct from changing
the mathematics of the map, gather, scatter, or reduction it implements.

An emitter interface names the operation and its correctness conditions;
only its NVIDIA implementation may contain `nvvm.*` or PTX assembly.
Existing `ReductionEmitter`, `ScatterEmitter`, `CompactionEmitter`, and
`GatherEmitter` remain the shared algorithm boundaries. Their sites should
call those boundaries instead of duplicating a second CPU/GPU algorithm
or wrapping each generated instruction independently. The runtime's
allocation, transfer, launch, synchronization, and FFT-plan interface is
a separate boundary: it does not make an FFT a different semantic
primitive (#452). Subsequent PRs move one operation group at a time and
keep NVIDIA's generated lowered program and PTX byte-identical; any
exception requires an explicit correctness and performance comparison.

The same migration will divide the current `MDExecToGPU.cpp` lowering by
responsibility: neighbor build, refresh, and pruning; pair and tuple
interactions; PME, reductions, and FFT collectives; launch construction; and
the runtime ABI. These parts share the plan and only the state needed for
their operations. This is a future behavior-preserving refactor, with
byte-identical PTX as its gate, rather than five new semantic primitives.

The neighbor-group runtime boundary declares stable buffer slots and their element/shape/role descriptors in a C-compatible shared header (D350). Slot range checking precedes indexing. This is an ABI formalization with unchanged kernels and storage sizes, not a new primitive strategy.

## 7. Lanes of the host's pair rows (D402)

On the CPU target a loop over the pairs of the neighbor matrix with the
policy `(directed, owner_only)` may run each row $W$ candidates at a time in
registers of MLIR's `vector` dialect: the strategy `lanes(W)`, the host's
counterpart of a device's lanes of a row (`RowLanes`). Issue #554, step 4 of
D267.

### 7.1 In the IR

`host(lanes(W))` on `md_exec.pair_for`, printed only where it is set, so
that every program without it and every GPU program print as before.
`md-exec-choose-host-pairs` sets it on the CPU target, after
`md-exec-assign-algebra` and before `md-exec-assign-storage`, which carries
it. Absent, the row is scalar, in the order of its list.

### 7.2 Precondition, choice, and switches

One precondition, `md_exec::hostpairs::checkLanes`
(`include/mdir/Dialect/MDExec/HostPairs.h`), which the chooser reads and
`convert-md-exec-to-loops` checks again, failing on an attribute that it
refuses (docs/principles.md, principle 2):

1. the policy `(directed, owner_only)`, without `centers`, `center_set`,
   `ghost_free`, or `images(explicit)`;
2. a kernel each of whose ops has a lane mapping (`getLaneMapping`: the
   elementwise ops of `arith` and `math`; `math.fpowi` with a scalar
   constant exponent; `vector.extract`, `broadcast`, and `from_elements` of one
   dimension; the reads `md.lookup`, `vector.load`, and `memref.load`;
   constants and globals), without regions;
3. a kernel in f32 or f64 whose values are numbers or vectors of one
   dimension;
4. the algebra of the reduced values stated (D301);
5. $W$ a power of two from 1 to 64.

Every loop over pairs of the corpus of `scripts/builder-equivalence`
meets it (the survey in the decision).

$W$ is `width` where it is given. In the deterministic mode it is 8 in f32
and 4 in f64 on every host (the maintainer's ruling on PR #823): a host of
narrower registers holds the lanes in several of them, in the same order,
and a wider one does not widen, so the bits do not depend on the host's
vector width. Otherwise it is the width of the host's registers over the
bits of the kernel's type: 512 bits with `avx512f`, 256 with `avx`, and 128
otherwise, from the machine that compiles the host code
(`compiler::createHostMachine`), so 8 in f32 and 4 in f64 on AVX2.

Whether the lanes are the default is the host's measured policy
(`hostpairs::findPolicy`, keyed by the CPU that LLVM names, #433's host
column). Outside the deterministic mode a host without an entry keeps the
scalar row (the documented conservative default), and the remark of
`explain` says so. The deterministic mode takes the lanes on every host,
measured or not, so that its bits are the same everywhere (the maintainer's
ruling on PR #823); `MDIR_HOST_PAIRS=scalar` still selects the scalar row.
`MDIR_HOST_PAIRS=scalar|lanes|lanes:W` overrides it for comparisons and
tests ([environment.md](environment.md)), and `MDIR_HOST_CPU` compiles the
host code for another CPU, such as `x86-64` (SSE2 alone). The lit suite
pins `scalar`, so that `mdir emit` of a CPU program does not depend on the
host; the tests of the lanes state $W$.
The driver checks the variables before it lowers anything
(`compiler::checkHostEnvironment`): for every program, `MDIR_HOST_CPU`, a
64-bit CPU that LLVM's X86 back end knows, whose width counts each of its
features and every feature they imply; for a program for the CPU,
`MDIR_HOST_PAIRS`, `scalar`, `lanes`, or `lanes:W` with $W$ a power of two
from 1 to 64, which a program for a GPU does not read. Every refusal of the precondition is a remark of
`explain`. The op's verifier refuses `host(lanes(W))` on a loop whose
buffers are on a device, so a GPU program cannot carry it.

### 7.3 The emitter

`kernels::emitPairRowLanes` (`include/mdir/Conversion/HostPairEmitter.h`,
`lib/Conversion/MDExecKernels/HostPairLanes.cpp`), which the host's
`lowerPairFor` calls in place of `emitPairKernel` where the attribute is
set. `emitPairKernel` is not changed, so the device lowering and the scalar
CPU row emit the same code as before.

- *Groups.* A row of $n$ candidates runs in $\lfloor n/W \rfloor$ full
  groups, each read by one `vector.load` of the row of the matrix, and,
  where $n$ is not a multiple of $W$, one tail read by `vector.maskedload`.
  A padding lane takes the row's last candidate, so every lane evaluates
  the kernel at a pair that the scalar row also evaluates; its
  contribution is masked.
- *Layout.* Each value of the kernel is held as its components, one
  `vector<W x T>` each (a `vector<3 x T>` becomes three). A value that every
  lane shares (a constant, a global, the center's position and fields)
  stays one scalar and is splat where a lane op takes it.
- *Gathers.* The positions, the fields of `ins`, `md.lookup`, and the rows
  of a radial table are read one lane at a time and transposed into
  components. `vector.gather` and relaid tables are later strategies, by
  measurement.
- *The kernel.* An elementwise op becomes the same op on the vectors of the
  lanes. `math.fpowi` with a constant exponent becomes `llvm.intr.powi` of
  the vector with the scalar exponent, which LLVM's code generator expands
  by repeated squaring as it expands the scalar one (MLIR's `math.fpowi`
  takes a vector of exponents, which its lowering refuses). `erfc` and
  `log` reach `convert-math-to-libm`, which calls the scalar function for
  each lane.
- *The pair.* The difference of the positions in their type, the minimum
  image and $r^2 = (d_x^2 + d_y^2) + d_z^2$ in the kernel's type, the
  scalar row's order, and the mask
  $(r^2 < r_c^2) \wedge (j \ne i) \wedge (\text{lane in the row})$
  with the scalar row's $r_c^2$ (`createCutoff2`).
- *Order.* Lane $l$ sums the candidates $k \equiv l \pmod W$ in increasing
  $k$, in the type of the scalar row's sum. A sum that the kernel widens
  (the energy and the virial of the mixed mode) is widened in each lane, as
  the device's lanes widen before their butterfly. The lanes are then
  combined by `emitLaneReduce`. The destinations and the global sums
  (D171) follow as in the scalar row. A row's result is a function of its
  list, $W$, and the kernel: it does not depend on the number of threads or
  on the run, and it differs from the scalar row by the rounding of the
  sum's order alone (Section 5.1).

### 7.4 Tests

- `test/Dialect/MDExec/Transforms/choose-host-pairs.mlir`: the widths, the
  policy, every refusal under `explain` (the two-ended form, a domain,
  `images(explicit)`, a power by a field or by a vector, a region, a value
  of two dimensions), the attribute through `md-exec-assign-storage`, and
  the options' bounds.
- `test/Dialect/MDExec/host-pairs-invalid.mlir`: the verifier's widths, the
  lanes on a device, and the kernel types that the lanes would refuse.
- `test/Conversion/MDExecToLoops/host-pair-lanes.mlir`: the groups, the
  tail, its padding and its mask in every sum, the gathers, `powi`, the
  widening, and the halving at $W$ = 4; `host-pair-lanes-w8.mlir`: the
  halving at $W$ = 8 for the force components and the energy;
  `host-pair-lanes-invalid.mlir`: the lowering refuses an attribute that
  fails the precondition.
- `test/Driver/host-pair-lanes-bound.test`: on the dipeptide in water, a
  dense system of ten types with exclusions, `lanes(8)` and `lanes(4)`,
  checked to be on every loop over pairs, against the scalar row at step 0,
  in double and mixed precision, every force component and the potential
  within the bound of the order of a sum (Section 5.1), from a NumPy
  reference of the terms of the rows.
- `test/Driver/host-pair-lanes.test`: `lanes(1)` and the dilute `lanes(8)`
  to the bit, and the deterministic mode across threads, runs, and a host
  of SSE2 alone; `host-pairs-environment.test`: the host's variables, the
  machine of the host code, and the GPU pipeline without the chooser.
- `test/Driver/host-pair-lanes-output-independence.test`,
  `-deterministic-run.test`, `-thermostats.test`: the deterministic
  properties of output independence, of Python against `mdir run` in
  segments, and of checkpoints in both directions, with the lanes.

## 8. Tuning policies (D420)

The device lowering takes every threshold and launch parameter that a
measurement chose from one table for each strategy, after CUB's dispatch
policies. CUB keeps one policy record for each algorithm and architecture
and selects one for the target, and the algorithm reads its parameters
only from that record. The tables are in
`include/mdir/Dialect/MDExec/DevicePolicy.h` and
`lib/Dialect/MDExec/DevicePolicy.cpp`, the host's counterpart beside
`HostPairs.h` (D402).

### 8.1 The tables

| Table | Values | Default entry | Other entries | Measured |
|---|---|---|---|---|
| Pruning in the loop over pairs | `fusedGroups` | 4096 | major version 12: 20,480 | D284, 2026-10-18: TIP3P boxes of 52,686 and 103,158 sites on an RTX 4090; TIP3P boxes, Factor IX, Cellulose, and STMV on an RTX PRO 6000 Blackwell Max-Q at 300 W |
| Scatter-accumulates | `tileMinPoints`, `tileEdge`, `hashLeast`, `hashProbes`, `pairHashLeast` | 500,000, 8, 100,000, 8, 0 | `sm_89` and the class `RTX4090`: `tileMinPoints` 300,000 (D[pme-tile-points-rtx4090], 2026-12-17: JAC, DHFR, TYK2, BACE, and intermediate grids on an RTX 4090); `sm_120` and the class `RTXPRO6000BlackwellMaxQWorkstationEdition`: 600,000 (D[pme-tile-points-rtx6000], 2026-12-18: the same and ApoA1 on an RTX PRO 6000 Blackwell Max-Q) | D282 and D283, 2026-10-18: the Amber suite on an RTX 4090 and an RTX PRO 6000; D291 for the loops over pairs |
| Launches | `blockSize`, `rowLanes`, `stageBlockSize`, `blockMemoryBytes`, the gathering's lanes | 128, 16, 256, 48 KiB, 4 a particle up to order 4 and 8 above | none | Not measured as a choice; the lanes of the gathering in the prototype of #334 (Cellulose, RTX 4090; #411) |
| The SIMT schedule of a list of units | `blockSize`, `rotationLanes`, `columnUnits` | 128, 16, 128 | none | D421, 2026-11-18: the block and rotation are #795's; the units of a column swept over 64 to 256 on #795's six systems on an RTX 4090 (`sm_89`); other architectures take it as a fallback |
| The build of the groups | `columnParticles` | 64 | `sm_89`: 96 | The default is D89's, not measured as a choice; the entry of `sm_89` is D423, 2026-11-18: the particles of a column swept over 64 to 192 on JAC, Factor IX, Cellulose, STMV, and a TIP3P box on an RTX 4090, NPT |

### 8.2 Key, selection, and fallback

The key of an entry is an architecture, a major and a minor version
parsed from the target's name (`sm_120a` is 12 and 0, the minor -1 for
every minor), and a device class, empty for every device of the
architecture. The selection takes an entry of the architecture and the
class, then one of the architecture, then one of its major version, then
the default entry. The RTX 5090 and the RTX PRO 6000 are both `sm_120`;
D284's 20,480 was measured on the PRO 6000, and every `sm_12x` device takes
it, the RTX 5090 included. The class is the model of the device that the
program is compiled for: the NVML name without "NVIDIA" and "GeForce",
letters and digits alone (`RTX4090`), which `getGpuPipelineOptions()`
adds as `device-class=` to the options of `mdir-gpu-lower-to-nvvm` where
NVML gives the architecture (D[pme-tile-points-rtx4090]). Where `MDIR_GPU_ARCH` names
the architecture, or the devices that an index may name differ in model,
or the device is a MIG instance, there is no class. The scatter table's
entry of `sm_89` and `RTX4090` is the one entry with a class; other
devices of `sm_89` take the default entry. A target that names no architecture (PTX for the
default one) takes the default entries.

Each entry names the architectures that its measurement covered: the
default entry of the scatter table `sm_89` and `sm_120`, that of the
pruning table `sm_89`, and the pruning's entry of the major version 12
`sm_120` alone, so that `sm_121` takes its 20,480 groups as a fallback. A
selected entry not measured on the architecture is a fallback
(`pruningFallback` and the others of `DevicePolicy`). The policy follows
the compile options, not the device: with `MDIR_GPU_BINARY=ptx` and no
`MDIR_GPU_ARCH` the options name no architecture, and the default entries
apply. With `explain`,
`md-exec-choose-scatter` adds to a choice that a value of a default entry
made, on another architecture, `(the default of the policy: sm_80 was
not measured)`; without an architecture the remarks are those of before.

### 8.3 How the passes read them

`getPipeline()` takes the architecture from the option `cubin-chip=` of
`mdir-gpu-lower-to-nvvm`, and the class from its option `device-class=`,
which it passes as `device-class` to `md-exec-choose-scatter`. The options
are part of the key of the compile cache, so a program compiled on another
model is compiled again. It passes the architecture as `arch` to
`md-exec-choose-scatter`, `convert-md-exec-to-gpu`, and
`md-exec-lower-stage-bodies`, and it writes the pruning's
`fuse-pruning-groups` as before. An option of these passes that a table
gives defaults to -1, the entry for `arch`; any other value overrides the
entry. `MDIR_FUSED_PRUNE`, `MDIR_PME_SPREAD`, `MDIR_TUPLE_SUMS`, and
`MDIR_PAIR_SUMS` set these options as before, and `MDIR_GPU_ARCH` names the
architecture ([environment.md](environment.md)). The block memory of the
strategies is a parameter of the preconditions of `Scatter.h`. The chooser
and the lowering pass the same entry, so they check the same bound.

Capabilities of the device, such as the subgroup width, are not tuning and
are not in the tables; they come from the target description of #558. The
geometry of one emitter or template, such as the parts of a reduction or
the threads of the tile kernel, stays with it (D420,
Section 6).

### 8.4 Tests

`test/Driver/device-policy.test` prints each table's values and fallback
for `sm_120`, `sm_121a`, `sm_89`, `sm_80`, and no architecture
(`mdir-device-policy-test`), and the pipeline for the same and checks
the pruning's groups and the option `arch`. It also checks the scatter
entries and the fallback remark of the chooser, the entry of the class
`RTX4090` against another class and another architecture, and the
choice of tiles on grids of 343,000 and 157,464 points with and without
the class. `test/Driver/device-class-gpu.test` checks that a device's
class reaches the pipeline and that `MDIR_GPU_ARCH` gives none. The corpus of D406 is
identical to that of the base on `sm_89` and `sm_120` (PR #900).
