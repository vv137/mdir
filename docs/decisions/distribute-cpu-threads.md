# D[distribute-cpu-threads]

Recorded at its merge.

CPU domain kernels visit the rank's local topology tuples in stable domain
order. Each tuple retains its original index for parameter lookup. Fixed
chunks of a domain's tuples compute independent energy subtotals, combined
in chunk order. Parallel force kernels stage the member forces and gather each
destination's contributions in topology and member order. A serial force kernel adds directly to each member row in that same order,
skipping the temporary member-force buffer and both incidence passes.
Constraint groups
write disjoint rows and combine their convergence flags with bitwise OR.

A snapshot used to distribute a field copies the particle identities of the
local domains. A tuple parameter snapshot uses the same local tuple order
as its kernel. MPI partitioning reads an identity interval and a disjoint
interval of each constraint relation. The initial registration routes
group assignments to identity intervals and then to spatial owners.

A migrating group carries its center, members and original topology index.
Each rank merges incoming records with survivors in domain and identity
order. Each new row refers to an old local field slot or a peer receive
slot. Fields use the same permutation. Halo discovery distributes sites
whose periodic images can enter the receiver's boxes. Receivers assign
ghost rows in identity and image order, then send their requested source
rows to the exporters. Cell bounds, domain counts and reporting summaries
remain collective.

The MPI driver evaluates disjoint intervals of bonded topology. A temporary
directory partitions current site coordinates by identity. A topology
interval requests its own member sites, computes the interaction midpoint
and routes the tuple and its image shifts to the midpoint owner. Parameter
lookup uses the original tuple index. Constraints instead enumerate group
centers on their spatial owners. When the native integrator requests a
complete field, identity intervals assemble consecutive output ranges.

The halo plan stores the peer stream offset of each crossing row.
Packing and forward delivery write disjoint rows. The transpose groups
the existing stream by destination, preserving its order within each
owned row for both floating-point and checked wide sums.

Within a Verlet list, identities and exclusions determine the static
candidate rows. The midpoint test still uses the current coordinates on
each evaluation, since a midpoint can cross a domain face before the list
is rebuilt. Deterministic execution retains the original list order.

An epoch remains valid only if the maximum squared displacement stays
within the existing skin bound. Independent particle checks reduce by
maximum. Sorted exclusion keys live across serial steps while their
topology relation is invariant. A permutation establishes a new relation
and a new sorted table.

The mesh uses independent particle blocks to mark occupied planes and bin
fixed-point charges. A plane visits the bins in particle order. Overlap
packets have prescribed offsets for their periodic intersections. Fourier
lines have private work buffers and reuse pocketfft plans of the same
dimensions. Spectrum planes form separate energy and virial subtotals,
which the rank combines in increasing plane order.

Migration initializes owner and constraint metadata by contiguous blocks
within the same parallel region that assigns the new owners. Each worker
first writes the output pages of its block. Redistribution and particle
maps assign independent domain rows to workers, including the kick and
drift maps. Each domain builds its own tuple-force incidence lists in
topology order. The rank compacts their destination offsets in domain order.
For a two-member tuple the owner midpoint uses the minimum-image distance
from the lower identity, which also determines both periodic images.
A transpose gather writes each active destination component
once after summing its incident ghost entries in stream order.

Ranks gather ownership changes as one packed stream in rank order when
MPI counts and offsets fit. A second gather shares the new domain row
counts. Each packed observable exchanges all domain partials in a single
collective and adds them in domain order. One-rank halo transfers use the local copy and transpose kernels
directly. Mesh ranks begin the charge exchange before processing the
subgrid intersections they own.

With MPI transport and no explicit particle grid, the driver uses the
communicator size as the particle-domain count and logs the choice.
The launcher determines process placement. For threaded PME the launch
recommendation is one rank per NUMA node, with its OpenMP threads bound
within the node. An explicit domain count or factor grid overrides the
particle grid independently of the mesh pencil count.

For distributed PME, each domain uses one OpenMP team to find its charge
footprint and another to bin particles and spread charge. A single worker
scans the block counts in order. Each output plane has one writer. Both
teams use a particle-row threshold of 512. Mesh overlap transfers execute
serially below 128 intersecting rows.

Particle halos pack one contiguous stream per nonempty peer and field
direction using row offsets assigned when the epoch first uses the
schedule. Each rank posts receives and sends before copying local ghosts.
For a force transpose, it sums destinations with only local contributions
during transfer and completes the other destinations after the wait. Each
destination retains the original order of its contributions.
For comparison, `MDIR_DIST_HALO_OVERLAP=0` waits immediately after
posting the same peer streams, then visits the same two sets of rows.

The MPI lowering packs consecutive forward copies of the same halo into
one peer message. An intervening distribution can produce the next field.
A consumer or a new halo ends the batch. The packet holds the components
of each field in program order at each scheduled row.
Return packets can span independent tuple-force producers until a result
is first read. Every component still gathers the original stream for its
owned row, including checked wide-word additions in deterministic mode.


Layout and halo handles own their row-count and identity arrays. Lowered
epochs borrow views of these arrays for the lifetime of the handles.
A migrated layout can share frozen constraint membership until a caller
adds a group. Each rank materializes image translations only for its own
ghost rows. With one local domain, surviving identities are already in
order, so the rank sorts only incoming identities and merges the two runs.

The midpoint matrix stores three candidate classes in original neighbor
order. A componentwise coordinate interval extends half the list skin
around each owned or unshifted ghost coordinate. Applying interval
endpoints to the actual midpoint arithmetic bounds its cell. A pair whose
interval misses the domain is dropped. A pair wholly inside is tagged for
direct inclusion. Other candidates retain the per-step midpoint test.
Leaving any coordinate interval refreshes the classification, as does a
list rebuild or an exclusion change.

The midpoint pair kernel assigns runs of eight consecutive rows from each
of sixteen bands in turn. A static worker interval then visits both the
heavily populated owned centers and the shorter ghost rows. The final
incomplete cycle uses the original row order.

The CPU PME driver reports the communicator size and the number of ranks
sharing the reporting node, including runs with an explicit particle grid.
It recommends binding a rank to each NUMA domain and placing its threads
on cores with close affinity. At the same particle-domain count, the
one-node JAC step measured 38.72 ms with one rank per NUMA domain,
59.87 ms with two ranks, and 72.37 ms with one rank. The corresponding
Factor IX measurements were 127.07, 196.50, and 235.56 ms at 2 fs.

For eight equal row slices, interleaving reduced the peak selected-neighbor
count relative to an equal share from 3.16 to 1.17 in JAC, from 2.40 to
1.12 in Factor IX, and from 1.74 to 1.05 in Cellulose. The comparison sums
the peak and ideal counts separately over the same domain evaluations.

A tuple relation retains its member-to-directory plan while its SSA input
is invariant. Remote identities are sorted and requested once per peer.
On each geometry evaluation the peer returns one site per requested identity.
Workers read the requested sites through their planned slots and resolve
the received midpoint records into disjoint tuple rows. Parameter and force order are preserved.
When a rank has more tuples than domains, it resolves each domain's
destination rank once and reuses the mapping to count and pack records.

In a floating midpoint pair loop, neighbors whose midpoint ownership is
stable over the Verlet bounds form a prefix of each row. The prefix uses
a smaller Verlet skin, one quarter of the list skin. A position check
refreshes it before either endpoint can move more than half that smaller
skin. Neighbors with ambiguous midpoint ownership are tested each
evaluation. The filter selects the owned row or explicit image once
for a candidate and checks the three axes in their original order.
The force kernel applies its physical cutoff to every
retained pair. Both radial tests include the binary32 roundoff guard.
Deterministic execution preserves the original row and lane order.

The scalar-loop runtime change reduced the filter clock per call from
16.8 to 13.6 ms for Cellulose and from 35.6 to 26.9 ms for STMV. Whole-step
times fell from 101.74 to 98.84 ms for Cellulose mixed, from 130.92 to
127.37 ms for Cellulose double, and from 217.86 to 207.45 ms for STMV
mixed.

Inside an MPI native integration loop, the particle state uses a separate
particle set for the rank's contiguous interval of identities. Kicks, drifts,
constraint updates, and their loop-carried copies use that extent. The layout
routes spatially owned values to interval owners for collection. Distribution
reads the same schedule in reverse. Group registration requests coordinates
for its disjoint interval of constraint tuples. Scalar reporting combines the
interval sums. Deterministic sums retain their wide integer representation
until all intervals have contributed. A complete-field consumer at an output
boundary materializes particle-set order.

Each rank reads an interval of exclusion tuples. It sends each unordered pair
to the directory rank of the smaller identity. Directory ranks own consecutive
identity intervals. A new halo requests sorted owned and ghost identities.
The replies concatenate in key order. A returned pair whose second endpoint
is absent cannot match any local candidate. An immutable relation version identifies this projection to the
candidate matrix.

The midpoint candidate builder bins the explicit owned and ghost image
coordinates in Cartesian cells. Each center visits intersecting bins and
rejects identities below its own before testing distance. The final midpoint
test still chooses the owner of the pair. Constraint projections retain the
group ownership layout across a fixed-cell integration segment. Each solve
wraps current coordinates on that layout, so updated positions do not require
a fresh ownership exchange between projections.

A group layout retains the stable topology order, parameter indices, and
owned member rows for each disjoint constraint relation. Every projection
holds a reference while it uses this schedule. On a single MPI rank the
native and spatial permutations copy directly between row views, including
integer conversion or position wrapping when required.

The checkpoint execution fingerprint retains the configured
`[execution] threads` value by maintainer decision. Changing the configured
count changes that fingerprint and its dependent checksum. The physical
checkpoint datasets remain bitwise equal across team sizes.

At a fixed configuration, the energy, force, and virial kernels can use
the same read-only local tuple schedule. The lowering reuses a table only
within its defining block, for the same relation, halo, and position
field. Constraint row numbers refer to the group layout and require no
position-field match. Each kernel still reads its own current geometry.

An MPI tuple packet identifies the input tuple and its midpoint domain.
Each owned member needs only its nonnegative row. A ghost in one of
the neighboring periodic images uses a negative base-three encoding of
its three translations. The receiver reads the particle identity from
the immutable input tuple and resolves the image to its local ghost row.
If any sender needs a larger translation, all ranks use the full
identity and three signed translations for that exchange. Complemented
destination counts communicate this choice in the existing count exchange.

Midpoint selection uses the exact binary64 coordinate thresholds for
entering and leaving each domain along each axis. Bisection over ordered
binary64 numerators evaluates the original division, wrapping and cell
index at each probe. The resulting half-open interval serves both the
Verlet membership bounds and the individual tests of ambiguous pairs.

Reporting consumers in a block share the complete view of each distinct
native field. Several constraint relations can therefore read the same
positions, velocities, or forces after a single interval collection per
field. A new field value or a different execution block has its own view.

Each reported native particle sum gathers one value per rank for each
observable component in a single collective. The fold still visits
ranks in communicator order, including the checked wide-word addition
for a deterministic observable.

The driver distributes an immutable field without a periodic image once
per field and layout within a block. When both operands are invariant
over an enclosing step loop, their owned rows are available before
that loop. Distributions of evolving fields still follow their inputs.

Disjoint constraint sets read the same uncorrected particle field at
their own members. The distributed driver applies D83 while the native
tuple operations still carry the union proof. This lets multiple group
projections read a single distributed copy of the input.

Mixed PME spread multiplies the rounded charge weights along the second
and third stencil axes in binary32. Mixed interpolation uses binary32
products of inverse grid points, weights, and derivatives. The rounded
product enters the component sum in stencil order. The final reciprocal
force still uses the original charge and box scale.

Floating constraint observations can reuse a preceding disjoint tuple
projection for the same relation and block when the observation reads
only gathered fields. Each group is evaluated on its owner and the
domain subtotals are combined in domain order. An observation that
uses an internal coordinate keeps its own geometry.

In floating-point execution, a constraint correction can be added on
its group layout when the incoming particle field already has an
unwrapped view in those owned rows. Consecutive corrections add in
the original order. Native consumers collect the sum at the point
where they need it. An imaged position view cannot supply the
unwrapped operand.

A rank can derive wrapped positions from an unwrapped owned field on
the same layout. If a native position field needs both forms in a
block, one distribution supplies the unwrapped rows. Wrapping writes
a separate buffer before the trajectory epoch aligns its periodic
images. The reciprocal mesh and unwrapped constraint consumers keep
the original coordinates.

The tuple geometry plan stores a slot per member. During midpoint
assignment, each worker reads coordinates, domain, and row directly
from the local directory or the unique replies for its peer requests.
Only the members of the current tuple need temporary geometry. Repeated
members of the same site share its reply across tuples.

When a floating field returns from identity order to the same owned
layout without an image change, the original owned field supplies that
consumer. A remaining native consumer still triggers a collection.
Fixed-point sums retain their explicit field materialization.

In mixed precision the owned spatial transport delivers binary64 charge
values. When every use of its isolated scalar copy is a pair input, the
copy rounds each value once to binary32. The pair kernel reads binary32
charges directly. A scalar with a native consumer keeps its assigned
precision. Explicit midpoint images still form displacements in binary64
before the force calculation rounds them.

For a Verlet interval, the exact midpoint numerator is half the sum of
the two coordinates and the rounded relative image shift. Its extrema
occur at the respective lower and upper coordinate bounds. A binary64
error margin covers both endpoint evaluation and the subtraction sequence
used by the pair kernel. A near-face or extreme-scale result falls back
to the current-coordinate ownership check. This proves stable ownership
for more pairs while preserving force coverage at a rounded face.

Immutable bonded relations in the same loop block share remote site
requests when their rows use the same coordinate snapshot. The first
schedule gathers the union of remote particle identities. Each relation
maps its members into the reply in its original tuple order. The next
snapshot refreshes the coordinates even if the allocator reused an
address. Loop-local relations use a plan with their own lifetime.

A midpoint rebuild records the largest actual raw row. Both filtered
matrices need at most that many entries per row. A later rebuild can
grow them before generating new candidates. The general neighbor builder
continues to supply its allocated width when it has no measured maximum.

A retained partition used only for disjoint constraint groups and owned
fields assigns each group to the native identity interval of its first
member when each rank has one domain. Ungrouped atoms keep their native
owner. A physical halo, migration or other spatial use requires spatial
ownership. The original identity carries every solved field back to its
caller, including members crossing an identity interval boundary.

When each rank owns one spatial domain and the real PME pencil grid
subdivides the physical x and y grid, assign each column of physical z
ranks the real pencils inside its x/y tile. Apply the same rank
permutation to all three FFT layouts. Partly occupied or incompatible
pencil grids keep their original assignment.

The mixed gather computes the independent derivative products along the
contiguous stencil axis as SIMD lanes. At a periodic boundary, the
potential values come from the tail and head of the same mesh row.
Each component adds the rounded products in stencil order in a binary32
accumulator. The previous fold widened each operand and rounded the sum
back to binary32 after each addition. The current fold widens the three
finished components once for the force calculation.

The mixed Gaussian spectrum forms each axis factor once per local mode
index and combines the rounded factors in binary32. The complex
influence multiplication also uses binary32 inputs. Mode powers,
virial terms, and the ordered plane sums keep their existing precision.
The prolate radial factor still depends on the full wave vector.

Distributed tuple kernels reuse the raw displacement when every component
lies within a quarter of its positive periodic edge. This bound ensures
that the rounded fractional displacement plus one half has floor zero.
The full minimum-image calculation handles other displacements, including
ones near a half-cell face.

The midpoint neighbor filter batches the distance checks for stable-owner
neighbors and compacts their indices in row order. The Verlet coverage
check batches contiguous coordinate differences while keeping the
three-component sum order. Compact tuple packets recover remote member
identities from the topology row and column strides.
With these changes, STMV mixed step time fell from 229.08 to 216.05 ms.
The ratio to the ordinary run fell from 2.08 to 1.96.

With `MDIR_DIST_FILTER_COUNTS=1` on every rank, the run log reports midpoint
filter calls, candidate rebuilds, prune refreshes (including those triggered
by a rebuild), and stable and uncertain candidates tested, summed across
MPI ranks at the end of the run. Each call covers one domain matrix, and
reuse of a cached stable selection adds no stable candidate tests.

The 96-step mixed-precision Cellulose run (2 fs, 2 Å pair-list skin, four
MPI ranks, 16 domains) logged 1,584 filter calls, 256 candidate rebuilds,
832 prune refreshes, and $4.13 \times 10^9$ stable and $1.66 \times 10^9$
uncertain candidate tests. Excluding the 256 rebuilds, about 43% of calls
refreshed the prune cache. `MDIR_DIST_PRUNE_INNER_SKIN` lets the runtime vary
the fraction of pair-list skin used for the stable prefix. With the setting enabled,
the sum of the two largest displacements bounds the approach of every
pair by the triangle inequality. Endpoints occupy distinct explicit rows,
so equal displacements of periodic images count separately. The runtime
rounds the displacement bound conservatively. A wider buffer can reduce
refreshes while increasing the work in the pair loop.

The same run tested about 1.05 million uncertain candidates per domain
on every call and about 3.8 million stable candidates per non-rebuild
refresh. In the distributed timing run, the non-rebuild filter cost about
7.7 ms per step out of 93.6 ms per distributed step, compared with
55.7 ms per ordinary step. With `MDIR_DIST_MIDPOINT_RECLASSIFY=1` on every
rank, each buffered refresh reclassifies the uncertain candidates using
half the inner skin as the midpoint motion bound under either refresh
rule. Midpoints proved outside cannot enter before the next refresh.
Midpoints proved inside join the cached prefix if they pass the buffered
distance test, since the pair can close by at most one inner skin before
the next refresh. The other candidates keep their per-call midpoint and
distance checks, and the pair kernel applies its cutoff to the entire
selection. This preserves the set of active pairs at the same coordinates.
Pair order and floating-point summation can change.

The following mixed-precision timings use bonded schedule reuse as the
baseline. The distributed runs used one EPYC 7543 node with 16 MPI ranks,
four threads per rank, and 16 domains. Times are means in ms/step, with
both repeats in parentheses.

| Filter settings with reuse | Cellulose mixed | STMV mixed |
|---|---:|---:|
| Default | 89.52 (89.20, 89.84) | 202.14 (198.67, 205.61) |
| Inner skin fraction 0.5 | 91.58 (90.71, 92.45) | 197.50 (197.31, 197.70) |
| Reclassification | 103.96 (91.96, 115.96) | 194.56 (194.39, 194.72) |
| Both | 91.18 (89.70, 92.66) | 198.94 (198.42, 199.46) |

One Cellulose mixed repeat with reclassification was slow. For Cellulose
double, combining both settings took 127.40 ms/step (126.34, 128.46),
compared with 123.55 ms/step with reuse alone.

An inner skin fraction of 0.5 roughly halved prune refreshes, from 832
to 448 for Cellulose and from 1,632 to 849 for STMV. Stable candidate
tests fell from $4.13 \times 10^9$ to $2.22 \times 10^9$ and from
$2.10 \times 10^{10}$ to $1.09 \times 10^{10}$, respectively. The filter
clock per call fell from 13.8 to 12.5 ms for Cellulose and from 26.7 to
23.3 ms for STMV. Reclassification cut uncertain candidate tests by
about 36%, from $1.66 \times 10^9$ to $1.07 \times 10^9$ for Cellulose
and from $6.07 \times 10^9$ to $3.90 \times 10^9$ for STMV. Its filter
clock per call rose from 13.8 to 14.1–14.4 ms for Cellulose and from
26.7 to 27.7 ms for STMV. Neither setting lowered step time for both
mixed-precision systems beyond the repeat ranges with reuse alone, so
`MDIR_DIST_PRUNE_INNER_SKIN=0.5` and `MDIR_DIST_MIDPOINT_RECLASSIFY=1`
remain opt-in.

By default, the MPI runtime retains the last bonded schedule for each
registered immutable relation. Reuse requires an unchanged member view
and unchanged halo, owned-row, and directory ownership generations on
every rank. The kernels
read the current coordinates at the retained rows and apply the minimum
image. Reuse changes which domain evaluates a tuple, so image arithmetic
and summation can differ by rounding in floating-point modes. The first
collective schedule miss populates the topology coordinate directory for
the force evaluation. If every schedule is reused, the directory exchange
is skipped. Unset and `1` enable reuse on a rank.
`MDIR_DIST_REUSE_TUPLE_SCHEDULES=0` on any rank restores routing on
every call and eager directory population for all ranks. Any other
value aborts MPI startup.

The fixed-point driver also passes this directory and can register the same
tuple plans. Its force evaluations bypass the MATRIX trajectory cache
and rebuild the owned rows and halo. Each new halo generation misses
the reuse check.
Retaining a route could change image rounding before fixed-point
quantization and change a contribution word. The log reports reused and
routed bonded schedules summed across ranks at the end of a run with
reuse enabled.

In the eight-step, two-rank alanine run with eight domains, reuse occurred
on 36 of 61 calls per rank in both double and mixed floating-point
precision. The energy files were byte-identical to the routing runs, the
checkpoint positions were identical, and velocities differed by at most
one ulp ($5 \times 10^{-16}$). With `deterministic=true`, reuse occurred on
0 of 61 calls per rank in both precisions. The energy files and all 28
checkpoint objects were bitwise identical to the routing runs. In the
96-step, four-rank Cellulose run with 16 domains in mixed floating-point
precision, reuse occurred on 360 of 491 calls per rank. The relative
conserved-energy drift was $1.720 \times 10^{-5}$ in both runs, and the
final total energies differed by $10^{-9}$ relative.

The default was chosen from two interleaved repeats per setting on one
EPYC 7543 node. Distributed runs used 16 MPI ranks with four threads per
rank and 16 domains. The ordinary reference used one rank with 64
threads. The reuse measurements include deferred directory population.
Times are means in ms/step, with both distributed repeats in parentheses.

| System and precision | Routing | Reuse | Ordinary | Distributed / ordinary, routing to reuse |
|---|---:|---:|---:|---:|
| Cellulose mixed | 95.57 (95.28, 95.86) | 89.52 (89.20, 89.84) | 55.55 | 1.720 to 1.611 |
| STMV mixed | 216.25 (215.37, 217.12) | 202.14 (198.67, 205.61) | 111.94 | 1.932 to 1.806 |
| Cellulose double | 126.52 (125.45, 127.58) | 123.55 (121.63, 125.48) | 153.57 | 0.824 to 0.805 |

The Cellulose double repeat ranges touch. Over steps 49–96, the
mixed-precision bonded schedule clock per rank fell from 0.52 to 0.29 s
for Cellulose and from 1.10 to 0.65 s for STMV. Summed across ranks,
Cellulose reused 5,760 schedules and routed 2,096. STMV reused 11,440
and routed 4,096.

The filter rebuild reads identities from a contiguous array in owned
then ghost row order. The 72-byte `MidpointBounds` stores the lower
and upper coordinates and image shifts. The filter reads each center's
image separately and skips the scan for centers with an empty exclusion
range.
The candidate rows, stable counts, and index encodings remain bitwise
identical. Rebuild time per call fell from 47.1 to 43.7 ms for Cellulose
mixed, from 47.0 to 43.7 ms for Cellulose double, and from 104.9 to
99.0 ms for STMV mixed. Calls without rebuilds stayed at 7.8 ms for
Cellulose and 15.5 ms for STMV.

Fixed-point pair image staging was dropped after mixed-precision step
times went from 101.23 to 101.35 ms for Cellulose and from 215.37 to
214.27 ms for STMV.
