# D[towers-trial-buffers]

Recorded at its merge.

**The TOWERS setup trial allocates rebuild buffers from the layout used to
emit its kernels.** Issue #1059.

D453 expanded the raw triclinic geometry to three rows of 18 binary64
values. The trial still allocated three rows of 13 values (312 bytes), so
the kernel could write 120 bytes past the allocation. The trial now uses
`TowersLayout::rawColumns()` for the 432-byte buffer. The same layout
supplies the counts, keys, slots, inverse, stencil, and box dimensions.

The trial and the moving dispatch use the same two-column exclusion index
after D457. For each ordered pair $(i,j)$ with $i < j$, row $i$ sets
bit $j-i-1$ when the gap is 1 through 32 and tracks the maximum $j$ at
any gap.
The trial's prior fill produces the same two words as dispatch for every
valid exclusion list. Its fixed two-word stride was incompatible with
D455's four-column layout until D457 restored two columns. The trial now
uses the shared column definitions for allocation and host initialization.
It also uses the shared virial limb count to allocate and clear the
nine-component pressure accumulator used by the force and finish kernels.

`towers-trial-buffers.test` compares the trial allocation sizes against
the emitted rebuild, force, finish, and retry argument types on the CPU.
It covers triclinic and fixed and adaptive rectangular grids with
exclusion pairs and includes the exclusion index and pressure virial
arguments in the size comparisons.
