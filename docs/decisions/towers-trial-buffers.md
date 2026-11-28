# D[towers-trial-buffers]

Recorded at its merge.

**The TOWERS setup trial allocates rebuild buffers from the layout used to
emit its kernels.** Issue #1059.

D453 expanded the raw triclinic geometry to three rows of 18 binary64
values. The trial still allocated three rows of 13 values (312 bytes), so
the kernel could write 120 bytes past the allocation. The trial now uses
`TowersLayout::rawColumns()` for the 432-byte buffer. The same layout
supplies the counts, keys, slots, inverse, stencil, and box dimensions.

`towers-trial-buffers.test` compares the trial allocation sizes against
the emitted rebuild, force, finish, and retry argument types on the CPU.
It covers triclinic and fixed and adaptive rectangular grids with
exclusion pairs. The exclusion index is deferred to the follow-up for
issue #1059.
