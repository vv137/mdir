### Changed

- The primary capacity of a TOWERS cell covers the mean starting population of the occupied cells plus two square roots of it (and at least the largest starting population $m$, a multiple of 8, at least 32), in place of $m$ rounded up to a multiple of 8. The two Trp-cage cells, which start at a multiple of 8, overflowed into the serial chain in 73–85% of evaluations; they now take 224 and 176 slots and overflow in at most 1.5%. TIP3P 10k and JAC keep their capacities (D[towers-pack-occupancy], #1056).
