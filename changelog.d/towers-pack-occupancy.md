### Changed

- TOWERS cells get headroom above the largest starting population: the capacity is at least $m + \lceil 3\sqrt{m}\,\rceil$ (a multiple of 8, at least 32) in place of $m$ rounded up to a multiple of 8, so that cell populations rarely exceed it and take the serial overflow chain (D[towers-pack-occupancy], #1056).
