### Added

- `[energy] coulomb_cutoff` (and `System.coulomb_cutoff` in Python) cuts the real-space Coulomb sum of particle mesh Ewald below the Lennard-Jones `cutoff`, with $\beta$ from `[pme] tolerance` at it; on TOWERS the screen then skips the pairs beyond it that share no Lennard-Jones. Without the key, or with it equal to `cutoff`, a run is unchanged to the bit (D[coulomb-cutoff], #1170).
