### Added

- `lennard_jones_modifier = "POTENTIAL_SWITCH"`: the potential switch of GROMACS (`vdw-modifier = Potential-switch`, or `vdw-type = switch`, with `rvdw-switch` as `switch_distance` and `rvdw` as `cutoff`) for the Lennard-Jones of a topology, the quintic $1 - 10t^3 + 15t^4 - 6t^5$ on $[r_s, r_c]$; the 1-4 pairs and Coulomb are not switched. In Python, `Truncation.PotentialSwitch` (D[lj-potential-switch], #1073).
