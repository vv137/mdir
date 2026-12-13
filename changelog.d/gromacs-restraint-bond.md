### Added

- **GROMACS topologies with bonds of function 10, the restraint potential, are read**: flat between `low` and `up1`, harmonic below and beyond them, linear beyond `up2`, as the term `restraint_bond`, with no exclusions; `[ intermolecular_interactions ]` stays refused, now with a message that points to `[[energy.bond]]` (D[gromacs-restraint-bond], #1074).
