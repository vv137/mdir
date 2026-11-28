### Fixed

- **TOWERS diagnostics follow what TOWERS uses** (D[towers-audit], #1060). With `neighbor_structure = "TOWERS"`, a positive `rebuild_interval` warns that it has no effect (`rebuild_interval_unused`) instead of warning that pairs may be missed, a numeric `pruned_distance` is refused, and `mdir pin` writes the resolved `screen` of the TOWERS shape.
