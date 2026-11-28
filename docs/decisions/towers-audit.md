# D[towers-audit]

Recorded at its merge.

**The diagnostics of `rebuild_interval`, `pruned_distance`, and `mdir pin` follow what an explicit TOWERS run uses.** Issue #1060.

TOWERS rebuilds its grid from the current positions at each direct force evaluation and certifies the forces before integration (D428, D430). Its refresh of the neighbor structure ignores the rebuild policy, so a positive `rebuild_interval` has no effect on it. `mdir check` and `mdir run` nevertheless warned that the structures "may miss pairs within the cutoff" and counted late rebuilds. With TOWERS they now warn `rebuild_interval_unused`: the key has no effect and can be removed. The log line and the late-rebuild count at the end, which describe a fixed interval, are left out. The run is unchanged, and the input is not refused (the key never changed a TOWERS run). MATRIX and GROUPS keep the warning of D88.

`pruned_distance` keeps a dual list (D114), which TOWERS does not have. A numeric `pruned_distance` with an explicit `neighbor_structure = "TOWERS"` passed validation, and `mdir check` reported the TOWERS neighbors as "pruned to" that reach. It is now refused with the words used for MATRIX. A refusal rather than a warning: the key asks for a structure that the explicit choice excludes, as with MATRIX, and the report of a pruned reach that no loop used was wrong. A run that gave both differed from one without `pruned_distance` in nothing but that report. `AUTO` never resolves to TOWERS, so the refusal applies to the explicit choice only.

`mdir pin` wrote the TOWERS launch shape and cell height but not `screen`, which `AUTO` resolves per device (MMA from compute capability 7.5, scalar before; D442). A pinned file then let another device choose again, against the contract that every automatic choice can be pinned (#952). The pin now writes the resolved `screen` and refuses a record whose screen is missing or unresolved, as it refuses one without a cell height.

Alternatives: refusing `rebuild_interval` under TOWERS would stop inputs that ran before, for a key without effect; a warning says the same without changing a run.
