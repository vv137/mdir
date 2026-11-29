### Changed

- **Short runs on the groups take an outer skin of 4 Å.** Where `neighbor_structure = "AUTO"` chose the groups, the reaches are `"AUTO"`, and the run is too short to search the skins and has no cached choice, the outer reach is the cutoff + 4 Å instead of + 3 Å. The source is `rule` in the log and the manifest; `MDIR_SKIN_SEARCH=never` keeps the previous default (D[short-run-skins], #1082).
