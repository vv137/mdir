### Added

- **Every automatic choice is in the manifest** (D[choice-planner-record], #1146): `resolved_choices` gives each choice that the control file leaves open with `requested`, `value`, `source` (`given`, `rule`, `model`, `cached`, or `measured`), and `reason`. New entries are the neighbor structure, the two reaches of the lists (with the status of their cache entry), the rigid units, the parameters of PME (each part with its own source), the strategies of the kernels by site (`pme_spread`, `tuple_sums`, `pair_sums`, `host_pairs`), the FFT path of PME, the pruning in the loop over pairs, and the policies of the device algorithms; the entries that existed gain `source`. No choice and no generated code changes.

### Changed

- **One cache for the measured choices** (D[choice-planner-record]): the skins' choice (D281) and the TOWERS launch (D474) are kept in `choices/` of the compile cache, one JSON entry a key, under its bound and eviction, cleared by `mdir.clear_compile_cache()` (`choice_entries`), and off with `MDIR_COMPILE_CACHE=off`. `MDIR_SKIN_CACHE_DIR` is removed; `MDIR_SKIN_CACHE=off` still turns off the skins alone. Entries of the skins' old directory and `.shape` entries in `gpu/` are not read, so the first long run or TOWERS setup after the update measures again.
