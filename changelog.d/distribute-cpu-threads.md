### Changed

- Distributed CPU runs evaluate topology terms and disjoint constraint
  groups in parallel (D[distribute-cpu-threads]).
- MPI particle migration and bonded tuple scheduling use rank-local records.
- Distributed MPI CPU runs reuse bonded tuple schedules by default. Set
  `MDIR_DIST_REUSE_TUPLE_SCHEDULES=0` to restore routing on every call
  (D[distribute-cpu-threads]).

MPI integration carries compact identity intervals between spatial force
evaluations. Neighbor-list exclusion caches use the halo's local endpoints.
