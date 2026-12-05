### Fixed

- **TOWERS refuses a setup trial without the physical exclusion correction** (#1107). When a program has a loop over the excluded pairs but none in the force evaluation of the timed direct pair region, the setup trial stops with `towers_shape: the physical correction of the excluded set is missing from the force evaluation of the direct pair region ...` instead of timing and checking a force kernel with a zero correction. Programs without such a loop (e.g. `electrostatics = "CUTOFF"`) keep the exact zero correction ([docs/neighbors.md](docs/neighbors.md)).
