### Fixed

- `mdir check` no longer refuses `AUTO` and partially pinned `towers_shape` inputs when the provisional `blocks_per_sm = 2` launch misses compiled occupancy while another candidate in `launch_candidates` fits (#1078).
