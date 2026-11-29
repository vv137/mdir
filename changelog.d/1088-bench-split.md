### Added

- **A standing throughput benchmark**, `scripts/benchmarks/throughput`
  (#1088): one job that has a GPU to itself times JAC, Factor IX,
  Cellulose, STMV, TIP3P 10k, and two Trp-cage systems, NVT and NPT at
  2 fs in mixed precision, under the AUTO choice and under TOWERS where
  `mdir check` accepts it, with interleaved builds, three or more passes,
  the stationary second half, and the device's clocks; it writes a CSV and
  a JSON table with the conditions and the commit of every row.

### Changed

- **`check-mdir` is for correctness only** (#1088): the short runs of the
  whole Amber suite and the ten-step run of Cellulose behind the size rule
  of `step_graph = "AUTO"` moved to the release tier (`-Drelease=1`); the
  default suite keeps a part of the Amber runs and checks the size rule
  with `mdir check`, without a device.
