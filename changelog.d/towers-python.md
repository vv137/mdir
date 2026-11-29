### Added

- **TOWERS from Python** is available for periodic mixed-precision GPU simulations. Select `mdir.NeighborStructure.Towers`, optionally pin the launch with `Execution.towers_shape`, and inspect the resolved shape and height in `Program.plan` (D[towers-python], #1071).

### Changed

- **Internal**: TOWERS launch shape selection, pack specialization, and the setup trial moved into the shared compiler library (D[towers-python], #1071).
