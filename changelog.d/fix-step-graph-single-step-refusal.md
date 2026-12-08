### Fixed

- `Control::stepGraphRefusal()` now refuses `step_graph = "GRAPH"` up front (and resolves `step_graph = "AUTO"` to `"SPANS"` by rule) whenever a schedule has fewer than two ordinary steps between coupling boundaries—such as NVT or exact-work NPT with `interval = 2`, or Trotter-work NPT with `interval <= 3`—instead of failing during MLIR lowering after canonicalization inlines a single-trip ordinary step loop (#1104).
