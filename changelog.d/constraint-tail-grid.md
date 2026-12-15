### Changed

- **The groups of constraints across warps run in parallel on a device** (D[constraint-tail-grid]). The second kernel of an integration run takes them in blocks of one warp, a block for every 1024 particles, instead of one block of 128 threads. An input whose hydrogens do not follow their heavy atom, run under TOWERS, lists such groups at every step: TYK2 (48,940 atoms) went from 293.0 to 246.0 µs a step (590 to 702 ns/day, RTX 4090, 2 fs, NVT). JAC lists none and keeps its rate. The deterministic mode gives the same state to the bit.
