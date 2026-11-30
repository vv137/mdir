### Fixed

- Hoist the lazily allocated device cell mirror in `TowersChunk::mirrorMemory()` before the capture `scf.if` when an ordinary barostat TOWERS step-graph chunk has no enclosing `scf.for`, fixing an SSA dominance error during `mdir-towers-step-graph` verification (#1095).
