# D[towers-npt-plain-trial]

Recorded 2026-11-29.

**Time the plain TOWERS force kernel (`towers_force`) in the pressure-coupled setup trial whenever the program has a plain force-only pair region, falling back to `towers_force_virial` only when every step evaluates the fused virial; do not force `nvvm.minctasm > 1` on `towers_force_virial`.** Part 2 of issue #1077.

## 1. Context and what changes

Under pressure coupling with period $I$ (typically $I = 10, 25,$ or $50$), the fused virial kernel (`towers_force_virial`) runs only on the two closing steps of each coupling period (4% of steps at $I = 50$, 8% at $I = 25$), while the plain force kernel (`towers_force`) runs on the remaining $I - 2$ steps (92%–96%). Previously, `prepareTowersSpecialization` always selected the virial-yielding pair region when `control.barostat` was set, so the setup trial:

1. timed `towers_force_virial` and applied the resulting shape to `towers_force`;
2. checked register occupancy against `towers_force_virial` (128–168 registers/thread), rejecting high-throughput shapes such as `threads = 512, blocks_per_sm = 2` that fit `towers_force` cleanly at 64 registers/thread;
3. compiled the heavier fused virial kernel for every trial candidate (~137–157 s cold against ~102 s for `towers_force`).

Changes:

- `tools/mdir/TowersSpecialization.h`, `tools/mdir/TowersSpecialization.cpp`: `prepareTowersSpecialization` prefers a plain force-only `PairForOp` (`op.getReduce().empty()`), falling back to a virial-yielding `PairForOp` under `control.barostat` only when no plain force-only region exists (e.g., coupling interval $\le 2$). It reports whether the timed kernel is the virial kernel via an optional `bool *timedVirial` output.
- `tools/mdir/TowersShape.cpp`: uses `timedVirial` rather than `control.barostat` for `result["force_kernel"]`, `measureTowersTrial`, and `checkRegisters`.
- `lib/Conversion/MDExecKernels/TowersForce.cpp`: omits `nvvm.minctasm` when `fused()` is true (`if (residency > 1 && !fused())`), so `towers_force` keeps the winning launch residency while `towers_force_virial` compiles at its natural register count (without forced spilling when `towers_force` selects `threads = 512, blocks_per_sm = 2`). `separateResidual()` already guarantees that `towers_force_virial` fits in a single block's shared memory for any shape accepted by `towers_force`.

## 2. User-visible design

No control-file keys, defaults, checkpoint formats, or overwrite behaviors change. In the setup log and run manifest, `effective.towers_shape.force_kernel` (already `"towers_force" | "towers_force_virial"` in `docs/run-manifest.schema.json`) now reports `"towers_force"` on pressure-coupled runs that have a plain force-only region and `"towers_force_virial"` only when no plain force-only region exists.
