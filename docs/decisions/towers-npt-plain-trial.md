# D[towers-npt-plain-trial]

Recorded 2026-11-29.

**Time the plain TOWERS force kernel (`towers_force`) in the pressure-coupled setup trial whenever the program has a plain force-only pair region, falling back to `towers_force_virial` only when every step evaluates the fused virial; do not force `nvvm.minctasm > 1` on `towers_force_virial`.** Part 2 of issue #1077.

## 1. Context and what changes

Under pressure coupling with period $I$ (typically $I = 10, 25,$ or $50$), the fused virial kernel (`towers_force_virial`) runs only on the two closing steps of each coupling period (4% of steps at $I = 50$, 8% at $I = 25$), while the plain force kernel (`towers_force`) runs on the remaining $I - 2$ steps (92%–96%). Previously, `prepareTowersSpecialization` always selected the virial-yielding pair region when `control.barostat` was set, so the setup trial:

1. timed `towers_force_virial` and applied the resulting shape to `towers_force`;
2. checked register occupancy against `towers_force_virial` (128–168 registers/thread), rejecting high-throughput shapes such as `threads = 512, blocks_per_sm = 2` (or `threads = 256, blocks_per_sm = 2` on JAC) that fit `towers_force` cleanly at 64–80 registers/thread;
3. compiled the heavier fused virial kernel for every trial candidate (96–189 s cold against 76–124 s for `towers_force`).

Changes:

- `lib/Compiler/TowersSpecialization.h`, `lib/Compiler/TowersSpecialization.cpp`: `prepareTowersSpecialization` prefers a plain force-only `PairForOp` (`op.getReduce().empty()`), falling back to a virial-yielding `PairForOp` under `control.barostat` only when no plain force-only region exists (e.g., coupling interval $\le 2$). It reports whether the timed kernel is the virial kernel via an optional `bool *timedVirial` output.
- `lib/Compiler/TowersShape.cpp`: uses `timedVirial` rather than `control.barostat` for `result["force_kernel"]`, `measureTowersTrial`, and `checkRegisters`.
- `lib/Conversion/MDExecKernels/TowersForce.cpp`: omits `nvvm.minctasm` when `fused()` is true (`if (residency > 1 && !fused())`), so `towers_force` keeps the winning launch residency while `towers_force_virial` compiles at its natural register count (without forced spilling when `towers_force` selects `threads = 512, blocks_per_sm = 2`). `separateResidual()` already guarantees that `towers_force_virial` fits in a single block's shared memory for any shape accepted by `towers_force`.

## 2. User-visible design

No control-file keys, defaults, checkpoint formats, or overwrite behaviors change. In the setup log and run manifest, `effective.towers_shape.force_kernel` (already `"towers_force" | "towers_force_virial"` in `docs/run-manifest.schema.json`) now reports `"towers_force"` on pressure-coupled runs that have a plain force-only region and `"towers_force_virial"` only when no plain force-only region exists.

## 3. Validation

1. **Targeted GPU tests:** `test/Driver/towers-selector-gpu.test` verifies both `force_kernel == "towers_force"` on default NPT (`interval = 10`) and `force_kernel == "towers_force_virial"` on `interval = 2` NPT (no plain force-only region); `test/Driver/towers-virial-exclusions-gpu.test`, `test/Driver/towers-pressure-restart-gpu.test`, and `test/Driver/towers-shape-gpu.test` pass.
2. **Direct virial and potential energy parity across changed NPT launch shapes (RTX 4090, `mixed`, step 0):**
   Comparing `main` (`a8c6b38c5`, `towers_force_virial` trial) against this branch (`towers_force` trial, `towers_force_virial` compiled without `nvvm.minctasm > 1`):

| System | Launch change (`main` $\to$ branch) | Quantity | `main` | Branch | Rel. diff | Tolerance |
|---|---|---|---:|---:|---:|---:|
| JAC NPT (23,558 atoms) | `threads=128` $\to$ `256`, `blocks_per_sm=2` | Potential energy (kcal/mol) | $-72300.837600$ | $-72300.837600$ | $0.00 \times 10^{0}$ | $10^{-6}$ |
| | | Total virial (kcal/mol) | $-19272.679500$ | $-19272.679300$ | $1.04 \times 10^{-8}$ | $10^{-6}$ |
| | | Diagonal virial (max component rel.) | — | — | $6.58 \times 10^{-10}$ | $10^{-6}$ |
| Factor IX NPT (90,906 atoms) | `threads=256` $\to$ `512`, `blocks_per_sm=2` | Potential energy (kcal/mol) | $-288844.483500$ | $-288844.483500$ | $0.00 \times 10^{0}$ | $10^{-6}$ |
| | | Total virial (kcal/mol) | $-68520.141100$ | $-68520.140800$ | $4.38 \times 10^{-9}$ | $10^{-6}$ |
| | | Diagonal virial (max component rel.) | — | — | $3.59 \times 10^{-10}$ | $10^{-6}$ |

3. **CPU and `double` modes:** unchanged (TOWERS runs on GPU in `mixed` precision only).

## 4. Timing

RTX 4090 (idle device), mixed precision, 2 fs, `step_graph = "SPANS"`, `main` (`a8c6b38c5`, including D465) vs this branch, four interleaved repeats per arm in ABBA order (20,000 steps on Hexagonal 34,779 and JAC, 10,000 steps on Factor IX; steady-state second-half rate). Cold setup trial times were measured from fresh empty compile caches.

| System (NPT, TOWERS AUTO) | `main` shape & regs | Branch shape & regs | `main` (ns/day) | Branch (ns/day) | Paired change | Cold trial (`main` $\to$ branch) |
|---|---|---|---:|---:|---:|---:|
| Hexagonal 34,779 (60°, 12 Å PME, $I=25$) | `th=256, blk=2` (128 regs) | `th=512, blk=2` (64 regs) | 759.5 ± 1.7 | **785.5 ± 2.7** | **+3.42% ± 0.22%** (−7.8 µs/step) | 188.7 s $\to$ **124.0 s** (−34%) |
| JAC NPT (23,558 atoms, 8 Å PME, $I=25$) | `th=128, blk=2` (157 regs) | `th=256, blk=2` (80 regs) | 1519.9 ± 4.2 | **1647.6 ± 3.7** | **+8.40% ± 0.20%** (−8.8 µs/step) | 96.0 s $\to$ **76.5 s** (−20%) |
| Factor IX NPT (90,906 atoms, 8 Å PME) | `th=256, blk=2` (128 regs) | `th=512, blk=2` (64 regs) | 612.4 ± 1.7 | **664.6 ± 1.5** | **+8.54% ± 0.28%** (−22.3 µs/step) | 100.2 s $\to$ **80.2 s** (−20%) |

1. [measured] On the 34,779-atom 60° hexagonal cell, TOWERS NPT reaches 785.5 ns/day against 821.8 ± 0.7 ns/day for TOWERS NVT on the same device (0.956× of NVT, up from 0.739× before D465 and 0.924× after D465 alone).
2. [measured] On the Amber suite NPT systems, timing `towers_force` raises JAC NPT by +8.40% (1519.9 $\to$ 1647.6 ns/day) and Factor IX NPT by +8.54% (612.4 $\to$ 664.6 ns/day).
3. [measured] Cold NPT setup trial time drops by 20%–34% across all three systems because the trial compiles the lighter `towers_force` kernel rather than `towers_force_virial`.
