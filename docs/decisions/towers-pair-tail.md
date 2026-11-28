# D[towers-pair-tail]

Recorded 2026-11-29.

**On the certified GPU path of the TOWERS force loop, a central pair region converts its force with one radial factor and one range screen. The loop selects the factor, not the three components, for a rejected candidate. On the moving dispatch it multiplies the factor by the power-of-two word scale before the displacement. One sum of squares screens the three scaled components; the six endpoint comparisons decide only when the screen fails. Force words and failure votes are those of main.** Issue #954 (force-only kernels: shared subexpressions after differentiation), after D430.

## 1. The account of the pair loop

Performance counters were not available to the jobs (Nsight Compute), so the account rests on the SASS and resource usage of the production kernels, on Nsight Systems kernel times, and on the ablations that keep the certificate valid. The numbers of this section were taken on main at 7c4780269 (RTX 4090).

- **JAC** (trial winner: 256 threads, panel and stripe 192): 80 registers, since the kernel is compiled for three resident blocks; 20.5 KB static and 4.6 KB dynamic shared memory; no local memory.
- **Trp-cage ff19SB+OPC** (512 threads, one block per SM): 128 registers, 47.6 KB static shared memory, no local memory. Shapes with more resident warps were slower on that input: 256 threads at two blocks took 163 µs and 512 threads at two blocks 187 µs (64 registers with stack spills) against 94 µs.
- **The candidate loop of JAC** has 145 SASS instructions on its static path:
  - 12 shared atomics: 3 at the source endpoint, 3 when the target changes, and 6 on the coarse quotient;
  - 6 shared loads and 1 global load of the radial cubic;
  - 1 reciprocal;
  - the conversion tail: 6 comparisons with a predicate merge, 3 selects and 6 multiplies.

  With this change the loop has 138 instructions.

**Ablations.** A variant that removes work gives wrong words, and wrong words make the certificate fail. The run then replays the exact two-limb evaluation on every step: about 7 ms in the finish kernel instead of 3 µs. In such runs the force kernel itself took 1.5 to 4.6 µs less on JAC, TIP3P 10k and Trp-cage, so the ablations that dropped the source atomics, the range test or the pair evaluation do not measure those costs and are not used. Two variants kept the certificate, with the finish kernel at 2.7 µs. With all words scaled by $2^{-10}$, JAC took 32.07 instead of 33.16 µs and Trp-cage 65.53 instead of 68.18 µs. The scaling makes the coarse quotient path (taken when a word reaches $2^{21}$, a pair force of 8 kJ/mol/nm) rare, but it also changes the dynamics, so the difference is not attributed to that path alone. With the same scaling, the conversion tail of main took 32.32 and 66.48 µs.

**Levers.**

- **The conversion tail** (this decision). It is measurable only with the scaled words: 0.25 µs on JAC and 0.95 µs on Trp-cage.
- **The coarse quotient path.** Its branch is taken per warp, so a narrower threshold helps only if few warp iterations have a lane over it. The quotient shift is 22 for panels and stripes up to 512, and a shift of 23 would fit up to 256, which excludes Trp-cage.
- **The source-endpoint atomics.** Not measured. A 64-bit shared add would carry two components in one atomic, but on this architecture it compiles to a compare-and-swap loop. The lanes of a warp hold different sources, so a warp-level sum does not apply.
- **Occupancy.** Not a lever on these inputs: JAC already runs three blocks of 256 threads, and the Trp-cage shapes with more warps were slower.

## 2. What changes

A pair region is central when its force yield is `arith.mulf` of `vector.broadcast` of an f32 factor $s$ and the displacement argument. The change applies on the certified GPU path, to direct pairs. The exclusion cancellation, the wide replay, the observers and the CPU keep their arithmetic.

1. **The rejected candidate.** It selects $s = 0$ instead of three zero components. The displacement is finite, so each component is $\pm 0$ and converts to the word 0 with no vote, as before.
2. **The word scale.** The moving dispatch passes the word scale $w = 2^{18}$ (`forceWordScale`), and the loop computes $x_a = d_a\,\mathrm{fl}(s w)$. Multiplication by a power of two is exact unless it overflows, and a product below the normal range converts to the word 0 in either order. So $\mathrm{fl}(d_a\,\mathrm{fl}(s w))$ and $\mathrm{fl}(\mathrm{fl}(d_a s)\,w)$ give the same word whenever $s w$ is finite. Where $s w$ overflows, the pair fails conversion in both forms unless every $\lvert d_a s\rvert < 2^{13}$, which needs a distance below $2^{-97}$ nm. Other entries keep $(d_a s) w$.
3. **The range screen.** $n = \mathrm{fl}(x_1^2 + \mathrm{fl}(x_2^2 + \mathrm{fl}(x_3^2)))$ is computed with fused multiply-adds. Rounding to nearest is monotone and the addends are nonnegative. So a component of magnitude at least $2^{31}$ gives $n \ge 2^{62}$, and a NaN or an infinity gives a NaN or an infinity. If $n < 2^{62}$, every component lies in $(-2^{31}, 2^{31})$ and the words are accepted. Otherwise the comparisons $-2^{31} \le x_a < 2^{31}$ decide, which keeps $-2^{31}$ accepted and $+2^{31}$ and NaN rejected.

**What was tried and dropped.**

- **Accepting by the norm alone** ($n < 2^{62}$, with no endpoint comparisons). The certificate fixture failed: twelve failed conversions against none expected.
- **The constant powers of the Lennard-Jones term as explicit products** (D430 tried it as well): 30.14 against 30.05 µs on JAC.

## 3. Validation and timings

On main at 1238c767f, RTX 4090, mixed precision, explicit TOWERS, with the trial winners pinned for both arms.

**Force words.** For the force-only kernel, the first force-only evaluation of Trp-cage with zero charges agrees bitwise with main; two runs of main also agree with each other there. The provisional and published words of the first evaluation, which runs the fused force and virial kernel, agree bitwise between main and the change and between two runs of main on JAC NVT and NPT, Factor IX, TIP3P 10k NVT and NPT, and both Trp-cage inputs, NVT and NPT.

**Forces against the double references.** Relative RMS after two steps of $10^{-9}$ ps (the protocol of the gap table):

| System | Main | This change |
|---|---:|---:|
| JAC | 1.3112e-3 | 1.3112e-3 |
| Factor IX | 1.4302e-3 | 1.4302e-3 |
| TIP3P 10k | 7.320e-4 | 7.320e-4 |
| Trp-cage ff14SB+TIP3P | 2.0774e-4 | 2.0773e-4 |
| Trp-cage ff19SB+OPC (Coulomb force) | 3.2991e-4 | 3.2991e-4 |

The total forces of any two runs differ, main against main included, by at most $1.2\times10^{-3}$ kJ/mol/nm per component: the rest of the step is not deterministic, while the TOWERS words are.

**NVE.** One ns of JAC (2 fs, 500,000 steps, no thermostat). The slope of the total energy from 0.1 to 1 ns was 1.71 kcal/mol/ns with the change and 0.81 and 0.00 for two runs of main; on main at 7c4780269 two runs of main gave 0.36 and 1.43.

**Tests.** The certificate fixture gains a frame whose components fit but whose diagonal pairs have norms of at least $2^{31}$. The screen must accept them; a norm-only acceptance fails the fixture with twelve failed conversions. The 29 TOWERS tests pass on the GPU.

**Kernel times** (Nsight Systems; means and SD over six runs of 1,000 steps per arm, in two jobs of opposite arm order, each with three alternating passes; Cellulose and STMV 400 steps):

| System | Kernel | Main (µs) | This change (µs) | Ratio |
|---|---|---:|---:|---:|
| JAC | force only | 33.73 ± 0.41 | 34.07 ± 0.12 | 1.010 |
| JAC | force and virial | 55.92 ± 1.08 | 56.72 ± 0.54 | 1.014 |
| TIP3P 10k | force only | 21.10 ± 0.16 | 21.03 ± 0.15 | 0.997 |
| TIP3P 10k | force and virial | 28.64 ± 0.11 | 28.68 ± 0.13 | 1.001 |
| Factor IX | force only | 106.04 ± 0.83 | 102.24 ± 2.19 | 0.964 |
| Factor IX | force and virial | 215.91 ± 1.18 | 212.34 ± 5.08 | 0.983 |
| Trp-cage ff19SB+OPC | force only | 67.01 ± 1.02 | 66.48 ± 1.42 | 0.992 |
| Trp-cage ff19SB+OPC | force and virial | 154.30 ± 3.02 | 155.03 ± 3.79 | 1.005 |
| Trp-cage ff14SB+TIP3P | force only | 45.99 ± 0.41 | 45.95 ± 0.37 | 0.999 |
| Trp-cage ff14SB+TIP3P | force and virial | 100.39 ± 0.88 | 101.83 ± 0.74 | 1.014 |
| Cellulose | force only | 490.65 ± 8.62 | 491.28 ± 10.02 | 1.001 |
| Cellulose | force and virial | 1220.08 ± 19.01 | 1218.15 ± 20.24 | 0.998 |
| STMV | force only | 1250.18 ± 24.81 | 1244.72 ± 23.62 | 0.996 |
| STMV | force and virial | 4274.58 ± 59.02 | 4277.62 ± 50.67 | 1.001 |

**Whole step** (ns/day; 2 fs; 60,000 steps, Factor IX 30,000; the 10% trimmed mean of the row intervals after the plateau cut of the gap table). Each value is the mean and SD of four runs per arm in two jobs of opposite order, on two RTX 4090 cards with SM clocks of 2,715 to 2,790 MHz.

| System | Ensemble | Main | This change | Ratio |
|---|---|---:|---:|---:|
| JAC | NVT | 1777.0 ± 20.3 | 1775.7 ± 20.2 | 0.999 |
| JAC | NPT | 1627.7 ± 18.8 | 1628.7 ± 18.9 | 1.001 |
| TIP3P 10k | NVT | 2481.8 ± 30.8 | 2482.6 ± 32.3 | 1.000 |
| TIP3P 10k | NPT | 2245.1 ± 29.8 | 2245.2 ± 28.2 | 1.000 |
| Factor IX | NVT | 720.8 ± 8.5 | 721.3 ± 7.6 | 1.001 |
| Factor IX | NPT | 671.4 ± 8.1 | 672.6 ± 9.0 | 1.002 |
| Trp-cage ff19SB+OPC | NVT | 1325.8 ± 14.8 | 1330.5 ± 15.5 | 1.004 |
| Trp-cage ff19SB+OPC | NPT | 1016.9 ± 11.7 | 1019.8 ± 11.7 | 1.003 |
| Trp-cage ff14SB+TIP3P | NVT | 1677.2 ± 23.9 | 1674.7 ± 21.4 | 0.999 |
| Trp-cage ff14SB+TIP3P | NPT | 1296.9 ± 15.9 | 1295.1 ± 12.1 | 0.999 |

**Result.** On this main the change shortens the loop by seven instructions and changes no kernel time and no step rate beyond the spread. On main at 7c4780269, before the slot virial of #1049, the same change made the fused force and virial kernel 7 to 27% faster (JAC 64.89 to 57.10 µs, TIP3P 10k 45.56 to 33.17 µs) and the NPT steps up to 2.7% faster; that gain did not survive #1049. The reason was not measured.
