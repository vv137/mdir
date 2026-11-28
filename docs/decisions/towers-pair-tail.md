# D[towers-pair-tail]

Recorded 2026-11-29.

**On the certified GPU path of the TOWERS force loop, a central pair region converts its force with one radial factor and one range screen. The loop selects the factor, not the three components, for a rejected candidate. On the moving dispatch it multiplies the factor by the power-of-two word scale before the displacement. One sum of squares screens the three scaled components; the six endpoint comparisons decide only when the screen fails. Force words and failure votes are those of main.** Issue #954 (force-only kernels: shared subexpressions after differentiation), after D430.

## 1. The account of the pair loop

Nsight Compute counters are not available to the jobs on the RTX 4090 nodes (the driver restricts profiling to administrators). The account therefore rests on the SASS and resource usage of the production kernels, on Nsight Systems kernel times, and on the ablations that keep the certificate valid.

- **JAC** (trial winner: 256 threads, panel and stripe 192): 80 registers, since the kernel is compiled for three resident blocks; 20.5 KB static and 4.6 KB dynamic shared memory; no local memory.
- **Trp-cage ff19SB+OPC** (512 threads, one block per SM): 128 registers, 47.6 KB static shared memory, no local memory. Shapes with more resident warps were slower on that input: 256 threads at two blocks took 163 µs and 512 threads at two blocks 187 µs (64 registers with stack spills) against 94 µs.
- **The candidate loop of JAC** has 145 SASS instructions on its static path on main:
  - 12 shared atomics: 3 at the source endpoint, 3 when the target changes, and 6 on the coarse quotient;
  - 6 shared loads and 1 global load of the radial cubic;
  - 1 reciprocal;
  - the conversion tail: 6 comparisons with a predicate merge, 3 selects and 6 multiplies.

  With this change the loop has 138 instructions.

**Ablations.** A variant that removes work gives wrong words, and wrong words make the certificate fail. The run then replays the exact two-limb evaluation on every step: about 7 ms in the finish kernel instead of 3 µs. With the replay, the force kernel itself ran 3 to 12 µs faster, so the ablations that dropped the source atomics, the range test or the pair evaluation do not measure those costs, and they are not used here. Two variants kept the certificate, with the finish kernel at 2.7 µs:

- **Words scaled by $2^{-10}$.** JAC fell from 33.16 to 32.07 µs and Trp-cage from 68.18 to 65.53 µs (three passes each). The quotient test takes the six coarse atomics when a component word reaches $2^{21}$, a pair force of 8 kJ/mol/nm. The coarse path therefore costs about 1.1 and 2.6 µs.
- **The old conversion tail, with the words scaled the same way.** It took 32.32 and 66.48 µs.

Levers by measured or bounded cost:

1. **The conversion of the fused force and virial kernel.** This decision takes it: 7 to 27% of that kernel (Section 3).
2. **The coarse quotient path.** Up to about 3 to 4% of the force-only kernel. The quotient shift is 22 for panels and stripes up to 512, and a shift of 23 would fit up to 256.
3. **The source-endpoint atomics.** Not measured. A 64-bit shared add would carry two components in one atomic, but on this architecture it compiles to a compare-and-swap loop. The lanes of a warp hold different sources, so a warp-level sum does not apply.
4. **Occupancy.** Not a lever on these inputs: JAC already runs three blocks of 256 threads, and the Trp-cage shapes with more warps were slower.

## 2. What changes

A pair region is central when its force yield is `arith.mulf` of `vector.broadcast` of an f32 factor $s$ and the displacement argument. The change applies on the certified GPU path, to direct pairs. The exclusion cancellation, the wide replay, the observers and the CPU keep their arithmetic.

1. **The rejected candidate.** It selects $s = 0$ instead of three zero components. The displacement is finite, so each component is $\pm 0$ and converts to the word 0 with no vote, as before.
2. **The word scale.** The moving dispatch passes the word scale $w = 2^{18}$ (`forceWordScale`), and the loop computes $x_a = d_a\,\mathrm{fl}(s w)$. Multiplication by a power of two is exact unless it overflows, and a product below the normal range converts to the word 0 in either order. So $\mathrm{fl}(d_a\,\mathrm{fl}(s w))$ and $\mathrm{fl}(\mathrm{fl}(d_a s)\,w)$ give the same word whenever $s w$ is finite. Where $s w$ overflows, the pair fails conversion in both forms unless every $\lvert d_a s\rvert < 2^{13}$, which needs a distance below $2^{-97}$ nm. Other entries keep $(d_a s) w$.
3. **The range screen.** $n = \mathrm{fl}(x_1^2 + \mathrm{fl}(x_2^2 + \mathrm{fl}(x_3^2)))$ is computed with fused multiply-adds. Rounding to nearest is monotone and the addends are nonnegative. So a component of magnitude at least $2^{31}$ gives $n \ge 2^{62}$, and a NaN or an infinity gives a NaN or an infinity. If $n < 2^{62}$, every component lies in $(-2^{31}, 2^{31})$ and the words are accepted. Otherwise the comparisons $-2^{31} \le x_a < 2^{31}$ decide, which keeps $-2^{31}$ accepted and $+2^{31}$ and NaN rejected.

**What was tried and dropped.**

- **Accepting by the norm alone** ($n < 2^{62}$, with no endpoint comparisons). The certificate fixture failed: twelve failed conversions against none expected.
- **The constant powers of the Lennard-Jones term as explicit products** (D430 tried it as well): 30.14 against 30.05 µs on JAC.

## 3. Validation

All on RTX 4090, in mixed precision, with explicit TOWERS and the trial winners pinned for both arms.

**Force words.** The provisional and the published words of the first evaluation agree bitwise between main and the change, and between two runs of main. The check covers JAC NVT and NPT, Factor IX, TIP3P 10k NVT and NPT, and both Trp-cage inputs, NVT and NPT. That evaluation is the fused kernel. For the force-only kernel, the first force-only evaluation of Trp-cage with zero charges, where two runs of main agree, also agrees bitwise.

**Forces against the double references** (relative RMS after two steps of $10^{-9}$ ps; the protocol of the gap table):

| System | Main | This change |
|---|---:|---:|
| JAC | 1.3112e-3 | 1.3112e-3 |
| Factor IX | 1.4302e-3 | 1.4302e-3 |
| TIP3P 10k | 7.320e-4 | 7.320e-4 |
| Trp-cage ff14SB+TIP3P | 2.0773e-4 | 2.0773e-4 |
| Trp-cage ff19SB+OPC (Coulomb force) | 3.2991e-4 | 3.2991e-4 |

The total forces differ between any two runs, main against main included, by at most $7.3\times10^{-4}$ kJ/mol/nm per component. That is the nondeterminism of the rest of the step, not of the TOWERS words.

**NVE.** One ns of JAC (2 fs, 500,000 steps, no thermostat). The slope of the total energy from 0.1 to 1 ns was 0.43 kcal/mol/ns with the change and 0.36 and 1.43 for two runs of main.

**Tests.** The certificate fixture gains a frame whose components fit but whose diagonal pairs have norms of at least $2^{31}$; the screen must accept them, which a norm-only acceptance fails. The 28 TOWERS tests pass on the GPU.

**Kernel times** (Nsight Systems; means and SD over six runs of 1,000 steps per arm, in two jobs of opposite arm order, each with three alternating passes; Cellulose and STMV 400 steps):

| System | Kernel | Main (µs) | This change (µs) | Ratio |
|---|---|---:|---:|---:|
| JAC | force only | 33.72 ± 0.31 | 33.86 ± 0.15 | 1.004 |
| JAC | force and virial | 64.89 ± 0.65 | 57.10 ± 0.31 | 0.880 |
| TIP3P 10k | force only | 21.10 ± 0.10 | 20.98 ± 0.20 | 0.994 |
| TIP3P 10k | force and virial | 45.56 ± 0.94 | 33.17 ± 0.30 | 0.728 |
| Factor IX | force only | 103.90 ± 2.31 | 105.05 ± 1.11 | 1.011 |
| Factor IX | force and virial | 197.80 ± 4.27 | 184.35 ± 1.73 | 0.932 |
| Trp-cage ff19SB+OPC | force only | 67.22 ± 1.33 | 66.17 ± 1.56 | 0.984 |
| Trp-cage ff19SB+OPC | force and virial | 123.19 ± 3.57 | 106.71 ± 3.61 | 0.866 |
| Trp-cage ff14SB+TIP3P | force only | 46.18 ± 0.71 | 45.70 ± 0.70 | 0.990 |
| Trp-cage ff14SB+TIP3P | force and virial | 84.85 ± 1.52 | 69.30 ± 1.06 | 0.817 |
| Cellulose | force only | 491.89 ± 8.69 | 491.86 ± 6.90 | 1.000 |
| Cellulose | force and virial | 1091.74 ± 18.40 | 923.53 ± 17.69 | 0.846 |
| STMV | force only | 1232.82 ± 14.97 | 1226.29 ± 16.01 | 0.995 |
| STMV | force and virial | 2371.80 ± 25.26 | 2191.09 ± 23.06 | 0.924 |

The force-only kernel does not change beyond its spread: the seven instructions removed from its loop do not shorten it. The fused kernel, which evaluates the pair region inside a branch on the cutoff, gains 7 to 27%.

**Whole step** (ns/day; 2 fs; 60,000 steps, Factor IX 30,000; the 10% trimmed mean of the row intervals after the plateau cut of the gap table). Each value is the mean and SD of four runs per arm in two jobs of opposite order, on two RTX 4090 cards with SM clocks of 2,715 to 2,790 MHz. The ratio is the mean ratio; the two per-job ratios agree within 0.4%.

| System | Ensemble | Main | This change | Ratio |
|---|---|---:|---:|---:|
| JAC | NVT | 1769.6 ± 21.4 | 1769.4 ± 18.8 | 1.000 |
| JAC | NPT | 1607.7 ± 19.3 | 1615.2 ± 17.4 | 1.005 |
| TIP3P 10k | NVT | 2520.5 ± 32.7 | 2519.8 ± 28.9 | 1.000 |
| TIP3P 10k | NPT | 2224.2 ± 23.9 | 2250.9 ± 25.2 | 1.012 |
| Factor IX | NVT | 715.3 ± 7.4 | 717.2 ± 8.0 | 1.003 |
| Factor IX | NPT | 673.4 ± 7.8 | 677.3 ± 8.4 | 1.006 |
| Trp-cage ff19SB+OPC | NVT | 1328.2 ± 14.0 | 1335.9 ± 14.1 | 1.006 |
| Trp-cage ff19SB+OPC | NPT | 1054.9 ± 11.7 | 1075.6 ± 12.9 | 1.020 |
| Trp-cage ff14SB+TIP3P | NVT | 1676.3 ± 17.5 | 1687.0 ± 20.8 | 1.006 |
| Trp-cage ff14SB+TIP3P | NPT | 1315.5 ± 14.1 | 1350.4 ± 16.9 | 1.027 |

No suite system is slower beyond its spread (Cellulose and STMV kernels in the table above).
