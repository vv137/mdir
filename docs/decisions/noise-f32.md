# D[noise-f32]

Recorded at its merge.

**In mixed and single precision the normal deviates of the noise of Langevin and Brownian dynamics are computed in binary32: each Philox word $k$ becomes the uniform $u = \mathrm{RD}\big((k+\tfrac12)\,2^{-32}\big)$, the binary64 uniform of before rounded toward zero to binary32, and the Box–Muller transform is binary32. Double precision keeps binary64.** Issue #1152; it follows D482.

*Before.* Every step draws one block of Philox4x32-10 [[Salmon2011]](../references.md#salmon2011) for each particle (D135, D265). The counter is (step, particle, $2^{25}$) and the key is the seed. Each of the four words $k$ became a uniform $(k+\tfrac12)\,2^{-32}$, and the Box–Muller transform [[BoxMuller1958]](../references.md#boxmuller1958) of the two pairs gave three deviates:
$$z_0 = r_0\cos\theta_0,\quad z_1 = r_0\sin\theta_0,\quad z_2 = r_1\cos\theta_1,\qquad r_j = \sqrt{-2\ln u_{2j}},\quad \theta_j = 2\pi u_{2j+1}.$$
All of this was binary64, in mixed precision too. On a consumer GPU, binary64 `log`, `sqrt`, `sin`, and `cos` run at a small fraction of the rate of binary32. On JAC (RTX 4090, 2 fs, TOWERS) a build without the noise took at most 8.4 µs a step less, out of 111.

*The uniform.* In binary32, rounding $(k+\tfrac12)\,2^{-32}$ to nearest gives $u = 1$ for the 128 largest words, with probability $2^{-25}$, and then $z = 0$. Forming $u$ from the 24 high bits as $(\lfloor k/2^8\rfloor + \tfrac12)\,2^{-24}$ does not help: $2^{24} - \tfrac12$ needs 25 bits and rounds to $2^{24}$. A 23-bit form, or $1-u$, would make the smallest uniform $2^{-24}$ or $2^{-25}$ and cut the tail at $\lvert z\rvert \le 5.8$ or $5.9$. Instead the uniform is the binary64 one rounded toward zero, and it is computed exactly:

- For $k < 2^{23}$, $k + \tfrac12 = (2k+1)/2$ has at most 24 significant bits, so $u = (k+\tfrac12)\,2^{-32}$ exactly.
- For $k \ge 2^{23}$, write $b$ for the bit length of $k$. The leading 24 bits of $2k+1$ are those of $k$, so rounding $(k+\tfrac12)$ toward zero to 24 bits clears the $s = b - 24 = \max(8 - \mathrm{clz}(k), 0)$ low bits of $k$: $u = \big(\lfloor k/2^s\rfloor\,2^s\big)\,2^{-32}$.

The IR computes $s$ with `math.ctlz`, `subi`, and `maxsi`, clears the bits with two shifts, and converts to binary32 with `uitofp`, which is exact here. It then adds $\tfrac12$ when $k < 2^{23}$ (exact) and multiplies by $2^{-32}$ (exact). An enumeration of all $2^{32}$ words checks that the result is $\mathrm{RD}$ of the binary64 uniform for every word, and that $8{,}388{,}608 = 2^{23}$ words give exactly the binary64 uniform.

- *Range.* $2^{-33} \le u \le 1 - 2^{-24}$. The smallest uniform is that of binary64, so the largest radius is $\sqrt{-2\ln 2^{-33}} = \sqrt{66\ln 2} = 6.7637$, as before. The largest uniform is below 1, so $r \ge \sqrt{-2\ln(1-2^{-24})} = 3.45\times10^{-4}$ and no deviate is 0. In binary64 the smallest radius is $\sqrt{2\cdot 2^{-33}} = 1.53\times10^{-5}$.
- *Distribution.* $u$ takes every binary32 value $v \ge 2^{-9}$ below 1 with probability $\mathrm{ulp}_{32}(v)$ (at most $2^{-24}$), and every value $(k+\tfrac12)\,2^{-32}$, $k < 2^{23}$, with probability $2^{-32}$. In other words, $u$ is the continuous uniform on cells whose left ends are the binary32 numbers, which is the binary64 uniform with its cells merged.

*The transform.* $\ln$, $\sqrt{\ }$, $\sin$, and $\cos$ are the accurate binary32 functions, not the intrinsics:

- On a device, `convert-gpu-to-nvvm` maps them to libdevice's `__nv_logf` (1 ulp), `__nv_sinf`, and `__nv_cosf` (2 ulp) [[CUDAGuideMath]](../references.md#cudaguidemath). The NVVM IR of a mixed-precision Langevin program with constraints calls these and no `__nv_fast_*` function of them. That guide is version 13.5; the toolkit here is 13.2.
- The square root is `__nv_sqrtf`. Without the reflection parameter `__CUDA_PREC_SQRT`, which MDIR does not set, it lowers to `sqrt.approx.f32`, whose maximum relative error is $2^{-23}$ [[PTXISA]](../references.md#ptxisa). This holds for every binary32 square root in the kernels of the engine, and no flag on the operation causes it.
- On the CPU it uses the C library's `logf`, `sinf`, `cosf`, and `sqrtf`.

The intrinsics `__logf`, `__sinf`, and `__cosf` have an absolute error of $2^{-21.41}$ on $[0.5, 2]$ and $[-\pi, \pi]$. Near $u = 1$ that error is larger than $-\ln u$ itself, so they are not used. No `afn` flag reaches these operations: `md-exec-approximate` touches the loops over pairs and tuples only. The PTX of a mixed-precision Langevin program has no `lg2.approx`, `sin.approx`, or `cos.approx`. The three deviates are widened exactly to binary64; the O step multiplies them by $\sigma/\sqrt{m}$ in the type of the integrator (binary64 in mixed precision), as before.

*Error against binary64.* The binary32 deviate differs from the binary64 one of the same words by $\lvert\Delta z\rvert \le \lvert\Delta r\rvert + r\,\lvert\Delta c\rvert$, where $c$ is the cosine or sine. An enumeration of all $2^{32}$ words gives the following, with each binary32 function rounded correctly; the functions of the engine add their ulp bounds.

| Quantity | Largest difference |
|---|---|
| $\lvert\Delta r\rvert$ for $r_{64} > 1$ | $4.0\times10^{-7}$ |
| $\lvert\Delta r\rvert$ for $r_{64} > 0.01$ | $5.9\times10^{-6}$, at $r = 0.01$ |
| $\lvert\Delta r\rvert$ for $r_{64} \le 0.01$ | $3.3\times10^{-4}$, at $u = 1 - 2^{-24}$ ($r_{32} = 3.45\times10^{-4}$ against $r_{64} = 1.53\times10^{-5}$) |
| $\lvert\Delta\cos\theta\rvert$, $\lvert\Delta\sin\theta\rvert$ | $4.9\times10^{-7}$, $4.4\times10^{-7}$ |

For $r > 1$ the deviates therefore agree within $4.0\times10^{-7} + 6.76 \times 4.9\times10^{-7} = 3.7\times10^{-6}$. The engine's functions add their ulp bounds: at most $2^{-24}$ of $r$ from the logarithm, $2^{-23}$ from the square root, and 2 ulp of the cosine. The difference near $r = 0$ is the lattice of $u$ below 1: the spacing $2^{-24}$ gives $\Delta r \approx 2^{-24}/r$. That region has probability $1 - e^{-r^2/2} \approx r^2/2$, which is $6\times10^{-8}$ for $r < 3.45\times10^{-4}$.

*Moments and tails, exact.* $r$ and $\theta$ come from different words, so they are independent. The moments of the discrete deviate are then $E[z^n] = E[r^n]\,E[\cos^n\theta]$, summed over all $2^{32}$ words of each. The tail is
$$P(\lvert z\rvert > t) = 2^{-32}\sum_{k'} P\big(r > t/\lvert\cos\theta(k')\rvert\big),$$
where $P(r > x)$ counts the words with $u < e^{-x^2/2}$ exactly through the uniform map. These values are exact for the discrete distributions, not samples:

| | Mean | Variance $- 1$ | Skewness | Kurtosis $- 3$ | $P(\lvert z\rvert>3)$ | $P(\lvert z\rvert>4)$ | $P(\lvert z\rvert>5)$ | $P(\lvert z\rvert>6)$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Normal | 0 | 0 | 0 | 0 | $2.699796\times10^{-3}$ | $6.334248\times10^{-5}$ | $5.733031\times10^{-7}$ | $1.973175\times10^{-9}$ |
| binary64, $z_0$ | $-4\times10^{-17}$ | $-8.1\times10^{-11}$ | $-1\times10^{-16}$ | $-5.4\times10^{-9}$ | $2.699796\times10^{-3}$ | $6.334248\times10^{-5}$ | $5.733021\times10^{-7}$ | $1.970759\times10^{-9}$ |
| binary32, $z_0$ | $-1.3\times10^{-8}$ | $+5.0\times10^{-8}$ | $-4.6\times10^{-8}$ | $-1.2\times10^{-7}$ | $2.699796\times10^{-3}$ | $6.334249\times10^{-5}$ | $5.733021\times10^{-7}$ | $1.970759\times10^{-9}$ |
| binary32, $z_1$ | $+1.4\times10^{-8}$ | $+3.3\times10^{-8}$ | $+3.3\times10^{-8}$ | $-9.0\times10^{-8}$ | $2.699796\times10^{-3}$ | $6.334248\times10^{-5}$ | $5.733021\times10^{-7}$ | $1.970759\times10^{-9}$ |

($z_1 = r\sin\theta$; the binary64 $z_1$ agrees with $z_0$ to the digits shown.) Rounding $u$ toward zero raises $-\ln u$ by about half an ulp of $u$, relative to $u$, which is about $+5\times10^{-8}$ in the variance. That is $1.5\times10^{-5}$ K at 300 K. The relative differences of the tail frequencies, binary32 against binary64, are $+7.9\times10^{-8}$, $+5.2\times10^{-8}$, $+5.6\times10^{-8}$, and $+1.8\times10^{-7}$ at 3, 4, 5, and 6σ.

Both are $1.2\times10^{-3}$ below the normal at 6σ, because both cap the radius at 6.76.

*Sampled from the kernels.* An ideal gas of $10^6$ argon atoms ($\epsilon = 0$, a lattice 1.2 nm apart), one step of $10^{-9}$ ps with $\gamma = 10^{12}$/ps, so $c = e^{-1000} = 0$ and each velocity is $\sqrt{k_BT/m}\,z$, run with 34 seeds in mixed precision and in double precision on an RTX 4090: $1.02\times10^8$ deviates of each. $z$ is recovered from the velocities as $v\sqrt{m/k_BT}$.

| | Mean | Variance | Skewness | Kurtosis | $P(\lvert z\rvert>3)$ | $P(\lvert z\rvert>4)$ | $P(\lvert z\rvert>5)$ | Largest $\lvert z\rvert$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Mixed | $-1.9\times10^{-5}$ | 0.999945 | $+2.1\times10^{-4}$ | 2.99974 | $2.6995\times10^{-3}$ | $6.267\times10^{-5}$ | $6.1\times10^{-7}$ | 5.664 |
| Double | $-1.9\times10^{-5}$ | 0.999945 | $+2.1\times10^{-4}$ | 2.99974 | $2.6995\times10^{-3}$ | $6.267\times10^{-5}$ | $6.1\times10^{-7}$ | 5.664 |
| Standard error (normal) | $9.9\times10^{-5}$ | $1.4\times10^{-4}$ | $2.4\times10^{-4}$ | $4.9\times10^{-4}$ | $5\times10^{-6}$ | $8\times10^{-7}$ | $8\times10^{-8}$ | |

The two samples come from the same words, so they agree to all the digits shown. Both are within one or two standard errors of the normal. Every mixed-precision deviate is a binary32 number: $z$ and $z$ rounded to binary32 differ by at most $2.2\times10^{-16}$ relative, which is the rounding of $v$. In double precision they differ by up to $6.0\times10^{-8}$.

*Ensembles.* NVT Langevin dynamics at 300 K ($\gamma$ = 1/ps, 2 fs, TOWERS, mixed precision, RTX 4090), 50,000 steps from the same input with each seed, the mean of the rows (every 100 steps) of the second half. Standard errors are those of the mean over the seeds; those of 5 blocks of each run, combined, are similar.

| System | Seeds | $\langle T\rangle$ `main` (K) | $\langle T\rangle$ this change | $\Delta T$ | $\langle U\rangle$ `main` (kcal/mol) | $\langle U\rangle$ this change | $\Delta U$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| JAC | 9 | 300.01 ± 0.08 | 300.05 ± 0.10 | +0.05 ± 0.13 | −72409.6 ± 9.0 | −72401.2 ± 6.2 | +8 ± 11 |
| TYK2 | 21 | 300.02 ± 0.04 | 300.08 ± 0.04 | +0.06 ± 0.06 | −155635.9 ± 9.2 | −155619.8 ± 8.6 | +16 ± 13 |

$T$ is the `TEMPERATURE` of the log, which under Langevin dynamics is $2K_\text{half}/(N_fk_B)$: the mean kinetic energy of the two half-step drifts around the end of the step, with the degrees of freedom of the constraints removed (D265; `docs/driver.md`). TYK2 first ran with 9 seeds, which gave $\Delta T = +0.17 \pm 0.08$ K and $\Delta U = +34 \pm 18$ kcal/mol. 12 further seeds were then run as a replication, and on their own they give $\Delta T = -0.02 \pm 0.08$ K and $\Delta U = +3 \pm 18$ kcal/mol. The row above pools all 21. JAC at constant pressure (C-rescale, 1 bar, 3 seeds × 50,000 steps): $\langle V\rangle$ = 234,694 ± 135 Å³ for `main` and 234,575 ± 159 Å³ for this change, a difference of $-119 \pm 209$ Å³ ($-5\times10^{-4}$ relative).

*Rates.* RTX 4090, 2 fs, TOWERS with the shape fixed, NVT. Each value is the rate of the last third of each run, two runs of each build interleaved in each of two exclusive jobs, in µs per step: the mean of the two runs of a job, the two jobs separated by a slash.

| System | Thermostat | `main` | this change | Difference |
|---|---|---:|---:|---:|
| JAC | Langevin | 113.9 / 117.5 | 106.4 / 109.7 | −7.5 / −7.8 |
| JAC | velocity rescaling | 97.6 / 100.6 | 97.6 / 100.6 | +0.1 / −0.1 |
| TYK2 | Langevin | 246.3 / 255.3 | 230.8 / 238.7 | −15.5 / −16.6 |
| TYK2 | velocity rescaling | 203.6 / 210.9 | 203.4 / 210.6 | −0.2 / −0.2 |

Langevin dynamics takes 7.5 to 7.8 µs a step less on JAC (1,517 → 1,624 ns/day in the first job) and 15.5 to 16.6 µs less on TYK2 (702 → 749 ns/day). JAC's gain is most of the 8.4 µs that a build without noise saved. Velocity rescaling, which draws no deviates per particle, keeps its rate within 0.2 µs.

*Double precision* builds the same IR as before. `mdir emit` (the module, and the lowered program on the CPU and on a GPU) of `main` and of this change are byte-identical for Langevin dynamics (the dipeptide of `langevin.test`) and Brownian dynamics (argon in wells). In the deterministic mode, 400 steps of the dipeptide in water (2 fs, $\gamma$ = 1/ps, hydrogen bonds and rigid water) in double precision end in identical states and identical rows of the log, on the CPU and on a GPU; in mixed precision they differ. For JAC and TYK2 under TOWERS in mixed precision, the module differs from that of `main` only in the loops that draw the deviates. Mixed-precision trajectories change, because the deviates change by rounding.

*The IR.* The emitter `mdir/Dialect/MD/MDNoise.h` builds the deviates for the driver (`NoiseIR.cpp`) and for the expansion of `dyn.noise`, which gains a unit attribute `binary32`. Before, each had a copy of the binary64 transform. The binary32 operations carry `md.fixed_precision`. `md-exec-assign-precision` keeps the types of such operations and drops the conversions that become the identity once it has assigned the other types; in single precision these are the widenings to the type of the kernel. CPU and GPU follow the same rule for each precision. Single precision is included because its integrator is binary32 already: there the binary64 transform computed deviates that were then rounded to binary32. The issue asked for mixed precision; one step of the dipeptide in single precision agrees with the binary32 reference within $6.3\times10^{-7}$ on the CPU and $7.2\times10^{-7}$ on an RTX 4090. The dialect verifies that `md.fixed_precision` is a unit attribute.

*Tests.* `langevin.test` and `langevin-gpu.test` compare the noise of one step in mixed precision with a binary32 reference, `check_langevin_noise.py --binary32`, built on the binary32 functions of the C library. The largest difference is $5.0\times10^{-7}$ of $\sqrt{k_BT/m}$ on the CPU and $5.9\times10^{-7}$ on an RTX 4090, within a bound of $1.5\times10^{-6}$; the remainder is the part of the forces. For the words 0 and $2^{32}-1$ the tests check that the deviates are finite, not 0, at most 6.7638 in radius, and, for word 0, within $10^{-5}$ of binary64. The binary64 reference is $2.3\times10^{-6}$ away. Two seeds give a particle whose word 0 is 0 or $2^{32}-1$:

- The deviates of word 0 are $(-3.9322, 5.5032)$, of radius 6.7637.
- Those of word $2^{32}-1$ are $(1.93\times10^{-4}, -2.86\times10^{-4})$: not 0, and $2.7\times10^{-4}$ from binary64.

`assign-precision-fixed.mlir` covers the pass. `fixed-precision-attr.mlir` covers the verifier and its refusal. `expand-couplings-noise-binary32.mlir` covers the expansion. `lift-couplings.test` lifts and lowers Langevin dynamics in mixed precision to the same program.
