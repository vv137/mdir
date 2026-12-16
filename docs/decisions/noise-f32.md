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

- On a device the lowering uses libdevice's `logf` (1 ulp), `sinf` and `cosf` (2 ulp) (CUDA Programming Guide, Section 5.6). The square root is `sqrt.approx.f32`, whose maximum relative error is $2^{-23}$ (PTX ISA), as for every binary32 square root in the kernels of the engine.
- On the CPU it uses the C library's `logf`, `sinf`, `cosf`, and `sqrtf`.

The intrinsics `__logf`, `__sinf`, and `__cosf` have an absolute error of $2^{-21.41}$ on $[0.5, 2]$ and $[-\pi, \pi]$. Near $u = 1$ that error is larger than $-\ln u$ itself, so they are not used. No `afn` flag reaches these operations: `md-exec-approximate` touches the loops over pairs and tuples only. The PTX of a mixed-precision Langevin program has no `lg2.approx`, `sin.approx`, or `cos.approx`. The three deviates are widened exactly to binary64; the O step multiplies them by $\sigma/\sqrt{m}$ in the type of the integrator (binary64 in mixed precision), as before.

*Error against binary64.* The binary32 deviate differs from the binary64 one of the same words by $\lvert\Delta z\rvert \le \lvert\Delta r\rvert + r\,\lvert\Delta c\rvert$, where $c$ is the cosine or sine. An enumeration of all $2^{32}$ words gives the following, with each binary32 function rounded correctly; the functions of the engine add their ulp bounds.

| Quantity | Largest difference |
|---|---|
| $\lvert\Delta r\rvert$ for $r_{64} > 1$ | RESULT |
| $\lvert\Delta r\rvert$ for $r_{64} > 0.01$ | RESULT |
| $\lvert\Delta r\rvert$ for $r_{64} \le 0.01$ | RESULT, at $u = 1 - 2^{-24}$ ($r_{32} = 3.45\times10^{-4}$ against $r_{64} = 1.53\times10^{-5}$) |
| $\lvert\Delta\cos\theta\rvert$, $\lvert\Delta\sin\theta\rvert$ | RESULT |

The difference near $r = 0$ is the lattice of $u$ below 1: the spacing $2^{-24}$ gives $\Delta r \approx 2^{-24}/r$. That region has probability $1 - e^{-r^2/2} \approx r^2/2$, which is $6\times10^{-8}$ for $r < 3.45\times10^{-4}$.

*Moments and tails, exact.* $r$ and $\theta$ come from different words, so they are independent. The moments of the discrete deviate are then $E[z^n] = E[r^n]\,E[\cos^n\theta]$, summed over all $2^{32}$ words of each. The tail is
$$P(\lvert z\rvert > t) = 2^{-32}\sum_{k'} P\big(r > t/\lvert\cos\theta(k')\rvert\big),$$
where $P(r > x)$ counts the words with $u < e^{-x^2/2}$ exactly through the uniform map. These values are exact for the discrete distributions, not samples:

TABLE-EXACT

The binary32 tail frequencies agree with those of binary64 within $2\times10^{-7}$ relative at 3 to 6σ. Both are $1.2\times10^{-3}$ below the normal at 6σ, because both cap the radius at 6.76.

*Sampled from the kernels.* SAMPLE

*Ensembles.* ENSEMBLES

*Rates.* RATES

*Double precision* builds the same IR as before. `mdir emit` (the module, and the lowered program on the CPU and on a GPU) of `main` and of this change are byte-identical for Langevin dynamics (the dipeptide of `langevin.test`) and Brownian dynamics (argon in wells), so double-precision trajectories are bitwise unchanged. Mixed-precision trajectories change, because the deviates change by rounding.

*The IR.* The emitter `mdir/Dialect/MD/MDNoise.h` builds the deviates for the driver (`NoiseIR.cpp`) and for the expansion of `dyn.noise`, which gains a unit attribute `binary32`. Before, each had a copy of the binary64 transform. The binary32 operations carry `md.fixed_precision`. `md-exec-assign-precision` keeps the types of such operations and drops the conversions that become the identity once it has assigned the other types; in single precision these are the widenings to the type of the kernel. CPU and GPU follow the same rule for each precision.

*Tests.* `langevin.test` and `langevin-gpu.test` compare the noise of one step in mixed precision with a binary32 reference, `check_langevin_noise.py --binary32`, built on the binary32 functions of the C library. The largest difference is $5.0\times10^{-7}$ of $\sqrt{k_BT/m}$ on the CPU and $5.9\times10^{-7}$ on an RTX 4090, which is the part of the forces. The binary64 reference is $2.3\times10^{-6}$ away. Two seeds give a particle whose word 0 is 0 or $2^{32}-1$:

- The deviates of word 0 are $(-3.9322, 5.5032)$, of radius 6.7637.
- Those of word $2^{32}-1$ are $(1.93\times10^{-4}, -2.86\times10^{-4})$: not 0, and $2.7\times10^{-4}$ from binary64.

`assign-precision-fixed.mlir` covers the pass. `expand-couplings-noise-binary32.mlir` covers the expansion. `lift-couplings.test` lifts and lowers Langevin dynamics in mixed precision to the same program.
