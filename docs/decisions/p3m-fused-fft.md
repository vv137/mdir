# D[p3m-fused-fft]

Recorded at its merge.

**On a device, influence `"P3M"` (D304) takes the generated five-pass transform of D435 and D451 wherever the Gaussian influence does: with `MDIR_PME_AXIS_FFT=on` on a supported mesh, and under AUTO on the Gaussian's measured range (`sm_89`, mixed precision, axes of 18 to 224 points, 7,200 to 2,612,736 points). A step of forces takes the Gaussian's product; a step with energy or virial sums the virial of eq. 2.28 of [[Ballenegger2012]](../references.md#ballenegger2012) in the X pass.** Issue #1173.

*Before.* The storage pass reserved the pitched spectrum of the transform only for the Gaussian influence, and the lowering fell back with the reason `requires Gaussian influence`. A P3M sum ran cuFFT: the forward transform, the product in cuFFT's callback in a step of forces (the separate kernel `mdrt_gpu_pme_convolve_p3m` with energy and virial), and the inverse. The transforms of SPME took the five generated kernels on the same mesh. In nsys traces of `main` (one RTX 4090, mixed precision, TOWERS, 2 fs) the kernels of the transform took, a step: TYK2 at 9 Å on 70³, 12.2 µs with SPME and 16.9 µs with P3M; TYK2 at 7 Å on 96³, 20.1 and 32.2 µs; JAC on 54³, 8.9 and 13.9 µs. No other kernel differed by more than 0.4 µs.

*Why it is the same product.* In a rectangular cell the sums over the aliases factor over the edges (D304, [pme.md](../pme.md), Section 1.1), $G = (f/\pi V)\prod_aF_a/\sum_a\langle\mu_a^2\rangle$. The tables of the edges hold $\langle\mu_a\rangle$, $\langle\mu_a^2\rangle$, and $F_a$ in the three rows where the Gaussian's hold $m_a$, $m_a^2$, and its factor, and the product of the X pass, three factors over a sum of three squares, is the same arithmetic. The two rows after them, $\langle\mu_a\rangle_g$ and $\langle\mu_a^2\rangle_g$, serve the virial alone.

*The virial.* With energy and virial the X pass reads the two rows of each edge and adds, at each mode of energy $E$ (with its Hermitian weight),
$W_{ab} = E\big(\delta_{ab} - (2\pi^2/\beta^2)A_{ab} - 2B_{ab}/\mathrm{tr}\,B\big)$, with $A_{ab} = \langle\mu_a\rangle_g\langle\mu_b\rangle_g$ for $a \ne b$ and $\langle\mu_a^2\rangle_g$ for $a = b$, and $B$ likewise under the weights $u$: the sums of `mdrt_gpu_pme_convolve_p3m`, term by term.

*What stays.* The dispersion sum of LJ-PME keeps cuFFT (its reason now reads `requires Gaussian or P3M influence`); P3M stays refused in a triclinic cell (#475); `MDIR_PME_AXIS_FFT=off`, the deterministic mode, and a run in double precision under AUTO keep cuFFT, bitwise as before. The name of the generated function takes `_p3m`.

*Validation.* `Integration/pme-p3m-axis-fft-gpu.test`: on meshes of 8 × 9 × 12 and 15 × 7 × 10, the energy, the forces, and the nine components of the virial against the separate product after cuFFT, and both against a direct DFT in NumPy with the sums over the aliases (any cell), whose virial is the central difference of the energy under each of the nine strains. In double precision the generated transform equals cuFFT to $1.4\times10^{-14}$ (energy), $4.5\times10^{-14}$ (forces), and $2.1\times10^{-14}$ (virial) absolute, against a bound of $2\times10^{-12}$ of the largest value; a swap of the two alias rows fails it. In mixed precision it is within $3.9\times10^{-5}$ of the direct DFT and $2.4\times10^{-5}$ of cuFFT (forces, absolute, largest value 12), against a bound of $3\times10^{-5}$ of the largest value. `Driver/pme-p3m-axis-fft-gpu.test`: the three waters of `pme-p3m.test` with the transform, the reciprocal energy of cuFFT to the digits of the log in double precision, the virial checks of `pme-p3m.test`, the plan chosen under AUTO on `sm_89`, and the dispersion sum's reason.

*Measured.* One RTX 4090, mixed precision, TOWERS, NVT at 2 fs, `main` and the change interleaved in two exclusive jobs (orders ABBAAB and BAABBA), the rate of the last third of each run, median of six runs a build:

| System, influence, mesh | `main` | Change | Difference |
|---|---:|---:|---:|
| TYK2, P3M, 9 Å, 70³ | 213.0 µs | 208.3 µs | −4.8 µs (−2.2 %) |
| TYK2, P3M, 7 Å, 96³ | 235.8 µs | 223.1 µs | −12.7 µs (−5.4 %) |
| JAC, P3M, 8 Å, 54³ | 112.8 µs | 107.5 µs | −5.3 µs (−4.7 %) |
| TYK2, SPME, 9 Å, 70³ (control) | 209.0 µs | 208.8 µs | −0.1 µs |

In nsys traces the five generated kernels of P3M take 12.0 µs a step on TYK2 at 70³ (SPME: 12.0), 19.5 µs at 96³, and 8.7 µs on JAC, where cuFFT and its callback took 16.9, 32.2, and 13.9 µs. The reciprocal energy at the start differs from `main`'s (cuFFT) by $3.8\times10^{-7}$ (TYK2, 70³), $2.5\times10^{-7}$ (96³), and $3.4\times10^{-7}$ (JAC) of its value, the rounding of the two transforms in f32.
