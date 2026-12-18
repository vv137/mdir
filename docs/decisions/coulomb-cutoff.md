# D[coulomb-cutoff]

Recorded at its merge.

**`[energy] coulomb_cutoff` cuts the real-space Coulomb sum of particle mesh Ewald (Gaussian kernel) below the Lennard-Jones cutoff, with $\beta$ from the tolerance at it, and the TOWERS screen drops a pair beyond it unless its particles share the Lennard-Jones role.** By default it equals `cutoff`, and every input runs as before, bit for bit. Issue #1170, part (b) of #1124.

**Outcome.** At matched force error the split makes a step at most about 1% faster on TYK2 and slower on JAC, on an RTX 4090 (Section 5); a gain worth its cost, about 7%, is out of reach (Section 6). The key stays as an option that is off by default: no automatic choice takes it. It is for a user who wants a shorter real-space Coulomb cutoff than the Lennard-Jones cutoff, for a comparison with a setup that uses one or for a study of the accuracy. An automatic choice of the split, if one is ever made, belongs to the planner (#1146).

## 1. The key

| Key | Meaning | Default |
|---|---|---|
| `coulomb_cutoff` in `[energy]` | The cutoff $R_Q$ of the direct (real-space) Coulomb sum of `electrostatics = "PME"`, in Å, with $0 < R_Q \le$ `cutoff` | `cutoff` |

- The Lennard-Jones term, `switch_distance`, `lennard_jones_modifier`, the dispersion correction and the neighbor structures keep `cutoff` ($R_L$).
- $\beta$ comes from `[pme] tolerance` at $R_Q$, $\mathrm{erfc}(\beta R_Q) = \texttt{tolerance}$, unless `beta` is given. With $x = \beta R_Q$ equal to the default's $\beta R_L$, the energy a pair carries across the cutoff, $f q_iq_j\,\mathrm{erfc}(x)/R_Q$, is the default's times $R_L/R_Q$, and the jump of its force, $f\lvert q_iq_j\rvert\,[\mathrm{erfc}(x) + 2x e^{-x^2}/\sqrt\pi]/R_Q^2$, the default's times $(R_L/R_Q)^2$ (Section 3).
- `coulomb_modifier = "POTENTIAL_SHIFT"` shifts the direct sum at $R_Q$; `mdir check` evaluates `pme_cutoff_jump` at $R_Q$.
- The mesh is unchanged: `grid` or `max_spacing` of `[pme]` (default 1.2 Å).
- A `coulomb_cutoff` equal to `cutoff` is the run without it, to the bit: the driver emits no test.
- The checkpoint fingerprint records `[energy] coulomb_cutoff`, in Å, only when it is below `cutoff`, from the control file and from the Python model alike. A run with a split continues only with the same $R_Q$, in either front end and across them; a file with `coulomb_cutoff = cutoff` and one without the key continue each other.
- The cache of the skins (D401) keys a run with a split by $R_Q$ as well, so that a skin measured with one is not taken without it.
- `validateControl` checks $0 \le R_Q \le$ `cutoff` (0 for the key not given) for every route that fills the control, besides the reader of the file and the Python model.

`[distribute]` refuses PME itself (`test/Driver/distribute-refusals.test`), so it never meets the key. Refused, each with a negative test: `coulomb_cutoff` above `cutoff`; without `electrostatics = "PME"`; with `kernel = "PROLATE"` (its splitting is a function of its own cutoff); with `lennard_jones = "PME"`; with `[free_energy]`; and `rigid_units = "ON"` (the route of the units has no Coulomb cutoff of its own). Python's `System` takes `coulomb_cutoff`.

## 2. The pair term

The Coulomb part of the pair kernel of the topology becomes

$$u_Q(r) = f q_i q_j\,\Big[\frac{\mathrm{erfc}(\beta r)}{r} - s\Big]\,[r^2 < R_Q^2],$$

with $s = \mathrm{erfc}(\beta R_Q)/R_Q$ under `POTENTIAL_SHIFT` and $0$ otherwise. The test is on $r^2$, outside the radial function, so the table of $\mathrm{erfc}(\beta r)/r$ in $r^2$ (D94) stays a table of a smooth function and is not interpolated across the step. The excluded pairs, the self term, the background of a net charge and the reciprocal sum depend on $\beta$ alone and are unchanged in form. Every path takes this kernel: the CPU, the GPU lists, and TOWERS; only TOWERS also skips the pairs it zeroes.

## 3. The error and its estimate

The tail of the direct sum at $R_Q$ is that of the default: $\mathrm{erfc}(\beta R_Q) = 10^{-5}$. The mesh is the part that grows, since $\beta$ grows as $1/R_Q$ and the grid of `max_spacing` does not follow it.

**Measured.** The rms error of the Coulomb force over all atoms, against a converged Ewald sum: CPU, double precision, one frame, $\mathrm{erfc}(\beta r_c) = 10^{-13}$ at $R_L$, 0.33 Å, order 8. $\Delta$ is the error over the rms Coulomb force, the force of the topology minus that of the same topology with every charge 0 (the method of `scripts/benchmarks/prolate-ewald/grid_sweep.py`). Order 4, influence `"SPME"` unless marked.

| System | $R_Q$ (Å) | Grid | $\beta$ (Å⁻¹) | rms error (kcal/mol/Å) | $\Delta$ | vs default |
|---|---:|---:|---:|---:|---:|---:|
| TYK2, $R_L$ = 9 | 9 (default) | 70³ | 0.347046 | 0.014833 | 6.109e-4 | 1 |
| | 7.0 | 90³ | 0.446202 | 0.021427 | 8.826e-4 | 1.445 |
| | 7.0 | 96³ | 0.446202 | 0.015375 | 6.333e-4 | 1.037 |
| | 7.0 | 96³, `"P3M"` | 0.446202 | 0.014691 | 6.051e-4 | 0.990 |
| | 7.0 | 98³ | 0.446202 | 0.013974 | 5.756e-4 | 0.942 |
| | 7.5 | 84³ | 0.416455 | 0.019648 | 8.093e-4 | 1.325 |
| | 7.5 | 90³ | 0.416455 | 0.013518 | 5.568e-4 | 0.911 |
| | 8.0 | 80³ | 0.390427 | 0.016873 | 6.950e-4 | 1.138 |
| | 8.0 | 84³ | 0.390427 | 0.013146 | 5.415e-4 | 0.886 |
| JAC, $R_L$ = 8 | 8 (default) | 54³ | 0.390427 | 0.032272 | 1.426e-3 | 1 |
| | 7.5 | 60³ | 0.416455 | 0.031324 | 1.384e-3 | 0.971 |
| | 7.0 | 64³ | 0.446202 | 0.037079 | 1.638e-3 | 1.149 |
| | 7.0 | 70³ | 0.446202 | 0.023533 | 1.040e-3 | 0.729 |
| | 6.5 | 72³ | 0.480525 | 0.034508 | 1.525e-3 | 1.069 |
| | 6.5 | 80³ | 0.480525 | 0.020465 | 9.043e-4 | 0.634 |

The defaults agree with an independent NumPy evaluation of the same frames to four digits (0.01483 and 0.03227 kcal/mol/Å).

**Predicted.** `mdir check` prints, with `coulomb_cutoff` below `cutoff`, the rms force error that two published estimates give for $N$ charges at uncorrelated places:

- the real space, $2 f S e^{-\beta^2 R_Q^2}/\sqrt{N R_Q V}$, with $S = \sum_i q_i^2$ [[KolafaPerram1992]](../references.md#kolafaperram1992);
- the mesh, $f S\sqrt{Q/(NV)}$, with $Q$ the error functional of analytic differentiation of docs/pme.md, Section 1.1, for the influence function the kernels take [[DesernoHolm1998]](../references.md#desernoholm1998).

It prints the same estimate for the run without the key ($\beta$ at `cutoff`, the grid of `max_spacing` even where `grid` is given), and warns with `coulomb_cutoff_error` when the first is larger. On 4,000 random charges of $\pm1$ in a 32 Å cube ($\beta$ = 0.39 Å⁻¹, 16³ to 32³), the measured mesh error is 1.06 to 1.10 times the estimate. On the two proteins in water it is 0.21 to 0.39 times the estimate, and the factor grows with $\beta$ and with the spacing of the grid (TYK2: 0.210 at the default, 0.223 to 0.268 at $R_Q$ = 7 to 8 Å; JAC: 0.256, then 0.271 to 0.385 at $R_Q$ = 6.5 to 7.5 Å). The estimate therefore puts a split cutoff too low against the default. For example, TYK2 at 7 Å on 96³ is predicted 0.896 times the default and measured 1.037 times. It is reported as the error of uncorrelated charges, not as a bound for molecular systems; the warning catches only the larger misses (TYK2 7 Å on 90³, predicted 1.134 and measured 1.445). In a small, dilute box the real-space part dominates, and it grows as $R_Q^{-1/2}$ at a fixed tail: there the warning comes at any grid.

## 4. The TOWERS screen

The role analysis of D480 gains one atom, "the pair lies at $r^2 \ge R^2$", which a select on $r^2 < R^2$ takes on its other branch. The analysis then proves, for the pair region of the topology, that beyond $R_Q$ a pair contributes only if its particles share the Lennard-Jones role. The screen of each 32-source group keeps a source when it lies within the near limit of $R_Q$ and shares a role with the target, or within the limit of $R_L$ and shares the Lennard-Jones role. The near test reuses the residual of the matrix screen, shifted by the difference of the two limits, so it adds four additions and one bit vote per fragment. AUTO takes the roles when two particles of the setup frame share no role beyond $R_Q$ (in TIP3P water, every hydrogen).

## 5. Validation and measurements

**Default to the bit.** With the key absent, and with `coulomb_cutoff = cutoff`, the emitted module and the lowered program are byte-identical to `main`'s. This holds for TYK2 on TOWERS with a pinned shape and for JAC on the CPU in double precision. Under AUTO the shape trial may choose another shape than a cached one; that comes from the cache, not from the program. `test/Driver/coulomb-cutoff.test` compares the emitted modules of three waters with and without the key equal to `cutoff`.

**Tests.**

- `test/Driver/coulomb-cutoff.test`, on the CPU in double precision: three OPC waters with $\beta$ of 9 Å given, so that $\mathrm{erfc}(\beta R_Q) = 6.94\times10^{-2}$ at $R_Q$ = 3.7 Å. The direct sum agrees with the Ewald sum of `test/Driver/Inputs/ewald_reference.py` at $R_Q$ to the eight digits printed, without the shift (−14.462197 kcal/mol) and with it (−11.590334); the Lennard-Jones (including an O–O pair at 4.367 Å, in the shell), the excluded pairs, the reciprocal sum and the self term keep the values of the run without the key. The trace of the virial agrees with $-dU/d\lambda$ to $2.0\times10^{-5}$. It also holds each refusal of Section 1 and the warning of Section 3.
- The same test: at $R_Q$ = 1.2 Å every excluded pair of the waters lies beyond $R_Q$, and the excluded term keeps the value of the Ewald sum; in alanine dipeptide in OPC at $R_Q$ = 2.0 Å, 68 of the 98 excluded pairs of the solute and all its 41 1-4 pairs lie beyond $R_Q$, and the excluded and 1-4 terms keep the values of the run without the key.
- `test/Driver/coulomb-cutoff-python.test`, on the CPU: `System.coulomb_cutoff` and its refusals (above the cutoff, 0, negative, without PME, PROLATE, `RigidUnits.On`), the key of the cache of the skins (with $R_Q$ only when it splits), and the fingerprint: a split run continues only with the same $R_Q$, in Python, in `mdir run`, and across the two; equal to the cutoff it continues the run without the key.
- `test/Driver/coulomb-cutoff-gpu.test`, through `System.coulomb_cutoff`: alanine dipeptide in OPC water, $R_L$ = 9 Å, $R_Q$ = 5 Å, $\beta$ of 9 Å given. The split changes the forces by $6.0\times10^{-2}$ of their rms. Against the CPU in double precision, the rms force difference over the rms force is:

| Path | Measured | Bound |
|---|---:|---:|
| CPU, mixed | 3.1e-6 | 5e-5 |
| GPU matrix, double | 8.6e-12 | 1e-9 |
| GPU matrix, mixed | 3.1e-6 | 5e-5 |
| GPU groups, mixed | 3.1e-6 | 5e-5 |
| TOWERS, mixed, MMA screen, roles ON, OFF, AUTO (AUTO takes them) | 2.5e-6 | 5e-5 |
| TOWERS, mixed, scalar screen, roles ON, OFF | 2.5e-6 | 5e-5 |

The potential energy and the virial are held to the same bounds (measured at most 3.5e-6 in mixed precision, 2.3e-12 in double). With `POTENTIAL_SHIFT`, which changes the potential by −408 kJ/mol here and not the forces or the virial, the GPU matrix and TOWERS with the roles agree with the shifted reference to 3.4e-6. In TIP3P water (403 molecules, cutoff 7 Å, $R_Q$ = 5 Å), where every site carries a charge, AUTO takes the roles by the rule of the near radius alone (`near_radius` 5 Å, the Lennard-Jones the only role beyond it); AUTO, ON and OFF agree with the CPU in double precision to 2.1e-6, and ON with OFF to 9.8e-4 kJ/mol/nm. Without the key AUTO leaves the roles off.

With either screen, the roles ON and OFF differ by at most 4.9e-4 kJ/mol/nm in a force component (bound 1e-2; the Lennard-Jones of two oxygens between 5 and 9 Å is 0.07 to 0.8 kJ/mol/nm). With the key equal to `cutoff`, the forces are those without it to the bit on the CPU in double precision, and within 9.6e-8 of the rms force on the GPU in mixed precision, where two runs without the key differ by 1.2e-7 (the order of the atomic sums).

**Forces on TYK2.** $R_Q$ = 7 Å, 96³, one step with constraints off, TOWERS in mixed precision with the roles of Section 4 differs from the CPU in double precision by 1.0e-4 of the rms force. The same holds without the roles. The two GPU runs differ by 1.8e-7, the run-to-run noise of the atomic sums.

**Speed.** RTX 4090, TOWERS with the AUTO shape, NVT Langevin, 2 fs, mixed precision. The step is the mean of four runs in two exclusive jobs, interleaved with `main`, each the rate over the last third of a run. Only settings whose measured error is at most the default's (Section 3) are listed. Within one job, two runs of one setting differ by up to 1.3 µs; the second job ran 3 to 4 µs slower than the first for every setting, so the ratios are taken within each job. TYK2 at 7.5 Å on 90³ is 0.993 and 0.990 of `main` in the two jobs (1.4 and 2.2 µs a step), the one setting faster in both; at 8 Å on 84³ it is 0.999 and 0.996. At 7 Å on 96³, whose error is 1.037 times the default's, the step was 0.982 of `main`'s in one job.

| System | Setting | µs/step | vs `main` |
|---|---|---:|---:|
| TYK2 | `main`, 9 Å, 70³ | 208.9 | 1 |
| | 7.0 Å, 98³ | 209.9 | 1.005 |
| | 7.0 Å, 96³, `"P3M"` | 217.2 | 1.040 |
| | 7.5 Å, 90³ | 207.2 | 0.992 |
| | 8.0 Å, 84³ | 208.3 | 0.997 |
| JAC | `main`, 8 Å, 54³ | 107.7 | 1 |
| | 7.5 Å, 60³ | 110.9 | 1.030 |
| | 7.0 Å, 70³ | 112.2 | 1.042 |

The TOWERS force kernel, from a trace of 8,000 steps:

| System | Setting | Roles | Kernel (µs/step) |
|---|---|---|---:|
| TYK2 | `main`, 9 Å | off | 87.7 |
| | 7.0 Å, 96³ | on | 74.1 |
| | 7.0 Å, 96³ | off | 88.0 |
| JAC | `main`, 8 Å | off | 31.1 |
| | 7.0 Å, 70³ | on | 31.1 |
| | 7.0 Å, 70³ | off | 30.8 |

The screen removes about 43% of the pairs that are evaluated on TYK2 and 27% on JAC, but the cells, the stage and the screen keep the size of $R_L$. The kernel loses 14 µs on TYK2 and nothing on JAC, and the finer mesh costs about as much.

## 6. Why the split does not pay, and what was not built

The split saves pair work only if the cells shrink with $R_Q$. A second cell layout for the Lennard-Jones pairs between $R_Q$ and $R_L$ was estimated before it was built, against a bound of 0.933 times the step of `main` (a gain of about 7%). RTX 4090, TOWERS with the AUTO shape, NVT, mixed precision, 2 fs; each step the mean of two runs in one exclusive job, kernel times from traces of 6,000 steps. These numbers come from one job and are compared only with the `main` of that job.

| TYK2 (48,940 atoms, 19,440 with Lennard-Jones) | Step (µs) | TOWERS force (µs) | PME (µs) |
|---|---:|---:|---:|
| `main`, 9 Å, 70³ | 207.2 | 88.0 | 45.3 |
| Both cutoffs at 7 Å, 98³: the least the split could cost, with no Lennard-Jones beyond 7 Å | 184.4 | 50.6 | 59.6 |
| The particles with Lennard-Jones alone, at 9 Å: a stand-in for the second layout | | 40.5, with 5.0 of packing and 2.5 of the finish | |

- The bound, 0.933 × 207.2 = 193.3 µs, leaves 8.9 µs for the second layout. The stand-in costs about 48 µs, which predicts a step of about 232 µs.
- Most of that cost is the capacity of the cells. The particles with Lennard-Jones are dense in the protein (about 0.1 Å⁻³) and sparse in the water (about 0.033 Å⁻³, the oxygens). The capacity is set by the fullest cell (D461), so a typical tile is about a third full: 29 ps per pair, against 11.7 ps in `main`.
- Even an ideal second layout misses the bound. At the best cost per pair measured (11.7 to 14.4 ps), over only the 0.730 M pairs of the shell between 7 and 9 Å, with about 2 µs of packing, the step would be 194.9 to 206.4 µs.
- JAC misses before any cost of the shell: both cutoffs at 7 Å on 70³ take 107.5 µs against 106.7 µs for `main`. The force kernel drops from 31.2 to 27.7 µs, and PME rises from 27.9 to 32.0 µs.

The Lennard-Jones terms between the two cutoffs cost about as much as the shorter Coulomb cutoff saves, and the finer mesh that keeps the error takes the rest. The split could pay only where those terms are almost free: with a shorter Lennard-Jones cutoff, which is a choice of the force field, or with the Lennard-Jones beyond $R_Q$ on a mesh, a combination with `lennard_jones = "PME"` that this decision refuses. No second layout is built.

So the default leaves the key off, and no automatic choice takes it. The key is kept for a user who wants a real-space Coulomb cutoff shorter than the Lennard-Jones cutoff: to compare with a setup that uses one, or to study the accuracy of the split. Its cost is the test on $r^2$ in the pair term and the second limit of the TOWERS screen, both emitted only when the key is below `cutoff`.

## 7. Open

- The drift of the energy in NVE with a split was not measured. $\beta$ from the tolerance at $R_Q$ keeps $\mathrm{erfc}(\beta R_Q)$ equal to the default's $\mathrm{erfc}(\beta R_L)$; the energy a pair carries across the cutoff is larger by $R_L/R_Q$, and the jump of its force by $(R_L/R_Q)^2$ (Section 1). `POTENTIAL_SHIFT` is the setting for a run at constant energy (docs/pme.md, Section 4).
- The estimate of the run without the key takes the grid of `max_spacing` even where `grid` is given, so it is not the run that removing the key gives. It compares the split with the default mesh, which is the comparison that matters when the split needs a finer grid; whether it should take the given grid instead is open.
- The uniform capacity of the cells of TOWERS (D461) may also slow ordinary runs of dense solutes; to be filed as its own issue.
