# D[barostat-work-auto]

Recorded at its merge.

**`[barostat] work = "AUTO"`, the default, takes the Trotter closing steps of C-rescale where the gain $G_P$ of one scaling on the pressure of the bonds that are not constrained is at most 0.5, and the exact ones above it.** `mdir check` and the log estimate $G_P$ and warn above 0.5 under a Trotter count and above 1.0 under any count. Issue #1084, the maintainer's ruling of 2026-11-29, options (a), (b), and (e).

## 1. Why

`work` chooses the closing steps of a period as well as the count of the work (#1084, item 1).
- `TROTTER` and `TROTTER_FIRST_ORDER` take the strain from the pressure at $\mathbf x_{n+1}$ and scale at $\mathbf x_{n+3/2}$, half a step later.
- `EXACT` scales where the pressure was measured and evaluates again.

With bonds that are not constrained the scaling stretches them with the cell. The bond part of the pressure then responds with the affine modulus of the bonds, about 25 times $1/\beta_T$ for flexible water. The Trotter steps sampled flexible water 2.2 K too warm, with a 0.67% larger volume, at $\tau_P$ 1 ps, interval 50, and 1 fs.

## 2. The gain

The derivation is in the white paper, Section 6.4, and docs/dynamics.md, Section 2.4.

$G_P$ is the largest eigenvalue of
$\Gamma_{\xi\zeta} = \frac{f_\zeta}{3\lvert\mathcal A_\xi\rvert}\sum_{a\in\mathcal A_\xi}\sum_{b\in\mathcal A_\zeta}c\sum_ik_ir_{0,i}^2(1 + 2\delta_{ab})/(15V)$
over the channels of the coupling, with $f_\xi = \beta_\xi N_P\Delta t/\tau_P$.
- The sum is over the harmonic bonds and the terms of Urey and Bradley that the readers leave after the constraints.
- $V$ is the volume of the input cell.
- For isotropic coupling, $G_P = \beta_T c\sum_ik_ir_{0,i}^2N_P\Delta t/(9V\tau_P)$.

The estimate is a rule of the input files and the control file. A continuation therefore resolves it as the run did. The code is `lib/Driver/BarostatGain.cpp` (`resolveBarostatWork`).

## 3. The limits, measured

On 1618 flexible TIP3P waters (semi-isotropic coupling, leapfrog, mixed precision, RTX 4090), each point is three seeds of 1 ns per count, with 100 ps left out. The table is in the white paper, Section 6.4.

At 1 fs and interval 50, `TROTTER` minus `EXACT` in $\langle T\rangle$:

| $G_P$ | Difference (K) |
|---|---|
| 0.305 | +0.13 ± 0.12 |
| 0.610 | +0.09 ± 0.11 |
| 0.813 | +0.16 ± 0.07 |
| 1.016 | +0.40 ± 0.10 |
| 1.219 | +2.17 ± 0.15, with $\langle V\rangle$ +0.67 ± 0.02% |

- At 0.5 fs (interval 50) the differences at 0.610, 0.305, and 0.152 are within 0.03 ± 0.14 K. At interval 100, $G_P$ = 1.219, the difference is 0.15 ± 0.11 K. The 1 fs data, the worst case, set the limits.
- `EXACT` against runs without a strain (299.95 ± 0.11 K): +0.12 ± 0.13 K at 0.61 and +0.18 ± 0.12 K at 0.81, neither resolved; +0.35 ± 0.14 K at 1.02 and +0.52 ± 0.14 K at 1.22.

The limits:
- **Trotter, 0.5.** It is 1.6 times below the smallest gain with a resolved bias (0.81) and 1.2 times below the largest without one (0.61).
- **Exact, 1.0.** It has no margin: the exact steps are resolved above the runs without a strain at 1.02, and nothing was measured between 0.81 (not resolved) and 1.02. The ruling named one limit, that of the Trotter steps. This second one only warns; it is an open question of the PR.

## 4. Constrained runs keep `TROTTER`, at the rate of `main`

With hydrogen bonds and rigid water constrained:

| System | $G_P$ |
|---|---|
| JAC NPT | 0.074 (0.149 at 4 fs) |
| Factor IX NPT | 0.046 |
| Cellulose NPT | 0.152 |
| The 34,779-atom protein–DNA system of #1073 (2 fs, $\tau_P$ 1 ps, interval 50) | 0.239; without constraints, 1.339 |

On JAC, three seeds of 1 ns per count, `TROTTER` minus `EXACT`:
- At the settings of the suite: −0.01 ± 0.04 K and +0.01 ± 0.03% in $\langle V\rangle$.
- At $\tau_P$ 0.33 ps ($G_P$ = 0.451, below the limit): +0.02 ± 0.01 K and +0.01 ± 0.03%.

`mdir emit` of the four NPT systems of the suite and of the constrained protein–DNA system is byte for byte that of `main` at the base c757144f6. At any base it is that of `work = "TROTTER"`, which `barostat-work-auto.test` checks on rigid water. On the protein–DNA system without constraints, AUTO emits `main`'s program of `work = "EXACT"`.

Timings on an RTX 4090, two jobs, with `main` (code of f1976b2bf, the base c757144f6 differing only in docs) and the branch before its rebase interleaved:

| System | `main` (ns/day) | Branch (ns/day) |
|---|---|---|
| JAC NPT | 1404.8, 1350.4 | 1401.9, 1348.9 |
| Protein–DNA NPT | 733.8, 712.0 | 732.6, 712.7 |

The differences are within 0.2%.

## 5. The record and the keys

- `requested`, `value`, `category` (`"rule"`), `reason`, `gain`, and `inputs` (`coupling`, `bonds`, `stiffness_kj_mol`, `volume_nm3`, `rate`, `channel_gains`, `trotter_limit`, `exact_limit`) appear in:
  - `mdir check --json` (`run.barostat_work`);
  - the log line `MDIR: barostat_work`;
  - the manifest (`resolved_choices.barostat_work`, docs/run-manifest.schema.json).
- `mdir pin` writes `[barostat] work`.
- In Python, `BarostatWork.Auto` is the default. `Program.plan["barostat"]` adds `work_requested`, `work_reason`, and `gain`, and the model warns as `mdir check` does.
- The warnings `barostat_gain_trotter` and `barostat_gain` never refuse a run.

## 6. The fingerprint holds the resolved work

The maintainer's ruling on #1093 (2026-11-30): with a barostat, the fingerprint of a checkpoint holds `[barostat] work` as resolved, `"TROTTER"` or `"EXACT"`, whether the file gives the key or not. The file's spelling stays its written form. The Python model records it the same way.

A continuation under AUTO that would take other closing steps than its checkpoint is therefore another run:
- `--continue` refuses it, unless `--force` is given;
- a run from `checkpoint` of `[input]` notes it and evaluates the forces and the barostat's state at its first step.

`barostat-work-auto-continue.test` checks a flexible checkpoint written with `work = "TROTTER"` and continued under AUTO, which is refused with `[barostat] work: "TROTTER" -> "EXACT"`. It also checks that a constrained one continues.

A checkpoint written before this decision holds no entry of the work when its file gave none. Its run took the default of then, the Trotter closing steps, and the comparison reads a missing entry beside `[barostat] method` as `"TROTTER"`. This reads what the old file meant; it is not a shim. A constrained run that AUTO keeps on `TROTTER` continues such a checkpoint, and a flexible one that AUTO takes to `EXACT` shows the difference (`mdir-model-test --old-work`).

## 7. Left out

- Angles: an isotropic strain does not change them.
- Custom tuple terms, and the affine response of the intermolecular forces.
- A Trotter step that takes the pressure at the point of the scaling is #1092.
