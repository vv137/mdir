# D[coulomb-constant]

Recorded 2026-12-01.

**`[energy] coulomb_constant` sets the Coulomb constant $f$ of every
electrostatic term: MDIR's own by default, a preset of CHARMM or Amber, or
a number.** Issue #1047, part (i); the maintainer's ruling of 2026-11-28.

## 1. The key

| Value | $f$ (kcal Å mol⁻¹ e⁻²) | Source |
|---|---:|---|
| not given, or `"MDIR"` | 332.06371307417066 | $N_A e^2/(4\pi\varepsilon_0)$ from the SI definitions and CODATA 2022 (`include/mdir/Support/PhysicalConstants.h`, [conventions.md](../conventions.md), Section 1) |
| `"CHARMM"` | 332.0716 | CHARMM 51b1, `CCELEC_charmm` of `source/ltm/consta_ltm.F90`, the value that `ffield_ltm.F90` sets by default |
| `"AMBER"` | $18.2223^2$ = 332.05221729 | Amber 26, `AMBER_ELECTROSTATIC` = 18.2223 of `src/pmemd/src/constants.F90` and AmberTools `lib/constants.F90`: a `prmtop` stores each charge times it |
| a number | as given | a positive finite number in kcal Å mol⁻¹ e⁻² |

The names are read without regard to case, as the other choices of the
control file. Zero, a negative number, `inf`, `nan`, an unknown name, and
a value of another type are refused with a message that lists what the key
takes. The two programs are compatibility references: their values were
read in their sources, and no code of theirs is used.

`"AMBER"` is computed as `18.2223 * 18.2223` in f64, not written as a
rounded literal: MDIR reads a `prmtop`'s charge as `CHARGE / 18.2223`
([conventions.md](../conventions.md), Section 4), so the product of two
such charges times $f$ is then the product of the file's numbers, as in
sander and pmemd, up to the rounding of the divisions.

The default does not change, and it does not follow the format of the
input: a run that reads CHARMM's or Amber's files keeps MDIR's constant
unless the key names another. Where the key is not given (or is
`"MDIR"`), the builder takes the constant of the header itself, both in
kJ nm mol⁻¹ e⁻² and in the units of the control file, so that the programs
are those of before, bit for bit. Another value $f$ in kcal Å mol⁻¹ e⁻²
enters the builder as $f \cdot 4.184 \cdot 0.1$ kJ nm mol⁻¹ e⁻², the
conversion by which the header derives the control-file value.

## 2. Where it applies

Every term whose energy is proportional to $f$ takes the one value of the
run's `Control`:

- the direct sum of the Coulomb term, under a cutoff, PME (Gaussian or
  prolate kernel, with or without `coulomb_modifier`), and the reaction
  field, on every neighbor structure (MATRIX, GROUPS, TOWERS) and on the
  CPU and the GPU, since all of them lower the same IR of the builder;
- the reciprocal sum of PME (the `coulomb` attribute of
  `md.reciprocal_sum`, whose lowerings on the CPU and the GPU take it from
  the op);
- the self term and the term of the net charge of PME, the self term of
  the reaction field, and the terms of the excluded pairs;
- the pairs three bonds apart (their products $f q_i q_j s_C$, and
  $f s_C$ of the gradient in the charges);
- the Coulomb within the selection of `[free_energy]` and the λ-dependent
  constants of the self term;
- the energy of generalized Born, $-f\,\tau\, q_i q_j / f_\text{GB}$;
- the name `coulomb` of the expressions of `[[energy.pair]]`, in the
  kernels and in the tails of the correction for the dispersion;
- the frame evaluator's constants (the gradient in the charges of the PME
  self and background terms) and the estimate of `mdir check` for the
  jump of the energy at the cutoff.

The virial follows: the virial of each of these terms is computed from
the same products. Lennard-Jones, LJPME, and the bonded terms do not take
$f$ and do not change.

The Debye screening of generalized Born, $\kappa^2 = 8\pi f N_A
10^{-24} c/(R\,\varepsilon_r T)$, is not an energy prefactor but a
property of the solvent, and keeps the header's $f$ (Section 4).

## 3. Records

- The checkpoint fingerprint takes the key as written, among the keys of
  `[energy]` (physics): `--continue` with another value, or with the key
  added or removed, is refused as for any other key of `[energy]`.
  Presets are recorded in upper case.
- The manifest's `effective` records `coulomb_constant` (the value in
  kcal Å mol⁻¹ e⁻²) and `coulomb_constant_source` (`"MDIR"`, `"CHARMM"`,
  `"AMBER"`, or `"NUMBER"`) for every run.
- The log names the constant where the key is given:
  `MDIR: Coulomb constant 332.0716 kcal Ang/mol/e^2 (CHARMM)`. A run
  without the key prints what it printed before.

## 4. Open

- Python: `mdir.System` builds the `Control` of its runs with the default;
  a property of its own (and its unit) is left to a ruling.
- The Debye screening of generalized Born keeps the header's constant.
- `mdir check` does not yet note an input format whose program uses
  another constant (the issue's "may note").

## 5. Validation

`test/Driver/coulomb-constant.test` (CPU) and
`test/Driver/coulomb-constant-gpu.test` (RTX 4090), on the dipeptide in
water (1,168 particles, PME, cutoff 9 Å), with the checker
`test/Driver/Inputs/coulomb_constant.py`:

- every term of the log whose name begins with "Coulomb" (direct, 1-4,
  excluded, reciprocal, self) is $r E_0$ with $r = f/f_0$
  (1.0000237512 for `"CHARMM"`, 0.9999653808 for `"AMBER"`), to the
  printed digits in double precision (largest relative deviation
  $6.5\times10^{-9}$, the six printed decimals of the 1-4 term) and to
  $8\times10^{-8}$ in mixed precision, about one rounding error of
  binary32 (the constant and the sums in f32);
- every other term (Lennard-Jones, bonded, dispersion) is unchanged, bit
  for bit at the printed digits;
- the forces and the diagonal of the virial lie on the line through the
  default and the run with $2f_0$: in double precision within
  $10^{-12}$ (forces) and $2\times10^{-10}$ (virial) of their largest
  magnitudes, in mixed within $8\times10^{-7}$ and $1.1\times10^{-7}$;
- on the CPU with PME in double and mixed precision and with the reaction
  field in double; on the GPU with PME on MATRIX, GROUPS, and TOWERS in
  mixed precision and on MATRIX in double;
- `"MDIR"` gives the default's checkpoint bit for bit, and `mdir emit`
  of the default (module and lowered stages) is byte-identical to that of
  `main` for PME (CPU double and mixed, GPU mixed), the reaction field, a
  plain cutoff, OBC2 generalized Born with salt, and a pair term that
  names `coulomb`; with `"CHARMM"`, the generalized Born term and such a
  pair term scale by $r$ as well (CPU, double);
- the refusals (0, −332, `inf`, `nan`, `"GROMACS"`, an array, a boolean),
  `--continue` under another constant, the log line, the manifest, and
  `mdir check` (text and JSON).
