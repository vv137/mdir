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
- the energy of generalized Born, $-f\,\tau\, q_i q_j / f_\text{GB}$, and
  its Debye screening (below);
- the name `coulomb` of the expressions of `[[energy.pair]]`, in the
  kernels and in the tails of the correction for the dispersion;
- the frame evaluator's constants (the gradient in the charges of the PME
  self and background terms) and the estimate of `mdir check` for the
  jump of the energy at the cutoff.

The virial follows: the virial of each of these terms is computed from
the same products. Lennard-Jones, LJPME, and the bonded terms do not take
$f$ and do not change.

The Debye screening of generalized Born, $\kappa^2 = 8\pi f N_A
10^{-24} c/(R\,\varepsilon_r T)$, takes the same $f$ (the maintainer,
2026-12-01: one value everywhere): the header's coefficient is multiplied
by $f/f_0$, which is exactly 1 for the default. Since $\kappa \propto
\sqrt f$, `"CHARMM"` makes $\kappa$ larger by $\sqrt r - 1 = 1.19\times10^{-5}$
and `"AMBER"` smaller by $1.73\times10^{-5}$; on the dipeptide with OBC2
and 0.1 mol/L of salt (CPU, double), the generalized Born term with
`"CHARMM"` is −2110.872827 kcal/mol, against −2110.872817 for $r$ times the
default's alone: the screening adds $-1.0\times10^{-5}$ kcal/mol
($4.7\times10^{-9}$ of the term).

## 3. Records

- The checkpoint fingerprint holds the constant as resolved, as D469 does
  for `[barostat] work` (the maintainer, 2026-12-01): no entry for MDIR's
  constant, so that `"MDIR"`, an omitted key, and the checkpoints written
  before the key are one physics; otherwise
  `[energy] coulomb_constant` with the value in kcal Å mol⁻¹ e⁻² (the
  shortest text of its double), so that `"CHARMM"` and `332.0716` are one
  constant. The file's spelling is kept as written. `--continue` under
  another resolved value is refused, as for any other key of `[energy]`,
  unless `--force`.
- The manifest's `effective` records `coulomb_constant` (the value in
  kcal Å mol⁻¹ e⁻²) and `coulomb_constant_source` (`"MDIR"`, `"CHARMM"`,
  `"AMBER"`, or `"NUMBER"`) for every run, and so does the `run` object of
  `mdir check --json`. These two keys are new in a run without the key as
  well; the other outputs of such a run are unchanged.
- The log names the constant where the key is given:
  `MDIR: Coulomb constant 332.0716 kcal Ang/mol/e^2 (CHARMM)`. A run
  without the key prints what it printed before.

## 4. Python

`mdir.System.coulomb_constant` (the maintainer, 2026-12-01) takes a preset
name, `"MDIR"` (the default), `"CHARMM"`, or `"AMBER"`, without regard to
case and read back in upper case, or a positive finite number in
kJ nm mol⁻¹ e⁻², the unit of the model's other quantities (a quantity of
`openmm.unit` is converted). The model builds the same `Control` as the
control file: a number $x$ enters as $x$ kJ nm mol⁻¹ e⁻² exactly, and is
recorded as $x/0.4184$ kcal Å mol⁻¹ e⁻². Its fingerprint follows the
control file's rule. Unknown names, zero, negative and non-finite numbers,
and booleans are refused.

`mdir check` does not yet note an input format whose program uses another
constant (the issue's "may note"); that is left open.

## 5. Validation

`test/Driver/coulomb-constant.test` (CPU) and
`test/Driver/coulomb-constant-gpu.test` (RTX 4090) use the dipeptide in
water (1,168 particles, PME, cutoff 9 Å). Two checks are made.

**The terms against the ratio of the constants**
(`test/Driver/Inputs/coulomb_constant.py`, one step of $10^{-6}$ ps):

- **Coulomb terms.** Every term of the log whose name begins with
  "Coulomb" (direct, 1-4, excluded, reciprocal, self) equals $r E_0$, with
  $r = f/f_0$ = 1.0000237512 for `"CHARMM"` and 0.9999653808 for
  `"AMBER"`.
  - In double precision this holds to the printed digits: the largest
    relative deviation is $6.5\times10^{-9}$, set by the six printed
    decimals of the 1-4 term.
  - In mixed precision it holds to $8\times10^{-8}$, about one rounding
    error of binary32. It is not to the printed digits. The constant
    itself rounds in f32: the ratios of the f32 constants differ from $r$
    by $2.9\times10^{-8}$ (CHARMM) and $2.4\times10^{-8}$ (AMBER). The
    f32 sums add the rest.
- **Other terms.** Lennard-Jones, the bonded terms, and the dispersion
  are unchanged at the printed digits.
- **Forces and virial.** They lie on the line through the default and the
  run with $2f_0$, relative to their largest magnitudes:
  - in double, within $10^{-12}$ (forces) and $2\times10^{-10}$ (virial);
  - in mixed, within $8\times10^{-7}$ and $1.1\times10^{-7}$.
- **Where.** On the CPU: PME in double and mixed, and the reaction field
  and a plain cutoff in double. On the GPU: PME on MATRIX, GROUPS, and
  TOWERS in mixed, and on MATRIX in double.

**An invariance that a path left on $f_0$ fails**
(`coulomb_constant_invariance.sh`, `compare_states.py`). A copy of the
`prmtop` has its charges ten times larger (the same digits with the
exponent raised by one), and the run takes `coulomb_constant` = $f_0/100$.
This defines the same forces and energies, while any path that ignored the
key would be off by a factor of 100.

- **The run.** Ten steps of 1 fs, with energies at the last step only, so
  that the steps between take the force-only routes.
- **The result.** Each run reproduces the default's forces, positions, and
  velocities:
  - within $10^{-11}$ of their largest magnitudes in double (bound
    $10^{-9}$);
  - within $10^{-4}$ in mixed (bound $10^{-3}$), where the f32 rounding of
    the forces, different for the two charge sets, grows over the steps.
- **Where.** CPU double and mixed; GPU MATRIX and TOWERS in mixed, and
  MATRIX in double.

**The default is unchanged.**

- **Same IR.** `mdir emit` of a run without the key is byte-identical to
  that of `main`, at the lowered stage:
  - CPU: PME in double and mixed, the reaction field, a plain cutoff,
    OBC2 generalized Born with salt, and a pair term that names `coulomb`;
  - GPU: PME on MATRIX and GROUPS in mixed and double, and TOWERS in
    mixed.
- **Same checkpoint.** `"MDIR"` gives the default's checkpoint bit for
  bit.
- **Outside the lit tests.** With `"CHARMM"`, the generalized Born term
  and a pair term that names `coulomb` scale by $r$ to the printed digits
  (CPU, double). This was checked by hand.

**Python** (`test/Driver/python-coulomb-constant.test`, CPU, double,
deterministic): `"CHARMM"`, and the same constant as the number
$332.0716 \cdot 0.4184$ kJ nm mol⁻¹ e⁻², and `"AMBER"` give the state of
`mdir run` with the preset after ten steps to the bit; `"MDIR"` gives the
default's to the bit; the refusals.

**Refusals and records.** The tests cover each refusal (0, −332, `inf`,
`nan`, `"GROMACS"`, an array, a boolean), `--continue` (`"MDIR"` continues
an omitted key, `332.0716` continues `"CHARMM"`, another resolved value is
refused both ways and continues with `--force`), the log line, the manifest, and `mdir check` (text and JSON).
