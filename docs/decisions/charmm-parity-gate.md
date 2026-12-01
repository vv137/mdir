# D[charmm-parity-gate]

Recorded 2026-12-02.

**The comparison with CHARMM 51b1 runs on every path that MDIR offers for
its systems, with `coulomb_constant = "CHARMM"` (D472). A lit gate checks
each path against CHARMM's stored terms, on two inputs that a script in the
repository generates; it needs no CHARMM.** Issue #1047, part (ii).

## 1. The inputs of the gate

The systems of M1 (`scripts/validation/charmm/run.py`, phases `build` and
`hexagonal`) were packed by packmol and minimized in CHARMM. They cannot be
made again without CHARMM, and their files are too large to commit
(1.7 MB of coordinates for Trp-cage). The gate takes two other inputs,
written by `scripts/validation/charmm/parity.py generate`:

| Input | Contents | Cell | Particles |
|---|---|---|---:|
| `trpcage` | Trp-cage (NLYIQWLKDGGPSSGRPPPS) in CHARMM36m, its coordinates from `trpcage-peptide.txt` (304 atoms, the peptide of the M1 build); 3,977 waters on the sites of a 25 × 13 × 13 lattice farther than 3 Å from the peptide; 6 Na⁺ and 7 Cl⁻ on sites spread over the lattice | 76 × 40 × 40 Å | 12,248 |
| `hexwater` | 1,452 waters on an 11 × 11 × 12 lattice of the cell, in CHARMM's symmetric frame (the rows of $G^{1/2}$) | hexagonal, 36, 36, 38 Å, γ = 120° | 4,356 |

The waters are TIP3 residues whose geometry is away from the minimum of
the bonds and the angle (O–H 1.0 and 0.9425 Å, H–O–H 103.3°), so that
these terms count, and each takes one of the 24 rotations of the cube by a
fixed rule. The script uses neither random numbers nor the functions of
the mathematical library: the files are the same text on every machine.

**The PSF is made from the RTF** in `CHARMM_TOPPAR`, as `generate ...
setup` makes it: the residues and the patches NTER and CTER, the angles and
dihedrals of the peptide from its bonds (`AUTO ANGLES DIHE`), and those of
water and ions without (`noangle nodihedral`, the explicit angle of TIP3).
`run.py --phases gate` has CHARMM generate the PSF of the same sequence
and compares the two: the type, charge, and mass of each atom, and the
bonds, angles, dihedrals, impropers (in order), and cross-terms of CMAP.
They are the same; a difference stops the phase. Nothing of CHARMM's files
is in the repository: the PSF is written at the time of the test from the
RTF that the validation reads.

## 2. The reference

`run.py --phases gate` reads the generated files in CHARMM 51b1 (PME with
κ = 0.34 Å⁻¹, order 6, grids 80 × 40 × 40 and 36 × 36 × 40, VFSWITCH 10 to
12 Å) and stores each term, with all the digits CHARMM keeps (`format
(F20.12)` and `incr`; some terms, BOND among them, are kept to nine
digits), in `scripts/validation/charmm/parity-reference.json`, with the
baselines of Section 3. The phase writes the same for the M1 systems where
they were built, and `--phases parity` runs every path on all four.

The terms compared: bonds, angles, Urey–Bradley, dihedrals, harmonic
impropers, CMAP, the Lennard-Jones with its 1–4 pairs (VDW + IMNB), the
reciprocal (EWKS) and self (EWSE) Coulomb terms, the direct and excluded
Coulomb terms together (ELEC + IMEL + EWEX), and the whole Coulomb energy.
The direct and excluded terms are compared as a sum because the programs
divide them differently: CHARMM counts the pairs three bonds apart with
$\mathrm{erfc}$ in ELEC and their $\mathrm{erf}$ in EWEX, MDIR counts the
whole $1/r$ of these pairs in "Coulomb 1-4".

## 3. The bounds

Declared before the GPU rows were measured. For a term with CHARMM
components $c_i$, $S = \sum_i \lvert c_i\rvert$.

- **Double precision.** $10^{-6} S$ plus the printed quanta: half a unit
  in the ninth significant digit of each CHARMM component, and
  $5\times10^{-7}$ for each MDIR component (six decimals). The double paths
  compute the sums of CHARMM with the same parameters; the relative part
  allows for CHARMM's real-space $\mathrm{erfc}$, interpolated from a
  table by a cubic spline (`doc/ewald.info`), and is 25 times the
  4 × 10⁻⁸ that M1 measured on the hexagonal cell.
- **Mixed precision.** The double bound, plus $4\,\varepsilon_{32} S$
  ($\varepsilon_{32} = 2^{-23}$, the rounding of the f32 arithmetic and
  sums, the ruling of 2026-11-26 for mixed against double), plus $3B$:
  $B$ is the larger change of the term in double on the CPU when every
  coordinate moves by $\pm\delta$, $\delta$ half a unit in the last place of
  f32 at the longest edge of the cell (3.8 × 10⁻⁶ Å for 76 Å, 1.9 × 10⁻⁶ Å
  for 38 Å), with two fixed patterns of signs. Positions in f32 carry this
  error whatever the frame of the run; the factor 3 is that of a rounding
  baseline (tolerance principles, 2026-11-09).
- **The prolate split**, whose real, reciprocal, and self terms are not
  CHARMM's: the whole Coulomb energy only, with the bound of its
  precision, plus $3M$, plus $\eta S$. $M$ is the error of CHARMM's own
  mesh, the difference of MDIR's Gaussian sum at CHARMM's parameters from a
  converged one (tolerance $10^{-10}$, spacing 0.5 Å, order 8) on the CPU in
  double; $\eta = 10^{-5}$ is the default tolerance of the prolate split,
  continuity 0, its six-point prolate window, and its grid from its
  aliasing estimate (D266).

The constants of MDIR and CHARMM differ by $2.38\times10^{-5}$ of each
Coulomb component, above every Gaussian bound: the gate runs the Gaussian
paths without the key as well, and they must fail in the Coulomb terms and
only there. The prolate row cannot tell the constants apart: the shift of
the whole Coulomb energy (0.16 kcal/mol for `trpcage`) is below CHARMM's
own mesh error (0.49 kcal/mol). That row checks the split, not the
constant.

## 4. The paths

A path is a target, a precision, a neighbor structure, and a variant. The
checker reads the run's manifest and fails a row whose target, precision,
structure, PME kernel, `term_streams`, or Coulomb constant is not the one
the row names, so that a path that falls back to another is not counted
twice.

- CPU: the matrix in double and mixed precision (the groups and TOWERS
  are for a device).
- GPU: the matrix and the groups in double and mixed precision; TOWERS in
  mixed precision (D428 takes mixed precision only); `term_streams =
  "TERMS"` (D449) on the groups and on TOWERS, which runs the tuples on a
  stream of their own; the prolate split.
- Not compared here: `step_graph` (SPANS, D448) and `coupling_step`
  (D452). Both act on the steps of a run, and a run of no steps issues the
  same kernels with or without them; they are left for the dynamics part
  (#1046).

## 5. The gate

`test/Driver/charmm-parity.test` (the CPU paths) and
`test/Driver/charmm-parity-gpu.test` (`REQUIRES: cuda`, the GPU paths)
generate the inputs, run each path, and compare it with the stored terms;
each also runs two Gaussian paths without the key, which must fail. They
take the lit feature `charmm-toppar`, set when `CHARMM_TOPPAR` names a
directory that holds `top_all36_prot.rtf`, `par_all36m_prot.prm`, and
`toppar_water_ions.str` (`docs/environment.md`); without it they are
unsupported.

No file format, default, or key of the control file changes.
