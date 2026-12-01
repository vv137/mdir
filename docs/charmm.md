# CHARMM force fields in M1

Status: kept current (last checked 2026-12-02); written 2026-10-02 with
D121 and D122, and Section 8 with D175. What a run of a CHARMM force field needs, what CHARMM
computes where its documentation leaves a choice open, what MDIR does, and
how the two were compared. CHARMM 51b1 served as a reference program only:
its energies were measured, as those of sander and GROMACS are (D58), and
nothing of it is in this repository. The formulas are those of the papers
cited.

## 1. What runs

A CHARMM system runs from its own files, a PSF with the files of its
parameters and a CRD (Section 4), or from a topology of GROMACS: the one
that CHARMM-GUI writes, a port of a force field such as `charmm27.ff` of
GROMACS, or a conversion of a PSF by ParmEd with the correction of
Section 4. The Python interface loads the same files by the same readers
(D191, [python-topology.md](python-topology.md)).

| Term | In the topology of GROMACS | In MDIR |
|---|---|---|
| Bonds | `[ bonds ]`, function 1 | `bonds` |
| Angles with a Urey–Bradley term between the outer atoms | `[ angles ]`, function 5: θ0, kθ, r13, k_UB | `angles` and `Urey-Bradley`, ½ k_UB (r₁₃ − r13)²; a term with k_UB = 0 is dropped |
| Proper dihedrals, several terms on one set of atoms | `[ dihedrals ]`, function 9 | `dihedrals` |
| Harmonic impropers | `[ dihedrals ]`, function 2: ξ0, k | `harmonic impropers`, ½ k (ξ − ξ0)², the difference taken in [−π, π) |
| CMAP | `[ cmaptypes ]`, `[ cmap ]` | `CMAP` [[MacKerell2004]](references.md#mackerell2004) (Section 6 of [tuples.md](tuples.md)) |
| Special Lennard-Jones of pairs three bonds apart | `[ pairtypes ]` | `Lennard-Jones 1-4` |
| Pair-specific Lennard-Jones (NBFIX) | `[ nonbond_params ]` | the table of the types |
| TIP3P with Lennard-Jones on its hydrogens | the parameters of the topology | nothing particular |

The control file of a CHARMM36 run:

```toml
[energy]
cutoff                 = 12.0
switch_distance        = 10.0
lennard_jones_modifier = "POWER_FORCE_SWITCH"
dispersion_correction  = "NONE"
electrostatics         = "PME"
```

## 2. What CHARMM computes

The CHARMM36 parameter files give their own nonbonded defaults, the same in
`par_all36m_prot.prm`, `par_all36_lipid.prm`, and `par_all36_na.prm`:
`vfswitch ctonnb 10.0 ctofnb 12.0 cutnb 14.0 e14fac 1.0`. The Lennard-Jones
force is switched off between 10 and 12 Å, there is no correction for the
dispersion beyond the cutoff, and the pairs three bonds apart are not
scaled; some types carry their own parameters for them instead. Amber force
fields are run differently: a plain cutoff of 8 to 10 Å with the
correction for the dispersion, and the pairs three bonds apart scaled
(1/1.2 and 1/2.0). A force field is fit with its truncation, so the
truncation is part of the force field; the reach of 12 Å also makes a
CHARMM system cost (12/9)³ ≈ 2.4 times the pairs of an Amber system at 9 Å.

Two particles at 3 to 12.5 Å in CHARMM 51b1 (ε = 0.238 kcal/mol,
R_min = 3.76 Å, from 10 to 12 Å; `scripts/validation/charmm/run.py`,
phase `pair`) settle what the documentation of CHARMM does not write out:

- **VFSWITCH is the force switch of Steinbach and Brooks**
  [[Steinbach1994]](references.md#steinbach1994), within 2.2 × 10⁻⁹ (the printed
  digits). Each inverse power r⁻ⁿ of A r⁻¹² − B r⁻⁶ is switched on its own:

  $$
  \Phi_n(r) = \begin{cases} r^{-n} - (r_s r_c)^{-n/2} & r \le r_s \\
  k_n \left(r^{-n/2} - r_c^{-n/2}\right)^2 & r_s < r < r_c \end{cases}
  \qquad k_n = \frac{r_c^{n/2}}{r_c^{n/2} - r_s^{n/2}}
  $$

  The force of each power is its own force times a switch that falls
  linearly in r^{n/2} from 1 at r_s to 0 at r_c, and the energy below r_s
  is shifted by a constant. CHARMM applies it to every nonbonded pair,
  those three bonds apart among them, with their own parameters.
- **The force switch of GROMACS is another function.** `vdw-modifier =
  force-switch` adds to the force of each power a cubic polynomial in
  r − r_s that makes the force and its slope vanish at r_c
  [[GromacsManual2025]](references.md#gromacsmanual2025). A rerun of GROMACS 2026.3 on the same two
  particles follows that polynomial; against VFSWITCH it differs by a
  constant below 10 Å (3.4 × 10⁻⁵ of the energy at 3 Å) and by up to 60%
  between 10 and 12 Å. The difference is small per pair but not per
  system: on the system of Section 5 the two switches differ by
  9.23 kcal/mol over the pairs that are not three bonds apart.
- **VSWITCH is the potential switch**
  S = (r_c² − r²)² (r_c² + 2r² − 3r_s²) / (r_c² − r_s²)³, a polynomial in
  r², within 2.8 × 10⁻⁹. It is not the potential switch of GROMACS, a
  polynomial in r (`truncation(switch)` of ops.md, Section 4.8).
- **The Coulomb constant is 332.0716 kcal/mol Å/e²**: unit charges 10 Å
  apart give −33.20716 kcal/mol. By default MDIR keeps its own constant,
  derived from the SI definitions and CODATA 2022
  ([conventions.md](conventions.md), Section 1), 332.0637 kcal/mol Å/e² to
  seven digits, whatever the format it reads (Section 4 there): its Coulomb
  energies are then 2.38 × 10⁻⁵ below CHARMM's, as they are 3.5 × 10⁻⁵
  above sander's (332.0522). `[energy] coulomb_constant = "CHARMM"`
  (D472) takes CHARMM's value (`CCELEC_charmm` of CHARMM
  51b1, `source/ltm/consta_ltm.F90`) for every electrostatic term, and
  `"AMBER"` takes $18.2223^2$, Amber's.

## 3. The power force switch in MDIR

`lennard_jones_modifier = "POWER_FORCE_SWITCH"` gives the Lennard-Jones of a
topology the switch of Section 2, in the kernel of the pairs, and switches
the pairs three bonds apart as well (D121). It is not a kind of the
`truncation` attribute of the IR (ops.md, Section 4.8): the attribute
applies to any kernel u(r), and this switch is defined only for a sum of
inverse powers, each switched on its own. The driver writes the kernel as
4ε (σ¹² Φ₁₂ − σ⁶ Φ₆) with s = σ/r and the powers of σ, so that no power of
r alone leaves the range of `f32`, and differentiation gives the forces.
`FORCE_SWITCH` stays the polynomial of GROMACS, and `POTENTIAL_SHIFT`
subtracts the value at the cutoff of each power; with a topology, each
modifies the Lennard-Jones only, not the direct sum of PME. A switch
(`FORCE_SWITCH`, `POWER_FORCE_SWITCH`, `SQUARED_DISTANCE_SWITCH`) takes
`dispersion_correction = "NONE"`; `POTENTIAL_SHIFT` may take the
correction, which then adds the estimate of what the shift takes within
the cutoff (D210; [the control file](paper/A-control-file.md)).

## 4. Reading the files of CHARMM, and converting them

```toml
[input]
format      = "CHARMM"               # or from the extension .psf
topology    = "system.psf"
coordinates = "system.crd"
parameters  = ["top_all36_prot.rtf", "par_all36m_prot.prm",
               "toppar_water_ions.str"]

[boundary]
type = "PERIODIC"
box  = [76.0, 40.0, 40.0]            # a CRD has no cell
```

A cell that is not orthorhombic is given by its lengths and angles, as
`crystal define` takes them, `box = [a, b, c, α, β, γ]`; CHARMM keeps it
in a symmetric frame, the rows of $G^{1/2}$ for the metric $G$, and MDIR
rotates the coordinates of the CRD into the lower-triangular frame of
docs/triclinic.md (D123, D127).

`lib/Driver/Charmm.cpp` reads them as the documentation of CHARMM 51b1
describes them (`doc/io.info`, `doc/parmfile.info`, `doc/rtop.info`),
with the conventions that the documentation leaves open settled against
CHARMM's energies (D122):

- **The PSF** of the XPLOR kind, which CHARMM 51 writes by default and
  CHARMM-GUI writes (`PSF EXT CMAP XPLOR`): the atoms (segment, residue,
  names, the name of the type, charge, mass) by fields, the bonds, angles,
  dihedrals, impropers, the excluded pairs of `!NNB`, and the cross-terms
  of CMAP (`!NCRTERM`). A PSF whose types are numbers, whose meaning
  depends on the order the RTF was read in, is refused, as are lone pairs
  (`!NUMLP`) and the Drude model.
- **The CRD**, standard or extended (`count EXT`), by fields; the names of
  the atoms must be those of the PSF.
- **Files of topology, parameters, and streams**, read in the order given;
  what a later file defines replaces what an earlier one did. From an RTF
  only the masses; a PRM by its sections (`ATOMS`, `BONDS`, `ANGLES` with
  Urey–Bradley terms, `DIHEDRALS`, `IMPROPER`, `CMAP`, `NONBONDED` with
  the special 1-4 parameters and `E14FAC` in its options, `NBFIX` with
  optional 1-4 values); a stream file by its `read rtf card` and
  `read para card` blocks, skipping the other commands and stopping at the
  first `return`, which takes the first of two alternatives where CHARMM
  takes the one whose condition holds.
- **Wildcards.** Lines of the same dihedral types that follow one another
  make one set of terms; a later set of those types replaces it whole, and
  a set of the four types takes precedence over the set `X B C X`.
  Impropers try the four types, then `A X X D`, `X B C D`, `X B C X`, and
  `X X C D`, each in either direction; an improper of multiplicity 0 is
  harmonic, of another a periodic term.
- **Exclusions and pairs three bonds apart** from the graph of the bonds,
  as `NBXMOD 5`: the pairs one, two, and three bonds apart are excluded,
  those exactly three apart take their own Lennard-Jones (and NBFIX's 1-4
  values) and the Coulomb term times `E14FAC`, and the power force switch
  switches them too.
- **Units**: the energies of CHARMM are K (x − x0)² for bonds, angles,
  Urey–Bradley terms, and impropers; MDIR takes ½ k (x − x0)² with k = 2K.
  Rigid water is the residues `TIP3` by default, with the length H–H from
  the bond that TIP3P carries for SHAKE.

ParmEd 4 converts a PSF with its parameters to a topology of GROMACS, with
two defects found here:

- **It leaves out the special parameters of the pairs three bonds apart.**
  CP1, CP2, CP3, CT1, CT2, CT2A, CT3, N, NH1, and O have them in
  `par_all36m_prot.prm`. On the system of Section 5, 340 of the 812 pairs
  have such a type, and the Lennard-Jones of the pairs is 167.81 kcal/mol
  with the parameters of the other pairs against 43.90 with their own.
  The validation adds them as `[ pairtypes ]`.
- **Its `.gro` keeps 0.001 nm.** The bonds of 3900 flexible waters lose
  60 kcal/mol to the rounding; the validation writes the coordinates of
  the CRD with seven decimals, which the readers of GROMACS and MDIR both
  take from the width of the fields.

## 5. Validation

`scripts/validation/charmm/run.py` builds Trp-cage (NLYIQWLKDGGPSSGRPPPS)
in CHARMM36m from internal coordinates, packs 3900 TIP3P waters, 6 Na⁺,
and 7 Cl⁻ around it in a cell of 76 × 40 × 40 Å (12,017 particles),
minimizes it in CHARMM, and compares the energy of the written coordinates
term by term: CHARMM 51b1 (PME with κ = 0.34 Å⁻¹, grid 80 × 40 × 40,
order 6, VFSWITCH), GROMACS 2026.3 by a rerun (force-switch), and MDIR on
the CPU in double precision, with each switch. The parameter files are read
from `$CHARMM_TOPPAR`; nothing of CHARMM is copied.

| kcal/mol | CHARMM | MDIR, power force switch | relative | GROMACS | MDIR, force switch | relative |
|---|---|---|---|---|---|---|
| Bonds | 1839.518270 | 1839.518273 | 1.6e-9 | 1839.515117 | 1839.518273 | 1.7e-6 |
| Angles | 1296.684030 | 1296.684026 | −3.1e-9 | | | |
| Urey–Bradley | 4.367951 | 4.367951 | −5.3e-8 | | | |
| Angles and Urey–Bradley | | | | 1301.048031 | 1301.051977 | 3.0e-6 |
| Dihedrals | 183.561754 | 183.561754 | 0 | 183.561817 | 183.561754 | −3.5e-7 |
| Harmonic impropers | 1.246850 | 1.246850 | 4.8e-8 | 1.246834 | 1.246850 | 1.3e-5 |
| CMAP | 4.079922 | 4.079922 | 9.6e-8 | 4.079912 | 4.079922 | 2.5e-6 |
| Lennard-Jones, with 1-4 | 7920.937173 | 7920.935437 | −2.2e-7 | 7911.651418 | 7911.642465 | −1.1e-6 |
| Coulomb, all of it | −61630.970606 | −61629.506317 | 2.4e-5 | −61630.524105 | −61629.506317 | 1.7e-5 |

- The bonded terms agree with CHARMM to its printed digits.
- The Lennard-Jones agrees to the six digits of ε that ParmEd writes into
  the topology. An independent sum over all pairs in Python, with the
  parameters as CHARMM reads them, gives 7920.937170.
- The Coulomb energy differs from CHARMM's by the ratio of the constants,
  2.38 × 10⁻⁵ (Section 2); with it, by 2 × 10⁻⁷. GROMACS's is 1.7 × 10⁻⁵
  from both, in single precision with β from `ewald-rtol` = 7.9 × 10⁻⁹;
  not examined further.
- On the device in mixed precision with groups, the Lennard-Jones is
  7920.937481, and the bonded terms are within 2 × 10⁻⁶ of the CPU.
- From the files of CHARMM (the PSF, the CRD, and the three files of
  parameters), the Lennard-Jones is 7920.937169 against CHARMM's
  7920.937173 (5 × 10⁻¹⁰), with the parameters as CHARMM reads them, and
  every other term is that of the topology of GROMACS. Two POPC of
  CHARMM36 (the files of lipids appended to those of proteins) agree in
  every bonded term to the printed digits and in the Lennard-Jones to
  −6.334391 against −6.33439096; a synthetic system with wildcards of both
  kinds, a dihedral type of two terms, NBFIX, and a CMAP of 4 × 4 is
  `test/Driver/charmm.test`, its values those of CHARMM.
- From 50 ps of equilibration at 300 K (steps of 2 fs, SHAKE and SETTLE,
  mixed precision, 707 ns/day on one RTX 3090), 1 ns at constant energy
  drifts by +0.03 ± 0.23 kcal/mol/ns with the power force switch,
  −0.78 ± 0.23 with the force switch of GROMACS, and −0.92 ± 0.21 with a
  plain cutoff of the Lennard-Jones: the forces that differentiation gives
  are those of the energy. From the files of CHARMM, with TIP3 rigid by
  SETTLE, the drift is −1.19 ± 0.20 kcal/mol/ns at 706 ns/day.

The phase `hexagonal` of the script takes the 1417 waters of the build
within a hexagonal cell of CHARMM (36, 36, 38 Å, γ = 120°), in its frame,
minimizes them in CHARMM with PME, and evaluates the written coordinates:
MDIR, from the PSF and the CRD with `box = [36, 36, 38, 90, 90, 120]`,
agrees in the bonds and angles to the printed digits, in the
Lennard-Jones to 10⁻⁹, and in each term of the electrostatics, real
space, excluded pairs, reciprocal, and self, to 4 × 10⁻⁸ after the ratio
of the Coulomb constants; the same on the device in double precision,
and with the groups in mixed precision to 3 × 10⁻⁷ (D127).

`charmm27.ff` of GROMACS, through `scripts/validation/gromacs/run.sh`,
agrees with GROMACS within 4.3 × 10⁻⁶ in every term, angles with their
Urey–Bradley terms and dihedrals with the harmonic impropers among them.
`test/Driver/gromacs-charmm-terms.test` checks each term and each modifier
on a small topology against the formulas.

### 5.1 Every path, and the gate (D[charmm-parity-gate])

The comparison above was made on the CPU in double precision and on the
device with the groups in mixed precision. With `coulomb_constant =
"CHARMM"` (D472) it runs on every path that MDIR offers for these systems:
`scripts/validation/charmm/run.py --phases gate,parity`, and in the test
suite `test/Driver/charmm-parity.test` (CPU) and the four
`charmm-parity-*-gpu.test` (GPU: the matrix and the groups, and TOWERS,
of each input), which need `CHARMM_TOPPAR` and not CHARMM.

**Inputs.** The systems of M1 cannot be made again without CHARMM, so the
gate takes two inputs that `scripts/validation/charmm/parity.py` writes
from the RTF in `CHARMM_TOPPAR`:
- `trpcage`: the peptide of the build (`trpcage-peptide.txt`), 3,977 TIP3
  waters on a 25 × 13 × 13 lattice of the 76 × 40 × 40 Å cell, and 6 Na⁺
  and 7 Cl⁻; 12,248 particles.
- `hexwater`: 2,197 TIP3 waters on a 13 × 13 × 13 lattice of a hexagonal
  cell of CHARMM, 42, 42, 40 Å, γ = 120°, in its symmetric frame. Its
  perpendicular heights, 36.4 and 40 Å, are three cutoffs, which TOWERS
  needs; the 36 Å cell of M1 (31.2 Å) TOWERS refuses ("cell height is
  unsupported for this box and cutoff").

The waters are away from the minimum of their bonds and angle, and the
files are the same text on every machine. Their PSF is the one CHARMM
generates for the same sequence, atom by atom and term by term; the phase
`gate` checks it. CHARMM's terms of these files, read to all the digits it
keeps, are in `scripts/validation/charmm/parity-reference.json`.

**Terms.** CHARMM puts $\mathrm{erfc}$ of the pairs three bonds apart in
ELEC and their $\mathrm{erf}$ in EWEX; MDIR puts the whole $1/r$ of these
pairs in "Coulomb 1-4". The direct and excluded Coulomb terms are
therefore compared as one sum (ELEC + IMEL + EWEX).

**Bounds** (D[charmm-parity-gate], Section 3). For a term with CHARMM
components $c_i$, $S = \sum_i \lvert c_i\rvert$:
- double: $10^{-6} S$ plus the printed quanta;
- mixed: that, plus $4\,\varepsilon_{32} S$, plus three times the change
  of the term in double when every coordinate moves by half a unit in the
  last place of f32 at the longest edge of the cell;
- prolate split: the whole Coulomb energy only, with that bound, plus
  three times the error of CHARMM's own mesh against a converged sum
  (0.49, 0.15, 0.047, and 0.016 kcal/mol for the four systems), plus
  $10^{-5} S$.

Without the key, the Gaussian rows fail in the direct and excluded,
reciprocal, and self terms: the constants differ by $2.38\times10^{-5}$ of
each, more than every bound. The prolate rows cannot tell the constants
apart: CHARMM's own mesh error is larger than the shift.

**Paths.**
- CPU: the matrix (the groups and TOWERS are for a device).
- GPU: the matrix and the groups in double and mixed precision.
- TOWERS in mixed precision (the only precision it takes), at the height
  that AUTO takes (HALF) and at FULL, with a pinned launch (the one the
  setup trial chose for `trpcage`), so that setup times no candidates. At
  a fixed height every launch gives the same force and energy words
  (D457): an earlier run of the TOWERS rows with the trial's launch gave
  the same Lennard-Jones and direct Coulomb terms to the printed digit, and
  reciprocal terms within $5.3\times10^{-4}$ kcal/mol, the run-to-run
  spread of the mesh's sums on the device.
- `term_streams = "TERMS"` (D449) on the groups and on TOWERS.
- The prolate split (continuity 0, its defaults) on each traversal.

The GPU rows run with `step_graph = "SPANS"`, the default, which gives
the results of `LAUNCH` bit for bit (D448); `coupling_step` (D452) acts on
the sums of the thermostat and the barostat at the end of a step, which a
run of no steps does not take. Both are left for the dynamics (#1046).

**Results.** Every path is within its bound on the four systems; the
largest difference is 0.57 of its bound, the Lennard-Jones of the groups
in mixed precision on `trpcage`. Each cell below is MDIR minus CHARMM in
kcal/mol, with the bound in parentheses; MDIR's value is CHARMM's plus the
difference. The device is an RTX 4090; CHARMM 51b1, MDIR at the head of
this decision.

*Table 5.1a. trpcage (gate).*

| Device | Precision | Traversal | bonds | angles | Urey-Bradley | dihedrals | impropers | CMAP | Lennard-Jones | Coulomb direct + excluded | Coulomb reciprocal | Coulomb self | Coulomb, all |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| | | CHARMM, kcal/mol | 3686.220020 | 179.072130 | 4.367951 | 183.561754 | 1.246850 | 4.079922 | -2312.041176 | 256777.749750 | 3377.373302 | -267017.560761 | -6862.437709 |
| CPU | double | MATRIX | 4.0e-6 (3.7e-3) | 4.2e-7 (1.8e-4) | -2.3e-7 (4.9e-6) | -2.7e-7 (1.8e-4) | 6.0e-8 (1.8e-6) | 3.9e-7 (4.6e-6) | -3.2e-7 (2.3e-3) | -3.0e-6 (2.7e-1) | -3.0e-7 (3.4e-3) | 1.7e-7 (2.7e-1) | -3.2e-6 (5.4e-1) |
| CPU | mixed | MATRIX | -7.5e-3 (5.9e-2) | -8.3e-4 (3.1e-3) | -8.2e-6 (9.6e-4) | 6.0e-5 (5.7e-4) | -1.6e-5 (2.6e-4) | -8.6e-6 (1.7e-3) | 1.7e-3 (4.7e-3) | 3.6e-3 (4.0e-1) | 3.7e-3 (8.1e-3) | 1.7e-7 (3.9e-1) | 7.3e-3 (8.1e-1) |
| CPU | double | MATRIX, prolate | 4.0e-6 (3.7e-3) | 4.2e-7 (1.8e-4) | -2.3e-7 (4.9e-6) | -2.7e-7 (1.8e-4) | 6.0e-8 (1.8e-6) | 3.9e-7 (4.6e-6) | -3.2e-7 (2.3e-3) |  |  |  | 2.6e-1 (7.4e0) |
| CPU | mixed | MATRIX, prolate | -7.5e-3 (5.9e-2) | -8.3e-4 (3.1e-3) | -8.2e-6 (9.6e-4) | 6.0e-5 (5.7e-4) | -1.6e-5 (2.6e-4) | -8.6e-6 (1.7e-3) | 1.7e-3 (4.7e-3) |  |  |  | 2.9e-1 (7.6e0) |
| GPU | double | MATRIX | 4.0e-6 (3.7e-3) | 4.2e-7 (1.8e-4) | -2.3e-7 (4.9e-6) | -2.7e-7 (1.8e-4) | 6.0e-8 (1.8e-6) | 3.9e-7 (4.6e-6) | -3.2e-7 (2.3e-3) | -3.0e-6 (2.7e-1) | -3.0e-7 (3.4e-3) | 1.7e-7 (2.7e-1) | -3.2e-6 (5.4e-1) |
| GPU | mixed | MATRIX | -7.7e-3 (5.9e-2) | -7.1e-4 (3.1e-3) | -7.2e-6 (9.6e-4) | 5.8e-5 (5.7e-4) | -1.6e-5 (2.6e-4) | -9.6e-6 (1.7e-3) | 1.8e-3 (4.7e-3) | 1.2e-2 (4.0e-1) | -3.1e-3 (8.1e-3) | 1.7e-7 (3.9e-1) | 8.5e-3 (8.1e-1) |
| GPU | double | GROUPS | 4.0e-6 (3.7e-3) | 4.2e-7 (1.8e-4) | -2.3e-7 (4.9e-6) | -2.7e-7 (1.8e-4) | 6.0e-8 (1.8e-6) | 3.9e-7 (4.6e-6) | -3.2e-7 (2.3e-3) | -3.0e-6 (2.7e-1) | -3.0e-7 (3.4e-3) | 1.7e-7 (2.7e-1) | -3.2e-6 (5.4e-1) |
| GPU | mixed | GROUPS | -7.7e-3 (5.9e-2) | -7.1e-4 (3.1e-3) | -7.2e-6 (9.6e-4) | 5.8e-5 (5.7e-4) | -1.6e-5 (2.6e-4) | -9.6e-6 (1.7e-3) | 2.7e-3 (4.7e-3) | 8.1e-3 (4.0e-1) | -2.7e-3 (8.1e-3) | 1.7e-7 (3.9e-1) | 5.4e-3 (8.1e-1) |
| GPU | mixed | TOWERS | -7.7e-3 (5.9e-2) | -7.1e-4 (3.1e-3) | -7.2e-6 (9.6e-4) | 5.8e-5 (5.7e-4) | -1.6e-5 (2.6e-4) | -9.6e-6 (1.7e-3) | -4.8e-4 (4.7e-3) | 1.1e-4 (4.0e-1) | -3.2e-3 (8.1e-3) | 1.7e-7 (3.9e-1) | -3.1e-3 (8.1e-1) |
| GPU | mixed | TOWERS, FULL height | -7.7e-3 (5.9e-2) | -7.1e-4 (3.1e-3) | -7.2e-6 (9.6e-4) | 5.8e-5 (5.7e-4) | -1.6e-5 (2.6e-4) | -9.6e-6 (1.7e-3) | -2.4e-4 (4.7e-3) | -3.2e-4 (4.0e-1) | -3.0e-3 (8.1e-3) | 1.7e-7 (3.9e-1) | -3.3e-3 (8.1e-1) |
| GPU | mixed | GROUPS, TERMS streams | -7.7e-3 (5.9e-2) | -7.1e-4 (3.1e-3) | -7.2e-6 (9.6e-4) | 5.8e-5 (5.7e-4) | -1.6e-5 (2.6e-4) | -9.6e-6 (1.7e-3) | 2.7e-3 (4.7e-3) | 9.0e-3 (4.0e-1) | -3.1e-3 (8.1e-3) | 1.7e-7 (3.9e-1) | 5.9e-3 (8.1e-1) |
| GPU | mixed | TOWERS, TERMS streams | -7.7e-3 (5.9e-2) | -7.1e-4 (3.1e-3) | -7.2e-6 (9.6e-4) | 5.8e-5 (5.7e-4) | -1.6e-5 (2.6e-4) | -9.6e-6 (1.7e-3) | -4.8e-4 (4.7e-3) | 1.0e-3 (4.0e-1) | -3.2e-3 (8.1e-3) | 1.7e-7 (3.9e-1) | -2.2e-3 (8.1e-1) |
| GPU | double | MATRIX, prolate | 4.0e-6 (3.7e-3) | 4.2e-7 (1.8e-4) | -2.3e-7 (4.9e-6) | -2.7e-7 (1.8e-4) | 6.0e-8 (1.8e-6) | 3.9e-7 (4.6e-6) | -3.2e-7 (2.3e-3) |  |  |  | 2.6e-1 (7.4e0) |
| GPU | mixed | GROUPS, prolate | -7.7e-3 (5.9e-2) | -7.1e-4 (3.1e-3) | -7.2e-6 (9.6e-4) | 5.8e-5 (5.7e-4) | -1.6e-5 (2.6e-4) | -9.6e-6 (1.7e-3) | 2.7e-3 (4.7e-3) |  |  |  | 2.5e-1 (7.6e0) |
| GPU | mixed | TOWERS, prolate | -7.7e-3 (5.9e-2) | -7.1e-4 (3.1e-3) | -7.2e-6 (9.6e-4) | 5.8e-5 (5.7e-4) | -1.6e-5 (2.6e-4) | -9.6e-6 (1.7e-3) | -4.8e-4 (4.7e-3) |  |  |  | 2.4e-1 (7.6e0) |

*Table 5.1b. hexwater (gate).*

| Device | Precision | Traversal | bonds | angles | Lennard-Jones | Coulomb direct + excluded | Coulomb reciprocal | Coulomb self | Coulomb, all |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| | | CHARMM, kcal/mol | 2023.242870 | 59.559815 | -2236.473136 | 140763.068889 | 1055.023106 | -146012.195973 | -4194.103978 |
| CPU | double | MATRIX | 2.0e-6 (2.0e-3) | -1.6e-7 (6.0e-5) | -4.0e-7 (2.2e-3) | 2.0e-6 (1.5e-1) | 7.6e-8 (1.1e-3) | 1.8e-7 (1.5e-1) | 2.2e-6 (2.9e-1) |
| CPU | mixed | MATRIX | 1.7e-3 (9.9e-3) | 1.2e-4 (1.9e-3) | 9.3e-4 (3.3e-3) | 1.1e-3 (2.2e-1) | 2.3e-4 (1.7e-3) | 1.8e-7 (2.2e-1) | 1.3e-3 (4.4e-1) |
| CPU | double | MATRIX, prolate | 2.0e-6 (2.0e-3) | -1.6e-7 (6.0e-5) | -4.0e-7 (2.2e-3) |  |  |  | 5.1e-2 (3.7e0) |
| CPU | mixed | MATRIX, prolate | 1.7e-3 (9.9e-3) | 1.2e-4 (1.9e-3) | 9.3e-4 (3.3e-3) |  |  |  | 4.8e-2 (3.8e0) |
| GPU | double | MATRIX | 2.0e-6 (2.0e-3) | -1.6e-7 (6.0e-5) | -4.0e-7 (2.2e-3) | 2.0e-6 (1.5e-1) | 7.6e-8 (1.1e-3) | 1.8e-7 (1.5e-1) | 2.2e-6 (2.9e-1) |
| GPU | mixed | MATRIX | 1.2e-3 (9.9e-3) | 1.1e-5 (1.9e-3) | 9.0e-4 (3.3e-3) | 6.4e-3 (2.2e-1) | 2.0e-4 (1.7e-3) | 1.8e-7 (2.2e-1) | 6.6e-3 (4.4e-1) |
| GPU | double | GROUPS | 2.0e-6 (2.0e-3) | -1.6e-7 (6.0e-5) | -4.0e-7 (2.2e-3) | 2.0e-6 (1.5e-1) | 7.6e-8 (1.1e-3) | 1.8e-7 (1.5e-1) | 2.2e-6 (2.9e-1) |
| GPU | mixed | GROUPS | 1.2e-3 (9.9e-3) | 1.1e-5 (1.9e-3) | 8.1e-4 (3.3e-3) | 4.8e-3 (2.2e-1) | 2.3e-4 (1.7e-3) | 1.8e-7 (2.2e-1) | 5.0e-3 (4.4e-1) |
| GPU | mixed | TOWERS | 1.2e-3 (9.9e-3) | 1.1e-5 (1.9e-3) | -2.0e-4 (3.3e-3) | 5.7e-3 (2.2e-1) | 2.5e-4 (1.7e-3) | 1.8e-7 (2.2e-1) | 5.9e-3 (4.4e-1) |
| GPU | mixed | TOWERS, FULL height | 1.2e-3 (9.9e-3) | 1.1e-5 (1.9e-3) | 8.6e-5 (3.3e-3) | 6.8e-3 (2.2e-1) | 1.8e-4 (1.7e-3) | 1.8e-7 (2.2e-1) | 6.9e-3 (4.4e-1) |
| GPU | mixed | GROUPS, TERMS streams | 1.2e-3 (9.9e-3) | 1.1e-5 (1.9e-3) | 8.1e-4 (3.3e-3) | 4.8e-3 (2.2e-1) | 2.4e-4 (1.7e-3) | 1.8e-7 (2.2e-1) | 5.0e-3 (4.4e-1) |
| GPU | mixed | TOWERS, TERMS streams | 1.2e-3 (9.9e-3) | 1.1e-5 (1.9e-3) | -2.0e-4 (3.3e-3) | 5.7e-3 (2.2e-1) | 2.1e-4 (1.7e-3) | 1.8e-7 (2.2e-1) | 5.9e-3 (4.4e-1) |
| GPU | double | MATRIX, prolate | 2.0e-6 (2.0e-3) | -1.6e-7 (6.0e-5) | -4.0e-7 (2.2e-3) |  |  |  | 5.1e-2 (3.7e0) |
| GPU | mixed | GROUPS, prolate | 1.2e-3 (9.9e-3) | 1.1e-5 (1.9e-3) | 8.1e-4 (3.3e-3) |  |  |  | 3.0e-2 (3.8e0) |
| GPU | mixed | TOWERS, prolate | 1.2e-3 (9.9e-3) | 1.1e-5 (1.9e-3) | -2.0e-4 (3.3e-3) |  |  |  | 4.3e-2 (3.8e0) |

*Table 5.1c. Trp-cage of M1 (phase build).*

| Device | Precision | Traversal | bonds | angles | Urey-Bradley | dihedrals | impropers | CMAP | Lennard-Jones | Coulomb direct + excluded | Coulomb reciprocal | Coulomb self | Coulomb, all |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| | | CHARMM, kcal/mol | 1839.518270 | 1296.684026 | 4.367951 | 183.561754 | 1.246850 | 4.079922 | 7920.937170 | 200060.942537 | 208.243034 | -261900.155622 | -61630.970051 |
| CPU | double | MATRIX | 3.0e-6 (1.8e-3) | 1.8e-7 (1.3e-3) | -2.3e-7 (4.9e-6) | -2.7e-7 (1.8e-4) | 6.0e-8 (1.8e-6) | 3.9e-7 (4.6e-6) | -5.2e-7 (7.9e-3) | 2.7e-7 (3.1e-1) | -2.3e-7 (2.1e-4) | 3.8e-7 (2.6e-1) | 4.2e-7 (5.7e-1) |
| CPU | mixed | MATRIX | -3.2e-3 (6.1e-2) | 5.4e-5 (2.4e-2) | -8.2e-6 (9.6e-4) | 6.0e-5 (5.7e-4) | -1.6e-5 (2.6e-4) | -8.6e-6 (1.7e-3) | 2.6e-3 (1.5e-2) | -1.1e-2 (5.5e-1) | 1.9e-5 (1.1e-3) | 3.8e-7 (3.9e-1) | -1.1e-2 (9.3e-1) |
| CPU | double | MATRIX, prolate | 3.0e-6 (1.8e-3) | 1.8e-7 (1.3e-3) | -2.3e-7 (4.9e-6) | -2.7e-7 (1.8e-4) | 6.0e-8 (1.8e-6) | 3.9e-7 (4.6e-6) | -5.2e-7 (7.9e-3) |  |  |  | 4.7e-2 (6.4e0) |
| CPU | mixed | MATRIX, prolate | -3.2e-3 (6.1e-2) | 5.4e-5 (2.4e-2) | -8.2e-6 (9.6e-4) | 6.0e-5 (5.7e-4) | -1.6e-5 (2.6e-4) | -8.6e-6 (1.7e-3) | 2.6e-3 (1.5e-2) |  |  |  | 4.3e-2 (6.8e0) |
| GPU | double | MATRIX | 3.0e-6 (1.8e-3) | 1.8e-7 (1.3e-3) | -2.3e-7 (4.9e-6) | -2.7e-7 (1.8e-4) | 6.0e-8 (1.8e-6) | 3.9e-7 (4.6e-6) | -5.2e-7 (7.9e-3) | 2.7e-7 (3.1e-1) | -2.3e-7 (2.1e-4) | 3.8e-7 (2.6e-1) | 4.2e-7 (5.7e-1) |
| GPU | mixed | MATRIX | -4.2e-3 (6.1e-2) | -2.9e-4 (2.4e-2) | -7.2e-6 (9.6e-4) | 5.8e-5 (5.7e-4) | -1.6e-5 (2.6e-4) | -9.6e-6 (1.7e-3) | 2.6e-3 (1.5e-2) | -3.1e-3 (5.5e-1) | 1.3e-4 (1.1e-3) | 3.8e-7 (3.9e-1) | -3.0e-3 (9.3e-1) |
| GPU | double | GROUPS | 3.0e-6 (1.8e-3) | 1.8e-7 (1.3e-3) | -2.3e-7 (4.9e-6) | -2.7e-7 (1.8e-4) | 6.0e-8 (1.8e-6) | 3.9e-7 (4.6e-6) | -5.2e-7 (7.9e-3) | 2.7e-7 (3.1e-1) | -2.3e-7 (2.1e-4) | 3.8e-7 (2.6e-1) | 4.2e-7 (5.7e-1) |
| GPU | mixed | GROUPS | -4.2e-3 (6.1e-2) | -2.9e-4 (2.4e-2) | -7.2e-6 (9.6e-4) | 5.8e-5 (5.7e-4) | -1.6e-5 (2.6e-4) | -9.6e-6 (1.7e-3) | 2.5e-3 (1.5e-2) | -3.5e-3 (5.5e-1) | 1.3e-4 (1.1e-3) | 3.8e-7 (3.9e-1) | -3.4e-3 (9.3e-1) |
| GPU | mixed | TOWERS | -4.2e-3 (6.1e-2) | -2.9e-4 (2.4e-2) | -7.2e-6 (9.6e-4) | 5.8e-5 (5.7e-4) | -1.6e-5 (2.6e-4) | -9.6e-6 (1.7e-3) | -2.2e-3 (1.5e-2) | -2.9e-3 (5.5e-1) | 1.3e-4 (1.1e-3) | 3.8e-7 (3.9e-1) | -2.8e-3 (9.3e-1) |
| GPU | mixed | TOWERS, FULL height | -4.2e-3 (6.1e-2) | -2.9e-4 (2.4e-2) | -7.2e-6 (9.6e-4) | 5.8e-5 (5.7e-4) | -1.6e-5 (2.6e-4) | -9.6e-6 (1.7e-3) | -2.2e-3 (1.5e-2) | -2.7e-3 (5.5e-1) | 1.4e-4 (1.1e-3) | 3.8e-7 (3.9e-1) | -2.6e-3 (9.3e-1) |
| GPU | mixed | GROUPS, TERMS streams | -4.2e-3 (6.1e-2) | -2.9e-4 (2.4e-2) | -7.2e-6 (9.6e-4) | 5.8e-5 (5.7e-4) | -1.6e-5 (2.6e-4) | -9.6e-6 (1.7e-3) | 2.5e-3 (1.5e-2) | -3.5e-3 (5.5e-1) | 1.4e-4 (1.1e-3) | 3.8e-7 (3.9e-1) | -3.4e-3 (9.3e-1) |
| GPU | mixed | TOWERS, TERMS streams | -4.2e-3 (6.1e-2) | -2.9e-4 (2.4e-2) | -7.2e-6 (9.6e-4) | 5.8e-5 (5.7e-4) | -1.6e-5 (2.6e-4) | -9.6e-6 (1.7e-3) | -2.2e-3 (1.5e-2) | -3.0e-3 (5.5e-1) | 1.3e-4 (1.1e-3) | 3.8e-7 (3.9e-1) | -2.9e-3 (9.3e-1) |
| GPU | double | MATRIX, prolate | 3.0e-6 (1.8e-3) | 1.8e-7 (1.3e-3) | -2.3e-7 (4.9e-6) | -2.7e-7 (1.8e-4) | 6.0e-8 (1.8e-6) | 3.9e-7 (4.6e-6) | -5.2e-7 (7.9e-3) |  |  |  | 4.7e-2 (6.4e0) |
| GPU | mixed | GROUPS, prolate | -4.2e-3 (6.1e-2) | -2.9e-4 (2.4e-2) | -7.2e-6 (9.6e-4) | 5.8e-5 (5.7e-4) | -1.6e-5 (2.6e-4) | -9.6e-6 (1.7e-3) | 2.5e-3 (1.5e-2) |  |  |  | 4.3e-2 (6.8e0) |
| GPU | mixed | TOWERS, prolate | -4.2e-3 (6.1e-2) | -2.9e-4 (2.4e-2) | -7.2e-6 (9.6e-4) | 5.8e-5 (5.7e-4) | -1.6e-5 (2.6e-4) | -9.6e-6 (1.7e-3) | -2.2e-3 (1.5e-2) |  |  |  | 4.3e-2 (6.8e0) |

*Table 5.1d. Hexagonal water of M1 (phase hexagonal).*

| Device | Precision | Traversal | bonds | angles | Lennard-Jones | Coulomb direct + excluded | Coulomb reciprocal | Coulomb self | Coulomb, all |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| | | CHARMM, kcal/mol | 610.697355 | 438.459435 | 2690.762693 | 73263.392914 | 112.306860 | -94173.546515 | -20797.846741 |
| CPU | double | MATRIX | 0.0e0 (6.1e-4) | 3.3e-7 (4.4e-4) | -4.7e-7 (2.7e-3) | -2.2e-7 (1.1e-1) | -2.8e-7 (1.1e-4) | 2.4e-7 (9.4e-2) | -2.5e-7 (2.1e-1) |
| CPU | mixed | MATRIX | -7.0e-4 (4.5e-3) | 2.0e-4 (2.1e-3) | 7.0e-4 (4.8e-3) | -4.3e-3 (1.7e-1) | 2.9e-5 (4.5e-4) | 2.4e-7 (1.4e-1) | -4.3e-3 (3.1e-1) |
| CPU | double | MATRIX, prolate | 0.0e0 (6.1e-4) | 3.3e-7 (4.4e-4) | -4.7e-7 (2.7e-3) |  |  |  | 1.7e-2 (2.3e0) |
| CPU | mixed | MATRIX, prolate | -7.0e-4 (4.5e-3) | 2.0e-4 (2.1e-3) | 7.0e-4 (4.8e-3) |  |  |  | 1.4e-2 (2.4e0) |
| GPU | double | MATRIX | 0.0e0 (6.1e-4) | 3.3e-7 (4.4e-4) | -4.7e-7 (2.7e-3) | -2.2e-7 (1.1e-1) | -2.8e-7 (1.1e-4) | 2.4e-7 (9.4e-2) | -2.5e-7 (2.1e-1) |
| GPU | mixed | MATRIX | -1.1e-3 (4.5e-3) | 1.3e-4 (2.1e-3) | 7.8e-4 (4.8e-3) | -1.1e-3 (1.7e-1) | 8.1e-5 (4.5e-4) | 2.4e-7 (1.4e-1) | -1.0e-3 (3.1e-1) |
| GPU | double | GROUPS | 0.0e0 (6.1e-4) | 3.3e-7 (4.4e-4) | -4.7e-7 (2.7e-3) | -2.2e-7 (1.1e-1) | -2.8e-7 (1.1e-4) | 2.4e-7 (9.4e-2) | -2.5e-7 (2.1e-1) |
| GPU | mixed | GROUPS | -1.1e-3 (4.5e-3) | 1.3e-4 (2.1e-3) | 1.4e-3 (4.8e-3) | -2.3e-3 (1.7e-1) | 8.3e-5 (4.5e-4) | 2.4e-7 (1.4e-1) | -2.2e-3 (3.1e-1) |
| GPU | mixed | GROUPS, TERMS streams | -1.1e-3 (4.5e-3) | 1.3e-4 (2.1e-3) | 1.4e-3 (4.8e-3) | -2.3e-3 (1.7e-1) | 9.6e-5 (4.5e-4) | 2.4e-7 (1.4e-1) | -2.2e-3 (3.1e-1) |
| GPU | double | MATRIX, prolate | 0.0e0 (6.1e-4) | 3.3e-7 (4.4e-4) | -4.7e-7 (2.7e-3) |  |  |  | 1.7e-2 (2.3e0) |
| GPU | mixed | GROUPS, prolate | -1.1e-3 (4.5e-3) | 1.3e-4 (2.1e-3) | 1.4e-3 (4.8e-3) |  |  |  | 1.4e-2 (2.4e0) |

TOWERS does not run on the hexagonal cell of M1 (Table 5.2d), whose
perpendicular height of 31.2 Å is below three cutoffs; `hexwater` covers
TOWERS and its triclinic filter instead. In double precision every term
agrees to $2.7\times10^{-9}$ of $S$, except the small bonded terms, which
agree to MDIR's six printed decimals ($9.6\times10^{-8}$ of CMAP, 4.08
kcal/mol). In mixed precision the largest relative difference is
$1.3\times10^{-5}$, the impropers of Trp-cage ($1.6\times10^{-5}$ of 1.25
kcal/mol), and the largest absolute one with the Gaussian split
0.012 kcal/mol, the direct and excluded Coulomb terms of `trpcage` on the
matrix of the GPU ($4.5\times10^{-8}$ of $S$); the prolate split differs
from CHARMM's whole Coulomb energy by at most 0.29 kcal/mol, less than
CHARMM's own mesh error of 0.49 kcal/mol on that system. The bonds of the flexible waters follow the rounding of the
positions to f32 that the baseline measures.

## 6. Not yet

| Item | Note |
|---|---|
| The cell from CHARMM-GUI's files | The box of a run from a PSF comes from `[boundary]`; CHARMM-GUI gives it in `step3_pbcsetup.str` and `sysinfo.dat` |
| Types given by numbers in a PSF | Their meaning depends on the order of the RTF; CHARMM 51 and CHARMM-GUI write names |
| VSWITCH | Implemented as `SQUARED_DISTANCE_SWITCH` (D175, Section 8) |
| Lone pairs of CGenFF, the Drude model | Virtual sites of other constructions, and polarization |
| The parameters of C36/LJ-PME | The mesh for the dispersion is in place (`lennard_jones = "PME"`, D162, validated on Trp-cage in CHARMM36m against GROMACS); the force field fitted to it has not been run |

## 8. Squared-distance potential switch (D175)

Roadmap F3: `[energy] lennard_jones_modifier =
"SQUARED_DISTANCE_SWITCH"` selects the VSWITCH potential described in
Section 2 [[Brooks1983]](references.md#brooks1983). It uses the existing `switch_distance` and `cutoff`, with
$0 < r_s < r_c$. It multiplies the topology's Lennard-Jones potential by
$S(r)$, including its pairs three bonds apart, and leaves Coulomb alone.
The energy is unchanged below $r_s$ and zero at and beyond $r_c$.
Dispersion correction and additional custom pair terms are refused, as
neither currently defines the corresponding switched correction.
No file format, default, or overwrite behavior changes.

`test/Driver/Inputs/check_squared_switch.py` compares energies, forces,
and the diagonal virial to the independent expanded polynomial and its
analytic slope, checked by central differences. Isolated ordinary and 1-4
pairs have separations of 6, 9.999, 10, 10.001, 10.5, 11, 11.999, 12,
12.001, and 13 Å. Charges check that Coulomb is unchanged, including the
1-4 Coulomb beyond the cutoff. Absolute tolerances are $10^{-6}$ in double
and $2\times10^{-5}$ in mixed precision, in kcal/mol for energy and virial
and kcal/(mol Å) for force, including the printed rounding.

`scripts/validation/charmm/squared-switch.py` compares the existing
Trp-cage or two-POPC inputs to CHARMM 51b1 with VSWITCH. On two POPC,
CHARMM's Lennard-Jones including 1-4 is −6.82392363 kcal/mol. CPU double
gives −6.823924 (absolute difference $3.70\times10^{-7}$, tolerance
$10^{-5}$); CPU mixed gives −6.823917 ($6.63\times10^{-6}$, tolerance
$5\times10^{-3}$). Use a private copy of the input directory; GPU runs
require the device lock. GPU double gives −6.823924 (difference $3.70\times10^{-7}$); GPU mixed
with groups gives −6.823921 ($2.63\times10^{-6}$), at the same tolerances.
Both GPU neighbor structures pass the boundary oracle in both precisions.
Across its energy columns the largest difference is $4.13\times10^{-7}$
kcal/mol; forces differ by at most $1.14\times10^{-8}$ kcal/(mol Å), and
the diagonal virial by $3.39\times10^{-7}$ kcal/mol.

History, the record of the pull request of D175: the full local GPU suite passed (235 tests, 4 unsupported, including all nine Amber systems with both
constraint solvers, no failures).
The new sanitizer test passes memcheck, initcheck, and racecheck. On GPU 0
alone under its lock, JAC NPT with groups and a dual list, mixed precision,
100,000 steps of 2 fs, gives 22.89 s on main e0eef74 and on this branch;
the second half gives 755.6 and 755.1 ns/day (0.229 ms/step each), a
0.07% lower rate on the branch in this single pair. The
emitted IR for that unchanged Hamiltonian is byte-identical to main. This
single timing pair does not resolve a performance cost; it does not measure the difference
in cost between switched and unswitched Hamiltonians.

## 9. The state of the work

From the roadmap (#603). Done (2026-10-02, D121, [charmm.md](charmm.md)): from a topology of GROMACS, Urey–Bradley angles (function 5), harmonic impropers (function 2), and `lennard_jones_modifier = "POWER_FORCE_SWITCH"`, CHARMM's VFSWITCH [[Steinbach1994]](references.md#steinbach1994), which is not the force switch of GROMACS; NBFIX and the special 1-4 parameters were in place. Trp-cage in CHARMM36m agrees with CHARMM 51b1 to its printed digits in the bonded terms and to 2.2e-7 in the Lennard-Jones; charmm27.ff with GROMACS within 4.3e-6. Done (2026-10-02, D122): the files of CHARMM themselves, a PSF of the XPLOR kind, its CRD, and the files of topology, parameters, and streams; Lennard-Jones within 5e-10 of CHARMM on Trp-cage, two POPC of CHARMM36 to the printed digits (MDIR keeps the Coulomb constant of CODATA, 2.38e-5 below CHARMM's). Done (2026-12-02, D[charmm-parity-gate], Section 5.1): with `coulomb_constant = "CHARMM"` (D472), every term of Trp-cage and of hexagonal water, those of M1 and two inputs generated by `scripts/validation/charmm/parity.py`, against CHARMM 51b1 on every path: the matrix on the CPU, the matrix and the groups on the GPU in double and mixed precision, TOWERS in mixed precision at both heights (on a hexagonal cell it takes; it refuses M1's), `term_streams = "TERMS"`, and the prolate split; the largest difference is 0.57 of its bound. The gate is `test/Driver/charmm-parity.test` and the two `charmm-parity-*-gpu.test`, which need `CHARMM_TOPPAR`, not CHARMM. Left: the other systems of #1047 (DHFR, a truncated octahedron, B-DNA, glucose, KSCN, a POPC bilayer) and the Amber presets (part iii), and the step graph and the coupling step in dynamics (#1046).
