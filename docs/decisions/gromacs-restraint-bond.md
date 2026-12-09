# D[gromacs-restraint-bond]

Recorded at its merge.

**The reader of GROMACS topologies takes a bond of function 10, the restraint potential, as the term `restraint_bond` given by an expression (D136), with no exclusions, and refuses parameters out of the order $0 \le$ `low` $\le$ `up1` $\le$ `up2` and the section `[ intermolecular_interactions ]`.**

## 1. The term

The GROMACS reference manual [[GromacsManual2025]](../references.md#gromacsmanual2025), Section "Distance restraints", defines the potential of bond function 10 with the parameters `low` $= r_0$, `up1` $= r_1$, `up2` $= r_2$ (nm), and `kdr` $= k$ (kJ mol⁻¹ nm⁻²):

$$
V(r) =
\begin{cases}
\tfrac12 k (r - r_0)^2 & r < r_0 \\
0 & r_0 \le r < r_1 \\
\tfrac12 k (r - r_1)^2 & r_1 \le r < r_2 \\
\tfrac12 k (r_2 - r_1)(2r - r_2 - r_1) & r_2 \le r
\end{cases}
$$

The last line is the tangent of the parabola at $r_2$: its value there is $\tfrac12 k (r_2 - r_1)^2$ and its slope $k (r_2 - r_1)$, so $V$ and $V'$ are continuous. With

$$
l = \max(0, r_0 - r), \qquad d = \min(\max(r, r_1), r_2) - r_1,
$$

$V = \tfrac12 k\, l^2 + k\, d\,(r - r_1 - \tfrac12 d)$ in every region when $r_0 \le r_1 \le r_2$: below $r_0$, $d = 0$ and $l = r_0 - r$; between $r_0$ and $r_1$ both are 0; between $r_1$ and $r_2$, $l = 0$ and $d = r - r_1$, which gives $\tfrac12 k (r - r_1)^2$; beyond $r_2$, $d = r_2 - r_1$, which gives $k (r_2 - r_1)(r - r_1 - \tfrac12 (r_2 - r_1)) = \tfrac12 k (r_2 - r_1)(2r - r_2 - r_1)$, the last line. The reader writes this expression as the term `restraint_bond` over the pairs of the bonds, with the per-bond parameters `low`, `up1`, `up2` in Å and `kdr` in kcal mol⁻¹ Å⁻², as `gromos_bond` is written (D136). The forces and the virial come from the differentiation of the expression (D2). Its derivative is $V' = -k\,l + k\,d + k\,d'\,(r - r_1 - d)$: the derivative $l'$ of the clamp enters only multiplied by $l$, and $d'$ only multiplied by $r - r_1 - d$, which is 0 wherever $d'$ can differ from 0 or 1 (at $r_1$ and $r_2$, where `min` and `max` switch branch, $r - r_1 = d$). The force is therefore the same whichever branch the differentiation takes at a breakpoint; a first form, $\tfrac12 k (l^2 + d^2) + k (r_2 - r_1) e$ with $e = \max(0, r - r_2)$, depended on it at $r_2$, where it sums the derivatives of two clamps, and was replaced. The test places restraints exactly at `low`, `up1`, and `up2`. No new form of term is needed: the expression is the potential, not an approximation.

A bond of function 10 is not a chemical bond: as in GROMACS it adds no exclusions, and it does not join atoms in the search for the atoms within `nrexcl` bonds. It is not a bond of `Topology.bonds`, so `[constraints] hydrogen_bonds` never constrains it. Its parameters come from the line or from `[ bondtypes ]` of function 10.

## 2. What is refused

- **Parameters out of order.** For $r_0 > r_1$ or $r_1 > r_2$ the manual's regions overlap and the definition depends on the order in which they are tested; the expression above would not follow any one order. The reader refuses such a bond, and a negative `low`, naming the three values.
- **A count other than 4 or 8, and a state B that differs.** Eight parameters are accepted when the four of the state B equal those of the state A, as for bonds of function 1; free-energy perturbation of the topology's bonded terms is not supported.
- **`[ intermolecular_interactions ]`.** The section numbers the atoms of the whole system, after `[ molecules ]`, which the reader's molecule-by-molecule expansion does not model; function-10 bonds in it are its most common content. The section was refused before as unknown; it is now refused with a message that points to `[[energy.bond]]`, `[[energy.angle]]`, and `[[energy.dihedral]]` of the control file, whose `particles` number the atoms of the whole topology from 1, as the section does. Reading it is left to a later piece of work.

Existing inputs run as before: a topology without bonds of function 10 builds the same terms.

The distance $r$ is that of the nearest image, as for the other terms over tuples; GROMACS takes the same: a restraint whose second atom is moved by one edge of the cell gives the same energy in both.

## 3. Validation

A generated topology of thirteen atoms (`test/Driver/gromacs-restraint-bond.test`): molecule R with one restraint in each region, below `low` ($r = 0.15$, `low` 0.20 nm, $k = 2000$), flat ($r = 0.25$), harmonic ($r = 0.62$, `up1` 0.40, $k = 1000$, with an equal state B), linear ($r = 1.30$, `up2` 0.90), and linear from `[ bondtypes ]` ($r = 0.45$, `up2` 0.30, $k = 5000$), with no charges or Lennard-Jones; molecule Q, charged, with `nrexcl = 3`, a chemical bond 1-2 and a harmonic restraint 2-3. The pairs lie along directions of rational components, so the exact forces are known. The oracle is a rerun of GROMACS 2026.3 (`mdrun -rerun`, `-nb cpu`, reaction field at 78.5, cutoff 0.9 nm); MDIR's forces come from the checkpoint after one step of $10^{-9}$ ps.

| Quantity | Reference | MDIR | Difference | Tolerance |
|---|---|---|---|---|
| Restraint energy, CPU double | 457.325 kJ/mol (GROMACS; exact 457.325) | 457.324999 | $1.2\times10^{-6}$ | the log's $10^{-6}$ kcal/mol = $4.2\times10^{-6}$ |
| Restraint energy, CPU mixed | 457.325 | 457.324995 | $5.4\times10^{-6}$ | $4\varepsilon_{32}\lvert E\rvert = 2.2\times10^{-4}$ |
| Restraint energy, GPU double | 457.325 | 457.324999 | $1.2\times10^{-6}$ | the same |
| Restraint energy, GPU mixed | 457.325 | 457.324995 | $5.4\times10^{-6}$ | $4\varepsilon_{32}\lvert E\rvert = 2.2\times10^{-4}$ |
| Forces, double (CPU, GPU), max over atoms | exact | | $1.2\times10^{-13}$ kJ/mol/nm | $10^{-9}$ (test) |
| Forces, mixed, max | exact | | $3.1\times10^{-5}$ (CPU and GPU) | $3\times10^{-4}$ (test), about $4\varepsilon_{32}\cdot 400\cdot 2$ plus the rounding of the positions |
| Forces against GROMACS, max | GROMACS's 6 printed digits | | $1.0\times10^{-4}$ | its print, $5\times10^{-4}$ at 400 |
| Forces at `low`, `up1`, `up2` exactly (`tie.top`), all four modes | 0, 0, $k(r_2 - r_1) = 200$ | | below $10^{-9}$ (double), $10^{-4}$ (mixed) | the same (test) |
| LJ (SR), all four modes | $-0.349535$ kJ/mol = $-0.0835409$ kcal/mol | $-0.083541$ | below the print | |
| Coulomb (SR) | $-30.5226$ kJ/mol = $-7.29508$ kcal/mol | $-7.295085$ (double), $-7.295088$ (mixed) | $1\times10^{-5}$ kcal/mol | GROMACS's print, $1.2\times10^{-5}$ |

Removing the rule that function 10 makes no exclusion makes the test fail on the Lennard-Jones and the Coulomb terms. `gromacs-restraint-bond-gpu.test` repeats the run on a GPU in mixed and double precision.
