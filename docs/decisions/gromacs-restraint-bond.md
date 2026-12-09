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
l = \max(0, r_0 - r), \qquad d = \max(0, \min(r, r_2) - r_1), \qquad e = \max(0, r - r_2),
$$

$V = \tfrac12 k (l^2 + d^2) + k (r_2 - r_1)\, e$ in every region when $r_0 \le r_1 \le r_2$: below $r_0$ only $l$ is nonzero; between $r_0$ and $r_1$ none is; between $r_1$ and $r_2$ only $d = r - r_1$; beyond $r_2$, $d = r_2 - r_1$ and $e = r - r_2$, which gives $\tfrac12 k (r_2 - r_1)^2 + k (r_2 - r_1)(r - r_2)$, the last line. The reader writes this expression as the term `restraint_bond` over the pairs of the bonds, with the per-bond parameters `low`, `up1`, `up2` in Å and `kdr` in kcal mol⁻¹ Å⁻², as `gromos_bond` is written (D136). The forces and the virial come from the differentiation of the expression (D2); `min` and `max` are differentiated by the branch they take, which is exact away from the three breakpoints and, $V'$ being continuous, exact at them too. No new form of term is needed: the expression is the potential, not an approximation.

A bond of function 10 is not a chemical bond: as in GROMACS it adds no exclusions, and it does not join atoms in the search for the atoms within `nrexcl` bonds. It is not a bond of `Topology.bonds`, so `[constraints] hydrogen_bonds` never constrains it. Its parameters come from the line or from `[ bondtypes ]` of function 10.

## 2. What is refused

- **Parameters out of order.** For $r_0 > r_1$ or $r_1 > r_2$ the manual's regions overlap and the definition depends on the order in which they are tested; the expression above would not follow any one order. The reader refuses such a bond, and a negative `low`, naming the three values.
- **A count other than 4 or 8, and a state B that differs.** Eight parameters are accepted when the four of the state B equal those of the state A, as for bonds of function 1; free-energy perturbation of the topology's bonded terms is not supported.
- **`[ intermolecular_interactions ]`.** The section numbers the atoms of the whole system, after `[ molecules ]`, which the reader's molecule-by-molecule expansion does not model; function-10 bonds in it are its most common content. The section was refused before as unknown; it is now refused with a message that points to `[[energy.bond]]`, `[[energy.angle]]`, and `[[energy.dihedral]]` of the control file, whose `particles` number the atoms of the whole topology from 1, as the section does. Reading it is left to a later piece of work.

Existing inputs run as before: a topology without bonds of function 10 builds the same terms.

## 3. Validation

See the pull request and `test/Driver/gromacs-restraint-bond.test`.
