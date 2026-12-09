# D[lj-potential-switch]

Recorded at its merge.

**`lennard_jones_modifier = "POTENTIAL_SWITCH"` multiplies the Lennard-Jones of a topology by the quintic potential switch of GROMACS, $S(t) = 1 - 10t^3 + 15t^4 - 6t^5$ with $t = (r - r_s)/(r_c - r_s)$, so that the energy, the force, and its derivative vanish at the cutoff.** Issue #1073: a protein–DNA system prepared for GROMACS with `vdw-type = switch` (`vdw-modifier = Potential-switch`, `rvdw-switch` = 1.0 nm, `rvdw` = 1.2 nm) had no counterpart in MDIR; `SQUARED_DISTANCE_SWITCH`, the cubic in $r^2$ of CHARMM's VSWITCH, gave its LJ (SR) energy 0.021% below a rerun of GROMACS 2026.3.

The function is the one of the GROMACS reference manual [[GromacsManual2025]](../references.md#gromacsmanual2025), "Modified non-bonded interactions", derived in the white paper, Section 3.3: the polynomial of lowest degree in $t$ with $S = 1$, $S' = S'' = 0$ at $t = 0$ and $S = S' = S'' = 0$ at $t = 1$. The driver writes it into the kernel of the Lennard-Jones as $(1 - t)^3(1 + 3t + 6t^2)$, with $t$ clamped to $[0, 1]$ (exactly 1 below $r_s$, and no cancellation as $S \to 0$), before differentiation: the force is $-(u'S + uS')\,\hat{\mathbf r}$ and the virial the same derivative under a strain, with nothing added and subtracted. The pairs three bonds apart keep their plain Lennard-Jones and Coulomb is unchanged, as in GROMACS. Pair terms of the control file beside a topology take `truncation(switch)`, the same quintic, as `FORCE_SWITCH` gives them `force_switch`. The switch is in the pair kernel, which MATRIX, GROUPS, and TOWERS compile alike, on the CPU and the GPU; no path refuses it.

Refused: `switch_distance` not below `cutoff`; the correction for the dispersion (as for every switch, D210; GROMACS allows `DispCorr` with a switch); `lennard_jones = "PME"`; `[free_energy]` decoupling (as for every switch); the key without a topology, where `switch_distance` alone already gives this quintic to the terms of the control file.

Alternatives: reusing `Truncation::Switch`, the generic switch of the same function, for the topology. On a topology that value is reachable only from Python, where it computes the Steinbach–Brooks force switch (#1118); reusing it would change those runs, so the modifier has its own enumerator (`Truncation.PotentialSwitch` in Python) until #1118 is settled. Reading `vdw-modifier` from an mdp: the GROMACS reader reads no mdp; the correspondence is documented instead (driver.md; ops.md, Section 4.8).

Validation: see the PR.
