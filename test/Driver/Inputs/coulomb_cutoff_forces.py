"""The Coulomb cutoff of PME below the Lennard-Jones cutoff
(D[coulomb-cutoff]) on the CPU and the GPU, through `System.coulomb_cutoff`.

Alanine dipeptide in OPC water, PME with the β of 9 A given, a cutoff of
9 A and a Coulomb cutoff of 5 A: the tail of the direct sum at 5 A,
erfc(β R_Q) = 1.4e-2, is large, so a path that kept the pairs between 5 and
9 A would be off by the size printed as "split". The reference is the CPU in
double precision with the split. Against it, at the input frame:

- the CPU in mixed precision; the GPU matrix in double and mixed precision,
  and the GPU groups in mixed precision;
- TOWERS in mixed precision, with the MMA screen and the roles ON, OFF and
  AUTO, which takes them (the hydrogens and extra points of a water share no
  role with an oxygen beyond R_Q: neither charge within it, nor
  Lennard-Jones), and with the scalar screen and the roles ON and OFF.

The bound of each is a fraction of the rms force: 1e-9 in double precision,
which differs from the reference by the order of its sums alone, and 5e-5 in
mixed precision, about ten times the roundings of binary32 measured here
(2.6e-6 to 3.1e-6). The split itself changes the forces by 6.0e-2 of the rms
force. The potential energy is held to the same relative bounds.

The roles ON and OFF are also compared with each other: the largest
difference of a force component is held to 1e-2 kJ/mol/nm (measured: 5e-4,
the noise of the atomic sums). A screen that dropped the Lennard-Jones of
two oxygens between 5 and 9 A would change a force by 0.07 to 0.8 kJ/mol/nm.

(The key of the model and its refusals are tested on the CPU, in
coulomb_cutoff_python.py.) Equal to the cutoff, the forces on the CPU in double precision
are those of the run without it, to the bit; on the GPU in mixed precision
they differ from it by no more than two runs without it differ from each
other (1.2e-7 of the rms force, the order of the atomic sums), held to
1e-6.
"""

from pathlib import Path
import sys

import mdir
import numpy as np

inputs = Path(sys.argv[1]).resolve()
topology, coordinates = inputs / "opc/opc.prmtop", inputs / "opc/opc.inpcrd"
BETA = 3.470459193712156  # nm^-1, erfc(β 0.9 nm) = 1e-5
R_Q = 0.5
PINS = dict(threads=128, blocks_per_sm=1, panel=64, stripe=64, records=64,
            split=1, pack="COMPACT")


def system(coulomb_cutoff=R_Q, shift=False, water="OPC"):
    if water == "OPC":
        loaded = mdir.load_amber(str(topology), str(coordinates))
    else:
        loaded = mdir.load_gromacs(str(inputs / "triclinic/water.top"),
                                   str(inputs / "triclinic/dodecahedron.gro"))
    s, state = loaded.make_system(), loaded.make_state()
    s.periodic = True
    s.cutoff = 0.9 if water == "OPC" else 0.7
    if shift:
        s.coulomb_modifier = mdir.CoulombModifier.PotentialShift
    s.electrostatics = mdir.Electrostatics.PME
    s.pme_alpha = BETA
    s.dispersion = mdir.DispersionCorrection.None_
    s.rigid_water = True
    s.rigid_hydrogen_bonds = True
    if coulomb_cutoff is not None:
        s.coulomb_cutoff = coulomb_cutoff
    return s, state


def evaluate(target, precision, coulomb_cutoff=R_Q, towers=None,
             structure=None, screen="MMA", shift=False, water="OPC"):
    s, state = system(coulomb_cutoff, shift, water)
    integrator = mdir.Integrator()
    integrator.method = mdir.IntegratorMethod.VelocityVerlet
    integrator.timestep = 0.002
    bath = mdir.Ensemble()
    bath.kind = mdir.EnsembleKind.NVE
    execution = mdir.Execution()
    execution.target = target
    execution.precision = precision
    if structure is not None:
        execution.neighbor_structure = getattr(mdir.NeighborStructure, structure)
    if towers is not None:
        execution.neighbor_structure = mdir.NeighborStructure.Towers
        execution.towers_shape = dict(PINS, screen=screen, pair_roles=towers)
        if water != "OPC":
            # The dodecahedron of 2.6 nm takes the half cells at 7 A.
            execution.towers_shape["cell_height"] = "HALF"
    compiled = mdir.compile(s, state, integrator, bath, execution,
                            mdir.Schedule())
    simulation = mdir.Simulation(compiled)
    simulation.run(0, energy=True)
    at = simulation.state()
    energies = {key: float(value) for key, value in at.energies.items()}
    return compiled, np.asarray(at.forces, dtype=np.float64), energies


def rms(f):
    return float(np.sqrt((f ** 2).sum(1).mean()))


CPU, GPU = mdir.Target.CPU, mdir.Target.GPU
DOUBLE, MIXED = mdir.Precision.Double, mdir.Precision.Mixed
_, reference, e_ref = evaluate(CPU, DOUBLE)
_, full, e_full = evaluate(CPU, DOUBLE, coulomb_cutoff=None)
scale = rms(reference)
split = rms(reference - full) / scale
print(f"split: {split:.3e} of the rms force {scale:.1f} kJ/mol/nm")
assert split > 1e-2, split
# The potential energy changes with the split (the terms apart, the
# Lennard-Jones unchanged among them, are checked in coulomb-cutoff.test).
assert abs(e_ref["potential"] - e_full["potential"]) > 1.0, (e_ref, e_full)
print(f"potential {e_ref['potential']:.4f}, without the split {e_full['potential']:.4f} kJ/mol")


def compare(name, forces, energies, bound, against=None):
    f_ref, e_against = against or (reference, e_ref)
    error = rms(forces - f_ref) / rms(f_ref)
    worst = max(abs(energies[k] - e_against[k]) / abs(e_against[k])
                for k in ("potential", "virial"))
    print(f"{name}: force {error:.2e}, energy and virial {worst:.2e} within "
          f"{bound:.0e}", flush=True)
    assert error <= bound and worst <= bound, (name, error, worst, bound)


compare("CPU mixed", *evaluate(CPU, MIXED)[1:], 5e-5)
for structure, precision, bound in (("Matrix", DOUBLE, 1e-9),
                                    ("Matrix", MIXED, 5e-5),
                                    ("Groups", MIXED, 5e-5)):
    compiled, forces, energies = evaluate(GPU, precision, structure=structure)
    assert compiled.plan["neighbor_structure"] == structure.lower(), compiled.plan
    compare(f"GPU {structure.lower()} {precision.name.lower()}", forces,
            energies, bound)
for screen, choices in (("MMA", ("ON", "OFF", "AUTO")), ("SCALAR", ("ON", "OFF"))):
    by_roles = {}
    for roles in choices:
        compiled, forces, energies = evaluate(GPU, MIXED, towers=roles,
                                              screen=screen)
        report = compiled.plan["towers_shape"]
        expected = "OFF" if roles == "OFF" else "ON"
        assert report["effective"]["pair_roles"] == expected, report
        compare(f"TOWERS {screen} roles {roles} -> {expected}", forces,
                energies, 5e-5)
        by_roles[roles] = forces
    largest = np.abs(by_roles["ON"] - by_roles["OFF"]).max()
    print(f"TOWERS {screen} roles ON vs OFF: largest difference {largest:.1e} "
          f"kJ/mol/nm within 1e-2", flush=True)
    assert largest <= 1e-2, (screen, largest)

# The shift at R_Q changes the energy, not the forces or the virial, on the
# CPU in double precision; on the GPU, with the matrix and with TOWERS
# (whose virial goes through the masks of both limits), the shifted energy,
# the virial and the forces agree with that reference.
_, shifted, e_shifted = evaluate(CPU, DOUBLE, shift=True)
change = e_shifted["potential"] - e_ref["potential"]
print(f"shift: {change:.4f} kJ/mol", flush=True)
assert abs(change) > 1.0, change
assert rms(shifted - reference) / scale <= 1e-12
assert abs(e_shifted["virial"] - e_ref["virial"]) <= 1e-9 * abs(e_ref["virial"])
compare("GPU matrix mixed, shifted",
        *evaluate(GPU, MIXED, structure="Matrix", shift=True)[1:], 5e-5,
        against=(shifted, e_shifted))
compare("TOWERS MMA roles ON, shifted",
        *evaluate(GPU, MIXED, towers="ON", shift=True)[1:], 5e-5,
        against=(shifted, e_shifted))

# Three-site water (TIP3P, 403 molecules in a rhombic dodecahedron), cutoff
# 7 A, R_Q = 5 A. Every site carries a charge, so every two particles share
# a role and the screen of D480 alone would leave the roles off; beyond R_Q
# a hydrogen, which has no Lennard-Jones, shares none with any particle, and
# AUTO takes the roles by the rule of the near radius. Without the key it
# does not.
_, t_reference, t_e = evaluate(CPU, DOUBLE, water="TIP3P")
t_forces = {}
for roles in ("AUTO", "ON", "OFF"):
    compiled, forces, energies = evaluate(GPU, MIXED, towers=roles, water="TIP3P")
    choice = compiled.plan["towers_shape"]["pair_roles_choice"]
    if roles == "AUTO":
        lennard_jones = [k for k, role in enumerate(choice["roles"])
                         if role["kind"] == "type with a nonzero row of a table"]
        assert choice["value"] == "ON", choice
        assert choice["pairs_sharing_none"] is False, choice
        assert choice["pairs_sharing_none_beyond_near_radius"] is True, choice
        assert abs(choice["near_radius"] - 5.0) < 1e-9, choice
        assert choice["roles_beyond_near_radius"] == lennard_jones, choice
        print(f"TIP3P AUTO -> ON: {choice['reason']}", flush=True)
    compare(f"TIP3P TOWERS roles {roles}", forces, energies, 5e-5,
            against=(t_reference, t_e))
    t_forces[roles] = forces
largest = np.abs(t_forces["ON"] - t_forces["OFF"]).max()
print(f"TIP3P roles ON vs OFF: largest difference {largest:.1e} kJ/mol/nm "
      f"within 1e-2", flush=True)
assert largest <= 1e-2, largest
compiled = evaluate(GPU, MIXED, coulomb_cutoff=None, towers="AUTO",
                    water="TIP3P")[0]
choice = compiled.plan["towers_shape"]["pair_roles_choice"]
assert choice["value"] == "OFF" and "near_radius" not in choice, choice
print(f"TIP3P without the key: AUTO -> OFF: {choice['reason']}")

# Equal to the cutoff, the run is the run without the key: on the CPU in
# double precision, whose sums have a fixed order, to the bit; on the GPU
# within the noise of its atomic sums (coulomb-cutoff.test shows that the
# programs are the same).
_, equal, _ = evaluate(CPU, DOUBLE, coulomb_cutoff=0.9)
same = np.array_equal(equal, full)
print(f"equal to the cutoff: same forces {same}")
assert same
_, gpu_equal, _ = evaluate(GPU, MIXED, coulomb_cutoff=0.9)
_, gpu_without, _ = evaluate(GPU, MIXED, coulomb_cutoff=None)
noise = rms(gpu_equal - gpu_without) / scale
print(f"equal to the cutoff on the GPU: {noise:.1e} of the rms force within 1e-6")
assert noise <= 1e-6, noise
print("coulomb cutoff passed")
