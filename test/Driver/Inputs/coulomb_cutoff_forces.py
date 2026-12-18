"""The Coulomb cutoff of PME below the Lennard-Jones cutoff
(D[coulomb-cutoff]) on the CPU and the GPU, through `System.coulomb_cutoff`.

Alanine dipeptide in OPC water, PME with the β of 9 A given, a cutoff of
9 A and a Coulomb cutoff of 5 A: the tail of the direct sum at 5 A,
erfc(β R_Q) = 1.4e-2, is large, so a path that kept the pairs between 5 and
9 A would be off by the size printed as "split". The reference is the CPU in
double precision with the split. Against it, at the input frame:

- the CPU in mixed precision, and the GPU in double and mixed precision with
  the lists;
- TOWERS in mixed precision with the roles of its screen ON and OFF, and
  AUTO, which takes them (the hydrogens and extra points of a water share no
  role with an oxygen beyond R_Q: neither charge within it, nor
  Lennard-Jones).

The bound of each is a fraction of the rms force: 1e-9 in double precision,
which differs from the reference by the order of its sums alone, and 5e-5 in
mixed precision, about ten times the roundings of binary32 measured here
(2.6e-6 to 3.1e-6). The split itself changes the forces by 6.0e-2 of the rms
force. The potential energy is held to the same relative bounds.

`System.coulomb_cutoff` reads the cutoff until it is set, takes nm, goes back
to the cutoff with None, and is refused above the cutoff, at or below 0, and
without PME. Equal to the cutoff, the forces on the CPU in double precision
are those of the run without it, to the bit.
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
            split=1, pack="COMPACT", screen="MMA")


def system(coulomb_cutoff=R_Q):
    loaded = mdir.load_amber(str(topology), str(coordinates))
    s, state = loaded.make_system(), loaded.make_state()
    s.periodic = True
    s.cutoff = 0.9
    s.electrostatics = mdir.Electrostatics.PME
    s.pme_alpha = BETA
    s.dispersion = mdir.DispersionCorrection.None_
    s.rigid_water = True
    s.rigid_hydrogen_bonds = True
    if coulomb_cutoff is not None:
        s.coulomb_cutoff = coulomb_cutoff
    return s, state


def evaluate(target, precision, coulomb_cutoff=R_Q, towers=None):
    s, state = system(coulomb_cutoff)
    integrator = mdir.Integrator()
    integrator.method = mdir.IntegratorMethod.VelocityVerlet
    integrator.timestep = 0.002
    bath = mdir.Ensemble()
    bath.kind = mdir.EnsembleKind.NVE
    execution = mdir.Execution()
    execution.target = target
    execution.precision = precision
    if towers is not None:
        execution.neighbor_structure = mdir.NeighborStructure.Towers
        execution.towers_shape = dict(PINS, pair_roles=towers)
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


def compare(name, forces, energies, bound):
    error = rms(forces - reference) / scale
    worst = abs(energies["potential"] - e_ref["potential"]) / abs(e_ref["potential"])
    print(f"{name}: force {error:.2e}, energy {worst:.2e} within {bound:.0e}",
          flush=True)
    assert error <= bound and worst <= bound, (name, error, worst, bound)


compare("CPU mixed", *evaluate(CPU, MIXED)[1:], 5e-5)
compare("GPU double", *evaluate(GPU, DOUBLE)[1:], 1e-9)
compare("GPU mixed", *evaluate(GPU, MIXED)[1:], 5e-5)
for roles in ("ON", "OFF", "AUTO"):
    compiled, forces, energies = evaluate(GPU, MIXED, towers=roles)
    report = compiled.plan["towers_shape"]
    expected = "OFF" if roles == "OFF" else "ON"
    assert report["effective"]["pair_roles"] == expected, report
    compare(f"TOWERS roles {roles} -> {report['effective']['pair_roles']}",
            forces, energies, 5e-5)

# The key of the Python model.
s, _ = system(coulomb_cutoff=None)
assert s.coulomb_cutoff == s.cutoff == 0.9, (s.coulomb_cutoff, s.cutoff)
s.cutoff = 1.0
assert s.coulomb_cutoff == 1.0, s.coulomb_cutoff
s.coulomb_cutoff = 0.7
assert s.coulomb_cutoff == 0.7, s.coulomb_cutoff
s.coulomb_cutoff = None
assert s.coulomb_cutoff == 1.0, s.coulomb_cutoff
print("System.coulomb_cutoff follows the cutoff until it is set")


def refused(expected, **changes):
    s, state = system(coulomb_cutoff=None)
    for key, value in changes.items():
        setattr(s, key, value)
    execution = mdir.Execution()
    execution.target = CPU
    try:
        mdir.compile(s, state, mdir.Integrator(), mdir.Ensemble(), execution,
                     mdir.Schedule())
    except Exception as error:  # noqa: BLE001
        assert expected in str(error), str(error)
        print(f"refused: {expected}")
        return
    raise AssertionError(f"not refused: {changes}")


refused("must be positive and at most the cutoff", coulomb_cutoff=1.0)
refused("must be positive and at most the cutoff", coulomb_cutoff=0.0)
refused("is the cutoff of the direct sum of Electrostatics.PME",
        electrostatics=mdir.Electrostatics.Cutoff, coulomb_cutoff=0.5)

# Equal to the cutoff, the run is the run without the key: on the CPU in
# double precision, whose sums have a fixed order, to the bit. (On the GPU
# the atomic sums of the mesh differ from run to run; coulomb-cutoff.test
# shows that the programs are the same.)
_, equal, _ = evaluate(CPU, DOUBLE, coulomb_cutoff=0.9)
same = np.array_equal(equal, full)
print(f"equal to the cutoff: same forces {same}")
assert same
print("coulomb cutoff passed")
