"""`Truncation.PotentialSwitch` of the Python model (D[lj-potential-switch]):
two particles of a GROMACS topology inside the window, against the quintic
of the GROMACS manual, on the CPU in double precision; without
switch_distance below the cutoff it is refused, as in the control file."""
import math
import sys
from pathlib import Path

import mdir

directory = Path(sys.argv[1])
directory.mkdir(parents=True, exist_ok=True)
(directory / "system.top").write_text("""[ defaults ]
1 2 yes 1.0 1.0
[ atomtypes ]
A 18 40.0 0.0 A 0.34 1.0
[ moleculetype ]
P 1
[ atoms ]
1 A 1 P A1 1 0.0 40.0
2 A 1 P A2 1 0.0 40.0
[ system ]
pair
[ molecules ]
P 1
""")
(directory / "system.gro").write_text(
    "pair\n2\n    1P       A1    1   1.00000   1.00000   1.00000\n"
    "    1P       A2    2   2.10000   1.00000   1.00000\n"
    "   4.00000   4.00000   4.00000\n")
loaded = mdir.load_gromacs(str(directory / "system.top"),
                           str(directory / "system.gro"))


def potential(switch_distance):
    system, state = loaded.make_system(), loaded.make_state()
    system.truncation = mdir.Truncation.PotentialSwitch
    system.cutoff, system.pairlist_distance = 1.2, 1.35
    if switch_distance is not None:
        system.switch_distance = switch_distance
    system.electrostatics = mdir.Electrostatics.Cutoff
    system.dispersion = mdir.DispersionCorrection.None_
    execution = mdir.Execution()
    execution.target = mdir.Target.CPU
    execution.precision = mdir.Precision.Double
    program = mdir.compile(system, state, mdir.Integrator(), mdir.Ensemble(),
                           execution, mdir.Schedule())
    simulation = mdir.Simulation(program)
    simulation.run(0, energy=True)
    return simulation.state().energies["potential"]


sigma, epsilon, r, rs, rc = 0.34, 1.0, 1.1, 1.0, 1.2
t = (r - rs) / (rc - rs)
expected = 4 * epsilon * ((sigma / r)**12 - (sigma / r)**6) * \
    (1 - 10 * t**3 + 15 * t**4 - 6 * t**5)
observed = potential(rs)
print(f"potential {observed:.12g} kJ/mol, quintic {expected:.12g}")
assert math.isclose(observed, expected, rel_tol=1e-12, abs_tol=1e-15)
try:
    potential(None)
except mdir.InputError as error:
    print(f"refused: {error}")
else:
    raise AssertionError("a switch without switch_distance was accepted")
print("python potential switch passed")
