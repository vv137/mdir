"""System.coulomb_constant of the Python model (D[coulomb-constant]): a
preset name, as `[energy] coulomb_constant` of the control file, or a number
in kJ nm mol^-1 e^-2; against `mdir run`, and the refusals."""
import math
import pathlib
import subprocess
import sys

import numpy as np
import mdir

root = sys.argv[1]
cli = sys.argv[2]
work = pathlib.Path(sys.argv[3])
SEED = 271828
# kJ nm per kcal Å, as the builder converts.
FACTOR = 4.184 * 0.1


def expect(error, call, text=""):
    try:
        call()
    except error as exc:
        assert text in str(exc), str(exc)
        return
    raise AssertionError(f"expected {error.__name__}")


def cli_run(name, constant):
    path = work / f"{name}.toml"
    path.write_text(f"""[input]
topology = "{root}/dipeptide.prmtop"
coordinates = "{root}/dipeptide.inpcrd"
[energy]
cutoff = 8.0
pairlist_distance = 9.0
electrostatics = "PME"
coulomb_constant = {constant}
[constraints]
hydrogen_bonds = true
rigid_water = true
[dynamics]
time_step = 0.0005
steps = 10
seed = {SEED}
[output]
checkpoint = "{name}.h5"
checkpoint_interval = 10
energy_interval = 10
[ensemble]
ensemble = "NVE"
temperature = 300.0
[boundary]
type = "PERIODIC"
[execution]
target = "CPU"
precision = "DOUBLE"
deterministic = true
""")
    subprocess.run([cli, "run", str(path)], cwd=work, check=True, stdout=subprocess.DEVNULL)
    state = {}
    for field in ("positions", "velocities", "forces"):
        out = subprocess.run([cli, "checkpoint", f"--print={field}", f"{name}.h5"], cwd=work,
                             check=True, stdout=subprocess.PIPE, text=True).stdout
        state[field] = np.array([[float(x) for x in line.split()[2:]] for line in out.splitlines()])
    return state


def make():
    loaded = mdir.load_amber(root + "/dipeptide.prmtop", root + "/dipeptide.inpcrd")
    system, state = loaded.make_system(), loaded.make_state()
    system.cutoff, system.pairlist_distance = 0.8, 0.9
    system.truncation = mdir.Truncation.None_
    system.electrostatics = mdir.Electrostatics.PME
    system.rigid_hydrogen_bonds = system.rigid_water = True
    return system, state


def python_run(constant):
    system, state = make()
    if constant is not None:
        system.coulomb_constant = constant
    state = state.draw_velocities(system, 300.0, SEED)
    integrator, ensemble, execution = mdir.Integrator(), mdir.Ensemble(), mdir.Execution()
    integrator.timestep, ensemble.temperature = 0.0005, 300.0
    execution.target, execution.precision = mdir.Target.CPU, mdir.Precision.Double
    execution.deterministic = True
    simulation = mdir.Simulation(mdir.compile(system, state, integrator, ensemble, execution,
                                              mdir.Schedule()))
    simulation.run(10, energy=True)
    return simulation.state()


def same(state, reference):
    return [float(np.abs(getattr(state, f) - reference[f]).max())
            for f in ("positions", "velocities", "forces")]


# The default is MDIR's constant.
assert mdir.System().coulomb_constant == "MDIR"
system = mdir.System()
system.coulomb_constant = "charmm"
assert system.coulomb_constant == "CHARMM"
system.coulomb_constant = 138.9
assert system.coulomb_constant == 138.9

# A preset, and the same constant as a number in kJ nm mol^-1 e^-2, give
# the state of `mdir run` with the preset, to the bit.
reference = cli_run("charmm", '"CHARMM"')
for constant in ("CHARMM", 332.0716 * FACTOR):
    differences = same(python_run(constant), reference)
    assert differences == [0.0, 0.0, 0.0], (constant, differences)
    print(f"{constant!r}: the state at step 10 equals that of mdir run to the bit")
# AMBER as well, and the constant changes the state.
reference = cli_run("amber", '"AMBER"')
assert same(python_run("AMBER"), reference) == [0.0, 0.0, 0.0]
print("'AMBER': the state at step 10 equals that of mdir run to the bit")
default = python_run(None)
moved = same(default, reference)[2]
assert moved > 1e-6, moved
print(f"the constant changes the forces by up to {moved:.1e} kJ/mol/nm")
named = python_run("MDIR")
assert all(np.array_equal(getattr(named, f), getattr(default, f))
           for f in ("positions", "velocities", "forces"))
print("'MDIR': the default, to the bit")

# Refusals: an unknown name, zero, a negative number, nan, inf, a boolean.
system = mdir.System()
expect(mdir.InputError, lambda: setattr(system, "coulomb_constant", "GROMACS"), "coulomb_constant")
for bad in (0.0, -138.9, math.nan, math.inf):
    expect(mdir.InputError, lambda: setattr(system, "coulomb_constant", bad), "positive finite")
expect(TypeError, lambda: setattr(system, "coulomb_constant", True), "coulomb_constant")
print("coulomb constant passed")
