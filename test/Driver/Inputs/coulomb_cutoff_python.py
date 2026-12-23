"""`System.coulomb_cutoff` of the Python model and the checkpoint
fingerprint of `coulomb_cutoff` (D[coulomb-cutoff]), on the CPU.

The key reads the cutoff until it is set, takes nm, goes back to the cutoff
with None, and is refused above the cutoff, at or below 0, without PME, with
the prolate kernel, and with `RigidUnits.On` (a GPU target, which `compile`
resolves without a device).

The three OPC waters of pme.test on the CPU in double precision. A run with
a Coulomb cutoff below the cutoff continues only with the same Coulomb
cutoff: without it, or with another, it is other physics, refused in both
front ends and across them. Equal to the cutoff it is the run without it,
and the two continue each other in both front ends: the key is recorded
only when it splits.

    coulomb_cutoff_python.py MDIR INPUTS WORK
"""

from pathlib import Path
import shutil
import subprocess
import sys

import mdir

cli, inputs, work = sys.argv[1], Path(sys.argv[2]).resolve(), Path(sys.argv[3])
work.mkdir(parents=True, exist_ok=True)
topology, coordinates = inputs / "opc/three.prmtop", inputs / "opc/three.inpcrd"
ENTRY = "[energy] coulomb_cutoff"


# The Python front end.
def program(coulomb_cutoff):
    loaded = mdir.load_amber(str(topology), str(coordinates))
    s, state = loaded.make_system(), loaded.make_state()
    s.periodic = True
    s.cutoff = 0.9
    s.electrostatics = mdir.Electrostatics.PME
    s.dispersion = mdir.DispersionCorrection.None_
    if coulomb_cutoff is not None:
        s.coulomb_cutoff = coulomb_cutoff
    integrator = mdir.Integrator()
    integrator.method = mdir.IntegratorMethod.VelocityVerlet
    integrator.timestep = 0.0001
    bath = mdir.Ensemble()
    bath.kind = mdir.EnsembleKind.NVE
    execution = mdir.Execution()
    execution.target = mdir.Target.CPU
    execution.precision = mdir.Precision.Double
    return mdir.compile(s, state, integrator, bath, execution, mdir.Schedule())


def written(coulomb_cutoff, name):
    simulation = mdir.Simulation(program(coulomb_cutoff))
    simulation.run(2)
    path = work / f"{name}.h5"
    simulation.save_checkpoint(str(path))
    return path


def python_continues(coulomb_cutoff, checkpoint):
    try:
        mdir.Simulation(program(coulomb_cutoff), checkpoint=str(checkpoint))
    except mdir.InputError as error:
        return False, str(error)
    return True, ""


# The key of the Python model.
s = mdir.load_amber(str(topology), str(coordinates)).make_system()
s.cutoff = 0.9
assert s.coulomb_cutoff == 0.9, s.coulomb_cutoff
s.cutoff = 1.0
assert s.coulomb_cutoff == 1.0, s.coulomb_cutoff
s.coulomb_cutoff = 0.7
assert s.coulomb_cutoff == 0.7, s.coulomb_cutoff
s.coulomb_cutoff = None
assert s.coulomb_cutoff == 1.0, s.coulomb_cutoff
print("System.coulomb_cutoff follows the cutoff until it is set")


def refused(expected, coulomb_cutoff=0.37, gpu=False, **changes):
    loaded = mdir.load_amber(str(topology), str(coordinates))
    s, state = loaded.make_system(), loaded.make_state()
    s.periodic = True
    s.cutoff = 0.9
    s.electrostatics = mdir.Electrostatics.PME
    s.dispersion = mdir.DispersionCorrection.None_
    s.rigid_water = True
    for key, value in changes.items():
        setattr(s, key, value)
    s.coulomb_cutoff = coulomb_cutoff
    execution = mdir.Execution()
    execution.target = mdir.Target.GPU if gpu else mdir.Target.CPU
    if gpu:
        execution.precision = mdir.Precision.Mixed
        execution.rigid_units = mdir.RigidUnits.On
    try:
        mdir.compile(s, state, mdir.Integrator(), mdir.Ensemble(), execution,
                     mdir.Schedule())
    except mdir.InputError as error:
        assert expected in str(error), str(error)
        print(f"refused: {expected}")
        return
    raise AssertionError(f"not refused: {expected}")


refused("must be positive and at most the cutoff", coulomb_cutoff=1.0)
refused("must be positive and at most the cutoff", coulomb_cutoff=0.0)
refused("must be positive and at most the cutoff", coulomb_cutoff=-0.1)
refused("is the cutoff of the direct sum of Electrostatics.PME",
        electrostatics=mdir.Electrostatics.Cutoff)
refused("the prolate kernel's splitting is a function of its own cutoff",
        pme_kernel=mdir.PMEKernel.Prolate)
refused("'rigid_units = \"ON\"' cannot apply: a 'coulomb_cutoff' below 'cutoff'",
        gpu=True)

# The key of the cache of the skins (D401) holds R_Q when it splits, and
# only then: a GPU target with the groups and AUTO reaches, which `compile`
# keys without a device.
def skin_key(coulomb_cutoff):
    loaded = mdir.load_amber(str(topology), str(coordinates))
    s, state = loaded.make_system(), loaded.make_state()
    s.periodic = True
    s.cutoff = 0.9
    s.electrostatics = mdir.Electrostatics.PME
    s.dispersion = mdir.DispersionCorrection.None_
    s.pairlist_distance = mdir.Auto
    if coulomb_cutoff is not None:
        s.coulomb_cutoff = coulomb_cutoff
    execution = mdir.Execution()
    execution.target = mdir.Target.GPU
    execution.precision = mdir.Precision.Mixed
    execution.neighbor_structure = mdir.NeighborStructure.Groups
    plan = mdir.compile(s, state, mdir.Integrator(), mdir.Ensemble(),
                        execution, mdir.Schedule()).plan
    assert plan["skin_cache_key"], plan["skin_cache_key_reason"]
    return plan["skin_cache_key"]


without = skin_key(None)
assert "coulomb_cutoff 3.7\n" in skin_key(0.37)
assert "coulomb_cutoff" not in without and skin_key(0.9) == without
print("the key of the skins holds the Coulomb cutoff when it splits")

split = written(0.37, "py-split")
unsplit = written(None, "py-unsplit")
ok, _ = python_continues(0.37, split)
assert ok
for other in (None, 0.4):
    ok, message = python_continues(other, split)
    assert not ok and ENTRY in message, (other, message)
ok, message = python_continues(0.9, unsplit)
assert ok, message
ok, message = python_continues(None, written(0.9, "py-equal"))
assert ok, message
print("Python: the same Coulomb cutoff continues, another is refused, "
      "equal to the cutoff is the run without it")


# The control file.
def control(name, line, steps, checkpoint=None):
    path = work / f"{name}.toml"
    start = f'checkpoint = "{checkpoint}"\n' if checkpoint else ""
    path.write_text(f"""[input]
topology = "{topology}"
coordinates = "{coordinates}"
{start}[output]
energy_interval = 1
checkpoint = "{name}.h5"
checkpoint_interval = 1
[energy]
cutoff = 9.0
{line}
electrostatics = "PME"
dispersion_correction = "NONE"
[dynamics]
integrator = "VELOCITY_VERLET"
time_step = 0.0001
steps = {steps}
[ensemble]
ensemble = "NVE"
temperature = 0.0
[boundary]
type = "PERIODIC"
""")
    return path


def run(*arguments):
    result = subprocess.run([cli, "run", *arguments], cwd=work, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    return result.returncode == 0, result.stdout


def cli_continues(name, line, start):
    shutil.copy(start, work / f"{name}.h5")
    return run("--continue", str(control(name, line, 4)))


ok, text = run(str(control("cli-split", "coulomb_cutoff = 3.7", 2)))
assert ok, text
ok, text = run(str(control("cli-unsplit", "", 2)))
assert ok, text
ok, text = cli_continues("cli-same", "coulomb_cutoff = 3.7", work / "cli-split.h5")
assert ok, text
for name, line in (("cli-none", ""), ("cli-other", "coulomb_cutoff = 4.0")):
    ok, text = cli_continues(name, line, work / "cli-split.h5")
    assert not ok and ENTRY in text, (line, text)
ok, text = cli_continues("cli-equal", "coulomb_cutoff = 9.0", work / "cli-unsplit.h5")
assert ok, text
print("mdir run: the same Coulomb cutoff continues, another is refused, "
      "equal to the cutoff is the run without it")

# Across the front ends: the entry is written alike, so it is never among
# the differences when the Coulomb cutoffs agree, and always when they do
# not. (Other entries of the two models may differ.)
ok, text = cli_continues("from-py-same", "coulomb_cutoff = 3.7", split)
assert ok or ENTRY not in text, text
ok, text = cli_continues("from-py-none", "", split)
assert not ok and ENTRY in text, text
ok, message = python_continues(0.37, work / "cli-split.h5")
assert ok or ENTRY not in message, message
ok, message = python_continues(None, work / "cli-split.h5")
assert not ok and ENTRY in message, message
ok, message = python_continues(0.9, work / "cli-unsplit.h5")
assert ok or ENTRY not in message, message
print("across the front ends: the entry agrees")
print("coulomb cutoff python passed")
