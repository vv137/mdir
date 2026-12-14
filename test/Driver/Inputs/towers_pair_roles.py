"""The roles of the TOWERS screen (D[towers-pair-roles]).

Alanine dipeptide in OPC water mixes the three role sets of a charge and
Lennard-Jones: the oxygens of the waters take Lennard-Jones alone, their
hydrogens and extra points charge alone, and most solute atoms both. The
screen with the roles drops the pairs of an oxygen with a charged site of
another water, whose every term is zero. At the input frame the forces on
the waters, which take the pair terms alone, must be those of the screen
without the roles bit for bit: the pair terms of TOWERS are integer words,
independent of the order of their sums, and the exclusion pass
re-evaluates every excluded pair whatever the screen keeps. The solute's
bonded terms add with atomics in no fixed order, so its forces and the
energies are held within binary32 roundings. Electrostatics by a plain
cutoff keep PME's spread out of the comparison.

A screen that dropped a pair with a shared role (a lost charge or
Lennard-Jones mask, or the masks of the two roles joined by "and") changes
the forces by the size of a pair term, and the test fails.

The refusals: `pair_roles = "ON"` for a pair region that the analysis
cannot prove zero by roles (a custom pair term of a sum of an energy that
does not vanish with the charges), for a build in which a kernel that
evaluates the energy goes without the roles while the force-only kernel
takes them (a constant energy within the cutoff), and a value that is not a
choice. Under AUTO that build keeps the roles and records the kernels
without them, with the reason.
"""

import json
from pathlib import Path
import subprocess
import sys

import mdir
import numpy as np

cli, inputs, work = sys.argv[1:]
inputs, work = Path(inputs).resolve(), Path(work).resolve()
topology, coordinates = inputs / "opc/opc.prmtop", inputs / "opc/opc.inpcrd"
# The solute's 22 atoms come first; the waters follow.
SOLUTE, EPS32 = 22, 2.0**-24
lines = topology.read_text().split("%FLAG ATOM_NAME")[1].split("%FLAG")[0].splitlines()[2:]
names = [line[k:k + 4].strip() for line in lines for k in range(0, len(line), 4)]
assert names[SOLUTE:SOLUTE + 4] == ["O", "H1", "H2", "EPW"], names[:30]
PINS = dict(threads=128, blocks_per_sm=1, panel=64, stripe=64, records=64,
            split=1, cell_height="FULL", pack="COMPACT")


def program(roles, screen, ensemble="NVT"):
    loaded = mdir.load_amber(str(topology), str(coordinates))
    system, state = loaded.make_system(), loaded.make_state()
    system.periodic = True
    system.cutoff = 0.8
    system.electrostatics = mdir.Electrostatics.Cutoff
    system.dispersion = mdir.DispersionCorrection.None_
    system.rigid_water = True
    system.rigid_hydrogen_bonds = True
    state = state.draw_velocities(system, 300.0, 1701)
    integrator = mdir.Integrator()
    integrator.method = mdir.IntegratorMethod.VelocityVerlet
    integrator.timestep = 0.002
    bath = mdir.Ensemble()
    bath.kind = getattr(mdir.EnsembleKind, ensemble)
    bath.temperature, bath.seed = 300.0, 1701
    if ensemble == "NPT":
        bath.pressure = 1.0
    execution = mdir.Execution()
    execution.target = mdir.Target.GPU
    execution.precision = mdir.Precision.Mixed
    execution.neighbor_structure = mdir.NeighborStructure.Towers
    execution.step_graph = "LAUNCH"
    execution.towers_shape = dict(PINS, screen=screen, pair_roles=roles)
    return mdir.compile(system, state, integrator, bath, execution,
                        mdir.Schedule())


def evaluate(compiled):
    simulation = mdir.Simulation(compiled)
    simulation.run(0, energy=True)
    at = simulation.state()
    return (np.asarray(at.forces, dtype=np.float64),
            {key: float(value) for key, value in at.energies.items()})


for ensemble in ("NVT", "NPT"):
    for screen in ("MMA", "SCALAR"):
        on, off = program("ON", screen, ensemble), program("OFF", screen, ensemble)
        report = on.plan["towers_shape"]
        choice = report["pair_roles_choice"]
        assert report["effective"]["pair_roles"] == "ON", report
        assert off.plan["towers_shape"]["effective"]["pair_roles"] == "OFF"
        kinds = sorted(role["kind"] for role in choice["roles"])
        assert kinds == ["nonzero", "type with a nonzero row of a table"], choice
        # The three role sets of the fixture, and pairs that share none.
        assert len(choice["particles_by_roles"]) == 3, choice
        assert choice["pairs_sharing_none"] is True, choice
        (fa, ea), (fb, eb) = evaluate(on), evaluate(off)
        # The waters feel the pair terms alone: identical words give identical
        # forces. The solute's bonded terms add with atomics in no fixed
        # order (an observed 1.1e-5 of 3.6e3 kJ/mol/nm on one atom between
        # two runs): there, and for the energies, the bound is 64 binary32
        # roundings of the largest force or of the sum of magnitudes.
        same = np.array_equal(fa[SOLUTE:], fb[SOLUTE:])
        worst = np.abs(fa[SOLUTE:] - fb[SOLUTE:]).max()
        solute = np.abs(fa[:SOLUTE] - fb[:SOLUTE]).max()
        bound = 64 * EPS32 * np.abs(fb).max()
        print(f"{ensemble} {screen}: water forces identical {same} (max "
              f"difference {worst:.3e}), solute {solute:.3e} within {bound:.3e}",
              flush=True)
        assert same, (ensemble, screen, worst)
        assert solute <= bound, (solute, bound)
        for key in eb:
            assert abs(ea[key] - eb[key]) <= 64 * EPS32 * (1 + abs(eb[key])), (key, ea[key], eb[key])

# AUTO takes the roles here, since an oxygen and a hydrogen share none.
auto = program("AUTO", "MMA").plan["towers_shape"]
assert auto["effective"]["pair_roles"] == "ON", auto
assert auto["pair_roles_choice"]["requested"] == "AUTO", auto
print("AUTO takes the roles")


def refused(name, toml, expected):
    directory = work / name
    directory.mkdir(exist_ok=True)
    (directory / "run.toml").write_text(toml)
    run = subprocess.run([cli, "check", "--json", "run.toml"], cwd=directory,
                         capture_output=True, text=True)
    text = run.stdout + run.stderr
    assert run.returncode != 0 and expected in text, text
    print(f"{name} refused: {expected}")
    return text


BASE = f"""[input]
topology = "{topology}"
coordinates = "{coordinates}"
[energy]
cutoff = 8.0
electrostatics = "CUTOFF"
dispersion_correction = "NONE"
{{pair}}
[constraints]
rigid_water = true
hydrogen_bonds = true
[dynamics]
integrator = "VELOCITY_VERLET"
time_step = 0.002
steps = 10
seed = 1701
[ensemble]
ensemble = "NVT"
temperature = 300.0
[thermostat]
method = "V-RESCALE"
[boundary]
type = "PERIODIC"
[execution]
target = "GPU"
precision = "MIXED"
neighbor_structure = "TOWERS"
towers_shape = {{{{pair_roles = {{roles}}}}}}
"""

refused("invalid", BASE.format(pair="", roles='"MAYBE"'), "pair_roles")
# A harmonic attraction of every pair within the cutoff: not zero when a pair
# shares no role, so ON has nothing to prove.
shifted = BASE.format(pair='[[energy.pair]]\nname = "shift"\n'
                      'expression = "0.001*r^2"\n', roles='"ON"')
refused("unproven", shifted, "needs a pair region that is zero by the roles")
# A constant energy within the cutoff: its force is zero, so the force-only
# kernel keeps the roles, but the kernels that evaluate the energy cannot
# drop a pair that shares no role. ON refuses the build; AUTO keeps the
# roles where they are proven and records why the others go without them.
constant = '[[energy.pair]]\nname = "constant"\nexpression = "0.001"\n'
text = refused("energy kernel", BASE.format(pair=constant, roles='"ON"'),
               "kernel takes no roles: no part of the pair region is zero")
assert "towers_force kernel" not in text, text
directory = work / "energy-auto"
directory.mkdir(exist_ok=True)
(directory / "run.toml").write_text(BASE.format(pair=constant, roles='"AUTO"'))
run = subprocess.run([cli, "check", "--json", "run.toml"], cwd=directory,
                     capture_output=True, text=True)
assert run.returncode == 0, run.stdout + run.stderr


def find(value, key):
    if isinstance(value, dict):
        if key in value:
            return value[key]
        value = list(value.values())
    if isinstance(value, list):
        for v in value:
            if (found := find(v, key)) is not None:
                return found
    return None


choice = find(json.loads(run.stdout), "pair_roles_choice")
assert choice and choice["value"] == "ON", choice
kernels = {k["kernel"]: k for k in choice["kernels"]}
assert kernels["towers_force"]["value"] == "ON", kernels
off = [k for k in choice["kernels"] if k["value"] == "OFF"]
assert off and all("no part of the pair region" in k["reason"] for k in off), kernels
print("AUTO records " + ", ".join(sorted(k["kernel"] for k in off)) + " without the roles")
print("pair roles passed")
