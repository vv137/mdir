"""Compare Python and CLI TOWERS trajectories and exercise launch setup."""

import json
from pathlib import Path
from shutil import copyfile
import subprocess
import sys
import warnings

import mdir
import numpy as np


cli, inputs, work = sys.argv[1:]
inputs, work = Path(inputs).resolve(), Path(work).resolve()
fixtures = {
    "rectangular": ("AMBER", inputs / "dipeptide/dipeptide.prmtop",
                    inputs / "dipeptide/dipeptide.inpcrd", 32, 0.8),
    "triclinic": ("GROMACS", inputs / "triclinic/water.top",
                  inputs / "triclinic/dodecahedron.gro", 28, 0.55),
}
STEPS, PERIOD, SEED = 20, 10, 1701
PINS = dict(threads=128, blocks_per_sm=1, panel=64, stripe=64, records=16,
            split=1, cell_height="FULL", pack="COMPACT", screen="scalar")


def control(directory, box, ensemble, pins, target="GPU", *, steps=STEPS,
            checkpoint_interval=STEPS):
    directory.mkdir(exist_ok=True)
    file_format, topology, coordinates, grid, cutoff = fixtures[box]
    table = ", ".join(f"{key} = {json.dumps(value)}" for key, value in pins.items())
    barostat = '[barostat]\nmethod = "C-RESCALE"' if ensemble == "NPT" else ""
    path = directory / "run.toml"
    path.write_text(f"""[input]
format = "{file_format}"
topology = "{topology}"
coordinates = "{coordinates}"
[energy]
cutoff = {10 * cutoff:g}
electrostatics = "PME"
[pme]
grid = [{grid}, {grid}, {grid}]
[constraints]
rigid_water = true
hydrogen_bonds = {str(box == "rectangular").lower()}
[dynamics]
integrator = "VELOCITY_VERLET"
time_step = 0.001
steps = {steps}
seed = {SEED}
center_of_mass_interval = {PERIOD}
[output]
energy = "cli.dat"
energy_interval = {PERIOD}
checkpoint = "cli.h5"
checkpoint_interval = {checkpoint_interval}
manifest = "cli.json"
[ensemble]
ensemble = "{ensemble}"
temperature = 300.0
[thermostat]
method = "V-RESCALE"
interval = {PERIOD}
{barostat}
[boundary]
type = "PERIODIC"
[execution]
target = "{target}"
precision = "MIXED"
neighbor_structure = "TOWERS"
step_graph = "LAUNCH"
coupling_step = "HOST"
towers_shape = {{{table}}}
""")
    return path


def model(box, ensemble):
    file_format, topology, coordinates, grid, cutoff = fixtures[box]
    load = mdir.load_amber if file_format == "AMBER" else mdir.load_gromacs
    loaded = load(str(topology), str(coordinates))
    system, state = loaded.make_system(), loaded.make_state()
    # Match the explicit [boundary] entry in the CLI continuation fingerprint.
    system.periodic = True
    system.cutoff = cutoff
    system.electrostatics = mdir.Electrostatics.PME
    system.pme_grid = [grid] * 3
    system.rigid_water = True
    system.rigid_hydrogen_bonds = box == "rectangular"
    state = state.draw_velocities(system, 300.0, SEED)
    integrator = mdir.Integrator()
    integrator.method = mdir.IntegratorMethod.VelocityVerlet
    integrator.timestep = 0.001
    bath = mdir.Ensemble()
    bath.kind = getattr(mdir.EnsembleKind, ensemble)
    bath.temperature, bath.seed = 300.0, SEED
    bath.coupling_period = bath.com_period = PERIOD
    execution = mdir.Execution()
    execution.target = mdir.Target.GPU
    execution.precision = mdir.Precision.Mixed
    execution.neighbor_structure = mdir.NeighborStructure.Towers
    execution.step_graph = "LAUNCH"
    schedule = mdir.Schedule()
    schedule.steps, schedule.energy_period = STEPS, PERIOD
    return system, state, integrator, bath, execution, schedule


def compare(quantity, actual, reference, relative, floor):
    actual, reference = np.asarray(actual), np.asarray(reference)
    assert actual.shape == reference.shape, (quantity, actual.shape, reference.shape)
    difference = np.abs(actual - reference)
    budget = floor + relative * np.abs(reference)
    print(f"{quantity}: max reference {np.abs(reference).max():.6g}, "
          f"max difference {difference.max():.6g}, tolerance {relative:g} relative + {floor:g}",
          flush=True)
    assert np.all(difference <= budget), (quantity, np.max(difference / budget))


def energies(path):
    rows = np.loadtxt(path)
    assert list(rows[:, 0]) == [0, PERIOD, STEPS], rows
    # Total, potential and kinetic energy, in kcal/mol.
    return rows[:, 2:5]


def against_cli(box, ensemble):
    directory = work / f"{box}-{ensemble}"
    path = control(directory, box, ensemble, PINS)
    run = subprocess.run([cli, "run", str(path)], cwd=directory,
                         capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr
    reference = mdir.read_checkpoint(str(directory / "cli.h5"))
    effective = json.loads((directory / "cli.json").read_text().splitlines()[0])["effective"]
    args = model(box, ensemble)
    execution = args[-2]
    execution.towers_shape = PINS
    assert execution.towers_shape == PINS
    program = mdir.compile(*args)
    assert program.plan["step_graph"] == "LAUNCH"
    assert program.plan["neighbor_structure"] == effective["neighbor_structure"] == "towers"
    for field in ("requested", "source", "effective", "selection", "grid_bins"):
        assert program.plan["towers_shape"][field] == effective["towers_shape"][field], field
    # Every particle of these waters is charged: AUTO keeps the roles off
    # (D[towers-pair-roles]).
    assert program.plan["towers_shape"]["effective"] == dict(
        PINS, screen="SCALAR", pair_roles="OFF")
    assert program.plan["towers_cell_height"] == effective["towers_cell_height"] == "FULL"

    simulation = mdir.Simulation(program)
    simulation.reporters = [mdir.EnergyReporter(str(directory / "python.dat"), PERIOD)]
    simulation.run(STEPS)
    simulation.close_reporters()
    state = simulation.state()
    assert state.step == reference.step == STEPS
    simulation.save_checkpoint(str(directory / "python.h5"))
    written = mdir.read_checkpoint(str(directory / "python.h5"))
    assert written.towers_cell_height == program.plan["towers_cell_height"]
    for field in ("neighbor_structure", "towers_shape"):
        key = f"[execution] {field}"
        assert [entry for entry in written.fingerprint if entry[1] == key] == [
            entry for entry in reference.fingerprint if entry[1] == key]

    # Outside deterministic mode, TOWERS accumulates binary32 forces in an
    # order that varies between runs. Two CLI runs differ on the same scale
    # as Python and CLI runs (D468).
    # Over 20 steps, each kick carries force roundoff into positions on a
    # dt**2 * F / m * eps32 scale. Force accumulation error scales with
    # k * eps32 * sum(abs(components)) for k additions. Energy bounds cover
    # binary32 sums and the energy file's six-decimal rounding.
    # The bounds allow roughly an order of magnitude over the RTX 4090 maxima
    # of 6.12e-8 nm, 0.0256 kJ/mol/nm, and 3.33e-4 kcal/mol, respectively.
    compare("positions (nm)", state.positions, reference.positions, 0.0, 1e-6)
    compare("forces (kJ/mol/nm)", state.forces, reference.forces, 5e-5, 0.05)
    compare("energies (kcal/mol)", energies(directory / "python.dat"),
            energies(directory / "cli.dat"), 1e-6, 2e-3)
    print(f"{box} {ensemble} matches")


def auto_and_reuse():
    args = model("rectangular", "NVT")
    execution = args[-2]
    assert execution.towers_shape == mdir.Auto
    execution.step_graph = "AUTO"
    program = mdir.compile(*args)
    report = program.plan["towers_shape"]
    assert report["requested"] == "AUTO", report
    assert report["selection"] in ("setup trial", "single candidate",
                                   "derived shape (no force-only region)"), report
    assert set(report["effective"]) == set(PINS) | {"pair_roles"}, report
    assert program.plan["towers_cell_height"] == report["effective"]["cell_height"]
    assert program.plan["step_graph"] == "LAUNCH"
    first = mdir.Simulation(program)
    first.run(PERIOD)
    del first
    second = mdir.Simulation(program)
    assert second.compile_stats["program_reused"], second.compile_stats
    second.run(PERIOD)
    assert program.plan["towers_shape"]["effective"] == report["effective"]
    del second

    # A warm grid cache must stay unused for an uncached compile.
    if report["selection"] == "setup trial":
        cached = mdir.compile(*args).plan["towers_shape"]
        assert cached["selection"] == "grid cache", cached
    fresh = mdir.compile(*args, cache=False)
    assert fresh.plan["towers_shape"]["selection"] == report["selection"]
    simulation = mdir.Simulation(fresh)
    assert not simulation.compile_stats["program_reused"], simulation.compile_stats
    simulation.run(PERIOD)
    del simulation

    partial = {"screen": "scalar", "threads": 128}
    execution.towers_shape = partial
    assert execution.towers_shape == partial
    execution.neighbor_structure = mdir.NeighborStructure.Matrix
    plain = mdir.compile(*args)
    assert "towers_shape" not in plain.plan and "towers_cell_height" not in plain.plan
    print("AUTO selection and reuse passed")


def checkpoint_height():
    source = work / "rectangular-NVT" / "python.h5"
    saved = mdir.read_checkpoint(str(source))
    assert saved.towers_cell_height == "FULL"
    opposite = dict(PINS, cell_height="HALF")
    directory = work / "checkpoint-height"
    path = control(directory, "rectangular", "NVT", opposite,
                   steps=STEPS + PERIOD, checkpoint_interval=PERIOD)
    copyfile(source, directory / "cli.h5")
    run = subprocess.run([cli, "run", "--continue", "--no-append", str(path)],
                         cwd=directory, capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr
    manifest = directory / f"cli.part{saved.part + 1:04d}.json"
    effective = json.loads(manifest.read_text().splitlines()[0])["effective"]
    assert effective["towers_shape"]["source"]["cell_height"] == "checkpoint"
    assert effective["towers_cell_height"] == saved.towers_cell_height
    assert mdir.read_checkpoint(str(directory / "cli.h5")).step == STEPS + PERIOD

    for name, shape in (("auto", mdir.Auto), ("half", opposite)):
        args = model("rectangular", "NVT")
        args[-2].towers_shape = shape
        program = mdir.compile(*args)
        if name == "half":
            assert program.plan["towers_cell_height"] == "HALF"
        with warnings.catch_warnings(record=True) as notes:
            warnings.simplefilter("always", UserWarning)
            resumed = mdir.Simulation(program, checkpoint=str(source))
        assert any("[execution] towers_shape" in str(note.message) for note in notes), notes
        assert resumed.step == saved.step
        resumed.run(2)
        # Program.plan reports the original compilation. The new checkpoint
        # records the height actually used by the continued simulation.
        output = str(directory / f"python-{name}.h5")
        resumed.save_checkpoint(output)
        written = mdir.read_checkpoint(output)
        assert written.step == saved.step + 2
        assert written.towers_cell_height == effective["towers_cell_height"]
    print("TOWERS checkpoint height preserved with AUTO and a conflicting pin")


def refused(path, action, expected):
    run = subprocess.run([cli, "check", "--json", str(path)],
                         capture_output=True, text=True)
    assert run.returncode == 1, run.stdout + run.stderr
    assert json.loads(run.stdout)["errors"][0].endswith(expected), run.stdout
    try:
        action()
    except mdir.InputError as error:
        assert str(error) == expected, str(error)
    else:
        raise AssertionError(f"expected {expected}")


def validation():
    args = model("rectangular", "NVT")
    execution = args[-2]
    unknown = {"other": 1}
    refused(control(work / "unknown", "rectangular", "NVT", unknown),
            lambda: setattr(execution, "towers_shape", unknown),
            "unknown keyword 'other' in [towers_shape]\n"
            "valid keywords: threads, blocks_per_sm, stripe, panel, records, split, "
            "cell_height, pack, screen, pair_roles\n"
            "try 'mdir template md' or 'mdir template amber' for a control file "
            "with the supported keywords")
    bad = {"pack": "HUGE"}
    refused(control(work / "bad", "rectangular", "NVT", bad),
            lambda: setattr(execution, "towers_shape", bad),
            "expected one of COMPACT, WIDE, AUTO for 'pack', got 'HUGE'")
    assert execution.towers_shape == mdir.Auto
    execution.target = mdir.Target.CPU
    refused(control(work / "cpu", "rectangular", "NVT", {}, target="CPU"),
            lambda: mdir.compile(*args), "TOWERS requires the GPU target and mixed precision")
    print("shared validation passed")


for box in fixtures:
    for ensemble in ("NVT", "NPT"):
        against_cli(box, ensemble)
auto_and_reuse()
checkpoint_height()
validation()
