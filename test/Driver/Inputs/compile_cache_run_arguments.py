"""Check run-time step counts and seeds with one CLI compile cache."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


SEED = 2**60 + 123


def given_velocities(path):
    # Add the velocity block of an Amber ASCII restart before the box.
    lines = path.read_text().splitlines()
    atoms = int(lines[1])
    assert atoms % 2 == 0 and len(lines) == 3 + atoms // 2
    velocities = (0.08, -0.04, 0.02, -0.08, 0.04, -0.02)
    row = "".join(f"{value:12.7f}" for value in velocities)
    return "\n".join(lines[:-1] + [row] * (atoms // 2) + lines[-1:]) + "\n"


def control(case, target, precision, steps, seed, energy):
    energy_file = 'energy = "energies.dat"\n' if energy else ""
    checkpoint = 'checkpoint = "state.h5"\ncheckpoint_interval = 8\n' if case == "nvt" else ""
    thermostat = ('method = "LANGEVIN"\nfriction = 2.0' if case == "langevin" else
                  'method = "V-RESCALE"\ninterval = 2\ntime_constant = 0.5')
    pressure = ""
    if case == "npt":
        pressure = """pressure = 1.0

[barostat]
method = "C-RESCALE"
time_constant = 2.0
"""
    return f"""[input]
topology = "dipeptide.prmtop"
coordinates = "dipeptide.inpcrd"

[output]
{energy_file}energy_interval = {energy}
manifest = "run.json"
{checkpoint}
[energy]
cutoff = 9.0
pairlist_distance = 10.0
electrostatics = "CUTOFF"

[dynamics]
integrator = "VELOCITY_VERLET"
time_step = 0.0005
steps = {steps}
seed = {seed}
center_of_mass_interval = 0

[ensemble]
ensemble = "{'NPT' if case == 'npt' else 'NVT'}"
temperature = 300.0
{pressure}
[thermostat]
{thermostat}

[constraints]
rigid_water = true

[boundary]
type = "PERIODIC"

[execution]
target = "{target}"
precision = "{precision}"
deterministic = true
"""


def main():
    inputs, work = (Path(path).resolve() for path in sys.argv[1:3])
    mdir, target, precision = sys.argv[3:]
    coordinates = given_velocities(inputs / "dipeptide.inpcrd")
    env = dict(os.environ, MDIR_COMPILE_CACHE_DIR=str(work / "cache"))
    for key in ("MDIR_COMPILE_CACHE", "MDIR_COMPILE_CACHE_MAX_MB",
                "MDIR_COMPILE_CACHE_SALT_OVERRIDE"):
        env.pop(key, None)

    def run(case, variant, *, steps=8, seed=SEED, energy=8, hit):
        name = f"{case}-{variant}"
        directory = work / name
        directory.mkdir(parents=True)
        shutil.copyfile(inputs / "dipeptide.prmtop", directory / "dipeptide.prmtop")
        (directory / "dipeptide.inpcrd").write_text(coordinates)
        (directory / "run.toml").write_text(
            control(case, target, precision, steps, seed, energy))
        result = subprocess.run([mdir, "run", "run.toml"], cwd=directory, env=env,
                                stdout=subprocess.PIPE, text=True)
        assert result.returncode == 0, (name, result.stdout)
        assert "the velocities are those of the file of coordinates" in result.stdout, name
        records = (directory / "run.json").read_text().splitlines()
        record = json.loads(records[0])["compile_cache"]
        expected_host = (0, 1) if hit else (1, 0)
        assert record["enabled"], (name, record)
        assert (record["host_compiled"], record["host_read"]) == expected_host, (name, record)

        energies = b""
        if energy:
            energies = (directory / "energies.dat").read_bytes()
            written = [int(row.split()[0]) for row in energies.splitlines()
                       if row and not row.startswith(b"#")]
            expected_steps = list(range(0, steps + 1, energy))
            assert written == expected_steps, (name, written, expected_steps)
        return energies, record

    cases = ("nvt", "npt", "langevin") if target == "gpu" else ("nvt", "npt")
    for case in cases:
        base, cold = run(case, "base", hit=False)
        longer, changed_steps = run(case, "steps", steps=16, hit=True)
        assert longer.startswith(base), case
        different, changed_seed = run(case, "seed", seed=SEED + 1, hit=True)
        assert different.splitlines()[-1] != base.splitlines()[-1], case
        if target == "gpu":
            modules = cold["gpu_modules"]
            cubins = cold["cubin_read"] + cold["cubin_compiled"]
            assert modules > 0, cold
            for warm in (changed_steps, changed_seed):
                assert warm["gpu_modules"] == modules, warm
                assert (warm["ptx_compiled"], warm["ptx_read"]) == (0, modules), warm
                assert (warm["cubin_compiled"], warm["cubin_read"]) == (0, cubins), warm
        print(f"{case}: reused for steps and seed, different energy with different seed")

    run("nvt", "interval", energy=4, hit=False)
    run("nvt", "no-interval", energy=0, hit=False)
    initial, _ = run("nvt", "zero-steps", steps=0, hit=True)
    repeated, _ = run("nvt", "repeat-seed", hit=True)
    base_dir, repeat_dir = work / "nvt-base", work / "nvt-repeat-seed"
    reference = (base_dir / "energies.dat").read_bytes()
    assert reference.startswith(initial)
    assert repeated == reference
    sys.stdout.flush()
    subprocess.run([mdir, "checkpoint", str(base_dir / "state.h5"),
                    str(repeat_dir / "state.h5")], check=True)
    print("interval changes missed, zero steps hit, repeated seed reproduced state")


if __name__ == "__main__":
    main()
