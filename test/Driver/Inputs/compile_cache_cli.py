"""Exercise the on-disk host-object cache through mdir run (D[cli-owned-jit])."""

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys


def main():
    inputs, work = (Path(path).resolve() for path in sys.argv[1:3])
    mdir, target, precision = sys.argv[3:]
    control = f"""[input]
topology = "dipeptide.prmtop"
coordinates = "dipeptide.inpcrd"

[output]
energy = "energies.dat"
energy_interval = 5
checkpoint = "state.h5"
checkpoint_interval = 20
manifest = "run.json"

[energy]
cutoff = 9.0
pairlist_distance = 10.0
electrostatics = "CUTOFF"

[dynamics]
integrator = "VELOCITY_VERLET"
time_step = 0.001
steps = 20
seed = 314159

[ensemble]
ensemble = "NVE"
temperature = 300.0

[constraints]
rigid_water = true

[boundary]
type = "PERIODIC"

[execution]
target = "{target}"
precision = "{precision}"
deterministic = true
"""

    env = dict(os.environ, MDIR_COMPILE_CACHE_DIR=str(work / "cache"))
    for key in ("MDIR_COMPILE_CACHE", "MDIR_COMPILE_CACHE_MAX_MB",
                "MDIR_COMPILE_CACHE_SALT_OVERRIDE"):
        env.pop(key, None)

    for name in ("off", "cold", "warm", "other-option"):
        directory = work / name
        directory.mkdir(parents=True)
        for filename in ("dipeptide.prmtop", "dipeptide.inpcrd"):
            shutil.copyfile(inputs / filename, directory / filename)
        (directory / "run.toml").write_text(control, encoding="utf-8")
        run_env = dict(env, MDIR_COMPILE_CACHE="off") if name == "off" else env
        options = ["-unroll-threshold=0"] if name == "other-option" else []
        result = subprocess.run(
            [mdir, "run", "run.toml", *options], cwd=directory, env=run_env,
            stdout=subprocess.PIPE, text=True)
        if result.returncode != 0:
            sys.exit(f"{name}: mdir run failed\n{result.stdout}")

        with (directory / "run.json").open(encoding="utf-8") as manifest:
            record = json.loads(manifest.readline())["compile_cache"]
        compiled, read, stored, rejected = (
            record[f"host_{key}"] for key in ("compiled", "read", "stored", "rejected")
        )
        for key in ("host_saved_seconds", "host_compile_seconds"):
            assert record[key] >= 0, record
        assert record["enabled"] == (name != "off"), record

        line = next(line for line in result.stdout.splitlines()
                    if line.startswith("MDIR: compile cache: "))
        assert ("; GPU modules " in line) == (target == "gpu"), line
        assert re.search(
            rf"; host objects {compiled} compiled, {read} read, "
            rf"{stored} stored, [0-9]+\.[0-9]{{2}} s saved$", line), line

        report = (f"{name}: compiled {compiled} read {read} stored {stored} "
                  f"rejected {rejected}")
        if name != "other-option":
            reference = work / "off"
            energies = ((directory / "energies.dat").read_bytes()
                        == (reference / "energies.dat").read_bytes())
            # Check the state bits through MDIR's reader. HDF5 object headers
            # can contain write timestamps that differ across the processes.
            checkpoint = subprocess.run(
                [mdir, "checkpoint", str(reference / "state.h5"),
                 str(directory / "state.h5")],
                stdout=subprocess.PIPE, text=True)
            if checkpoint.returncode != 0:
                sys.exit(f"{name}: checkpoint comparison failed\n{checkpoint.stdout}")
            report += f" energies {'same' if energies else 'DIFFERENT'} checkpoint state same"
        print(report, flush=True)


if __name__ == "__main__":
    main()
