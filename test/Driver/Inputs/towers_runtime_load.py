"""The CUDA runtime that the TOWERS setup loads, and the reasons it names
when it has no device to ask (#1157).

The driver is linked into a directory of its own, beside a lib that holds
libmdrt.so and libmdrt_cuda.so, as when a build is copied out of its tree.
The search path that the linker recorded in libmdrt_cuda.so is overwritten
with a directory that does not exist, as after that tree is removed: the
copy then finds libmdrt.so only if the setup loads it first.

Modes:
  missing  libmdrt_cuda.so is not a library: `mdir run` names it in its
           refusal, and `mdir check` warns (no device needed).
  moved    the copied driver runs TOWERS (needs a device).
  moved-check  `mdir check` of the copy loads the runtime (no device needed).
  device   an ordinal past the devices, and no visible device: the refusal
           names each (needs a device).
"""

import os
from pathlib import Path
import shutil
import subprocess
import sys

mdir, root, runtime, directory, mode = sys.argv[1:]
mdir = Path(shutil.which(mdir) or mdir).resolve()
runtime = Path(runtime).resolve().parent
directory = Path(directory)
shutil.rmtree(directory, ignore_errors=True)
(directory / "bin").mkdir(parents=True)
(directory / "lib").mkdir()

# The driver: a hard link where the file system allows it (it is large).
driver = directory / "bin" / "mdir"
try:
    os.link(mdir, driver)
except OSError:
    shutil.copy2(mdir, driver)
shutil.copy2(runtime / "libmdrt.so", directory / "lib" / "libmdrt.so")
cuda = directory / "lib" / "libmdrt_cuda.so"
if mode == "missing":
    cuda.write_bytes(b"not a shared library\n")
else:
    image = (runtime / "libmdrt_cuda.so").read_bytes()
    # The recorded search path names the lib of the build tree; replace it
    # by a relative name of the same length that does not exist.
    recorded = str(runtime).encode()
    assert image.count(recorded) >= 1, "the CUDA runtime does not name its tree"
    cuda.write_bytes(image.replace(recorded, b"x" * len(recorded)))
    cuda.chmod(0o755)

argon = Path(root).resolve() / "examples" / "argon"
control = directory / "argon.toml"
control.write_text(
    (argon / "argon.toml").read_text()
    .replace('"argon.pdb"', '"' + str(argon / "argon.pdb") + '"')
    .replace('trajectory          = "argon.dcd"\n', "")
    .replace("trajectory_interval = 100\n", "")
    .replace("steps      = 2000", "steps      = 20")
    .replace("energy_interval     = 100", "energy_interval     = 10")
    .replace('"CPU"', '"GPU"').replace('"DOUBLE"', '"MIXED"')
    .replace("threads   = 16\n", "")
    + 'neighbor_structure = "TOWERS"\n')

environment = dict(os.environ)
environment.pop("MDIR_RUNTIME_DIR", None)


def run(*arguments, **variables):
    result = subprocess.run([str(driver), *arguments, str(control)],
                            capture_output=True, text=True, cwd=directory,
                            env={**environment, **variables})
    print(f"{arguments[0]} {' '.join(f'{k}={v}' for k, v in variables.items())}"
          f" status {result.returncode}")
    print(result.stdout + result.stderr)
    return result


if mode == "missing":
    run("check")
    run("run")
elif mode == "moved-check":
    run("check")
elif mode == "moved":
    result = run("run")
    assert result.returncode == 0
elif mode == "device":
    run("run", MDRT_DEVICE="64")
    run("run", CUDA_VISIBLE_DEVICES="")
