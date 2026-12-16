"""The CUDA runtime that the TOWERS setup loads, and the reasons it names
when it has no device to ask (#1157).

The driver is linked into a directory of its own, beside a lib that holds
libmdrt.so and libmdrt_cuda.so, as when a build is copied out of its tree.
libmdrt_cuda.so finds libmdrt.so through $ORIGIN, not through the lib of
the build tree; with $ORIGIN overwritten too, it finds it only because the
setup loads libmdrt.so first.

Modes:
  missing      libmdrt_cuda.so, and then libmdrt.so, is not a library:
               `mdir run` names it in its refusal, and `mdir check` warns
               (no device needed); where the driver is installed, a runtime
               that needs a driver library that is missing is reported as
               unavailable, not as a host without the driver.
  moved-check  the search path of the runtime is $ORIGIN, and `mdir check`
               of the copy, with $ORIGIN overwritten, loads the runtime
               (no device needed).
  moved        the copy runs TOWERS, as built and with $ORIGIN
               overwritten (needs a device).
  device       an ordinal past the devices, a negative ordinal, and no
               visible device: the refusal names each (needs a device).
"""

import json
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
directory.mkdir(parents=True)
image = (runtime / "libmdrt_cuda.so").read_bytes()
if mode != "missing":
    # The search path that the linker recorded names no build tree.
    assert b"$ORIGIN" in image, "libmdrt_cuda.so has no $ORIGIN"
    assert str(runtime).encode() not in image, "libmdrt_cuda.so names its tree"


def copy(name, contents, host=None):
    """A driver in name/bin beside name/lib with libmdrt_cuda.so of contents,
    and libmdrt.so of host if given."""
    (directory / name / "bin").mkdir(parents=True)
    (directory / name / "lib").mkdir()
    driver = directory / name / "bin" / "mdir"
    try:  # A hard link where the file system allows it: the driver is large.
        os.link(mdir, driver)
    except OSError:
        shutil.copy2(mdir, driver)
    shutil.copy2(runtime / "libmdrt.so", directory / name / "lib" / "libmdrt.so")
    if host is not None:
        (directory / name / "lib" / "libmdrt.so").write_bytes(host)
    cuda = directory / name / "lib" / "libmdrt_cuda.so"
    cuda.write_bytes(contents)
    cuda.chmod(0o755)
    return driver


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


def run(driver, *arguments, **variables):
    result = subprocess.run([str(driver), *arguments, str(control)],
                            capture_output=True, text=True, cwd=directory,
                            env={**environment, **variables})
    print(f"{driver.parent.parent.name} {arguments[0]}"
          f"{''.join(f' {k}={v}' for k, v in variables.items())}"
          f" status {result.returncode}")
    print(result.stdout + result.stderr)
    return result


# $ORIGIN, blanked: the runtime then finds libmdrt.so only if it is loaded.
blanked = image.replace(b"$ORIGIN", b"xxxxxxx")
if mode == "missing":
    driver = copy("missing", b"not a shared library\n")
    run(driver, "check")
    run(driver, "run")
    driver = copy("host", image, host=b"not a shared library\n")
    run(driver, "check")
    run(driver, "run")
    # A runtime that needs a driver library that is not there, while the
    # driver is installed: broken, not a host without the driver.
    if subprocess.run([sys.executable, "-c",
                       "import ctypes; ctypes.CDLL('libcuda.so.1')"]).returncode == 0:
        assert b"libcuda.so.1" in image
        result = run(copy("driver", image.replace(b"libcuda.so.1", b"libcuda.so.0")),
                     "check", "--json")
        shape = json.loads(result.stdout)["run"]["neighbors"]["towers_shape"]
        assert shape["device_unavailable"]["cuda_runtime"] == "unavailable", shape
        assert any(w["code"] == "towers_cuda_runtime"
                   for w in json.loads(result.stdout)["warnings"]), result.stdout
elif mode == "moved-check":
    run(copy("blanked", blanked), "check")
elif mode == "moved":
    for name, contents in (("copied", image), ("blanked", blanked)):
        assert run(copy(name, contents), "run").returncode == 0
elif mode == "device":
    driver = copy("copied", image)
    run(driver, "run", MDRT_DEVICE="64")
    run(driver, "run", MDRT_DEVICE="-1")
    run(driver, "run", CUDA_VISIBLE_DEVICES="")
