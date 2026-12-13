import os

import lit.formats

from lit.llvm import llvm_config

config.name = "MDIR"
config.test_format = lit.formats.ShTest()
config.suffixes = [".mlir", ".toml", ".test"]
config.test_source_root = os.path.dirname(__file__)
config.test_exec_root = os.path.join(config.mdir_obj_root, "test")
config.excludes = ["CMakeLists.txt", "lit.cfg.py", "lit.site.cfg.py.in", "mdir_lit.py", "lib", "Inputs"]

# The options of the sanitizers reach the tests of a sanitized build
# (scripts/build-sanitized.sh), and the choice of the device reaches the
# tests that run on one: without it they took the first device whatever
# the shell chose, and shared it with a benchmark there. The cache of the
# CUDA driver, which holds the kernels that it compiles from PTX, reaches
# the tests as well, so that a suite can keep it off a home directory on a
# network file system (#223), and so do the bounds of that cache and of
# MDIR's compile cache, as lit was given them (#1068).
# Temporary files need nothing here: lit gives
# each run a directory of its own under the TMPDIR that lit was given, and
# sets TMPDIR, TMP, and TEMP of the tests to it.
llvm_config.with_system_environment(
    ["HOME", "TMP", "TEMP", "ASAN_OPTIONS", "UBSAN_OPTIONS",
     "CUDA_VISIBLE_DEVICES", "CUDA_CACHE_PATH", "CUDA_CACHE_MAXSIZE",
     "MDIR_COMPILE_CACHE_MAX_MB"])
# What lit itself was given, for the test that the tests receive it
# (test/Lit/environment.test).
for variable in ("CUDA_CACHE_PATH", "CUDA_CACHE_MAXSIZE", "MDIR_COMPILE_CACHE_MAX_MB",
                 "TMPDIR"):
    config.substitutions.append(
        ("%suite_" + variable.lower(), os.environ.get(variable, "")))
# with_system_environment forwards only values that are not empty; an empty
# choice of devices, which hides every GPU, is forwarded as well, so that
# the tests run on no device rather than on the first.
if os.environ.get("CUDA_VISIBLE_DEVICES") == "":
    config.environment["CUDA_VISIBLE_DEVICES"] = ""
# The cache of the chosen skins (D281) is off, so that no choice of
# an earlier run under HOME reaches a test; the tests of the cache give
# their own directory and turn it on.
config.environment["MDIR_SKIN_CACHE"] = "off"
# The rows of the loops over pairs on the host are scalar, so that what
# `mdir emit` prints for the CPU does not depend on the host; the tests of
# the lanes state their width (D402).
config.environment["MDIR_HOST_PAIRS"] = "scalar"
# The tests that name CPUs of LLVM's X86 back end (MDIR_HOST_CPU).
import platform

if platform.machine() in ("x86_64", "AMD64"):
    config.available_features.add("host-x86")
llvm_config.use_default_substitutions()

config.mdir_tools_dir = os.path.join(config.mdir_obj_root, "bin")
llvm_config.with_environment("PATH", config.llvm_tools_dir, append_path=True)

tool_dirs = [config.mdir_tools_dir, config.llvm_tools_dir]
tools = [
    "mdir-physical-constants-test",
    "mdir-term-ir-test",
    "mdir",
    "mdir-opt",
    "mdir-model-test",
    "mdir-dihedral-tunables-test",
    "mdir-output-rows-test",
    "mdir-prolate-test",
    "mdir-influence-test",
    "mdir-neighbor-count-test",
    "mdir-rigid-groups-test",
    "mdir-kind-pairs-test",
    "mdir-device-policy-test",
    "mdir-towers-height-test",
    "mdir-towers-trial-inputs-test",
    "mdir-towers-trial-buffers-test",
    "mdir-towers-exclusion-correction-test",
    "mdir-compile-test",
    "mdir-jit-memory-test",
    "mdir-compile-cache-test",
    "mlir-opt",
    "mlir-runner",
    "FileCheck",
    "not",
    "split-file",
    "mlir-tblgen",
]
if config.mdir_cuda:
    tools.append("mdir-trial-abi-test")
    tools.append("mdir-cuda-copy-scope-test")
    tools.append("mdir-cuda-copy-audit-test")
llvm_config.add_tool_substitutions(tools, tool_dirs)
# The headers of MLIR, for mlir-tblgen (test/Docs/dialect-docs.test).
config.substitutions.append(
    ("%mlir_include_dir", os.path.join(os.path.dirname(config.llvm_lib_dir), "include")))

# The library that provides printF64 and friends to code run by mlir-runner.
config.substitutions.append(
    (
        "%mlir_c_runner_utils",
        os.path.join(
            config.llvm_lib_dir, "libmlir_c_runner_utils" + config.llvm_shlib_ext
        ),
    )
)

# The Python that runs lit, for the scripts that check results.
import sys

config.substitutions.append(("%python", sys.executable))
# lit itself, for the tests of how the suite is scheduled (test/Lit).
config.substitutions.append(
    ("%lit", sys.executable + " -c 'import lit.main; lit.main.main()'"))

# The topology and parameter files of CHARMM36m, for the parity gate
# against CHARMM 51b1 (D475): read where the validation
# reads them, from CHARMM_TOPPAR; nothing of CHARMM is in the repository.
charmm_toppar = os.environ.get("CHARMM_TOPPAR", "")
if charmm_toppar and all(
        os.path.isfile(os.path.join(charmm_toppar, f))
        for f in ("top_all36_prot.rtf", "par_all36m_prot.prm",
                  "toppar_water_ions.str")):
    config.available_features.add("charmm-toppar")
    config.substitutions.append(("%charmm_toppar", os.path.abspath(charmm_toppar)))

# The runtime, and the OpenMP runtime that code lowered through the omp
# dialect needs.
config.substitutions.append(
    (
        "%mdrt",
        os.path.join(
            config.mdir_obj_root, "lib", "libmdrt" + config.llvm_shlib_ext
        ),
    )
)
config.substitutions.append(
    (
        "%openmp",
        os.path.join(config.llvm_lib_dir, "libomp" + config.llvm_shlib_ext),
    )
)

if config.mdir_python:
    config.available_features.add("python-api")
    config.substitutions.append(("%mdir_python", config.mdir_python_executable))
    llvm_config.with_environment("PYTHONPATH", os.path.join(config.mdir_obj_root, "python"))
    # OpenMM's unit module, for the tests of unit quantities (D200).
    import subprocess

    if subprocess.run([config.mdir_python_executable, "-c", "import openmm.unit"],
                      capture_output=True).returncode == 0:
        config.available_features.add("openmm")
    # ParmEd, which cuts and converts topologies of Amber in the tests of
    # the extra points of Amber (D384).
    if subprocess.run([config.mdir_python_executable, "-c", "import parmed"],
                      capture_output=True).returncode == 0:
        config.available_features.add("parmed")
    # PyTorch, the independent consumer of DLPack views (D220):
    # the interpreter of the tests if it imports torch, or one that lit is
    # given with -Dtorch_python=<interpreter>, which must import the module
    # of this build (the same Python version).
    torch_python = lit_config.params.get("torch_python", config.mdir_python_executable)
    if subprocess.run([torch_python, "-c", "import torch"], capture_output=True).returncode == 0:
        config.available_features.add("torch")
        config.substitutions.append(("%torch_python", torch_python))
        # torch-pme, the independent differentiable PME that the derivative
        # in the charges is checked against (D231).
        if subprocess.run([torch_python, "-c", "import torchpme"],
                          capture_output=True).returncode == 0:
            config.available_features.add("torchpme")
    # JAX, for its adapter of the frame evaluator (D371):
    # the interpreter that lit is given with -Djax_python=<interpreter> (or
    # MDIR_JAX_PYTHON), which the models in stages take as well (below) and
    # which must import the module of this build (the same Python version),
    # or the interpreter of the tests if it imports jax.
    jax_python = lit_config.params.get(
        "jax_python", os.environ.get("MDIR_JAX_PYTHON", "") or config.mdir_python_executable)
    if subprocess.run([jax_python, "-c", "import jax"], capture_output=True).returncode == 0:
        config.available_features.add("jax")
        config.substitutions.append(("%jax_python", jax_python))

# Checkpoints need HDF5.
if config.mdir_hdf5:
    config.available_features.add("hdf5")

# h5py, an independent reader of the trajectories in H5MD
# (D239), and MDAnalysis if it is there: the interpreter of the
# tests if it imports h5py, or one that lit is given with
# -Dh5md_python=<interpreter>, which need not import the module of this
# build.
if config.mdir_python:
    import subprocess

    h5md_python = lit_config.params.get("h5md_python", config.mdir_python_executable)
    if subprocess.run([h5md_python, "-c", "import h5py"], capture_output=True).returncode == 0:
        config.available_features.add("h5py")
        config.substitutions.append(("%h5md_python", h5md_python))

# Tests that run on a GPU need the runtime for NVIDIA GPUs and a device.
# The kernels find the device math library through CUDA_ROOT. The toolkit
# is the first of CUDA_ROOT, CUDA_HOME, and CUDA_PATH that lit's
# environment sets, as the runtime reads them (docs/environment.md), else
# the toolkit of the build: a machine that runs the tests with the toolkit
# at another path than the configured one states it there (#758).
for name in ("CUDA_ROOT", "CUDA_HOME", "CUDA_PATH"):
    if os.environ.get(name):
        config.mdir_cuda_root = os.environ[name]
        break
gpu_chip = ""
if config.mdir_cuda:
    # Emission/lowering needs the toolkit, not a visible device.
    config.available_features.add("cuda-toolkit")
    import subprocess

    try:
        # Probe in a child so lit can fork workers without a CUDA context.
        probe = subprocess.run(
            [sys.executable, os.path.join(config.test_source_root, "Inputs", "cuda-chip.py")],
            capture_output=True, text=True, timeout=30,
        )
        if probe.returncode == 0:
            gpu_chip = probe.stdout.strip()
            config.available_features.add("cuda")
            config.environment["MDIR_LIT_GPU_CHIP"] = gpu_chip
            if int(gpu_chip[3:]) >= 75:
                config.available_features.add("towers-mma")
            elif gpu_chip in ("sm_70", "sm_72"):
                config.available_features.add("volta")
    except (OSError, subprocess.SubprocessError):
        pass
    config.environment["CUDA_ROOT"] = config.mdir_cuda_root
# The tests share the host objects they compile (test/mdir_lit.py).
sys.path.insert(0, os.path.dirname(__file__))
import mdir_lit

mdir_lit.enable_compile_cache(config, lit_config)
# A shard of the suite is taken in the lexical order of the tests (D309).
mdir_lit.check_shards(lit_config)

# One device serves every worker of a suite: at most four tests that need it
# run at once, the others side by side (test/mdir_lit.py).
if "cuda" in config.available_features:
    mdir_lit.serialize_gpu_tests(config, lit_config)
# Runs of the driver under compute-sanitizer (memcheck, initcheck,
# racecheck) take about a minute; they run when lit is given
# -Dsanitize=1 (docs/principles.md, Section 6).
if "cuda" in config.available_features and lit_config.params.get("sanitize"):
    sanitizer = os.path.join(config.mdir_cuda_root, "bin", "compute-sanitizer")
    if os.path.exists(sanitizer):
        config.available_features.add("compute-sanitizer")
        config.substitutions.append(("%compute_sanitizer", sanitizer))

# The plugin of learned potentials (D270): "metatomic" where
# it is built; "mlip-python" where the Python of the environment that it was
# built against (MDIR_MLIP_PYTHON of the build, or -Dmlip_python=) imports
# torch, metatomic, and NequIP; and "allegro-package" where the model package
# of the tests, Allegro-OAM-L-0.1.nequip.zip (docs/metatomic-ml1.md,
# Section 2; never in the repository), is given by MDIR_ALLEGRO_PACKAGE or
# -Dallegro_package=. The tests build their artifact from it.
if config.mdir_metatomic:
    import subprocess

    config.available_features.add("metatomic")
    mlip_python = lit_config.params.get("mlip_python", config.mdir_mlip_python)
    if mlip_python and config.mdir_python and subprocess.run(
            [mlip_python, "-c", "import torch, metatomic.torch, nequip, ase"],
            capture_output=True).returncode == 0:
        config.available_features.add("mlip-python")
        config.substitutions.append(("%mlip_python", mlip_python))
    package = lit_config.params.get("allegro_package",
                                    os.environ.get("MDIR_ALLEGRO_PACKAGE", ""))
    if package and os.path.exists(package):
        config.available_features.add("allegro-package")
        config.substitutions.append(("%allegro_package", package))
    # ML4's baselines (D286, docs/ml4-baselines.md): "ml4-python"
    # where the interpreter of -Dml4_python= or MDIR_ML4_PYTHON imports torch,
    # metatomic, mace-torch, and SchNetPack (scripts/mlip/ml4-requirements.lock),
    # and "ml4-artifacts" where the directory of -Dml4_artifacts= or
    # MDIR_ML4_ARTIFACTS holds the checkpoints that
    # scripts/mlip/fetch-ml4-artifacts.py fetches (never in the repository).
    ml4_python = lit_config.params.get("ml4_python", os.environ.get("MDIR_ML4_PYTHON", ""))
    if ml4_python and config.mdir_python and subprocess.run(
            [ml4_python, "-c", "import torch, metatomic.torch, mace, schnetpack, ase"],
            capture_output=True).returncode == 0:
        config.available_features.add("ml4-python")
        config.substitutions.append(("%ml4_python", ml4_python))
    artifacts = lit_config.params.get("ml4_artifacts",
                                      os.environ.get("MDIR_ML4_ARTIFACTS", ""))
    if artifacts and all(os.path.exists(os.path.join(artifacts, f)) for f in (
            "painn_100k.ckpt", "MACE-OFF23_medium.model")):
        config.available_features.add("ml4-artifacts")
        config.substitutions.append(("%ml4_artifacts", artifacts))

# Models in stages (D294, docs/ml4-ir.md, Section 8):
# "stages-export" where the interpreter of -Djax_python= or MDIR_JAX_PYTHON
# imports JAX and NumPy, and -Dstablehlo_opt= or MDIR_STABLEHLO_OPT names
# StableHLO's stablehlo-opt, which legalizes the exported bodies to linalg
# (scripts/mlip/painn-stages.py export).
import subprocess as _subprocess

jax_python = lit_config.params.get("jax_python", os.environ.get("MDIR_JAX_PYTHON", ""))
stablehlo_opt = lit_config.params.get("stablehlo_opt",
                                      os.environ.get("MDIR_STABLEHLO_OPT", ""))
if jax_python and stablehlo_opt and os.access(stablehlo_opt, os.X_OK) and _subprocess.run(
        [jax_python, "-c", "import jax, numpy"], capture_output=True).returncode == 0:
    config.available_features.add("stages-export")
    # The same interpreter as that of the feature "jax" (above), whose
    # substitution is then already there.
    if not any(name == "%jax_python" for name, _ in config.substitutions):
        config.substitutions.append(("%jax_python", jax_python))
    config.substitutions.append(("%stablehlo_opt", stablehlo_opt))

# The tests that a release adds to the default suite: the whole matrix of
# a test whose default form runs a part of its cases, on every target and
# in every precision. They are named *-release.test and
# *-release-gpu.test, require "release-tests", and run when lit is given
# -Drelease=1, as the suite of scripts/release/publish.sh is
# (docs/workflow.md, Releases). The feature does not depend on a device:
# such a test names the device it needs.
if lit_config.params.get("release"):
    config.available_features.add("release-tests")

# Short runs of the systems of the Amber benchmark suite, which
# scripts/benchmarks/amber/bench.py prepares in MDIR_BENCH_DIR
# (docs/principles.md, Section 5).
bench = os.environ.get("MDIR_BENCH_DIR")
if bench and os.path.exists(os.path.join(bench, "jac_nve", "system.parm7")):
    config.available_features.add("amber-suite")
    config.environment["MDIR_BENCH_DIR"] = bench
    config.substitutions.append(("%amber_suite", bench))
    config.substitutions.append(
        (
            "%bench",
            "python3 "
            + os.path.join(
                os.path.dirname(__file__), "..", "scripts", "benchmarks", "amber",
                "bench.py",
            ),
        )
    )

# Every feature is known now: compare what they leave unsupported with
# test/expected-unsupported.txt (#608, test/mdir_lit.py).
mdir_lit.check_expected_unsupported(config, lit_config)

# It goes before "%mdrt", which is the beginning of its name.
config.substitutions.insert(
    0,
    (
        "%mdrt_cuda",
        os.path.join(
            config.mdir_obj_root, "lib", "libmdrt_cuda" + config.llvm_shlib_ext
        ),
    ),
)

# The passes of the semantic level, up to code in ordinary functions.
config.substitutions.append(
    (
        "%md_passes",
        "--md-check-exchange --md-differentiate --md-expand-truncation"
        " --md-inline --dyn-expand-couplings",
    )
)

# The transformations of the execution level. The second set reassociates
# floating-point arithmetic.
md_exec_transforms = "--md-exec-reuse-neighbors --md-exec-expose-validity --md-exec-fuse-loops --cse"
md_exec_fast_transforms = (
    "--md-exec-reuse-neighbors --md-exec-expose-validity --md-exec-fuse-loops"
    " --md-exec-simplify-distance --canonicalize --cse"
)
# The lowerings read the algebra of each sum, which md-exec-assign-algebra
# states (D301); these pipelines are in the default mode.
md_exec_lowering = (
    " --md-exec-assign-algebra --md-exec-assign-storage"
    " --convert-md-exec-to-loops"
)
config.substitutions.append(("%md_exec_transforms", md_exec_transforms))
config.substitutions.append(
    ("%md_exec_fast_transforms", md_exec_fast_transforms)
)

# The passes of the execution level, up to loops over buffers, in double
# precision.
config.substitutions.append(
    ("%md_exec_passes", md_exec_transforms + md_exec_lowering)
)
config.substitutions.append(
    (
        "%md_exec_fast_passes",
        md_exec_fast_transforms + md_exec_lowering,
    )
)

# The same for a device, up to ops of the gpu dialect, and the upstream
# pipeline that lowers those. The kernels are embedded as PTX text, which
# the driver compiles when the program starts. The md_alg ops that the
# lowering leaves are lowered after the place of the collection-level
# transformations, as in the pipeline of mdir (D408).
md_exec_gpu_lowering = (
    " --md-exec-assign-algebra --md-exec-assign-storage=memory=device"
    " --convert-md-exec-to-md-alg --convert-md-exec-to-gpu"
    " --md-alg-transform-collections"
    " --convert-md-alg-to-gpu"
)
config.substitutions.append(
    ("%md_exec_gpu_passes", md_exec_transforms + md_exec_gpu_lowering)
)
gpu_chip_option = f"cubin-chip={gpu_chip}" if gpu_chip else ""
config.substitutions.append(
    (
        "%lower_gpu_to_llvm",
        f'--gpu-lower-to-nvvm-pipeline="cubin-format=isa {gpu_chip_option}"'
        " --reconcile-unrealized-casts",
    )
)

# Lowers loops over buffers to the LLVM dialect: sequentially, or with the
# parallel loops run by OpenMP.
loops_to_llvm = (
    "--convert-scf-to-cf --convert-math-to-llvm --convert-math-to-libm"
    " --convert-vector-to-llvm --expand-strided-metadata"
    " --finalize-memref-to-llvm --convert-arith-to-llvm"
    " --convert-func-to-llvm --convert-cf-to-llvm --convert-ub-to-llvm"
)
config.substitutions.append(
    ("%lower_loops_to_llvm", loops_to_llvm + " --reconcile-unrealized-casts")
)
config.substitutions.append(
    (
        "%lower_loops_to_openmp",
        "--convert-scf-to-openmp --canonicalize "
        + loops_to_llvm
        + " --convert-openmp-to-llvm --reconcile-unrealized-casts",
    )
)

# Lowers functions of scalars and small vectors to the LLVM dialect.
config.substitutions.append(
    (
        "%lower_to_llvm",
        "--convert-math-to-llvm --convert-math-to-libm --convert-vector-to-llvm"
        " --convert-arith-to-llvm --convert-func-to-llvm"
        " --reconcile-unrealized-casts",
    )
)
