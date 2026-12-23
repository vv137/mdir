"""Compare the generated PME convolution with influence "P3M" (D304) with
cuFFT and the separate product, and both with an independent direct DFT.

The oracle forms eq. 2.28 of Ballenegger et al. (2012) for any cell from the
sums over the aliases nu = n + J K, |J_a| <= 2, with the normalized weights of
the B-spline of order 4 that the driver writes (lib/Driver/Influence.cpp):

    G(n) = f/(pi V) prod_a m_a(n_a) sum_J U_J exp(-pi^2 |mu_J|^2/beta^2) / sum_J U_J |mu_J|^2,

U_J = prod_a u_a(J_a; n_a), mu_J = nu_J h^-T, m_a = 1/sum_j |B(n_a + j K_a)|^2.
The virial is -dE/de under each of the nine strains, by central differences
of the oracle (the strained cells are not rectangular; the oracle takes them).
"""
import contextlib
import importlib.util
import itertools
from pathlib import Path
import os
import re
import subprocess
import sys

import numpy as np

spec = importlib.util.spec_from_file_location("gaussian", Path(__file__).with_name("reciprocal-grid.py"))
gaussian = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gaussian)
directory, libraries, mdir_opt = sys.argv[1:]
work = Path(directory)
work.mkdir(parents=True, exist_ok=True)
ALIASES = 2


def edge_rows(extent):
    """The rows of one edge: 1/sum_j B^2, then the five normalized weights."""
    k = np.arange(extent)
    n = np.where(k > extent // 2, k - extent, k)
    # The transform of the window is exactly 0 at a nonzero integer, as the
    # driver's (getBSpline); sin(pi t) in f64 is not.
    squares = np.stack([np.where((n + j * extent) % extent == 0, (n + j * extent == 0).astype(float),
                                 np.sinc((n + j * extent) / extent)) ** 8
                        for j in range(-ALIASES, ALIASES + 1)])
    total = squares.sum(axis=0)
    return 1.0 / total, squares / total


def p3m_inputs(tilted=False):
    x, h, q, _ = gaussian.reference_inputs(tilted)
    grid = gaussian.GRID
    moduli = np.zeros((18, max(grid)))
    for axis, extent in enumerate(grid):
        inverse, weights = edge_rows(extent)
        moduli[axis, :extent] = inverse
        moduli[5 * axis + 3:5 * axis + 8, :extent] = weights
    return x, h, q, moduli


def oracle(x, h, q, moduli):
    grid = np.asarray(gaussian.GRID)
    assignment, gradient, _ = gaussian.reference.assignment(x, h)
    coordinates = np.asarray(list(np.ndindex(tuple(grid))))
    modes = np.asarray(list(np.ndindex((grid[0], grid[1], grid[2] // 2 + 1))))
    transform = np.exp(-2j * np.pi * (modes / grid) @ coordinates.T)
    spectrum = transform @ (q @ assignment)
    signed = np.where(modes > grid // 2, modes - grid, modes)
    inverse_h = np.linalg.inv(h).T
    numerator = np.zeros(len(modes))
    denominator = np.zeros(len(modes))
    for J in itertools.product(range(-ALIASES, ALIASES + 1), repeat=3):
        weight = np.prod([moduli[5 * a + 3 + J[a] + ALIASES, modes[:, a]] for a in range(3)], axis=0)
        wave = (signed + np.asarray(J) * grid) @ inverse_h
        squared = np.sum(wave * wave, axis=1)
        numerator += weight * np.exp(-np.pi ** 2 * squared / gaussian.BETA ** 2)
        denominator += weight * squared
    product = np.prod([moduli[a, modes[:, a]] for a in range(3)], axis=0)
    origin = np.all(modes == 0, axis=1)
    influence = np.zeros(len(modes))
    influence[~origin] = (gaussian.COULOMB / (np.pi * np.linalg.det(h)) * product[~origin]
                          * numerator[~origin] / denominator[~origin])
    weights = np.where((modes[:, 2] == 0) | ((grid[2] % 2 == 0) & (modes[:, 2] == grid[2] // 2)), 1., 2.)
    energy = 0.5 * np.sum(weights * influence * np.abs(spectrum) ** 2)
    grid_potential = np.real(transform.conj().T @ (weights * influence * spectrum))
    force = -q[:, None] * np.einsum('ikc,k->ic', gradient, grid_potential)
    return energy, force


def expected():
    x, h, q, moduli = p3m_inputs()
    energy, force = oracle(x, h, q, moduli)
    strain = np.empty((3, 3))
    step = 2e-6
    for a in range(3):
        for b in range(3):
            epsilon = np.zeros((3, 3))
            epsilon[a, b] = step
            plus, minus = np.eye(3) + epsilon, np.eye(3) - epsilon
            ep = oracle(x @ plus, h @ plus, q, moduli)[0]
            em = oracle(x @ minus, h @ minus, q, moduli)[0]
            strain[b, a] = -(ep - em) / (2 * step)
    return np.concatenate(([energy], force.ravel(), strain.ravel()))


def run(mixed, axis, force_only=False):
    source = work / "input.mlir"
    with source.open("w") as out, contextlib.redirect_stdout(out):
        gaussian.emit(mixed=mixed, force_only=force_only, charge_derivative=False)
    text = source.read_text().replace(f"coulomb({gaussian.COULOMB}) :", f"coulomb({gaussian.COULOMB}) p3m :")
    assert " p3m :" in text
    source.write_text(text)
    args = [mdir_opt, str(source), "--md-inline", "--canonicalize",
            "--convert-md-to-md-exec", "--md-exec-assign-algebra",
            "--md-exec-assign-storage=memory=device pme-axis-fft=" + ("on" if axis else "off"),
            "--convert-md-exec-to-gpu", "--md-alg-transform-collections",
            "--convert-md-alg-to-gpu", "--symbol-dce"]
    ir = subprocess.check_output(args)
    # The product of P3M in the generated transform, or cuFFT with the
    # separate product (or, without energy and virial, the callback of
    # cuFFT where the runtime has it).
    assert (b"call @mdrt_gpu_pme_axis_fft_" in ir) == axis, (mixed, axis)
    assert bool(re.search(rb"call @mdrt_gpu_pme_axis_fft_\d+x\d+x\d+_p3m", ir)) == axis
    assert (b"call @mdrt_gpu_pme_convolve_p3m" in ir) == (not axis and not force_only)
    binary = subprocess.check_output(
        ["mlir-opt", f"--gpu-lower-to-nvvm-pipeline=cubin-format=isa cubin-chip={os.environ['MDIR_LIT_GPU_CHIP']}",
         "--convert-ub-to-llvm", "--reconcile-unrealized-casts"], input=ir)
    result = subprocess.check_output(
        ["mlir-runner", "-e", "main", "--entry-point-result=void",
         "--shared-libs=" + libraries], input=binary)
    return np.asarray([float(word) for word in result.split()])


def compare(label, actual, expected, tol):
    assert actual.shape == expected.shape, (actual.shape, expected.shape)
    for name, selection in (("energy", slice(0, 1)), ("forces", slice(1, 10)),
                            ("virial", slice(10, 19))):
        delta = np.max(np.abs(actual[selection] - expected[selection]))
        scale = np.max(np.abs(expected[selection]))
        print(f"{label} {name} max |reference| {scale:.9g}, max |difference| {delta:.9g}, bound {tol*scale:.9g}")
        assert delta <= tol * scale, (label, actual.tolist(), expected.tolist())


gaussian.reference_inputs = gaussian.inputs
gaussian.inputs = p3m_inputs
for grid in ((8, 9, 12), (15, 7, 10)):
    gaussian.GRID = gaussian.reference.GRID = grid
    reference = expected()
    print("mesh", grid)
    double = run(False, False)
    compare("double cuFFT / direct DFT", double, reference, 2e-7)
    compare("double axis / double cuFFT", run(False, True), double, 2e-12)
    emitter = run(True, True)
    compare("axis / direct DFT", emitter, reference, 3e-5)
    compare("axis / mixed cuFFT", emitter, run(True, False), 3e-5)
    force_only = run(True, True, True)
    np.testing.assert_allclose(force_only, reference[1:10], rtol=0,
                               atol=3e-5 * np.max(np.abs(reference[1:10])))
    print("force-only axis forces / direct DFT ok")
