"""The TOWERS input kernel keeps the cell geometry of the last cell (D458).

Thread 0 of the per-atom input kernel recomputes the geometry only when the
lattice words change. The oracle is a fresh process: a run continued from a
checkpoint starts with no geometry in memory, so its first evaluation
computes the geometry of the checkpoint's cell, and every later scaling
must be seen again. A run of 200 steps under a barostat that compresses
the cell by several percent is compared with 100 steps continued from the
checkpoint of the same run at step 100, within ten times the spread of
two uninterrupted runs. A geometry kept from an earlier cell moves the
cell offsets of the force kernel by the compression and fails the bound by
orders of magnitude (checked by keeping the first geometry).
"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import h5py
import numpy as np

inputs, work = (Path(p).resolve() for p in sys.argv[1:3])
mdir = sys.argv[3]
deck = Path(__file__).with_name("step-graph.toml.in").read_text()

# The dipeptide in a cell tilted by 2 degrees: a triclinic cell, whose
# geometry takes the cross products, divisions and square roots.
tilted = work / "tilted"
tilted.mkdir()
shutil.copy(inputs / "dipeptide.prmtop", tilted)
lines = (inputs / "dipeptide.inpcrd").read_text().splitlines()
box = lines[-1].split()
box[5] = "88.0"
lines[-1] = "".join(f"{float(v):12.7f}" for v in box)
(tilted / "dipeptide.inpcrd").write_text("\n".join(lines) + "\n")


def run(name, mode, steps, source, checkpoint=None, barostat=True, cutoff=8.0, timestep=0.001):
    directory = work / name
    directory.mkdir()
    control = deck.format(inputs=source, mode=mode, steps=steps, period=10)
    control = control.replace("cutoff            = 8.0", f"cutoff = {cutoff}")
    control = control.replace("time_step  = 0.001", f"time_step = {timestep}")
    control = control.replace("checkpoint_interval = 10", "checkpoint_interval = 100")
    if barostat:
        control = control.replace('ensemble    = "NVT"', 'ensemble    = "NPT"\npressure    = 500.0')
        control += '\n[barostat]\nmethod = "C-RESCALE"\ntime_constant = 0.1\n'
    if checkpoint:
        control = control.replace("[input]", f'[input]\ncheckpoint = "{checkpoint}"')
    (directory / "control.toml").write_text(control)
    proc = subprocess.run([mdir, "run", "control.toml"], cwd=directory, text=True,
                          capture_output=True, env=dict(os.environ))
    (directory / "log").write_text(proc.stdout + proc.stderr)
    assert proc.returncode == 0, (name, proc.stdout[-3000:], proc.stderr[-3000:])
    with h5py.File(directory / "state.h5") as f:
        group = f["particles/all"]
        edges = group["box/edges"]
        edges = (edges["value"] if isinstance(edges, h5py.Group) else edges)[()]
        return {"log": proc.stdout + proc.stderr,
                "position": group["position/value"][()], "velocity": group["velocity/value"][()],
                "edges": np.asarray(edges, dtype=float).ravel(),
                "step": int(np.asarray(group["position/step"][()]).ravel()[-1])}


# The cell edges are binary32 on the device and are read here in nm (2.5 to
# 3 nm; one ulp of an edge in [2, 4) nm is 2^-22 nm = 2.4e-7 nm). A continued
# run reaches step 200 by a trajectory a few roundings away from the
# uninterrupted one (positions differ by up to about 2e-5 relative), so the
# barostat, which scales the cell every 10 steps, takes scaling factors that
# differ in their last bits, and the edges differ by a few ulps: 1.19e-6 nm
# (5 ulps) while two uninterrupted runs agreed exactly (#1110), and up to
# 2.4e-6 nm (10 ulps) in later runs. The floor of the cell bound is
# 32 binary32 epsilons of the largest edge, 1.1e-5 nm at 2.97 nm (about 47
# ulps, 3.8e-6 relative, under the floor of 1e-5 of the positions): 4.6 times
# the largest difference seen. The barostat moves the edges by 2.2e-4 to
# 2.4e-4 nm per step on average over steps 100 to 200, 20 times the floor,
# and by about 2e-3 nm per scaling; compare checks that the floor stays below
# a tenth of the mean change per step, so a cell not restored or a scaling
# missed still fails.
EPS32 = 2.0 ** -23
CELL_EPSILONS = 32


def compare(whole, again, resumed, first, label):
    assert whole["step"] == resumed["step"] == 200, (label, whole["step"], resumed["step"])
    for key in ("position", "velocity"):
        spread = float(np.linalg.norm(whole[key] - again[key]) / np.linalg.norm(whole[key]))
        error = float(np.linalg.norm(whole[key] - resumed[key]) / np.linalg.norm(whole[key]))
        bound = max(10 * spread, 1e-5)
        print(f"{label} {key}: continued {error:.3e}, spread {spread:.3e}, bound {bound:.3e}")
        assert error <= bound, (label, key, error, bound)
    cell = np.abs(whole["edges"] - resumed["edges"]).max()
    spread = np.abs(whole["edges"] - again["edges"]).max()
    floor = CELL_EPSILONS * EPS32 * np.abs(whole["edges"]).max()
    step = np.abs(whole["edges"] - first["edges"]).max() / 100
    bound = max(10 * spread, floor)
    print(f"{label} cell: continued {cell:.3e} nm, spread {spread:.3e}, floor {floor:.3e},"
          f" mean change per step {step:.3e}")
    assert floor < step / 10, (label, floor, step)
    assert cell <= bound, (label, cell, spread, bound)


def volume(state):
    edges = state["edges"]
    return np.prod(edges[[0, 4, 8]] if edges.size == 9 else edges[:3])


def active_grid(state):
    marker = "MDIR: TOWERS launch shape "
    return next(json.loads(line[len(marker):]) for line in state["log"].splitlines()
                if line.startswith(marker))


def y_height(state):
    edges = state["edges"]
    if edges.size == 9:
        h = edges.reshape(3, 3)
        normal = np.cross(h[2], h[0])
        return float(abs(np.dot(h[1], normal) / np.linalg.norm(normal)))
    return float(edges[1])


# The last two cases are the adaptive grids of D456 and
# D465: at a cutoff of 7.35 A the y face height starts
# above 4 * 7.35 A = 29.4 A with four active bins and the barostat contracts it
# across 29.4 A, so the active count of y drops to three. That count is part of
# the kept geometry.
cases = (("rectangular", inputs, "LAUNCH", {}), ("triclinic", tilted, "LAUNCH", {}),
         ("triclinic graph", tilted, "GRAPH", {}),
         ("contracting grid", inputs, "LAUNCH", {"cutoff": 7.35, "timestep": 0.002}),
         ("contracting triclinic", tilted, "GRAPH", {"cutoff": 7.35, "timestep": 0.002}))
for label, source, mode, options in cases:
    tag = label.replace(" ", "-")
    start = run(f"{tag}-start", "LAUNCH", 200, source, **options)
    again = run(f"{tag}-again", "LAUNCH", 200, source, **options)
    first = run(f"{tag}-first", "LAUNCH", 100, source, **options)
    resumed = run(f"{tag}-resumed", mode, 100, source, checkpoint=work / f"{tag}-first" / "state.h5",
                  **options)
    # The barostat moved the cell: the volume at step 200 differs from that
    # at step 100 by more than a percent.
    change = abs(volume(start) / volume(first) - 1)
    print(f"{label}: volume change from step 100 to 200 {change:.3%}")
    assert change > 0.01, (label, change)
    if options:
        shape = active_grid(start)
        assert shape["adaptive_grid"] and shape["grid_bins"] == [3, 4, 3], shape
        y = [y_height(s) for s in (first, start)]
        print(f"{label}: y face height at steps 100 and 200 {y[0]:.4f}, {y[1]:.4f} nm")
        assert 3 * 0.735 < y[1] < 4 * 0.735, y
    compare(start, again, resumed, first, label)
print("towers input geometry: ok")
