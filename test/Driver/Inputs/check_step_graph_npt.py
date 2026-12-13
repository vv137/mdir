"""Graph replay of TOWERS steps under stochastic cell rescaling (D450).

The oracle is the same program submitted with LAUNCH. TOWERS has no
deterministic mode, so the bound on GRAPH is ten times the largest spread
of the LAUNCH runs of the case, with a floor (D448, GROUPS). The barostat
compresses the cell by about 6% in 200 steps, so a chunk that replayed the
cell of its capture would fail the bound by orders of magnitude;
MDRT_STEP_MIRROR_FAULT=1 makes the runtime keep the first cell and checks
that the test sees it.

The error model of the bounds (#1090). Atomic reductions round differently
from run to run, and the dynamics amplify those roundings. After a few
hundred steps the runs differ almost along one direction, the leading
Lyapunov vector: in 20 runs of the 400-step case 93% of the variance of the
velocities lies in one direction, concentrated on a few water hydrogens.
Each run is then one scalar draw a_i along it, GRAPH included, and every
difference (positions, velocities, edges, the values of a row) scales with
a_G - a_L. Ten times the difference of two LAUNCH runs bounds that only as
well as the ratio of two such differences, which has a tail like a Cauchy
distribution: drawn from normal a_i, the ratio exceeds 10 in 5.5% of the
cases with two LAUNCH runs, 0.37% with three, 0.027% with four and
0.0025% with five, the spread taken as the largest difference of the
LAUNCH runs. The floors cover the cases that stay at the level of
roundings: there the differences do not grow into one direction, and
resampling 20 runs of each of these cases gives no failure with two LAUNCH
runs, the largest ratio to the bound at most 0.9. The 400-step case grows
furthest (velocities up to 2.4e-3 relative, the pressure of its last row up
to 0.6 bar) and takes five LAUNCH runs: with two it failed in 3.3% of
60 resampled runs (#1090: 0.23 bar against a bound of 0.15 bar), with five
in 0.01%.

The cell edges are binary32 in nm (2.4 to 2.9 nm; an ulp is 2^-22 nm).
The barostat scales them every 10 steps with factors that follow the
pressure of each run, so two LAUNCH runs differ by up to 16 ulps after 200
steps of 2 fs (GRAPH runs alike), and two of them may agree exactly while
GRAPH differs by 5 (#1090). The
floor is 32 binary32 epsilons of the largest edge, as in
check_towers_input_geometry.py (#1110): 1.1e-5 nm, 46 ulps.
"""
import itertools
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import h5py
import numpy as np

inputs, work = (Path(p).resolve() for p in sys.argv[1:3])
mdir = sys.argv[3]
deck = Path(__file__).with_name("step-graph.toml.in").read_text()

# The dipeptide in a cell tilted by 2 degrees, for the six edges of a
# triclinic cell.
tilted = work / "tilted"
tilted.mkdir()
shutil.copy(inputs / "dipeptide.prmtop", tilted)
lines = (inputs / "dipeptide.inpcrd").read_text().splitlines()
box = lines[-1].split()
box[5] = "88.0"
lines[-1] = "".join(f"{float(v):12.7f}" for v in box)
(tilted / "dipeptide.inpcrd").write_text("\n".join(lines) + "\n")


def run(name, mode, steps=200, energy=10, barostat="", pressure=500.0, tau=0.1,
        source=inputs, checkpoint=None, env=None, fail=False, cutoff=8.0,
        timestep=0.001):
    directory = work / name
    directory.mkdir()
    control = deck.format(inputs=source, mode=mode, steps=steps, period=10)
    control = control.replace("cutoff            = 8.0", f"cutoff = {cutoff}")
    control = control.replace("time_step  = 0.001", f"time_step = {timestep}")
    control = control.replace("energy_interval = 10", f"energy_interval = {energy}")
    control = control.replace("checkpoint_interval = 10", f"checkpoint_interval = {energy}")
    control = control.replace('ensemble    = "NVT"', f'ensemble    = "NPT"\npressure    = {pressure}')
    control += f'\n[barostat]\nmethod = "C-RESCALE"\ntime_constant = {tau}\n{barostat}'
    if checkpoint:
        control = control.replace("[input]", f'[input]\ncheckpoint = "{checkpoint}"')
    (directory / "control.toml").write_text(control)
    proc = subprocess.run([mdir, "run", "control.toml"], cwd=directory, text=True,
                          capture_output=True, env={**os.environ, **(env or {})})
    (directory / "log").write_text(proc.stdout + proc.stderr)
    if fail:
        assert proc.returncode, name
        return proc.stdout + proc.stderr
    assert proc.returncode == 0, (name, proc.stdout[-3000:], proc.stderr[-3000:])
    with h5py.File(directory / "state.h5") as f:
        group = f["particles/all"]
        edges = group["box/edges"]
        edges = (edges["value"] if isinstance(edges, h5py.Group) else edges)[()]
        state = {"position": group["position/value"][()], "velocity": group["velocity/value"][()],
                 "edges": np.asarray(edges, dtype=float).ravel(),
                 "step": group["position/step"][()], "time": group["position/time"][()]}
    rows = [row.split() for row in re.findall(r"^INFO: +(\d+ .+)$", proc.stdout, re.M)]
    report = re.search(r"TOWERS step graph: (\d+) chunk graphs, (\d+) chunks, (\d+) cell writes,",
                       proc.stderr)
    return {"state": state, "rows": np.array(rows, dtype=float), "report": report,
            "log": proc.stdout + proc.stderr}


def difference(a, b, key):
    x, y = a["state"][key], b["state"][key]
    return float(np.linalg.norm(x - y) / np.linalg.norm(x))


EPS32 = 2.0 ** -23
CELL_EPSILONS = 32


def compare(launches, graph, label):
    """GRAPH against the first LAUNCH run within ten times the largest
    spread of the LAUNCH runs."""
    launch = launches[0]
    pairs = list(itertools.combinations(launches, 2))
    for key in ("step", "time"):
        assert graph["state"][key].tobytes() == launch["state"][key].tobytes(), (label, key)
    for key in ("position", "velocity"):
        spread = max(difference(a, b, key) for a, b in pairs)
        bound = max(10 * spread, 1e-5)
        error = difference(launch, graph, key)
        print(f"{label} {key}: GRAPH {error:.3e}, LAUNCH spread {spread:.3e}, bound {bound:.3e}")
        assert error <= bound, (label, key, error, bound)
    edges = launch["state"]["edges"]
    cell = np.abs(edges - graph["state"]["edges"]).max()
    spread = max(np.abs(a["state"]["edges"] - b["state"]["edges"]).max() for a, b in pairs)
    floor = CELL_EPSILONS * EPS32 * np.abs(edges).max()
    # The floor stays far below the motion of the cell: the volume of the
    # rows changes by more than 1% in every case (1.5% to 9.7%), an edge
    # by about 0.3% or more, which is 900 times the floor of 3.8e-6
    # relative to the largest edge.
    volume = launch["rows"][:, 9]
    assert abs(volume[-1] / volume[0] - 1) > 1e-2, (label, volume[0], volume[-1])
    bound = max(10 * spread, floor)
    print(f"{label} cell: GRAPH {cell:.3e} nm, LAUNCH spread {spread:.3e}, bound {bound:.3e}")
    assert cell <= bound, (label, cell, spread, bound)
    # The same rows: the same steps and times, the energies within the spread.
    l, g = launch["rows"], graph["rows"]
    assert l.shape == g.shape, (label, l.shape, g.shape)
    assert (l[:, :2] == g[:, :2]).all(), label
    spread = np.max([np.abs(a["rows"] - b["rows"]).max(axis=0) for a, b in pairs], axis=0)
    np.testing.assert_array_less(np.abs(l - g), 10 * spread + 0.05 + 1e-4 * np.abs(l), err_msg=label)
    # The cell moved, and the chunks read each new cell from the mirror
    # without a graph of their own. A scaling may leave the binary32 edges
    # as they were, and then the words are not written again.
    assert abs(l[-1, -2] / l[0, -2] - 1) > 0.01 or label != "isotropic", l[:, -2]
    graphs, chunks, writes = map(int, graph["report"].groups())
    # The chunk graphs are keyed by their banks, as at a fixed cell (D439);
    # the cell adds no key.
    assert graphs <= chunks and chunks >= 9 and chunks - 2 <= writes <= chunks, (label, graphs, chunks, writes)


launch = run("launch", "LAUNCH")
again = run("launch-again", "LAUNCH")
graph = run("graph", "GRAPH")
assert launch["report"] is None and graph["report"]
compare([launch, again], graph, "isotropic")

# Five coupling periods per row, as in production schedules: the outer
# loops of the schedule permute the banks over more chunks, and the chunk
# graphs repeat.
# The divergence of the runs grows furthest here: five LAUNCH runs (the
# error model above).
long = [run(f"long-{name}", mode, steps=400, energy=50)
        for name, mode in [(f"launch{i}", "LAUNCH") for i in range(5)] + [("graph", "GRAPH")]]
compare(long[:-1], long[-1], "five periods per row")

# A graph that kept its first cell: the cell is written once and the test
# sees the replay.
stale = run("stale", "GRAPH", env={"MDRT_STEP_MIRROR_FAULT": "1"})
assert int(stale["report"].group(3)) == 1, stale["report"].group(0)
for key in ("position", "velocity"):
    assert difference(launch, stale, key) > 100 * max(10 * difference(launch, again, key), 1e-5), key

# A continuation from the GRAPH checkpoint at step 200: the barostat's state
# and the cell come from the checkpoint.
checkpoint = work / "graph" / "state.h5"
resumed = [run(f"resume-{name}", mode, steps=100, energy=20, checkpoint=checkpoint)
           for name, mode in (("launch", "LAUNCH"), ("again", "LAUNCH"), ("graph", "GRAPH"))]
assert resumed[2]["state"]["step"].item() == 300
assert abs(resumed[2]["state"]["time"].item() - 0.300) < 1e-12
steps = resumed[2]["rows"][:, 0]
assert steps[-1] == 300 and (steps[steps > 200] == np.arange(220, 301, 20)).all(), steps
compare(resumed[:2], resumed[2], "continuation")
# A row interval that does not divide the restart step: the rows fall on the
# steps of LAUNCH (#1014).
resumed = [run(f"resume30-{name}", mode, steps=90, energy=30, checkpoint=checkpoint)
           for name, mode in (("launch", "LAUNCH"), ("again", "LAUNCH"), ("graph", "GRAPH"))]
compare(resumed[:2], resumed[2], "continuation, rows every 30 steps")

# The other couplings and a triclinic cell.
for label, keys, source in (("semi-isotropic", 'coupling = "SEMI_ISOTROPIC"\n', inputs),
                            ("anisotropic", 'coupling = "ANISOTROPIC"\n', inputs),
                            ("triclinic", "", tilted)):
    runs = [run(f"{label}-{name}", mode, steps=100, barostat=keys, source=source)
            for name, mode in (("launch", "LAUNCH"), ("again", "LAUNCH"), ("graph", "GRAPH"))]
    compare(runs[:2], runs[2], label)

# At 7.35 A cutoff, y starts at 29.718 A (29.700 A face height when tilted by
# 2 degrees) and takes four bins. The barostat crosses the 29.4 A boundary, so
# the next force and replay use three bins on both rectangular and triclinic
# cells.
for label, source in (("fine-grid boundary", inputs),
                      ("triclinic fine-grid boundary", tilted)):
    tag = label.replace(" ", "-")
    crossing = [run(f"{tag}-{name}", mode, cutoff=7.35, timestep=0.002, source=source)
                for name, mode in (("launch", "LAUNCH"), ("again", "LAUNCH"), ("graph", "GRAPH"))]
    for result in crossing:
        marker = "MDIR: TOWERS launch shape "
        shape = next(json.loads(line[len(marker):]) for line in result["log"].splitlines()
                     if line.startswith(marker))
        assert shape["adaptive_grid"] and shape["grid_bins"] == [3, 4, 3], shape
        edges = result["state"]["edges"]
        if edges.size == 9:
            h = edges.reshape(3, 3)
            normal = np.cross(h[2], h[0])
            final_y = abs(np.dot(h[1], normal) / np.linalg.norm(normal))
        else:
            final_y = edges[1]
        assert 3 * 0.735 < final_y < 4 * 0.735, (label, final_y)
    compare(crossing[:2], crossing[2], label)

# A cell compressed until its faces no longer cover the cutoff. The
# scaling is followed by a step of the host's launches, whose check of the
# faces stops the run before any chunk takes the cell: GRAPH stops where
# LAUNCH does, after the same rows.
stops = []
for mode in ("LAUNCH", "GRAPH"):
    log = run(f"crushed-{mode}", mode, steps=200, pressure=5.0e4, fail=True)
    kernel = re.search(r"the last kernel launched was (\w+)", log)
    assert kernel, log[-2000:]
    stops.append((kernel[1], len(re.findall(r"^INFO: +\d+ ", log, re.M))))
assert stops[0] == stops[1], stops
print("step graph npt: ok")
