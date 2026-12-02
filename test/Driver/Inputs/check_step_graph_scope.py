"""Exercise graph eligibility before any device-dependent setup."""
import json
from pathlib import Path
import subprocess
import sys

inputs = Path(__file__).parent
template = (inputs / "step-graph.toml.in").read_text()
control = Path(sys.argv[1])
base = template.format(inputs=inputs / "dipeptide", steps=20, period=4, mode="GRAPH")
pme = base[base.index("[pme]"):base.index("[dynamics]")]
# Observe every step of the prolate run so TOWERS needs no force-only
# kernel. The cutoff case exercises the same refusal with ordinary steps.
prolate = base.replace(pme, '[pme]\nkernel = "PROLATE"\ngrid = [32,32,32]\n')
cases = [
    (base.replace('"TOWERS"', '"MATRIX"'), "requires TOWERS"),
    (base.replace('"TOWERS"', '"GROUPS"'), "requires TOWERS"),
    (base.replace('"TOWERS"', '"MATRIX"').replace('[execution]', '[execution]\ndeterministic = true'), "deterministic execution"),
    (prolate.replace("interval = 4", "interval = 1"), "Gaussian PME"),
    (base.replace(pme, "").replace('"PME"', '"CUTOFF"'), "Gaussian PME"),
    (base.replace('"VELOCITY_VERLET"', '"LEAPFROG"'), "velocity Verlet"),
    (base.replace('"V-RESCALE"', '"NOSE-HOOVER"'), "V-rescale"),
    (base.replace("interval = 4", "interval = 1"), "no ordinary steps"),
    (base.replace("interval = 4", "interval = 2"), "at least two ordinary steps"),
    (base.replace('"NVT"', '"NPT"').replace("interval = 4", "interval = 2")
     + '\n[barostat]\nmethod = "C-RESCALE"\ninterval = 2\n', "no ordinary steps"),
    (base.replace('"NVT"', '"NPT"').replace("steps = 20", "steps = 18")
     .replace("energy_interval = 4", "energy_interval = 6")
     .replace("checkpoint_interval = 4", "checkpoint_interval = 6")
     .replace("interval = 4", "interval = 3")
     + '\n[barostat]\nmethod = "C-RESCALE"\ninterval = 3\n', "at least two ordinary steps"),
    (base.replace('"NVT"', '"NPT"').replace("interval = 4", "interval = 2")
     + '\n[barostat]\nmethod = "C-RESCALE"\nwork = "EXACT"\ninterval = 2\n',
     "at least two ordinary steps"),
]
for text, reason in cases:
    for request in ("GRAPH", "AUTO"):
        control.write_text(text.replace('step_graph = "GRAPH"', f'step_graph = "{request}"'))
        proc = subprocess.run([sys.argv[2], "check", "--json", str(control)], capture_output=True, text=True)
        if request == "GRAPH":
            assert proc.returncode and reason in proc.stdout, (reason, proc.stdout, proc.stderr)
        else:
            assert proc.returncode == 0, (reason, proc.stdout, proc.stderr)
            choice = json.loads(proc.stdout)["run"]["step_graph"]
            # Outside GRAPH's scope AUTO is the key not given: SPANS on the
            # GPU, with the refusal of GRAPH in the record
            # (D466); the deterministic mode takes SPANS too.
            assert choice["value"] == "SPANS" and choice["category"] == "rule", choice
            assert reason in choice["reason"] and reason in choice["graph_refusal"], choice
            assert "AUTO keeps the default, SPANS" in choice["reason"], choice
            assert choice["spans"] is True, choice

# A barostat is in scope (D450): GRAPH is kept and AUTO is
# left to its trial, in every coupling of the cell.
for coupling in ("ISOTROPIC", "SEMI_ISOTROPIC", "ANISOTROPIC"):
    npt = base.replace('"NVT"', '"NPT"') + f'\n[barostat]\nmethod = "C-RESCALE"\ncoupling = "{coupling}"\n'
    for request in ("GRAPH", "AUTO"):
        control.write_text(npt.replace('step_graph = "GRAPH"', f'step_graph = "{request}"'))
        proc = subprocess.run([sys.argv[2], "check", "--json", str(control)], capture_output=True, text=True)
        assert proc.returncode == 0, (coupling, request, proc.stdout, proc.stderr)
        choice = json.loads(proc.stdout)["run"]["step_graph"]
        assert choice["value"] == request, choice
        if request == "AUTO":
            assert choice["reason"] == "setup trial pending", choice

# Three-step coupling has two ordinary steps in NVT and exact-work NPT, so
# GRAPH remains eligible there (#1104).
three = (base.replace("steps = 20", "steps = 18")
         .replace("energy_interval = 4", "energy_interval = 6")
         .replace("checkpoint_interval = 4", "checkpoint_interval = 6")
         .replace("interval = 4", "interval = 3"))
for deck in (
    three,
    three.replace('"NVT"', '"NPT"')
    + '\n[barostat]\nmethod = "C-RESCALE"\nwork = "EXACT"\ninterval = 3\n',
):
    for request in ("GRAPH", "AUTO"):
        control.write_text(deck.replace('step_graph = "GRAPH"', f'step_graph = "{request}"'))
        proc = subprocess.run([sys.argv[2], "check", "--json", str(control)], capture_output=True, text=True)
        assert proc.returncode == 0, (request, proc.stdout, proc.stderr)
        choice = json.loads(proc.stdout)["run"]["step_graph"]
        assert choice["value"] == request, choice
