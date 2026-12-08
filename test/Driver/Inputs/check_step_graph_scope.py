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
NONE = "the schedule has no ordinary steps between boundaries"
ONE = "GRAPH requires at least two ordinary steps between boundaries"


def deck(period):
    """The NVT deck with every interval a multiple of `period` steps."""
    return template.format(inputs=inputs / "dipeptide", steps=period * 6,
                           period=period * 2, mode="GRAPH").replace(
        f"interval = {period * 2}\n\n[constraints]",
        f"interval = {period}\n\n[constraints]")


def npt(period, work=None):
    """`deck(period)` at constant pressure, the barostat at the same interval."""
    barostat = f'\n[barostat]\nmethod = "C-RESCALE"\ninterval = {period}\n'
    if work:
        barostat += f'work = "{work}"\n'
    return deck(period).replace('"NVT"', '"NPT"') + barostat


cases = [
    (base.replace('"TOWERS"', '"MATRIX"'), "requires TOWERS"),
    (base.replace('"TOWERS"', '"GROUPS"'), "requires TOWERS"),
    (base.replace('"TOWERS"', '"MATRIX"').replace('[execution]', '[execution]\ndeterministic = true'), "deterministic execution"),
    (prolate.replace("interval = 4", "interval = 1"), "Gaussian PME"),
    (base.replace(pme, "").replace('"PME"', '"CUTOFF"'), "Gaussian PME"),
    (base.replace('"VELOCITY_VERLET"', '"LEAPFROG"'), "velocity Verlet"),
    (base.replace('"V-RESCALE"', '"NOSE-HOOVER"'), "V-rescale"),
    (base.replace("interval = 4", "interval = 1"), NONE),
    (base.replace("interval = 4", "interval = 2"), ONE),
    # A barostat of Trotter type with an interval above one closes each
    # period with two steps, others with one (Builder::setSchedule, #1104).
    # The work AUTO resolves before the refusal (D469); this system takes
    # TROTTER.
    (npt(3), ONE),
    (npt(3, "TROTTER"), ONE),
    (npt(3, "TROTTER_FIRST_ORDER"), ONE),
    (npt(2, "EXACT"), ONE),
    (npt(2, "FIRST_ORDER"), ONE),
]
# A Trotter period of two steps is its two closing steps. GRAPH is refused
# before TOWERS preflight; AUTO goes on to it, which with a visible device
# refuses these decks for every step_graph (#1113), so only GRAPH is
# checked here until that is fixed.
graph_only = [
    (npt(2), NONE),
    (npt(2, "TROTTER"), NONE),
    (npt(2, "TROTTER_FIRST_ORDER"), NONE),
]
for text, reason in graph_only:
    control.write_text(text)
    proc = subprocess.run([sys.argv[2], "check", "--json", str(control)], capture_output=True, text=True)
    assert proc.returncode and reason in proc.stdout, (reason, proc.stdout, proc.stderr)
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
    coupled = base.replace('"NVT"', '"NPT"') + f'\n[barostat]\nmethod = "C-RESCALE"\ncoupling = "{coupling}"\n'
    for request in ("GRAPH", "AUTO"):
        control.write_text(coupled.replace('step_graph = "GRAPH"', f'step_graph = "{request}"'))
        proc = subprocess.run([sys.argv[2], "check", "--json", str(control)], capture_output=True, text=True)
        assert proc.returncode == 0, (coupling, request, proc.stdout, proc.stderr)
        choice = json.loads(proc.stdout)["run"]["step_graph"]
        assert choice["value"] == request, choice
        if request == "AUTO":
            assert choice["reason"] == "setup trial pending", choice

# Two ordinary steps remain eligible: a coupling of three steps in NVT and
# with a barostat that closes with one step, and of four steps with one of
# Trotter type (#1104).
for text in (
    deck(3),
    npt(3, "EXACT"),
    npt(3, "FIRST_ORDER"),
    npt(4),
    npt(4, "TROTTER"),
    npt(4, "TROTTER_FIRST_ORDER"),
):
    for request in ("GRAPH", "AUTO"):
        control.write_text(text.replace('step_graph = "GRAPH"', f'step_graph = "{request}"'))
        proc = subprocess.run([sys.argv[2], "check", "--json", str(control)], capture_output=True, text=True)
        assert proc.returncode == 0, (request, proc.stdout, proc.stderr)
        choice = json.loads(proc.stdout)["run"]["step_graph"]
        assert choice["value"] == request, choice
