"""AUTO on the groups: GRAPH is not eligible, so AUTO takes the default
SPANS, records why, and the run records spans (D[auto-step-graph])."""
import json
from pathlib import Path
import re
import subprocess
import sys

from manifest_schema import validate

inputs, work, mdir = Path(sys.argv[1]).resolve(), Path(sys.argv[2]), sys.argv[3]
schema = json.loads((Path(__file__).resolve().parents[3] / "docs/run-manifest.schema.json").read_text())
deck = Path(__file__).with_name("step-graph.toml.in").read_text()
control = deck.format(inputs=inputs, mode="AUTO", steps=40, period=10)
control = control.replace('"TOWERS"', '"GROUPS"')
control = re.sub(r"(?m)^towers_shape = .*\n", "", control)
work.mkdir(parents=True, exist_ok=True)
(work / "control.toml").write_text(control)
log = subprocess.check_output([mdir, "run", "control.toml"], cwd=work, text=True)
start = json.loads((work / "choices.jsonl").read_text().splitlines()[0])
validate(start, schema)
choice = start["resolved_choices"]["step_graph"]
assert choice["requested"] == "AUTO" and choice["value"] == "SPANS", choice
assert choice["category"] == "rule", choice
assert choice["graph_refusal"] == "GRAPH requires TOWERS", choice
assert choice["reason"] == "GRAPH requires TOWERS; AUTO keeps the default, SPANS", choice
assert choice["spans"] is True and "spans_reason" not in choice, choice
assert "launch_setup" not in choice and "setup_ms" not in choice, choice
logged = re.search(r"^MDIR: step_graph (.+)$", log, re.M)
assert logged and json.loads(logged[1]) == choice, log
# The counts of the spans end the log of a run that records them (D448).
assert re.search(r"^MDIR: spans: ", log, re.M), log
pin = subprocess.check_output([mdir, "pin", "choices.jsonl"], cwd=work, text=True)
assert 'step_graph = "SPANS"' in pin, pin
