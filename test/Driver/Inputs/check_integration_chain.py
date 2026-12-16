"""`[execution] integration_chain` (D[integration-chain-choice]),
without a device: the record of `mdir check --json` for each request on
the GPU and the CPU target; the pipeline and the kernels of a GPU program
(the chain of four stages of a Langevin step, D482, or none with OFF); the
record of CPU runs in the log and the manifest, against the schema; what
`mdir pin` writes; and the refusal of a value that is not a choice.

    check_integration_chain.py INPUTS WORK MDIR SCHEMA
"""
import json
import os
from pathlib import Path
import re
import subprocess
import sys

inputs, work = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
mdir, schema_path = sys.argv[3], Path(sys.argv[4])
work.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from manifest_schema import validate  # noqa: E402

schema = json.loads(schema_path.read_text())

DECK = """[input]
format      = "AMBER"
topology    = "{inputs}/dipeptide.prmtop"
coordinates = "{inputs}/dipeptide.inpcrd"

[output]
energy_interval = 5
manifest = "{name}.jsonl"

[energy]
cutoff         = 8.0
electrostatics = "PME"

[dynamics]
integrator = "VELOCITY_VERLET"
time_step  = 0.002
steps      = 10
seed       = 7

[ensemble]
ensemble    = "NVT"
temperature = 300.0

[thermostat]
method   = "LANGEVIN"
friction = 1.0

[constraints]
hydrogen_bonds = true
rigid_water    = true

[boundary]
type = "PERIODIC"

[execution]
target    = "{target}"
precision = "MIXED"
{chain}
"""


def deck(name, target="GPU", chain=None):
    path = work / f"{name}.toml"
    path.write_text(DECK.format(
        inputs=inputs, name=name, target=target,
        chain=f'integration_chain = "{chain}"' if chain else ""))
    return path


def run(*args, env=None, status=0):
    done = subprocess.run([mdir, *map(str, args)], text=True,
                          capture_output=True, cwd=work,
                          env=dict(os.environ, **(env or {})))
    assert done.returncode == status, (args, done.returncode, done.stdout,
                                       done.stderr)
    return done.stdout, done.stderr


def expect(record, requested, value, reason, target):
    assert record["requested"] == requested, record
    assert record["value"] == value, record
    assert record["reason"] == reason, record
    assert record["category"] == "rule", record
    assert record["inputs"]["target"] == target, record
    # Contraction is on (fast_math, not deterministic): the chain may fuse
    # across stages, so ON changes the rounding and OFF does not.
    assert record["changes_rounding"] is (value == "ON"), record


# 1. `mdir check --json`: the rule, the requests, and the CPU target, which
# resolves every request to OFF (as term_streams and coupling_step resolve
# theirs, without a refusal).
CASES = [
    ("GPU", None, "AUTO", "ON", "always on a device"),
    ("GPU", "AUTO", "AUTO", "ON", "always on a device"),
    ("GPU", "ON", "ON", "ON", "as requested"),
    ("GPU", "OFF", "OFF", "OFF", "as requested"),
    ("CPU", None, "AUTO", "OFF", "the CPU target has no chain"),
    ("CPU", "ON", "ON", "OFF", "the CPU target has no chain"),
    ("CPU", "OFF", "OFF", "OFF", "as requested"),
]
for target, chain, requested, value, reason in CASES:
    name = f"check-{target}-{chain or 'none'}".lower()
    out, _ = run("check", "--json", deck(name, target, chain))
    record = json.loads(out)["run"]["integration_chain"]
    expect(record, requested, value, reason, target)
    # `mdir check` does not lower the program: no counts.
    assert "chains" not in record and "stages" not in record, record
# The deterministic mode does not contract: the chain rounds as the runs
# apart (D482).
path = deck("check-deterministic")
path.write_text(path.read_text() + "deterministic = true\n")
record = json.loads(run("check", "--json", path)[0])["run"]["integration_chain"]
assert record["value"] == "ON" and record["changes_rounding"] is False, record
assert record["inputs"]["deterministic"] is True, record
out, _ = run("check", deck("check-text", "GPU", "OFF"))
assert "integration_chain OFF (as requested)" in out, out

# 2. A value that is not a choice is refused.
_, err = run("check", deck("invalid", "GPU", "MAYBE"), status=1)
assert "expected one of AUTO, ON, OFF for 'integration_chain', got 'MAYBE'" in err, err

# 3. The pipeline: OFF alone turns the chain off; the default is unchanged.
pipelines = {}
for chain in (None, "AUTO", "ON", "OFF"):
    name = f"pipeline-{chain or 'none'}".lower()
    pipelines[chain] = run("emit", deck(name, "GPU", chain),
                           "--stage=pipeline")[0]
assert "chain-integration=false" in pipelines["OFF"], pipelines["OFF"]
for chain in (None, "AUTO", "ON"):
    assert pipelines[chain] == pipelines[None], chain
    assert "chain-integration" not in pipelines[chain], chain
assert pipelines["OFF"].replace("chain-integration=false ", "") == pipelines[None]

# 4. The kernels of the GPU program: the four passes of g-BAOAB in one
# chain, or apart.
KERNEL = re.compile(r"gpu\.func @(mdir_run_particle_for_integration\w*)")
kernels = {}
for chain in ("AUTO", "OFF"):
    name = f"lowered-{chain}".lower()
    _, err = run("emit", deck(name, "GPU", chain), "--stage=lowered",
                 env={"MDIR_COMPILE_CACHE": "off",
                      "MDIR_PRINT_AFTER": "gpu-kernel-outlining"})
    kernels[chain] = set(KERNEL.findall(err))
    assert kernels[chain], (chain, err[-2000:])
assert any("_chain4_" in k for k in kernels["AUTO"]), kernels["AUTO"]
assert not any("_chain" in k for k in kernels["OFF"]), kernels["OFF"]

# 5. CPU runs: the log and the manifest give the record, with no chain, and
# it validates against the schema; `mdir pin` writes the value.
for chain, requested in ((None, "AUTO"), ("ON", "ON"), ("OFF", "OFF")):
    name = f"run-{chain or 'none'}".lower()
    out, err = run("run", deck(name, "CPU", chain))
    log = out + err
    line = [l for l in log.splitlines() if l.startswith("MDIR: integration_chain ")]
    assert len(line) == 1, log
    logged = json.loads(line[0][len("MDIR: integration_chain "):])
    rows = [json.loads(l) for l in (work / f"{name}.jsonl").read_text().splitlines()]
    for row in rows:
        validate(row, schema)
    start = [r for r in rows if r["event"] == "start"][-1]
    record = start["resolved_choices"]["integration_chain"]
    assert record == logged, (record, logged)
    reason = "as requested" if chain == "OFF" else "the CPU target has no chain"
    expect(record, requested, "OFF", reason, "CPU")
    assert record["chains"] == 0 and record["stages"] == [], record
    # The CPU target, not the rule, turned AUTO and ON off: the pin keeps
    # the request, which resolves the same way there again.
    pin, _ = run("pin", f"{name}.jsonl")
    assert f'integration_chain = "{requested}"\n' in pin, pin

# The schema of a start event requires the counts and takes no other value.
rule = next(event["properties"]["resolved_choices"]["properties"]
            ["integration_chain"] for event in schema["oneOf"]
            if "resolved_choices" in event.get("properties", {}))
validate(record, rule)
broken = dict(record)
del broken["stages"]
for bad in (broken, dict(record, value="AUTO"), dict(record, stages=[1]),
            dict(record, chains=-1)):
    try:
        validate(bad, rule)
    except AssertionError:
        pass
    else:
        raise AssertionError(f"the schema accepted {bad}")

# `mdir pin` writes ON where a manifest gives it (the rule's value on a
# device), and refuses a value that is not one.
rows = (work / "run-none.jsonl").read_text().splitlines()
for value, status in (("ON", 0), ("AUTO", 1)):
    edited = []
    for text in rows:
        row = json.loads(text)
        if row["event"] == "start":
            row["resolved_choices"]["integration_chain"]["value"] = value
        edited.append(json.dumps(row))
    (work / f"pin-{value}.jsonl").write_text("\n".join(edited) + "\n")
    out, err = run("pin", f"pin-{value}.jsonl", status=status)
    if status == 0:
        assert f'integration_chain = "{value}"\n' in out, out
    else:
        assert "invalid integration chain" in err, err

print("integration_chain: AUTO ON on a device, OFF on the CPU; OFF lowers the "
      "runs apart; recorded, validated and pinned; invalid refused")
