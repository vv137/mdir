"""D[integration-chain-choice]: Execution.integration_chain in Python: the
values, the plan's record, and the refusal of an unknown value."""
from pathlib import Path
import sys

import mdir

execution = mdir.Execution()
assert execution.integration_chain == "AUTO"
for value in ("ON", "OFF", "AUTO"):
    execution.integration_chain = value
    assert execution.integration_chain == value

inputs = Path(sys.argv[1])
data = mdir.load_amber(str(inputs / "dipeptide.prmtop"), str(inputs / "dipeptide.inpcrd"))
execution.target = mdir.Target.CPU
args = (data.make_system(), data.make_state(), mdir.Integrator(),
        mdir.Ensemble(), execution, mdir.Schedule())
for value in ("AUTO", "ON", "OFF"):
    execution.integration_chain = value
    plan = mdir.compile(*args).plan
    assert plan["integration_chain"] == "OFF", plan
    assert plan["integration_chain_requested"] == value, plan

execution.integration_chain = "MAYBE"
try:
    mdir.compile(*args)
except mdir.InputError as err:
    assert "integration_chain" in str(err), err
else:
    raise AssertionError("an unknown integration_chain was accepted")
print("integration_chain in Python: ok")
