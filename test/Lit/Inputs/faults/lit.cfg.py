# A suite of tests that only sleep and record when they ran, scheduled as
# the MDIR suite schedules its tests on a GPU (test/mdir_lit.py), with two
# tests that declare DEVICE-FAULTS. It needs no device: the feature cuda is
# declared here. -Dplain=1 keeps lit's own ShTest, without the lock of the
# device, for the check that the intervals show the difference.
import os
import sys

import lit.formats

config.name = "faults"
config.test_format = lit.formats.ShTest()
config.suffixes = [".test"]
config.test_source_root = os.path.dirname(__file__)
config.test_exec_root = lit_config.params["out"]
config.available_features.update(["cuda"])
config.substitutions.append(("%python", sys.executable))
config.substitutions.append(
    ("%record", os.path.join(os.path.dirname(__file__), "..", "serial", "record.py")))
config.substitutions.append(("%log", lit_config.params["out"]))

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))
import mdir_lit

mdir_lit.serialize_gpu_tests(config, lit_config)
if lit_config.params.get("plain"):
    config.test_format = lit.formats.ShTest()
