"""Check pinned, cached, and AUTO TOWERS split records."""

import json
import math
import os
from pathlib import Path
import subprocess
import sys

mdir, example, work = sys.argv[1:]
work = Path(work).resolve()
example = Path(example).resolve()
template = (example / "argon.toml").read_text()
template = template.replace('"argon.pdb"', json.dumps(str(example / "argon.pdb")))
template = template.replace('"CPU"', '"GPU"').replace('"DOUBLE"', '"MIXED"')
template = template.replace("= 2000", "= 100")
template = template.replace("[execution]", '[execution]\nneighbor_structure = "TOWERS"')
environment = {**os.environ, "MDIR_COMPILE_CACHE_DIR": str(work / "cache"),
               "MDIR_COMPILE_CACHE": "on"}
pins = "threads=128, blocks_per_sm=1, panel=32, stripe=32, split=1"


def run(height=None, text=template, pack=None, threads=None, cache_name="cache"):
    control = work / "run.toml"
    settings = pins + f', cell_height="{height}"' if height else pins.replace(", split=1", "")
    if pack:
        settings += f', pack="{pack}"'
    control.write_text(text.replace("[output]", '[output]\nmanifest = "run.jsonl"') +
                       f'\ntowers_shape = {{{settings}}}\n')
    env = {**environment, "MDIR_COMPILE_CACHE_DIR": str(work / cache_name)}
    if threads is not None:
        env["MDIR_COMPILE_THREADS"] = str(threads)
    output = subprocess.check_output(
        [mdir, "run", str(control)], cwd=work, env=env,
        stderr=subprocess.STDOUT, text=True,
    )
    prefix = "MDIR: TOWERS launch shape "
    line = next(line for line in output.splitlines() if prefix in line)
    record = json.loads(line.split(prefix, 1)[1])
    manifest = next(json.loads(line) for line in (work / "run.jsonl").read_text().splitlines()
                    if json.loads(line)["event"] == "start")
    assert manifest["effective"]["towers_shape"] == record
    # The log line gives the status of the choice cache alone
    # (D[choice-planner-record]); the entry, a path of this machine, and the
    # reasons are in resolved_choices.towers_shape.cache.
    cache = manifest["resolved_choices"]["towers_shape"]["cache"]
    assert record["cache"] == cache["status"], (record, cache)
    assert str(work) not in line and "choices/" not in line, line
    assert not {"cache_entry", "cache_refused", "cache_off"} & set(record), record
    if cache["status"] in ("hit", "stored"):
        assert os.path.samefile(os.path.dirname(cache["entry"]),
                                work / cache_name / "choices"), cache
    assert record["population_source"] == "device spans"
    assert 0 < record["mean_population"] <= record["maximum_population"]
    expected = pack or ("WIDE" if record["maximum_population"] > 128 else "COMPACT")
    assert record["effective"]["pack"] == expected
    # The cell capacity covers two square roots of the mean population of the
    # occupied cells above that mean, and at least the largest starting
    # population (D461).
    start, mean = record["start_maximum_population"], record["start_mean_population"]
    capacity = record["cell_capacity"]
    assert start == record["maximum_population"] and 0 < mean <= start, record
    cover = max(32, start, math.ceil(mean + 2 * math.sqrt(mean)))
    assert capacity == (cover + 7) // 8 * 8, record
    return record


for height in ["HALF", "FULL"]:
    first = run(height)
    assert first["selection"] == "setup trial" and first["timed_candidates"] == 2, first
    assert first["cache"] == "stored", first
    finalists = first["finalists"]
    assert len(finalists) == 2 and all(x["median_us"] > 0 for x in finalists), first
    assert first["effective"] == min(finalists, key=lambda x: x["median_us"])["shape"]
    assert {x["shape"]["records"] for x in finalists} == {16, 32}
    assert all(x["shape"]["cell_height"] == height for x in finalists)
    for cell in first["cells"]:
        for row, key in [(cell, "median_us"), *((c, "initial_us") for c in cell["candidates"]),
                         *((c, "median_us") for c in finalists)]:
            assert row["pair_us"] > 0 and row["rebuild_us"] > 0
            assert row[key] == row["pair_us"] + row["rebuild_us"]
            assert isinstance(row["stripe_retries"], int) and row["stripe_retries"] >= 0
            if row["shape"]["records"] == 32:
                assert row["stripe_retries"] == 0
    second = run(height)
    assert second["cells"] == first["cells"]
    assert second["selection"] == "grid cache" and second["effective"] == first["effective"]
    assert second["cache"] == "hit", second
    src = second["cache_source"]
    assert isinstance(src["device_name"], str) and src["device_name"], src
    assert len(src["device_uuid_hex"]) == 32, src
    assert src["driver_version"] > 0, src
    assert src["same_device"] is True and src["same_box"] is True, src
    assert len(src["box_nm"]) == 3 and len(src["tilt_nm"]) == 3, src

# A small box change that preserves the grid, cell capacity, and candidates
# hits the grid cache with same_box=False while recording the source box; a
# larger box that changes the grid still misses (D474).
first_full = run("FULL", cache_name="cache-box")
assert first_full["selection"] == "setup trial", first_full
# The entry is in the choice cache (D[choice-planner-record]).
assert not list((work / "cache-box" / "gpu").glob("*.shape"))
shape_files = list((work / "cache-box" / "choices").glob("*.json"))
assert len(shape_files) == 1, shape_files
shape_entry = json.loads(shape_files[0].read_text())
assert shape_entry["dimension"] == "towers_shape", shape_entry["dimension"]
key_text = shape_entry["key"]
assert "towers-moving-split-timing-v4" in key_text
assert shape_entry["key_fields"]["grid"] == first_full["grid_bins"], shape_entry
assert shape_entry["value"]["winner_index"] >= 0
same_grid_box = run(
    "FULL",
    template.replace("34.7786, 34.7786, 34.7786", "34.9, 34.9, 34.9"),
    cache_name="cache-box",
)
assert same_grid_box["grid_bins"] == first_full["grid_bins"], same_grid_box
assert same_grid_box["launch_candidates"] == first_full["launch_candidates"]
assert same_grid_box["selection"] == "grid cache", same_grid_box
assert same_grid_box["effective"] == first_full["effective"]
src_box = same_grid_box["cache_source"]
assert src_box["same_device"] is True and src_box["same_box"] is False, src_box
assert abs(src_box["box_nm"][0] - 3.47786) < 1e-5, src_box
assert src_box["device_name"] in key_text
assert src_box["device_uuid_hex"] not in key_text
different_steps = run(
    "FULL",
    template.replace("= 100", "= 200"),
    cache_name="cache-box",
)
assert different_steps["selection"] == "grid cache", different_steps
assert different_steps["cache_source"]["same_box"] is True, different_steps
# A refused entry (D[choice-planner-record]): the trial runs as without
# one, stores a whole entry again, and the record says both: `stored`, with
# the reason of the refusal.
for defect, reason in [("winner", "its winner is not among the candidates"),
                       ("cells", "it lacks the timed cells")]:
    entry = json.loads(shape_files[0].read_text())
    if defect == "winner":
        entry["value"]["winner_index"] = 999
    else:
        del entry["value"]["cells"]
    shape_files[0].write_text(json.dumps(entry))
    refused = run("FULL", cache_name="cache-box")
    assert refused["selection"] == "setup trial", refused
    assert refused["cache"] == "stored", refused
    stored = json.loads(shape_files[0].read_text())
    assert 0 <= stored["value"]["winner_index"] < 999 and "cells" in stored["value"], stored
    manifest = next(json.loads(line) for line in (work / "run.jsonl").read_text().splitlines()
                    if json.loads(line)["event"] == "start")
    cache = manifest["resolved_choices"]["towers_shape"]["cache"]
    assert cache["status"] == "stored" and cache["refused"] == reason, cache
    assert os.path.samefile(cache["entry"], shape_files[0]), (cache, shape_files[0])
changed_grid_box = run(
    "FULL",
    template.replace("34.7786, 34.7786, 34.7786", "48.0, 34.7786, 34.7786"),
    cache_name="cache-box",
)
assert changed_grid_box["grid_bins"] != first_full["grid_bins"], changed_grid_box
assert changed_grid_box["selection"] == "setup trial", changed_grid_box

auto = run()
cells = auto["cells"]
assert {(c["shape"]["cell_height"], c["shape"]["split"]) for c in cells} == {
    ("FULL", split) for split in (1, 2)
}
ranked = sorted(cells, key=lambda cell: cell["median_us"])
assert auto["winner"] == auto["effective"] == ranked[0]["shape"]
assert ranked[1]["median_us"] - ranked[0]["median_us"] == auto["margin_us"]
assert isinstance(auto["below_noise"], bool) and auto["trial_cost_ms"] > 0

pressure = template.replace('"NVE"', '"NPT"').replace("[execution]", """
[thermostat]
method = "V-RESCALE"
time_constant = 1.0
[barostat]
method = "C-RESCALE"
time_constant = 2.0
[execution]
""")
pressure_record = run("FULL", pressure, pack="WIDE")
assert pressure_record["force_kernel"] == "towers_force"
assert pressure_record["cells"][0]["median_us"] > 0

pressure_every = pressure.replace(
    "time_constant = 1.0", "time_constant = 1.0\ninterval = 2"
).replace("time_constant = 2.0", "time_constant = 2.0\ninterval = 2")
pressure_every_record = run("FULL", pressure_every, pack="WIDE")
assert pressure_every_record["force_kernel"] == "towers_force_virial"
assert pressure_every_record["cells"][0]["median_us"] > 0

# Parallel candidate compilation preserves candidates, register check, and
# stripe-retry counts across MDIR_COMPILE_THREADS (D471).
single_thread = run("FULL", threads=1, cache_name="cache-t1")
multi_thread = run("FULL", threads=4, cache_name="cache-t4")
assert single_thread["launch_candidates"] == multi_thread["launch_candidates"]
assert single_thread["register_check"] == multi_thread["register_check"]
retries_t1 = {c["shape"]["records"]: c["stripe_retries"]
              for cell in single_thread["cells"] for c in cell["candidates"]}
retries_t4 = {c["shape"]["records"]: c["stripe_retries"]
              for cell in multi_thread["cells"] for c in cell["candidates"]}
assert retries_t1 == retries_t4, (retries_t1, retries_t4)
