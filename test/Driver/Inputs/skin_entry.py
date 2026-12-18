"""Writes an entry of the cache of the skins (D401) in the choice
cache (D[choice-planner-record]) for the key that `mdir check --json`
reports, whole or with one defect, for the tests of the reader.

Usage: skin_entry.py CHECK_JSON COMPILE_CACHE_DIR CASE
The entry goes to COMPILE_CACHE_DIR/choices/, under the name that
`mdir check --json` gives. CASE is `whole`, the name of a defect (see
DEFECTS), or one of NOT_REGULAR: the whole entry is then written beside
`choices/` and the place of the entry holds a symbolic link to it, a FIFO,
or a directory, none of which is an entry.
"""
import json
import os
import shutil
import sys

check, directory, case = sys.argv[1:4]
skins = json.load(open(check))["run"]["skins"]
key, name = skins["cache_key"], skins["cache_entry_name"]
assert key and key.startswith("mdir choices 1\ndimension skins 3\n"), key


def candidate(outer, inner):
    return {"pairlist_distance_angstrom": outer, "pruned_distance_angstrom": inner,
            "predicted_relative": 1.0, "compile_seconds": 10.0, "run_seconds": 3.0,
            "microseconds_per_step": 100.0, "relative_error": 0.01,
            "steps_per_build": 30.0, "steps_per_pruning": 5.0}


value = {"pairlist_distance_angstrom": 12.0, "pruned_distance_angstrom": 9.6}
record = {
    "search": {
        "source": "measured", "reason": "the reference was the fastest",
        "searched": True, "cache": None, "cache_refused": None,
        "not_cached": None, "seconds": 40.0, "budget": 3,
        "budget_basis": {"policy": "always", "share": 0.02, "most": 7,
                         "run_seconds": 3600.0, "candidate_seconds": 13.0,
                         "compile_seconds": 10.0},
        "candidates": [candidate(12.0, 9.6), candidate(14.0, 9.5),
                       candidate(13.0, 9.6)]}}
entry = {"dimension": "skins", "format": 1, "key": key, "key_fields": {},
         "value": value, "record": record}
search = record["search"]
text = None
DEFECTS = {
    "whole": lambda: None,
    "cut": lambda: None,
    "not-object": lambda: None,
    "no-format": lambda: entry.pop("format"),
    "format-2": lambda: entry.update(format=2),
    "other-dimension": lambda: entry.update(dimension="towers_shape"),
    "no-value": lambda: entry.pop("value"),
    "no-record": lambda: entry.pop("record"),
    "other-key": lambda: entry.update(key=key + "another line\n"),
    "no-outer": lambda: value.pop("pairlist_distance_angstrom"),
    "no-reaches": lambda: value.pop("pruned_distance_angstrom"),
    "reach-zero": lambda: value.update(pairlist_distance_angstrom=0.0),
    "inner-negative": lambda: value.update(pruned_distance_angstrom=-1.0),
    "no-search": lambda: record.pop("search"),
    "no-budget": lambda: search.pop("budget"),
    "budget-2": lambda: search.update(budget=2),
    "no-candidates": lambda: search.pop("candidates"),
    "empty-candidates": lambda: search.update(candidates=[]),
    "over-budget": lambda: search["candidates"].append(candidate(15.0, 9.6)),
    "no-reason": lambda: search.pop("reason"),
    "no-seconds": lambda: search.pop("seconds"),
    "candidate-not-object": lambda: search["candidates"].__setitem__(1, 13.5),
    "candidate-no-reach": lambda: search["candidates"][1].pop("pairlist_distance_angstrom"),
    "not-chosen": lambda: value.update(pruned_distance_angstrom=9.7),
    "no-basis": lambda: search.pop("budget_basis"),
    "basis-no-policy": lambda: search["budget_basis"].pop("policy"),
    "basis-no-share": lambda: search["budget_basis"].pop("share"),
    "candidate-no-pruned": lambda: search["candidates"][1].pop("pruned_distance_angstrom"),
    "candidate-pruned-text": lambda: search["candidates"][1].update(pruned_distance_angstrom="9.5"),
    "candidate-no-predicted": lambda: search["candidates"][1].pop("predicted_relative"),
    "candidate-no-compile": lambda: search["candidates"][1].pop("compile_seconds"),
    "candidate-no-run": lambda: search["candidates"][1].pop("run_seconds"),
    # One list: a candidate's pruned reach of null is 0, which the chosen
    # pruned reach of 0 matches.
    "one-list": lambda: (value.update(pruned_distance_angstrom=0.0),
                         search["candidates"][0].update(pruned_distance_angstrom=None)),
}
NOT_REGULAR = ("symlink", "fifo", "directory")
if case not in NOT_REGULAR:
    DEFECTS[case]()
text = json.dumps(entry, indent=2)
if case == "cut":
    text = text[:len(text) // 2]
elif case == "not-object":
    text = json.dumps([entry])
choices = os.path.join(directory, "choices")
os.makedirs(choices, exist_ok=True)
path = os.path.join(choices, name)
# The place of the entry is emptied first: a write through a link that an
# earlier case left would change its target, not the entry.
if os.path.isdir(path) and not os.path.islink(path):
    shutil.rmtree(path)
elif os.path.lexists(path):
    os.remove(path)
if case == "symlink":
    target = os.path.join(directory, "linked-entry.json")
    with open(target, "w") as f:
        f.write(text)
    os.symlink(target, path)
elif case == "fifo":
    os.mkfifo(path)
elif case == "directory":
    os.makedirs(path)
else:
    with open(path, "w") as f:
        f.write(text)
