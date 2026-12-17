"""Checks the record of the automatic choices in the start event of a
manifest (D[choice-planner-record]): every entry holds a source among the
five, and the entries named on the command line have the value and source
given there.

Usage: check_choices_record.py MANIFEST NAME=VALUE:SOURCE...
VALUE is compared with the record's value as JSON text when it parses as
JSON, else as a string; `-` skips the value.
"""
import json
import sys

SOURCES = {"given", "rule", "model", "cached", "measured"}

start = None
for line in open(sys.argv[1]):
    event = json.loads(line)
    if event.get("event") == "start":
        start = event
choices = start["resolved_choices"]
for name, record in choices.items():
    assert record.get("source") in SOURCES, (name, record)
    assert isinstance(record.get("reason", ""), str), (name, record)
for spec in sys.argv[2:]:
    name, rest = spec.split("=", 1)
    value, source = rest.rsplit(":", 1)
    path = name.split(".")
    record = choices[path[0]]
    for part in path[1:]:
        record = record["parts"][part]
    assert record["source"] == source, (name, record["source"], source, record)
    if value != "-":
        try:
            expected = json.loads(value)
        except json.JSONDecodeError:
            expected = value
        assert record["value"] == expected, (name, record["value"], expected)
print("choices: ok,", len(choices), "entries")
