"""Write the decks of coupling-intervals-gpu.test: the dipeptide of
step-graph.toml.in under C-rescale with the intervals of #1075, thermostat
50, barostat 20, removal of the motion of the center of mass `com`
(D[independent-coupling-intervals]).

usage: coupling_intervals_decks.py <inputs> <out> <name> <step_graph> <com> [work] [barostat] [energy]
"""
import sys
from pathlib import Path

inputs, out, name, mode, com = sys.argv[1:6]
work = sys.argv[6] if len(sys.argv) > 6 else "EXACT"
barostat = sys.argv[7] if len(sys.argv) > 7 else "20"
energy = sys.argv[8] if len(sys.argv) > 8 else "10"
template = Path(__file__).with_name("step-graph.toml.in").read_text()
deck = template.format(inputs=Path(inputs) / "dipeptide", mode=mode, steps=200, period=10)
deck = deck.replace('checkpoint = "state.h5"\ncheckpoint_interval = 10\n', "")
deck = deck.replace("interval = 10\n\n[constraints]", "interval = 50\n\n[constraints]")
deck = deck.replace("steps = 200", f"steps = 200\ncenter_of_mass_interval = {com}")
deck = deck.replace("energy_interval = 10", f"energy_interval = {energy}")
deck = deck.replace('ensemble    = "NVT"', 'ensemble    = "NPT"\npressure    = 1.0')
deck += (f'\n[barostat]\nmethod = "C-RESCALE"\ntime_constant = 2.0\n'
         f'interval = {barostat}\nwork = "{work}"\n')
directory = Path(out) / name
directory.mkdir(parents=True, exist_ok=True)
(directory / "control.toml").write_text(deck)
