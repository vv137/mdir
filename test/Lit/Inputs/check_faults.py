"""Checks the intervals that the tests of Inputs/faults recorded: a test
that declares DEVICE-FAULTS ran while no other test that needs CUDA ran,
and the other tests that need CUDA shared the device."""
import itertools
import pathlib
import sys

intervals = {}
for path in pathlib.Path(sys.argv[1]).glob("*.interval"):
    start, end = map(float, path.read_text().split())
    intervals[path.stem] = (start, end)
gpu = {k: v for k, v in intervals.items() if k.startswith("gpu-")}
faults = {k: v for k, v in intervals.items() if k.startswith("fault-")}
assert len(gpu) == 4 and len(faults) == 2, sorted(intervals)


def overlap(a, b):
    return a[0] < b[1] and b[0] < a[1]


shared = [(f, o) for f, a in faults.items()
          for o, b in {**gpu, **faults}.items() if o != f and overlap(a, b)]
if shared:
    print("a faulting test shared the device: " +
          ", ".join(sorted(f"{f} with {o}" for f, o in shared if f < o or
                           not o.startswith("fault-"))))
    sys.exit(1)
assert any(overlap(a, b) for a, b in itertools.combinations(gpu.values(), 2)), \
    f"the other GPU tests never shared the device: {gpu}"
print("each faulting test had the device alone, the others shared it")
