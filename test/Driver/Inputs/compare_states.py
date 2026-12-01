"""Compares the forces, positions, and velocities of two checkpoints, as
`mdir checkpoint --print=...` prints them, relative to the largest
magnitude of each field (D[coulomb-constant]).

Usage: compare_states.py PREFIX_A PREFIX_B TOLERANCE

PREFIX.forces, PREFIX.positions, and PREFIX.velocities hold the printed
fields. Prints one line for each field and "states: ok" or
"states: FAILED".
"""
import sys


def read(path):
    values = []
    for line in open(path):
        values.extend(float(x) for x in line.split()[2:5])
    return values


def main():
    a, b, tolerance = sys.argv[1], sys.argv[2], float(sys.argv[3])
    ok = True
    for field in ("forces", "positions", "velocities"):
        x, y = read(f"{a}.{field}"), read(f"{b}.{field}")
        scale = max(abs(v) for v in x)
        worst = max(abs(p - q) for p, q in zip(x, y)) / scale
        print(f"{field}: largest difference / largest magnitude {worst:.1e}, "
              f"bound {tolerance:.0e}")
        ok &= len(x) == len(y) and worst <= tolerance
    print(f"states: {'ok' if ok else 'FAILED'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
