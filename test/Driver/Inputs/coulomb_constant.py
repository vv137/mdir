"""Checks that [energy] coulomb_constant scales every electrostatic term, and
no other, by the ratio of the constants (D[coulomb-constant]).

Usage: coulomb_constant.py DIR TOLERANCE [NAME...]

DIR holds, for each run, <name>.log (the terms and the diagonal of the
virial at the start, as `mdir run` prints them) and <name>.forces (the
output of `mdir checkpoint --print=forces` of its checkpoint after one step
of 1e-6 ps, so that the positions of the runs agree far below what the
check resolves). The runs are `mdir`, without the key (f0, MDIR's
constant), `double`, with the number 2 f0, and the presets of NAME (default
CHARMM and AMBER), each in the file of its name in lower case.

The electrostatic part of each quantity follows from the first two runs,
E_el = E(2 f0) - E(f0), and every preset must then give
E(f) = E(f0) + (f/f0 - 1) E_el: each term of the log whose name begins
with "Coulomb" equals r E(f0) with r = f/f0, the others are unchanged, and
the forces and the virial follow the same line. TOLERANCE bounds each
difference relative to the largest magnitude of its quantity (the forces:
of the force components of the run), and the printed six decimals of the
log in addition.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..",
                                "scripts"))
import mdir_physical_constants as constants  # noqa: E402

F0 = constants.COULOMB_CONTROL
PRESETS = {"CHARMM": 332.0716, "AMBER": 18.2223 * 18.2223}
PRINTED = 0.5e-6 * 4  # the rounding of up to four printed values


def read_log(path):
    terms, virial = {}, None
    lines = open(path).read().splitlines()
    for k, line in enumerate(lines):
        if line.startswith("MDIR: the diagonal of the virial"):
            virial = [float(x) for x in lines[k + 1].split()[1:]]
            break
        if line.startswith("MDIR:   ") and "total" not in line:
            name, value = line[len("MDIR:   "):].rsplit(None, 1)
            terms.setdefault(name.strip(), float(value))
    return terms, virial


def read_forces(path):
    forces = []
    for line in open(path):
        forces.extend(float(x) for x in line.split()[2:5])
    return forces


def main():
    directory, tolerance = sys.argv[1], float(sys.argv[2])
    names = sys.argv[3:] or ["CHARMM", "AMBER"]
    runs = {}
    for name in ["mdir", "double"] + [n.lower() for n in names]:
        base = os.path.join(directory, name)
        terms, virial = read_log(base + ".log")
        runs[name] = (terms, virial, read_forces(base + ".forces"))
    t0, v0, f0 = runs["mdir"]
    t2, v2, f2 = runs["double"]
    # The number 2 f0 of the control file, as the run reads it.
    r2 = float(repr(2 * F0)) / F0
    failed = False
    for preset in names:
        r = PRESETS[preset] / F0
        terms, virial, forces = runs[preset.lower()]
        for name, value in t0.items():
            if name.startswith("Coulomb"):
                expected = r * value
                bound = tolerance * abs(value) + PRINTED
            else:
                expected = value
                bound = tolerance * abs(value) + PRINTED
            difference = terms[name] - expected
            factor = f"r = {r:.10f}" if name.startswith("Coulomb") else "1"
            print(f"{preset} term {name}: {terms[name]:.6f}, expected "
                  f"{expected:.6f} ({factor}), measured ratio "
                  f"{terms[name] / value if value else 0:.10f}, "
                  f"difference {difference:.2e}")
            if abs(difference) > bound:
                print(f"  exceeds {bound:.2e}")
                failed = True

        def linear(label, a0, a2, a, scale):
            largest = 0.0
            for x0, x2, x in zip(a0, a2, a):
                electrostatic = (x2 - x0) / (r2 - 1.0)
                largest = max(largest, abs(x - (x0 + (r - 1.0) * electrostatic)))
            bound = tolerance * scale
            print(f"{preset} {label}: largest difference from the line "
                  f"{largest:.2e}, bound {bound:.2e}, "
                  f"{'ok' if largest <= bound else 'FAILED'}")
            return largest <= bound

        failed |= not linear("virial", v0, v2, virial,
                             max(abs(x) for x in v0 + v2) + PRINTED / tolerance)
        failed |= not linear("forces", f0, f2, forces,
                             max(abs(x) for x in f0 + f2))
        print(f"{preset}: {'FAILED' if failed else 'ok'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
