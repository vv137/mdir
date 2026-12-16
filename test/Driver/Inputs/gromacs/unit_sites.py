"""Writes sites.top and sites.gro for the order of the units (D[unit-order]):
propane whose first atom is a hydrogen, H11, before its carbon C1, with its
other hydrogens after all three carbons, and a virtual site M1 placed from
H11, C1, and H12, so that the site's first atom is a hydrogen of a group of
SHAKE; and a water of four sites whose extra point MW comes before its
oxygen. The units of propane (C1 with H11, H12, H13, and M1; C2 and C3 with
their hydrogens) are then not contiguous, the first member of the unit of C1
is not its anchor, and the anchor of the site is reached through a
hydrogen. The molecules stand on a lattice in a periodic box.

Usage: python3 unit_sites.py DIRECTORY [PROPANES WATERS EDGE SIDE]

The script prints the particles that the order of the units moves.
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import generate  # noqa: E402
import scrambled  # noqa: E402

PROPANES, WATERS, EDGE, SIDE = 40, 60, 3.0, 5
# The atoms of propane in the order of system.top (1 to 11) by their new
# numbers: H11 C1 C2 C3, then H12 H13 H21 H22 H31 H32 H33; the site is 12.
ORDER = [2, 1, 5, 8, 3, 4, 6, 7, 9, 10, 11]
NEW = {old: new for new, old in enumerate(ORDER, start=1)}
# The site from H11 (i), C1 (j), and H12 (k): (1 - a - b) x_i + a x_j + b x_k.
A, B = 0.5, 0.25
# The water of four sites: the extra point as TIP4P-Ew places it,
# (1 - 2c) x_O + c x_H1 + c x_H2.
C = 0.106676721


def propane_top(text):
    """The moleculetype of propane from system.top with its atoms renumbered,
    the charge of C1 shared with the site, and the site with its exclusions."""
    start = text.index("[ moleculetype ]")
    end = text.index('#include "water.itp"')
    section, out, atoms = None, [], []
    for line in text[start:end].splitlines():
        stripped = line.strip()
        if stripped.startswith("["):
            if atoms:
                out += [a for _, a in sorted(atoms)]
                out.append("  12  MW    1      PRO  M1    1      0.040  0.0")
                atoms = []
            section = stripped.strip("[] ")
            out.append(line)
            continue
        fields = line.split()
        if not fields or stripped.startswith(";") or section == "moleculetype":
            out.append(line)
            continue
        if section == "atoms":
            new = NEW[int(fields[0])]
            charge = "-0.160" if fields[4] == "C1" else fields[6]
            atoms.append((new, "  %2d   %s    1      PRO  %-4s  1     %s" %
                          (new, fields[1], fields[4], charge)))
            continue
        out.append("  " + " ".join(str(NEW[int(f)]) for f in fields))
    out.append("")
    out.append("[ virtual_sites3 ]")
    out.append("  12  %d %d %d  1  %.6f  %.6f" % (NEW[2], NEW[1], NEW[3], A, B))
    out.append("")
    out.append("[ exclusions ]")
    out.append("  12 " + " ".join(str(k) for k in range(1, 12)))
    return "\n".join(out) + "\n"


WATER = """
[ moleculetype ]
; name  nrexcl
  TIP   2

[ atoms ]
  1  MW  1  TIP  MW   1  -1.04844   0.00000
  2  OW  1  TIP  OW   1   0.0      15.99940
  3  HW  1  TIP  HW1  1   0.52422   1.00800
  4  HW  1  TIP  HW2  1   0.52422   1.00800

[ bonds ]
  2  3  1  0.09572  502416.0
  2  4  1  0.09572  502416.0

[ angles ]
  3  2  4  1  104.52  628.02

[ virtual_sites3 ]
  1  2  3  4  1  %.9f  %.9f

[ exclusions ]
  1  2  3  4
  2  3  4
  3  4
""" % (C, C)


def combine(points, weights):
    return [sum(w * p[k] for w, p in zip(weights, points)) for k in range(3)]


def propane():
    _, members = scrambled.propane()
    position = dict(members)
    site = combine([position["H11"], position["C1"], position["H12"]],
                   [1.0 - A - B, A, B])
    names = ["H11", "C1", "C2", "C3", "H12", "H13", "H21", "H22", "H31",
             "H32", "H33"]
    return "PRO", [(n, position[n]) for n in names] + [("M1", site)]


def water():
    _, members = generate.water()
    o, h1, h2 = (p for _, p in members)
    return "TIP", [("MW", combine([o, h1, h2], [1.0 - 2.0 * C, C, C])),
                   ("OW", o), ("HW1", h1), ("HW2", h2)]


def moved(propanes, waters):
    """The particles that the order of the units moves: each unit at the
    place of its first member, its members in their order."""
    order = []
    for m in range(propanes):
        base = 12 * m
        # Units by their first members: {H11, C1, H12, H13, M1} at 0,
        # {C2, H21, H22} at 2, {C3, H31, H32, H33} at 3.
        order += [base + k for k in (0, 1, 4, 5, 11, 2, 6, 7, 3, 8, 9, 10)]
    order += range(12 * propanes, 12 * propanes + 4 * waters)
    return sum(1 for k, p in enumerate(order) if k != p)


def main():
    global PROPANES, WATERS, EDGE, SIDE
    directory = sys.argv[1]
    if len(sys.argv) > 2:
        PROPANES, WATERS = int(sys.argv[2]), int(sys.argv[3])
        EDGE, SIDE = float(sys.argv[4]), int(sys.argv[5])
    print("particles moved %d" % moved(PROPANES, WATERS))
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "system.top")) as file:
        text = file.read()
    top = ("; Propane with a site placed from a hydrogen, and water of four "
           "sites (unit_sites.py)\n\n#include \"forcefield.itp\"\n\n" +
           propane_top(text) + WATER +
           "\n[ system ]\nUnits with sites\n\n[ molecules ]\nPRO  %d\nTIP  %d\n"
           % (PROPANES, WATERS))
    with open(os.path.join(directory, "sites.top"), "w") as file:
        file.write(top)
    molecules = ([propane() for _ in range(PROPANES)] +
                 [water() for _ in range(WATERS)])
    spacing = EDGE / SIDE
    lines, atom = [], 0
    for index, (residue, members) in enumerate(molecules):
        cell = [index % SIDE, (index // SIDE) % SIDE, index // (SIDE * SIDE)]
        centre = [(c + 0.5) * spacing for c in cell]
        matrix = generate.rotation()
        for name, point in members:
            atom += 1
            x = [centre[k] + v for k, v in enumerate(generate.turn(matrix, point))]
            lines.append("%5d%-5s%5s%5d%12.6f%12.6f%12.6f" % (
                index + 1, residue, name, atom, x[0], x[1], x[2]))
    with open(os.path.join(directory, "sites.gro"), "w") as out:
        out.write("Propane with a site, and water of four sites\n%5d\n" % atom)
        out.write("\n".join(lines) + "\n")
        out.write("%10.5f%10.5f%10.5f\n" % (EDGE, EDGE, EDGE))


if __name__ == "__main__":
    main()
