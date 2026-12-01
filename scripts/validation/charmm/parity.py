#!/usr/bin/env python3
"""The parity gate against CHARMM 51b1 (D[charmm-parity-gate], #1047).

    parity.py generate TOPPAR DIR
    parity.py check MDIR TOPPAR DIR PATH... [--negative]

`generate` writes two systems into DIR from the files of CHARMM36m in
TOPPAR (top_all36_prot.rtf, toppar_water_ions.str) and from
trpcage-peptide.txt beside this script; nothing of CHARMM is in the
repository:

  trpcage   Trp-cage (NLYIQWLKDGGPSSGRPPPS), its coordinates from
            trpcage-peptide.txt, with TIP3 waters on a lattice of
            25 x 13 x 13 sites in a cell of 76 x 40 x 40 Å, the sites
            near the peptide left empty, and 6 Na+ and 7 Cl- on lattice
            sites (12,248 particles, neutral).
  hexwater  TIP3 waters on a lattice of 13 x 13 x 13 sites of a hexagonal cell
            of CHARMM, a = b = 42 Å, c = 40 Å, γ = 120°, in its symmetric
            frame (the rows of G^(1/2) for the metric G), 6,591 particles.

The PSF is made from the residues and patches of the RTF as CHARMM's
`generate ... setup` makes it (first NTER, last CTER; angles
and dihedrals of the peptide from the bonds, `AUTO ANGLES DIHE`; the
waters and ions without), and the waters take one of the 24 rotations of
the cube, so that the files are the same text on every machine: no
random numbers and no function of the mathematical library.

`check` generates the inputs, runs `mdir run` on each PATH and compares
each term with the values of CHARMM 51b1 stored in parity-reference.json
(`run.py --phases gate` writes them). A PATH is
SYSTEM:TARGET:PRECISION:STRUCTURE[:VARIANT], for example
trpcage:gpu:mixed:towers or hexwater:cpu:double:matrix:prolate. The
variants, joined by +: `terms` (term_streams = "TERMS"), `prolate` (the
prolate split, continuity 0, its defaults), and `full` (TOWERS with
towers_shape = { cell_height = "FULL" }; AUTO takes HALF for both
inputs). `--negative` runs without
coulomb_constant = "CHARMM" and expects every path to fail.
"""
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EPS32 = 2.0 ** -23           # the machine epsilon of f32

SEQUENCE = ("ASN LEU TYR ILE GLN TRP LEU LYS ASP GLY GLY PRO SER SER GLY ARG "
            "PRO PRO PRO SER").split()
TRPCAGE_CELL = (76.0, 40.0, 40.0)
TRPCAGE_SITES = (25, 13, 13)
TRPCAGE_GRID = (80, 40, 40)
SODIUM, CHLORIDE = 6, 7
# The hexagonal cell of the phase hexagonal of run.py (M1).
HEXAGONAL = (36.0, 36.0, 38.0, 90.0, 90.0, 120.0)
HEXAGONAL_GRID = (36, 36, 40)
# The hexagonal cell of the gate: its perpendicular heights, 36.37, 36.37,
# and 40 Å, are at least three cutoffs, which TOWERS takes (D428); those of
# M1's cell, 31.18 Å, are not.
HEXWATER = (42.0, 42.0, 40.0, 90.0, 90.0, 120.0)
HEXWATER_COSINES = (0.0, 0.0, -0.5)    # of the angles above, as literals
HEXWATER_SITES = (13, 13, 13)
HEXWATER_GRID = (48, 48, 40)
KAPPA, ORDER, CUTOFF, SWITCH = 0.34, 6, 12.0, 10.0

# A water away from the minimum of its bonds and angle, so that they count:
# O-H 1.0 and 0.9425 Å, H-O-H 103.3° (TIP3P's are 0.9572 Å and 104.52°).
WATER = ((0.0, 0.0, 0.0), (0.8, 0.6, 0.0), (-0.72, 0.6, 0.1))


# --------------------------------------------------------------------------
# The RTF
# --------------------------------------------------------------------------

def read_rtf(paths):
    """The masses and the residues and patches of RTF files and of the
    `read rtf` blocks of stream files."""
    masses, residues = {}, {}
    for path in paths:
        current, in_rtf = None, not str(path).endswith(".str")
        for raw in open(path):
            line = raw.split("!")[0].strip()
            if not line:
                continue
            words = line.split()
            key = words[0].upper()
            if str(path).endswith(".str"):
                if key == "READ" and len(words) > 1 and words[1].upper() == "RTF":
                    in_rtf = True
                    continue
                if key == "READ":
                    in_rtf = False
                    continue
            if not in_rtf:
                continue
            if key == "END":
                current = None
                continue
            if key == "MASS":
                masses[words[2]] = float(words[3])
            elif key in ("RESI", "PRES"):
                current = {"atoms": [], "delete": [], "bonds": [],
                           "angles": [], "impropers": [], "cmap": [],
                           "auto": "NOANG" not in (w.upper() for w in words)}
                residues[words[1].upper()] = current
            elif current is None:
                continue
            elif key == "ATOM":
                current["atoms"].append((words[1], words[2], float(words[3])))
            elif key == "DELETE" and words[1].upper() == "ATOM":
                current["delete"].append(words[2])
            elif key in ("BOND", "DOUBLE", "TRIPLE"):
                rest = words[1:]
                current["bonds"] += [tuple(rest[k:k + 2])
                                     for k in range(0, len(rest) - 1, 2)]
            elif key in ("ANGL", "ANGLE", "THET", "THETA"):
                rest = words[1:]
                current["angles"] += [tuple(rest[k:k + 3])
                                      for k in range(0, len(rest) - 2, 3)]
            elif key in ("IMPR", "IMPH"):
                rest = words[1:]
                current["impropers"] += [tuple(rest[k:k + 4])
                                         for k in range(0, len(rest) - 3, 4)]
            elif key == "CMAP":
                current["cmap"].append(tuple(words[1:9]))
    return masses, residues


class Topology:
    def __init__(self, masses):
        self.masses = masses
        self.atoms = []        # [segment, resid, residue, name, type, charge]
        self.bonds, self.angles, self.dihedrals = [], [], []
        self.impropers, self.cmap = [], []
        self.groups = []       # the first atom of each residue

    def segment(self, residues, sequence, segid, first=None, last=None,
                auto=True):
        """A segment as `generate SEGID setup [first F last L]`."""
        index = {}             # (residue number in the segment, name) -> atom
        names = []             # per residue: the atoms, in order
        start = len(self.atoms)
        for number, name in enumerate(sequence, 1):
            rtf = residues[name]
            atoms = [list(a) for a in rtf["atoms"]]
            patches = []
            if number == 1 and first:
                patches.append(residues[first])
            if number == len(sequence) and last:
                patches.append(residues[last])
            terms = {k: list(rtf[k]) for k in ("bonds", "angles", "impropers",
                                               "cmap")}
            for patch in patches:
                for dead in patch["delete"]:
                    atoms = [a for a in atoms if a[0] != dead]
                    for k in terms:
                        terms[k] = [t for t in terms[k] if dead not in t]
                for patom in patch["atoms"]:
                    for a in atoms:
                        if a[0] == patom[0]:
                            a[1], a[2] = patom[1], patom[2]
                            break
                    else:
                        # A new atom goes after the atom before it in the
                        # patch's list.
                        names_ = [p[0] for p in patch["atoms"]]
                        before = names_[names_.index(patom[0]) - 1]
                        at = next((k + 1 for k, a in enumerate(atoms)
                                   if a[0] == before), len(atoms))
                        atoms.insert(at, list(patom))
                for k in terms:
                    terms[k] += patch[k]
            names.append((name, atoms, terms))
        for number, (name, atoms, terms) in enumerate(names, 1):
            self.groups.append(len(self.atoms))
            for a in atoms:
                index[(number, a[0])] = len(self.atoms)
                self.atoms.append([segid, number, name, a[0], a[1], a[2]])

        def resolve(number, ref):
            if ref.startswith("-"):
                return index.get((number - 1, ref[1:]))
            if ref.startswith("+"):
                return index.get((number + 1, ref[1:]))
            return index.get((number, ref))

        bonds = []
        for number, (name, atoms, terms) in enumerate(names, 1):
            for kind, out in (("bonds", bonds), ("angles", self.angles),
                              ("impropers", self.impropers),
                              ("cmap", self.cmap)):
                for t in terms[kind]:
                    ids = [resolve(number, r) for r in t]
                    if None not in ids:
                        out.append(tuple(ids))
        self.bonds += bonds
        if auto:
            neighbors = {}
            for i, j in bonds:
                neighbors.setdefault(i, set()).add(j)
                neighbors.setdefault(j, set()).add(i)
            angles = set()
            for j in range(start, len(self.atoms)):
                near = sorted(neighbors.get(j, ()))
                for x in range(len(near)):
                    for y in range(x + 1, len(near)):
                        angles.add((near[x], j, near[y]))
            self.angles += sorted(angles)
            dihedrals = set()
            for j, k in bonds:
                for i in neighbors[j]:
                    for m in neighbors[k]:
                        if i != k and m != j and i != m:
                            d = (i, j, k, m)
                            dihedrals.add(min(d, d[::-1]))
            self.dihedrals += sorted(dihedrals)

    def write_psf(self, path, title):
        out = ["PSF CMAP XPLOR", "", f"{1:8d} !NTITLE", f"* {title}", "",
               f"{len(self.atoms):8d} !NATOM"]
        for i, (seg, resid, res, name, typ, charge) in enumerate(self.atoms, 1):
            out.append(f"{i:8d} {seg:<4s} {str(resid):<4s} {res:<4s} "
                       f"{name:<4s} {typ:<4s} {charge:14.6f}"
                       f"{self.masses[typ]:14.4f}{0:12d}")

        def section(title, rows, per_line):
            out.append("")
            out.append(f"{len(rows):8d} !{title}")
            flat = [i + 1 for row in rows for i in row]
            width = per_line
            for k in range(0, len(flat), width):
                out.append("".join(f"{v:8d}" for v in flat[k:k + width]))
        section("NBOND: bonds", self.bonds, 8)
        section("NTHETA: angles", self.angles, 9)
        section("NPHI: dihedrals", self.dihedrals, 8)
        section("NIMPHI: impropers", self.impropers, 8)
        out += ["", f"{0:8d} !NDON: donors", "", "",
                f"{0:8d} !NACC: acceptors", "", "", f"{0:8d} !NNB", ""]
        zeros = [0] * len(self.atoms)
        for k in range(0, len(zeros), 8):
            out.append("".join(f"{v:8d}" for v in zeros[k:k + 8]))
        out += ["", f"{len(self.groups):8d}{0:8d} !NGRP NST2"]
        flat = []
        for g in self.groups:
            flat += [g, 0, 0]
        for k in range(0, len(flat), 9):
            out.append("".join(f"{v:8d}" for v in flat[k:k + 9]))
        out += ["", f"{0:8d}{0:8d} !NUMLP NUMLPH", "",
                f"{len(self.cmap):8d} !NCRTERM: cross-terms"]
        for c in self.cmap:
            out.append("".join(f"{i + 1:8d}" for i in c))
        open(path, "w").write("\n".join(out) + "\n")

    def write_crd(self, path, xyz, title):
        out = [f"* {title}", "*", f"{len(self.atoms):10d}  EXT"]
        resno, last = 0, None
        for i, ((seg, resid, res, name, _, _), p) in enumerate(
                zip(self.atoms, xyz), 1):
            if (seg, resid) != last:
                resno, last = resno + 1, (seg, resid)
            out.append(f"{i:10d}{resno:10d}  {res:<8s}  {name:<8s}"
                       f"{p[0]:20.10f}{p[1]:20.10f}{p[2]:20.10f}  "
                       f"{seg:<8s}  {resid:<8d}{0.0:20.10f}")
        open(path, "w").write("\n".join(out) + "\n")


# --------------------------------------------------------------------------
# Coordinates
# --------------------------------------------------------------------------

def rotations():
    """The 24 rotations of the cube: signed permutation matrices of
    determinant 1, in a fixed order."""
    out = []
    for p in ((0, 1, 2), (1, 2, 0), (2, 0, 1), (0, 2, 1), (2, 1, 0), (1, 0, 2)):
        even = p in ((0, 1, 2), (1, 2, 0), (2, 0, 1))
        for signs in ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1),
                      (-1, -1, -1), (-1, 1, 1), (1, -1, 1), (1, 1, -1)):
            negative = signs.count(-1) % 2 == 1
            if even != negative:
                out.append((p, signs))
    return out


def water(site, k):
    p, signs = ROTATIONS[k % len(ROTATIONS)]
    return [[site[i] + signs[i] * atom[p[i]] for i in range(3)]
            for atom in WATER]


ROTATIONS = rotations()


def symmetric_cell(lengths, cosines):
    """The rows of G^(1/2), the cell of CHARMM in its symmetric frame, by
    the iteration of Denman and Beavers."""
    a, b, c = lengths
    ca, cb, cg = cosines
    g = [[a * a, a * b * cg, a * c * cb],
         [a * b * cg, b * b, b * c * ca],
         [a * c * cb, b * c * ca, c * c]]

    def inverse(m):
        det = (m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
               - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
               + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]))
        return [[(m[(j + 1) % 3][(i + 1) % 3] * m[(j + 2) % 3][(i + 2) % 3]
                  - m[(j + 1) % 3][(i + 2) % 3] * m[(j + 2) % 3][(i + 1) % 3])
                 / det for j in range(3)] for i in range(3)]

    y, z = g, [[float(i == j) for j in range(3)] for i in range(3)]
    for _ in range(60):
        yi, zi = inverse(y), inverse(z)
        y, z = ([[0.5 * (y[i][j] + zi[i][j]) for j in range(3)]
                 for i in range(3)],
                [[0.5 * (z[i][j] + yi[i][j]) for j in range(3)]
                 for i in range(3)])
    return y


def nearest2(x, y, cell):
    """The square of the distance of the nearest images (no square root:
    the choice of the sites must not depend on the mathematical library)."""
    d = [x[i] - y[i] for i in range(3)]
    d = [d[i] - cell[i] * round(d[i] / cell[i]) for i in range(3)]
    return d[0] * d[0] + d[1] * d[1] + d[2] * d[2]


def trpcage(toppar, out):
    masses, residues = read_rtf([f"{toppar}/top_all36_prot.rtf",
                                 f"{toppar}/toppar_water_ions.str"])
    peptide = {}
    for line in open(HERE / "trpcage-peptide.txt"):
        if line.startswith("#"):
            continue
        resid, name, x, y, z = line.split()
        peptide[(int(resid), name)] = (float(x), float(y), float(z))
    top = Topology(masses)
    top.segment(residues, SEQUENCE, "PROA", first="NTER", last="CTER")
    xyz = [peptide.pop((a[1], a[3])) for a in top.atoms]
    if peptide:
        sys.exit(f"atoms of trpcage-peptide.txt not in the PSF: {peptide}")
    cell, n = TRPCAGE_CELL, TRPCAGE_SITES
    sites = []
    for i in range(n[0]):
        for j in range(n[1]):
            for k in range(n[2]):
                s = [(i + 0.5) * cell[0] / n[0], (j + 0.5) * cell[1] / n[1],
                     (k + 0.5) * cell[2] / n[2]]
                if all(nearest2(s, p, cell) >= 9.0 for p in xyz):
                    sites.append((s, i * 7 + j * 5 + k * 3))
    # The ions on sites spread over the list, the rest waters.
    stride = len(sites) // (SODIUM + CHLORIDE)
    ion_sites = [sites[stride // 2 + m * stride][0]
                 for m in range(SODIUM + CHLORIDE)]
    waters = [s for m, s in enumerate(sites)
              if not (m >= stride // 2 and (m - stride // 2) % stride == 0
                      and (m - stride // 2) // stride < SODIUM + CHLORIDE)]
    top.segment(residues, ["TIP3"] * len(waters), "SOLV", auto=False)
    for s, k in waters:
        xyz += water(s, k)
    top.segment(residues, ["SOD"] * SODIUM, "SOD", auto=False)
    top.segment(residues, ["CLA"] * CHLORIDE, "CLA", auto=False)
    xyz += ion_sites
    top.write_psf(os.path.join(out, "trpcage.psf"),
                  "TRP-CAGE IN TIP3P ON A LATTICE (SCRIPTS/VALIDATION/CHARMM)")
    top.write_crd(os.path.join(out, "trpcage.crd"), xyz,
                  "TRP-CAGE IN TIP3P ON A LATTICE")
    return top, xyz


def hexwater(toppar, out):
    masses, residues = read_rtf([f"{toppar}/toppar_water_ions.str"])
    rows = symmetric_cell(HEXWATER[:3], HEXWATER_COSINES)
    n = HEXWATER_SITES
    xyz = []
    count = 0
    for i in range(n[0]):
        for j in range(n[1]):
            for k in range(n[2]):
                f = [(i + 0.5) / n[0] - 0.5, (j + 0.5) / n[1] - 0.5,
                     (k + 0.5) / n[2] - 0.5]
                s = [f[0] * rows[0][m] + f[1] * rows[1][m] + f[2] * rows[2][m]
                     for m in range(3)]
                xyz += water(s, i * 7 + j * 5 + k * 3)
                count += 1
    top = Topology(masses)
    top.segment(residues, ["TIP3"] * count, "WAT", auto=False)
    top.write_psf(os.path.join(out, "hexwater.psf"),
                  "TIP3P ON A LATTICE IN A HEXAGONAL CELL")
    top.write_crd(os.path.join(out, "hexwater.crd"), xyz,
                  "TIP3P ON A LATTICE IN A HEXAGONAL CELL")
    return top, xyz


def generate(toppar, out):
    os.makedirs(out, exist_ok=True)
    return {"trpcage": trpcage(toppar, out), "hexwater": hexwater(toppar, out)}


# --------------------------------------------------------------------------
# MDIR
# --------------------------------------------------------------------------

CONTROL = """[input]
format      = "CHARMM"
topology    = "{psf}"
coordinates = "{crd}"
parameters  = [{files}]

[output]
energy_interval = 0
manifest        = "{name}.jsonl"

[energy]
{constant}cutoff            = {cutoff}
switch_distance   = {switch}
lennard_jones_modifier = "POWER_FORCE_SWITCH"
dispersion_correction  = "NONE"
electrostatics    = "PME"

[pme]
{pme}
[dynamics]
integrator = "VELOCITY_VERLET"
time_step  = 0.001
steps      = 0

[ensemble]
ensemble = "NVE"

[constraints]
hydrogen_bonds = false
rigid_water    = false

[boundary]
type = "PERIODIC"
box  = [{box}]

[execution]
target    = "{target}"
precision = "{precision}"
neighbor_structure = "{structure}"
{extra}"""

# The launch that the setup trial of TOWERS chose for `trpcage` on an RTX
# 4090 (D432), valid for both inputs.
TOWERS_LAUNCH = {"threads": 512, "blocks_per_sm": 1, "stripe": 512,
                 "panel": 320, "records": 2560, "split": 2}
FILES = ("top_all36_prot.rtf", "par_all36m_prot.prm", "toppar_water_ions.str")
SYSTEMS = {
    # The inputs of the gate, from `generate`.
    "trpcage": {"box": TRPCAGE_CELL, "grid": TRPCAGE_GRID,
                "psf": "trpcage.psf", "crd": "trpcage.crd"},
    "hexwater": {"box": HEXWATER, "grid": HEXWATER_GRID,
                 "psf": "hexwater.psf", "crd": "hexwater.crd"},
    # The systems of M1, built and minimized in CHARMM by run.py (phases
    # build and hexagonal), in their directories.
    "m1-trpcage": {"box": TRPCAGE_CELL, "grid": TRPCAGE_GRID,
                   "psf": "trpcage/system.psf",
                   "crd": "trpcage/system-charmm.crd"},
    "m1-hexagonal": {"box": HEXAGONAL, "grid": HEXAGONAL_GRID,
                     "psf": "hexagonal/hexa.psf", "crd": "hexagonal/hexa.crd"},
}

# CHARMM's terms (the names of its ?-variables) and MDIR's, summed.
TERMS = {
    "bonds": (("BOND",), ("bonds",)),
    "angles": (("ANGL",), ("angles",)),
    "Urey-Bradley": (("UREY",), ("Urey-Bradley",)),
    "dihedrals": (("DIHE",), ("dihedrals",)),
    "impropers": (("IMPR",), ("harmonic impropers",)),
    "CMAP": (("CMAP",), ("CMAP",)),
    "Lennard-Jones": (("VDW", "IMNB"), ("Lennard-Jones", "Lennard-Jones 1-4")),
    # CHARMM counts the pairs three bonds apart with erfc in ELEC and their
    # erf in EWEX, MDIR the whole of 1/r in "Coulomb 1-4": only the sum of
    # the direct and excluded terms is the same quantity.
    "Coulomb direct and excluded": (("ELEC", "IMEL", "EWEX"),
                                    ("Coulomb", "Coulomb 1-4",
                                     "Coulomb excluded")),
    "Coulomb reciprocal": (("EWKS",), ("Coulomb reciprocal",)),
    "Coulomb self": (("EWSE",), ("Coulomb self",)),
    "Coulomb": (("ELEC", "IMEL", "EWEX", "EWKS", "EWSE"),
                ("Coulomb", "Coulomb 1-4", "Coulomb excluded",
                 "Coulomb reciprocal", "Coulomb self")),
}
COULOMB_PARTS = ("Coulomb direct and excluded", "Coulomb reciprocal",
                 "Coulomb self")


def has(variant, name):
    """Whether a variant (names joined by +) holds a name."""
    return name in (variant or "").split("+")


def control(name, system, toppar, target, precision, structure,
            variant=None, constant=True, pme=None, crd=None):
    s = SYSTEMS[system]
    files = ", ".join(f'"{toppar}/{f}"' for f in FILES)
    if pme is None:
        if has(variant, "prolate"):
            pme = 'kernel = "PROLATE"\n'
        else:
            pme = (f"beta  = {KAPPA}\norder = {ORDER}\n"
                   f"grid  = [{', '.join(str(v) for v in s['grid'])}]\n")
    extra = 'term_streams = "TERMS"\n' if has(variant, "terms") else ""
    if structure.lower() == "towers":
        # The launch of TOWERS pinned, so that setup times no candidates:
        # at a fixed height every launch gives the same force and energy
        # words (D457), and the trial would compile and time 38 of them.
        # The height is AUTO's unless the variant says FULL.
        pins = dict(TOWERS_LAUNCH)
        if has(variant, "full"):
            pins["cell_height"] = '"FULL"'
        extra += ("towers_shape = { " + ", ".join(
            f"{k} = {v}" for k, v in pins.items()) + " }\n")
    return CONTROL.format(
        name=name, psf=s["psf"], crd=crd or s["crd"], files=files,
        constant='coulomb_constant = "CHARMM"\n' if constant else "",
        cutoff=CUTOFF, switch=SWITCH, pme=pme,
        box=", ".join(str(v) for v in s["box"]), target=target.upper(),
        precision=precision.upper(), structure=structure.upper(), extra=extra)


def run_mdir(mdir, work, name, text):
    path = os.path.join(work, f"{name}.toml")
    open(path, "w").write(text)
    result = subprocess.run([mdir, "run", f"{name}.toml"], cwd=work,
                            capture_output=True, text=True)
    log = result.stdout + result.stderr
    open(os.path.join(work, f"{name}.log"), "w").write(log)
    if result.returncode != 0:
        raise RuntimeError(f"mdir run {name}.toml failed:\n{log[-2000:]}")
    terms = {m.group(1): m.group(2) for m in re.finditer(
        r"^MDIR:   (\S.*?)\s+(-?[0-9]+\.[0-9]+)$", log, re.M)}
    return log, terms


def quantum(value):
    """Half a unit in the ninth significant digit: CHARMM keeps some of its
    terms to nine digits (`?BOND` of the gate reads 23.7544334000) whatever
    the format it prints them in."""
    if value == 0.0:
        return 0.0
    return 0.5 * 10.0 ** (math.floor(math.log10(abs(value))) - 8)


def read_psf(path):
    """The atoms (segment, residue, name -> type, charge, mass) and the
    bonds, angles, dihedrals, impropers and cross-terms of a PSF, by the
    names of their atoms; bonds, angles, and dihedrals in either
    direction."""
    lines = open(path).read().splitlines()
    atoms, keys, out, i = {}, [], {}, 0
    sizes = {"NBOND": 2, "NTHETA": 3, "NPHI": 4, "NIMPHI": 4, "NCRTERM": 8}
    while i < len(lines):
        line = lines[i]
        i += 1
        if "!N" not in line:
            continue
        count = int(line.split()[0])
        tag = line.split("!")[1].split(":")[0].split()[0]
        if tag == "NATOM":
            for row in lines[i:i + count]:
                f = row.split()
                key = (f[1], f[2], f[4])
                keys.append(key)
                atoms[key] = (f[5], round(float(f[6]), 6),
                              round(float(f[7]), 4))
            i += count
        elif tag in sizes:
            values = []
            while len(values) < count * sizes[tag]:
                values += [int(v) for v in lines[i].split()]
                i += 1
            rows = set()
            for k in range(0, len(values), sizes[tag]):
                t = tuple(keys[j - 1] for j in values[k:k + sizes[tag]])
                if tag in ("NBOND", "NTHETA", "NPHI"):
                    t = min(t, t[::-1])
                rows.add(t)
            out[tag] = rows
    out["atoms"] = atoms
    return out


def same_psf(ours, theirs):
    """The differences of two PSFs, by section; empty if they are the
    same system."""
    a, b = read_psf(ours), read_psf(theirs)
    return [f"{k}: {len(a.get(k, ()))} against {len(b.get(k, ()))}"
            for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)]


def resolved(work, name, target, precision, structure, variant, constant):
    """The path that the manifest says ran; a mismatch is a failure, not a
    row."""
    start = next(d for d in map(json.loads, open(os.path.join(
        work, f"{name}.jsonl"))) if d.get("event") == "start")
    effective = start["effective"]
    want = {"target": target.lower(), "precision": precision.lower(),
            "neighbor structure": structure.lower(),
            "PME kernel": "PROLATE" if has(variant, "prolate") else "GAUSSIAN",
            "term streams": "TERMS" if has(variant, "terms") else "SINGLE",
            "Coulomb constant": "CHARMM" if constant else "MDIR"}
    if has(variant, "full"):
        want["TOWERS cell height"] = "FULL"
    got = {"target": str(start.get("target")).lower(),
           "precision": str(start.get("precision")).lower(),
           "neighbor structure": effective.get("neighbor_structure"),
           "PME kernel": effective.get("pme", {}).get("kernel"),
           "term streams": start["resolved_choices"]["term_streams"]["value"],
           "Coulomb constant": effective.get("coulomb_constant_source"),
           "TOWERS cell height": effective.get("towers_cell_height")}
    return [f"the {k} is {got[k]}, not {want[k]}" for k in want
            if got[k] != want[k]]


def bounds(ref, term, precision, variant):
    """The bound of a term: CHARMM's components, their printed quanta and
    MDIR's, a relative part on the sum of the absolute values of the
    components (double), and in mixed precision k eps32 times that sum and
    three times the baseline of rounding the positions to f32."""
    charmm_names, mdir_names = TERMS[term]
    scale = sum(abs(ref["charmm"][c]) for c in charmm_names)
    floor = (sum(quantum(ref["charmm"][c]) for c in charmm_names)
             + 5e-7 * len(mdir_names))
    bound = ref["relative"] * scale + floor
    if precision == "mixed":
        bound += ref["k"] * EPS32 * scale + 3.0 * ref["baseline"].get(term, 0.0)
    if has(variant, "prolate") and term == "Coulomb":
        bound += 3.0 * ref["mesh"] + ref["prolate"] * scale
    return bound


def compare(ref, terms, precision, variant):
    rows = []
    names = [t for t in TERMS if all(c in ref["charmm"] for c in TERMS[t][0])]
    if has(variant, "prolate"):
        names = [t for t in names if t not in COULOMB_PARTS]
    for term in names:
        charmm_names, mdir_names = TERMS[term]
        if (all(ref["charmm"][c] == 0.0 for c in charmm_names)
                and all(float(terms.get(m, 0.0)) == 0.0 for m in mdir_names)):
            continue           # a term the system does not have
        if any(m not in terms for m in mdir_names):
            missing = [m for m in mdir_names if m not in terms]
            rows.append((term, None, None, None, None, f"missing {missing}"))
            continue
        a = sum(ref["charmm"][c] for c in charmm_names)
        b = sum(float(terms[m]) for m in mdir_names)
        bound = bounds(ref, term, precision, variant)
        rows.append((term, a, b, b - a, bound,
                     "ok" if abs(b - a) <= bound else "FAIL"))
    return rows


def check(argv):
    """Runs each path and compares it with the reference. With --negative,
    without the Coulomb constant of CHARMM: every path must then fail in
    its terms (and only there), else the bounds could not tell the
    constants apart."""
    options = {a.split("=")[0]: a.split("=", 1)[1] if "=" in a else True
               for a in argv if a.startswith("--")}
    mdir, toppar, work, *paths = [a for a in argv if not a.startswith("--")]
    negative = "--negative" in options
    if "--no-generate" not in options:
        generate(toppar, work)
    reference = json.load(open(options.get("--reference",
                                           HERE / "parity-reference.json")))
    wrong = 0
    for path in paths:
        system, target, precision, structure, *rest = path.split(":")
        variant = rest[0] if rest else None
        name = path.replace(":", "-") + ("-negative" if negative else "")
        text = control(name, system, toppar, target, precision, structure,
                       variant, constant=not negative)
        try:
            log, terms = run_mdir(mdir, work, name, text)
        except RuntimeError as error:
            last = " ".join([l for l in str(error).splitlines()
                             if l.strip()][-1:])
            if (structure.lower() == "towers" and "--not-applicable" in options
                    and "cell height is unsupported" in last):
                # TOWERS needs three cutoffs across each pair of faces
                # (D428); a thinner cell is not a path of the system.
                print(f"{path}: not applicable: {last}")
                continue
            print(f"{path}: REFUSED: {last}")
            wrong += 1
            continue
        errors = resolved(work, name, target, precision, structure, variant,
                          not negative)
        rows = compare(reference[system], terms, precision, variant)
        failed_terms = [r[0] for r in rows if r[5] != "ok"]
        print(f"{path}{' without the constant of CHARMM' if negative else ''}:")
        for e in errors:
            print(f"  {e}")
        print(f"  {'term':28s} {'CHARMM':>18s} {'MDIR':>18s} {'difference':>11s}"
              f" {'bound':>10s}")
        for term, a, b, d, bound, status in rows:
            if a is None:
                print(f"  {term:28s} {status}")
            else:
                print(f"  {term:28s} {a:18.6f} {b:18.6f} {d:11.3e} "
                      f"{bound:10.3e} {status}")
        if negative:
            ok = not errors and failed_terms
            print(f"{path}: {'failed in ' + ', '.join(failed_terms) if ok else 'NOT DETECTED'}")
        else:
            ok = not errors and not failed_terms
            print(f"{path}: {'passed' if ok else 'FAILED'}")
        wrong += not ok
    print(f"CHARMM parity{' (negative)' if negative else ''}: "
          f"{len(paths) - wrong} as expected, {wrong} not")
    return 1 if wrong else 0


def main():
    if len(sys.argv) >= 4 and sys.argv[1] == "generate":
        generate(sys.argv[2], sys.argv[3])
        return 0
    if len(sys.argv) >= 5 and sys.argv[1] == "check":
        return check(sys.argv[2:])
    sys.exit(__doc__)


if __name__ == "__main__":
    sys.exit(main())
