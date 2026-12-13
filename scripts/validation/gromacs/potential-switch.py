#!/usr/bin/env python3
"""The potential switch of the Lennard-Jones against GROMACS and NumPy
(D[lj-potential-switch], #1073).

A Lennard-Jones fluid of two types, A and B, with an override of the pair
A-B as [ nonbond_params ] gives it, and chains A-C-C-B of four particles
whose pair 1-4 lies either inside the switching window (1.11 nm) or at
0.45 nm. 560 + 80 particles in a cubic cell of 4 nm, r_s = 1.0 nm,
r_c = 1.2 nm, no charges.

  generate DIR         writes system.top, system.gro, gromacs.mdp (the
                       vdw-modifier spelling), gromacs-type.mdp (vdw-type =
                       switch), and run.toml for `mdir run` (the target,
                       precision, and neighbor structure given by --target,
                       --precision, --neighbors).
  reference DIR        prints the NumPy reference: LJ (SR) and LJ-14 in
                       kJ/mol, and the counts of pairs below, inside, and
                       beyond the window.
  check DIR LABEL      compare for an MDIR run, with assertions on the
                       bounds and on the stored energies of GROMACS (lit).
  compare DIR LABEL    compares the energies (kJ/mol) and forces
                       (kJ/mol/nm) of LABEL with the NumPy reference:
                       LABEL is a GROMACS rerun (DIR/LABEL/ener.edr read
                       through `gmx energy -dp`, DIR/LABEL/traj.trr) or an
                       MDIR run (DIR/LABEL/run.log and state.h5, read
                       through `mdir checkpoint`); --precision mixed for
                       the bounds of binary32 in check. --rounding nm takes
                       the reference at the positions rounded to binary32
                       in nm (a diagnostic of which positions an engine
                       holds; the bound covers the rounding);
                       --against OTHER compares LABEL with the label OTHER
                       instead.

The reference is an independent double-precision evaluation of
4 eps ((s/r)^12 - (s/r)^6) S(r), S the expanded quintic of the GROMACS
manual, over the minimum images, without a neighbor list.
"""

import argparse
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import sys

import numpy as np

L = 4.0  # nm
RS, RC = 1.0, 1.2
N_FREE, N_CHAIN, N_WIDE = 560, 20, 5
TYPES = {"A": (0.340, 0.996), "B": (0.300, 0.600), "C": (0.320, 0.300)}
OVERRIDES = {("A", "B"): (0.330, 1.100)}
FUDGE_LJ = 0.5


def build():
    rng = np.random.default_rng(1073)
    pos, names, chains = [], [], []

    def clear(p):
        if not pos:
            return True
        d = np.asarray(pos) - p
        d -= L * np.round(d / L)
        return bool(np.all(np.einsum("ij,ij->i", d, d) >= 0.30**2))

    while len(pos) < N_FREE:
        p = rng.random(3) * L
        if clear(p):
            pos.append(p)
            names.append("A" if len(pos) % 3 else "B")
    while len(chains) < N_CHAIN:
        start = rng.random(3) * L
        v = rng.normal(size=3)
        v /= np.linalg.norm(v)
        step = 0.37 if len(chains) < N_WIDE else 0.15
        points = [start + k * step * v for k in range(4)]
        if all(clear(p) for p in points):
            pos.extend(points)
            names.extend(["A", "C", "C", "B"])
            chains.append(len(pos) - 4)
    return np.asarray(pos), names, chains


def pair_parameters(a, b):
    if (a, b) in OVERRIDES or (b, a) in OVERRIDES:
        return OVERRIDES.get((a, b), OVERRIDES.get((b, a)))
    (sa, ea), (sb, eb) = TYPES[a], TYPES[b]
    return 0.5 * (sa + sb), math.sqrt(ea * eb)


def generate(directory, target, precision, neighbors):
    directory.mkdir(parents=True, exist_ok=True)
    pos, names, chains = build()
    top = ["[ defaults ]", f"1 2 yes {FUDGE_LJ} 0.8333", "[ atomtypes ]"]
    masses = {"A": 39.948, "B": 39.948, "C": 12.011}
    for t, (s, e) in TYPES.items():
        top.append(f"{t} 18 {masses[t]} 0.0 A {s} {e}")
    top.append("[ nonbond_params ]")
    for (a, b), (s, e) in OVERRIDES.items():
        top.append(f"{a} {b} 1 {s} {e}")
    for name, kind in (("AR", "A"), ("BR", "B")):
        top += ["[ moleculetype ]", f"{name} 1", "[ atoms ]",
                f"1 {kind} 1 {name} {kind} 1 0.0 {masses[kind]}"]
    for name, step in (("CW", 0.37), ("CH", 0.15)):
        top += ["[ moleculetype ]", f"{name} 3", "[ atoms ]"]
        for k, kind in enumerate("ACCB"):
            top.append(f"{k+1} {kind} 1 {name} {kind}{k+1} 1 0.0 "
                       f"{masses[kind]}")
        top += ["[ bonds ]"] + [f"{k} {k+1} 1 {step} 0.0" for k in (1, 2, 3)]
        top += ["[ pairs ]", "1 4 1"]
    top += ["[ system ]", "lj potential switch", "[ molecules ]"]
    runs = []
    molecules = ["AR" if n == "A" else "BR" for n in names[:N_FREE]]
    molecules += ["CW"] * N_WIDE + ["CH"] * (N_CHAIN - N_WIDE)
    for m in molecules:
        if runs and runs[-1][0] == m:
            runs[-1][1] += 1
        else:
            runs.append([m, 1])
    top += [f"{m} {c}" for m, c in runs]
    (directory / "system.top").write_text("\n".join(top) + "\n")

    lines = ["lj potential switch", str(len(pos))]
    residue = 0
    for i, (p, n) in enumerate(zip(pos, names)):
        if i < N_FREE or (i - N_FREE) % 4 == 0:
            residue += 1
        atom = n if i < N_FREE else f"{n}{(i - N_FREE) % 4 + 1}"
        mol = molecules[residue - 1]
        lines.append(f"{residue % 100000:5d}{mol:<5}{atom:>5}"
                     f"{(i + 1) % 100000:5d}"
                     f"{p[0]:12.8f}{p[1]:12.8f}{p[2]:12.8f}")
    lines.append(f"{L:10.5f}{L:10.5f}{L:10.5f}")
    (directory / "system.gro").write_text("\n".join(lines) + "\n")

    mdp = f"""integrator = md
nsteps = 0
nstcalcenergy = 1
nstenergy = 1
nstfout = 1
cutoff-scheme = Verlet
verlet-buffer-tolerance = -1
rlist = 1.3
coulombtype = Cut-off
rcoulomb = {RC}
rvdw = {RC}
rvdw-switch = {RS}
DispCorr = no
pbc = xyz
"""
    (directory / "gromacs.mdp").write_text(
        mdp + "vdw-type = Cut-off\nvdw-modifier = Potential-switch\n")
    (directory / "gromacs-type.mdp").write_text(mdp + "vdw-type = switch\n")
    (directory / "run.toml").write_text(f"""[input]
topology = "system.top"
coordinates = "system.gro"
[output]
energy_interval = 1
checkpoint = "state.h5"
checkpoint_interval = 1
[energy]
cutoff = {RC * 10}
switch_distance = {RS * 10}
pairlist_distance = {RC * 10 + 1.5}
lennard_jones_modifier = "POTENTIAL_SWITCH"
dispersion_correction = "NONE"
electrostatics = "CUTOFF"
[constraints]
hydrogen_bonds = false
[dynamics]
integrator = "VELOCITY_VERLET"
time_step = 1e-9
steps = 1
[ensemble]
ensemble = "NVE"
temperature = 0.0
[boundary]
type = "PERIODIC"
[execution]
target = "{target}"
precision = "{precision}"
neighbor_structure = "{neighbors}"
fast_math = false
""")


def switch(r):
    t = np.clip((r - RS) / (RC - RS), 0.0, 1.0)
    s = 1 - 10 * t**3 + 15 * t**4 - 6 * t**5
    ds = (-30 * t**2 + 60 * t**3 - 30 * t**4) / (RC - RS)
    return s, ds


# The rerun of GROMACS 2026.3 (mixed precision) of this system, from its
# energy file (`gmx energy -dp`), kJ/mol; vdw-type = switch gives the same.
GROMACS_SR = -902.341980
GROMACS_14 = -4.341778


def lennard_jones(r, sigma, epsilon):
    s6 = (sigma / r)**6
    return 4 * epsilon * (s6 * s6 - s6), 24 * epsilon * (s6 - 2 * s6 * s6) / r


def curvatures(r, sigma, epsilon):
    """u'' of the Lennard-Jones and S'' of the switch, for the bound."""
    s6 = (sigma / r)**6
    d2u = 24 * epsilon * (26 * s6 * s6 - 7 * s6) / r**2
    t = np.clip((r - RS) / (RC - RS), 0.0, 1.0)
    d2s = (-60 * t + 180 * t**2 - 120 * t**3) / (RC - RS)**2
    return d2u, d2s


def reference(rounding=None):
    """Energies, forces, the binary32 bound of the force of each particle
    divided by eps32 (compare), and
    the counts of pairs below, inside, and beyond the window. `rounding`,
    "nm" or "angstrom", first rounds the positions of the .gro file to
    binary32 in that unit, as an engine in mixed precision holds them; the
    evaluation stays in double."""
    pos, names, chains = build()
    pos = np.asarray([[float(f"{v:.8f}") for v in p] for p in pos])
    if rounding == "nm":
        pos = pos.astype(np.float32).astype(np.float64)
    elif rounding == "angstrom":
        pos = (10 * pos).astype(np.float32).astype(np.float64) / 10
    n = len(pos)
    excluded = set()
    for c in chains:
        for a in range(4):
            for b in range(a + 1, 4):
                excluded.add((c + a, c + b))
    forces = np.zeros((n, 3))
    magnitude = np.zeros(n)
    energy_sr = energy_14 = 0.0
    energy_bound = 0.0
    counts = [0, 0, 0]
    for i in range(n - 1):
        d = pos[i + 1:] - pos[i]
        d -= L * np.round(d / L)
        r = np.sqrt(np.einsum("ij,ij->i", d, d))
        for k in np.nonzero(r < RC + 0.3)[0]:
            j = i + 1 + k
            if (i, j) in excluded:
                continue
            rij = r[k]
            counts[0 if rij <= RS else 1 if rij < RC else 2] += 1
            if rij >= RC:
                continue
            sigma, epsilon = pair_parameters(names[i], names[j])
            u, du = lennard_jones(rij, sigma, epsilon)
            s, ds = switch(rij)
            energy_sr += u * s
            energy_bound += 8 * abs(u * s) + 4 * L * abs(du * s + u * ds)
            f = -(du * s + u * ds) * d[k] / rij  # on j
            forces[j] += f
            forces[i] -= f
            d2u, d2s = curvatures(rij, sigma, epsilon)
            slope = d2u * s + 2 * du * ds + u * d2s
            magnitude[[i, j]] += 8 * abs(du * s + u * ds) + 4 * L * abs(slope)
    for c in chains:
        i, j = c, c + 3
        d = pos[j] - pos[i]
        d -= L * np.round(d / L)
        rij = np.linalg.norm(d)
        sigma, epsilon = pair_parameters(names[i], names[j])
        u, du = lennard_jones(rij, sigma, FUDGE_LJ * epsilon)
        energy_14 += u
        forces[j] -= du * d / rij
        forces[i] += du * d / rij
        d2u, _ = curvatures(rij, sigma, FUDGE_LJ * epsilon)
        magnitude[[i, j]] += 8 * abs(du) + 4 * L * abs(d2u)
    # The energy of mixed precision is accumulated in binary64; its terms
    # carry the binary32 rounding of each pair as the forces do.
    return energy_sr, energy_14, forces, magnitude, counts, energy_bound


def read_trr_forces(path):
    """The forces of the first frame of a TRR file (XDR, big-endian)."""
    data = Path(path).read_bytes()
    offset = 0

    def ints(count):
        nonlocal offset
        values = struct.unpack_from(f">{count}i", data, offset)
        offset += 4 * count
        return values

    magic, = ints(1)
    assert magic == 1993, magic
    _, length = ints(2)  # the length with its terminator, then the XDR string
    offset += (length + 3) // 4 * 4
    (ir, e, box, vir, pres, top, sym, x, v, f, natoms, step, nre) = ints(13)
    real = 4
    if box:
        real = box // 9
    elif x:
        real = x // (3 * natoms)
    elif f:
        real = f // (3 * natoms)
    kind = ">d" if real == 8 else ">f"
    offset += 2 * real  # t, lambda
    offset += ir + e + box + vir + pres + top + sym + x + v
    count = 3 * natoms
    values = struct.unpack_from(f">{count}{kind[1]}", data, offset)
    return np.asarray(values).reshape(natoms, 3)


def gromacs_energies(directory, gmx):
    out = subprocess.run(
        [gmx, "energy", "-f", str(directory / "ener.edr"), "-dp",
         "-o", str(directory / "energy.xvg")],
        input="LJ-(SR)\nLJ-14\n\n", text=True, capture_output=True,
        check=True)
    del out
    text = (directory / "energy.xvg").read_text().splitlines()
    legends = [re.search(r'legend "(.*)"', line)[1] for line in text
               if re.match(r"@ s\d+ legend", line)]
    row = [float(v) for v in next(line for line in text
                                  if line and line[0] not in "#@").split()]
    values = dict(zip(legends, row[1:]))
    return values["LJ (SR)"], values["LJ-14"]


def mdir_results(directory, mdir):
    log = (directory / "run.log").read_text()

    def term(name):
        return 4.184 * float(re.search(r"MDIR:\s+" + re.escape(name) +
                                       r"\s+([-+0-9.eE]+)", log)[1])

    forces = subprocess.check_output(
        [mdir, "checkpoint", "--print=forces", str(directory / "state.h5")],
        text=True)
    values = np.asarray([[float(v) for v in line.split()[2:5]]
                         for line in forces.splitlines()])
    return term("Lennard-Jones"), term("Lennard-Jones 1-4"), values


def results(where, gmx, mdir):
    if (where / "ener.edr").exists():
        e_sr, e_14 = gromacs_energies(where, gmx)
        return e_sr, e_14, read_trr_forces(where / "traj.trr"), "GROMACS"
    return (*mdir_results(where, mdir), "MDIR")


def against(directory, label, other, gmx, mdir):
    a_sr, a_14, a_f, a_source = results(directory / label, gmx, mdir)
    b_sr, b_14, b_f, b_source = results(directory / other, gmx, mdir)
    error = np.abs(a_f - b_f)
    print(f"{label} ({a_source}) against {other} ({b_source}): LJ (SR) "
          f"{a_sr:.6f} against {b_sr:.6f} kJ/mol, difference "
          f"{a_sr - b_sr:.3g} (relative {(a_sr - b_sr) / abs(b_sr):.2g}); "
          f"LJ-14 difference {a_14 - b_14:.3g}; forces: largest difference "
          f"{error.max():.3g} kJ/mol/nm, largest force "
          f"{np.abs(b_f).max():.4g}")


def compare(directory, label, gmx, mdir, rounding):
    sr, one4, forces, magnitude, counts, energy_bound = reference(rounding)
    e_sr, e_14, observed, source = results(directory / label, gmx, mdir)
    error = np.abs(observed - forces)
    # The bound of binary32 arithmetic on each particle: eps32 times
    # sum_j (8 |f_ij| + 4 L |df_ij/dr|). The first term is the rounding of
    # the sum of its pair forces; the second that of each distance: the
    # positions rounded to binary32 (half an ulp, at most L eps32 / 2, in
    # each of three components of two particles, below 2 L eps32 in r)
    # and the arithmetic of the displacement and its length (another
    # 2 L eps32). The reference takes the positions of the .gro file as
    # they are, whatever an engine rounds them to.
    bound = 2.0**-24 * magnitude
    ratio = float(np.max(error / bound[:, None]))
    print(f"{label} ({source}): LJ (SR) {e_sr:.6f} against {sr:.6f} kJ/mol, "
          f"difference {e_sr - sr:.3g} (relative {(e_sr - sr) / abs(sr):.2g}, "
          f"of the binary32 bound {abs(e_sr - sr) / (2.0**-24 * energy_bound):.2g}); "
          f"LJ-14 {e_14:.6f} against {one4:.6f}, difference {e_14 - one4:.3g}")
    print(f"{label} ({source}): forces: largest difference {error.max():.3g} "
          f"kJ/mol/nm, largest of |difference| / bound "
          f"{ratio:.3g}; root mean square of the forces "
          f"{np.sqrt(np.mean(forces**2)):.4g}")
    return dict(sr=e_sr - sr, one4=e_14 - one4, ratio=ratio,
                force=float(error.max()), energy_bound=2.0**-24 * energy_bound,
                largest=float(np.abs(forces).max()), observed_sr=e_sr,
                observed_14=e_14)


def check(directory, label, mdir, precision):
    """Asserts the bounds for `mdir run` in DIR/LABEL, for lit."""
    found = compare(directory, label, None, mdir, None)
    # The log prints kcal/mol to 6 decimals: 0.5e-6 kcal/mol.
    printed = 0.5e-6 * 4.184
    if precision == "mixed":  # binary32 bounds
        energy = found["energy_bound"] + printed
        assert found["ratio"] < 1.0, found
    else:  # double: the printed digits and 1e-12 of the largest force
        energy = 2 * printed
        assert found["force"] < 1e-12 * found["largest"] + 1e-9, found
    assert abs(found["sr"]) < energy, (found, energy)
    assert abs(found["one4"]) < 2 * printed + 1e-7 * abs(found["observed_14"]), found
    # GROMACS 2026.3, mixed precision, rerun of gromacs.mdp (and of
    # gromacs-type.mdp, identical): within its binary32 bound of the
    # reference, as MDIR is within its own, so the two differ by at most
    # the sum of the bounds.
    _, _, _, _, _, gromacs_bound = reference()
    gromacs_bound *= 2.0**-24
    for name, observed, value in (("LJ (SR)", found["observed_sr"], GROMACS_SR),
                                  ("LJ-14", found["observed_14"], GROMACS_14)):
        difference = observed - value
        tolerance = gromacs_bound + energy if name == "LJ (SR)" else 1e-5
        print(f"{label}: {name} {observed:.6f} against GROMACS {value:.6f} "
              f"kJ/mol, difference {difference:.3g}, tolerance {tolerance:.3g}")
        assert abs(difference) < tolerance, (name, difference, tolerance)
    print(f"{label}: potential switch against NumPy and GROMACS passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=["generate", "reference",
                                            "compare", "check"])
    parser.add_argument("directory", type=Path)
    parser.add_argument("label", nargs="?")
    parser.add_argument("--target", default="cpu")
    parser.add_argument("--precision", default="double")
    parser.add_argument("--neighbors", default="MATRIX")
    parser.add_argument("--against",
                        help="compare LABEL with this other label instead "
                             "of the reference")
    parser.add_argument("--rounding", choices=["nm", "angstrom"],
                        help="compare with the reference at positions "
                             "rounded to binary32 in this unit")
    parser.add_argument("--gmx", default=os.environ.get("GMX", "gmx"))
    parser.add_argument("--mdir", default=os.environ.get("MDIR", "mdir"))
    args = parser.parse_args()
    if args.command == "generate":
        generate(args.directory, args.target, args.precision, args.neighbors)
    elif args.command == "reference":
        sr, one4, _, _, counts, _ = reference()
        print(f"LJ (SR) {sr:.9f} kJ/mol, LJ-14 {one4:.9f} kJ/mol; pairs "
              f"below r_s {counts[0]}, inside the window {counts[1]}, "
              f"beyond r_c (to r_c + 0.3 nm) {counts[2]}")
    elif args.command == "check":
        check(args.directory, args.label, args.mdir, args.precision)
    else:
        if not args.label:
            sys.exit("compare needs a LABEL")
        if args.against:
            against(args.directory, args.label, args.against, args.gmx,
                    args.mdir)
        else:
            compare(args.directory, args.label, args.gmx, args.mdir,
                    args.rounding)


if __name__ == "__main__":
    main()
