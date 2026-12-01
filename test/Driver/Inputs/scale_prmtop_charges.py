"""Writes a copy of a prmtop whose charges are ten times those of the input,
exactly: each number of the CHARGE section keeps its digits and takes an
exponent larger by one (D[coulomb-constant]).

Usage: scale_prmtop_charges.py INPUT OUTPUT
"""
import sys


def scale(field):
    mantissa, exponent = field.strip().split("E")
    return f"{mantissa}E{int(exponent) + 1:+03d}".rjust(len(field))


def main():
    lines = open(sys.argv[1]).read().split("\n")
    out, charges = [], False
    for line in lines:
        if line.startswith("%FLAG"):
            charges = line.split()[1] == "CHARGE"
        elif charges and not line.startswith("%FORMAT") and line.strip():
            line = "".join(scale(line[k:k + 16])
                           for k in range(0, len(line.rstrip()), 16))
        out.append(line)
    open(sys.argv[2], "w").write("\n".join(out))


if __name__ == "__main__":
    main()
