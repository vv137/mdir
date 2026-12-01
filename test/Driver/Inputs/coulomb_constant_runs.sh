#!/bin/sh
# Runs one step of the template TEMPLATE in DIR with each value of
# [energy] coulomb_constant that coulomb_constant.py compares: none
# (mdir), the number 2 f0 (double), "CHARMM" (charmm), and "amber" (amber,
# in lower case: the presets are read without regard to case). Each run
# writes <name>.log and <name>.forces in DIR. The template has the line
# `#CONSTANT` in [energy] and names its checkpoint `NAME.h5`; the remaining
# arguments are sed expressions applied to it (target, precision,
# neighbor structure).
#
# Usage: coulomb_constant_runs.sh DIR TEMPLATE [SED-EXPRESSION...]
set -e
dir=$1
template=$2
shift 2
mkdir -p "$dir"
python=${PYTHON:-python3}
mdir=${MDIR:-mdir}
# 2 f0, in the shortest text that reads back to the double, from the
# constants generated from the header.
double=$("$python" -c "import sys; sys.path.insert(0, '$(dirname "$0")/../../../scripts'); import mdir_physical_constants as c; print(repr(2 * c.COULOMB_CONTROL))")
for name in mdir double charmm amber; do
  case $name in
    mdir) constant= ;;
    double) constant="coulomb_constant = $double" ;;
    charmm) constant='coulomb_constant = "CHARMM"' ;;
    amber) constant='coulomb_constant = "amber"' ;;
  esac
  sed -e "s|NAME|$name|g" -e "s|^#CONSTANT|$constant|" "$template" > "$dir/$name.toml"
  for expression in "$@"; do
    sed -i -e "$expression" "$dir/$name.toml"
  done
  (cd "$dir" && "$mdir" run "$name.toml" > "$name.log" 2>&1)
  "$mdir" checkpoint "$dir/$name.h5" --print=forces > "$dir/$name.forces"
done
