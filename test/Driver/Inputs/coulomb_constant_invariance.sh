#!/bin/sh
# Runs the template TEMPLATE in DIR twice (D[coulomb-constant]): as given
# (base), and with the charges of its prmtop ten times larger
# (scale_prmtop_charges.py) and coulomb_constant = f0/100 (ten), which
# defines the same forces and energies, so that every path that ignored
# the key would be 100 times off. The template's topology is PRMTOP, its
# checkpoint `NAME.h5`, and it has the line `#CONSTANT` in [energy]; the
# remaining arguments are sed expressions applied to it.
# Each run writes <name>.log and <name>.forces, .positions, and
# .velocities of its checkpoint in DIR.
#
# Usage: coulomb_constant_invariance.sh DIR TEMPLATE PRMTOP [SED-EXPRESSION...]
set -e
dir=$1
template=$2
prmtop=$3
shift 3
mkdir -p "$dir"
python=${PYTHON:-python3}
mdir=${MDIR:-mdir}
inputs=$(dirname "$0")
"$python" "$inputs/scale_prmtop_charges.py" "$prmtop" "$dir/ten.prmtop"
hundredth=$("$python" -c "import sys; sys.path.insert(0, '$inputs/../../../scripts'); import mdir_physical_constants as c; print(repr(c.COULOMB_CONTROL / 100))")
for name in base ten; do
  case $name in
    base) topology=$prmtop; constant= ;;
    ten) topology=$dir/ten.prmtop; constant="coulomb_constant = $hundredth" ;;
  esac
  sed -e "s|NAME|$name|g" -e "s|$prmtop|$topology|" -e "s|^#CONSTANT|$constant|" "$template" > "$dir/$name.toml"
  for expression in "$@"; do
    sed -i -e "$expression" "$dir/$name.toml"
  done
  (cd "$dir" && "$mdir" run "$name.toml" > "$name.log" 2>&1)
  for field in forces positions velocities; do
    "$mdir" checkpoint "$dir/$name.h5" --print=$field > "$dir/$name.$field"
  done
done
