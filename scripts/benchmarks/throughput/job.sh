#!/bin/sh
# job.sh WORK LABEL=MDIR [LABEL=MDIR ...] [-- THROUGHPUT_OPTION ...]
#
# The body of one benchmark job that has a GPU to itself: it records the
# device and its clocks before and after, and runs throughput.py on the
# builds given, interleaved. MDIR_BENCH_DIR names the prepared Amber suite
# and MDIR_THROUGHPUT_INPUTS the other inputs (README.md). Run it in a job
# that refuses to start while another process computes on the device; the
# correctness suite (check-mdir) never runs it.
set -eu
[ $# -ge 2 ] || { echo "usage: job.sh WORK LABEL=MDIR... [-- OPTION...]" >&2; exit 2; }
here=$(cd "$(dirname "$0")" && pwd)
work=$1; shift
builds=""
while [ $# -gt 0 ] && [ "$1" != "--" ]; do
  builds="$builds --mdir $1"; shift
done
[ "${1:-}" = "--" ] && shift
mkdir -p "$work"
query=name,driver_version,clocks.sm,clocks.max.sm,temperature.gpu,power.limit
{
  echo "start $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  nvidia-smi --query-gpu=$query --format=csv
} > "$work/device.txt"
status=0
# shellcheck disable=SC2086
python3 "$here/throughput.py" --work "$work" $builds "$@" || status=$?
{
  echo "end $(date -u +%Y-%m-%dT%H:%M:%SZ) status $status"
  nvidia-smi --query-gpu=$query --format=csv,noheader
} >> "$work/device.txt"
exit $status
