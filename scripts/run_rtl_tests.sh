#!/bin/sh
# RTL regression gate, separate from the Python suite: the Python
# tests do not prove the SystemVerilog simulation passed.
# Needs iverilog/vvp on PATH (or IVERILOG/VVP set). Fails loudly if
# the simulator is missing -- never silently skips.
set -eu
cd "$(dirname "$0")/.."
IVERILOG="${IVERILOG:-iverilog}"
VVP="${VVP:-vvp}"
command -v "$IVERILOG" >/dev/null || { echo "iverilog not found; RTL regression NOT RUN" >&2; exit 1; }
command -v "$VVP" >/dev/null || { echo "vvp not found; RTL regression NOT RUN" >&2; exit 1; }
"$IVERILOG" -g2012 -o /tmp/tb_int8 rtl/int8_dot4.sv rtl/tb_int8_dot4.sv
# No pipe through tee: in POSIX sh the pipeline status would be
# tee's, hiding a simulator failure. Capture status explicitly.
set +e
"$VVP" /tmp/tb_int8 > /tmp/tb_int8.log 2>&1
sim_status=$?
set -e
cat /tmp/tb_int8.log
if [ "$sim_status" -ne 0 ]; then
  echo "RTL simulation failed (exit $sim_status)" >&2
  exit "$sim_status"
fi
grep -q INT8_DOT4_PASS /tmp/tb_int8.log
