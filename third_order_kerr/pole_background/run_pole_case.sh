#!/bin/sh
# Compute contour moments for a prepared pair of neutral and fourth-harmonic metric fields.
set -eu
if [ "$#" -lt 6 ]; then
    echo "Usage: sh run_pole_case.sh CHI RADIAL ANGULAR ELL_MAX NEUTRAL_TAG HARMONIC_TAG [NATIVE_JSON]" >&2
    exit 2
fi
study=$(CDPATH='' cd -- "$(dirname -- "$0")/../mixed/work" && pwd)
export MIXED_UCUT=0.06 MIXED_ULO=0.06 MIXED_UHI=0.6 MIXED_NAUX=14 MIXED_DEG=10
export MIXED_WORKERS=1
exec python -B "$study/third_pole.py" "$@"
