#!/bin/sh
# All tests: Python modules in parallel, then the C++ inference code against the Python reference.
cd "$(dirname "$0")/.." || exit 1
export MUJOCO_GL="${MUJOCO_GL:-egl}" OMP_NUM_THREADS=2
ls tests/test_*.py | sed 's#/#.#; s#\.py$##' | xargs -P 4 -I{} sh -c \
    'out=$(python3 -m unittest {} 2>&1) && echo "ok    {}" || { echo "$out"; echo "FAIL  {}"; exit 1; }' || exit 1
make -C deploy test
