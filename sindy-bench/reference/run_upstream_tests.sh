#!/usr/bin/env bash
# Run the pinned upstream PySINDy test suite against the INSTALLED reference package.
# Tests are copied to a scratch dir so the read-only source tree is never imported or written.
set -u
REF_PY=${REF_PY:-$HOME/anaconda3/envs/sindy-ref/bin/python}
SRC=${SRC:-$HOME/sindy_upstream/pysindy-v2.1.0}
OUT=${OUT:-$(cd "$(dirname "$0")/../.." && pwd)/results/reference}
WORK=$(mktemp -d)
cp -r "$SRC/test" "$SRC/examples" "$WORK/"; chmod -R u+w "$WORK"
cp "$SRC/pyproject.toml" "$WORK/"     # pytest config (markers) lives there
cd "$WORK"
# Notebook tests start a Jupyter kernel named "python3"; point it at the reference interpreter
# (otherwise jupyter resolves base anaconda python, which lacks pysindy: F-0006).
mkdir -p "$WORK/jupyter/kernels/python3"
printf '{"argv": ["%s", "-m", "ipykernel_launcher", "-f", "{connection_file}"], "display_name": "sindy-ref", "language": "python"}' "$REF_PY" > "$WORK/jupyter/kernels/python3/kernel.json"
export JUPYTER_PATH="$WORK/jupyter"
TS=$(date +%Y%m%d-%H%M%S)
"$REF_PY" -c "import pysindy,sys;print('imported', pysindy.__file__, pysindy.__version__)" | tee "$OUT/upstream-tests-$TS.provenance.txt"
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
  /usr/bin/time -v "$REF_PY" -m pytest test -p no:cacheprovider -q -rfEs --durations=40 \
  --junitxml="$OUT/upstream-tests-$TS.xml" "$@" > "$OUT/upstream-tests-$TS.log" 2>&1
RC=$?
echo "exit=$RC log=$OUT/upstream-tests-$TS.log"
exit $RC
