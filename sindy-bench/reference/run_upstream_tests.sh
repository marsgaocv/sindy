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
PROV="$OUT/upstream-tests-$TS.provenance.txt"
# Tree identity of the read-only source (content hash of every file) and of the installed package.
tree_hash() { (cd "$SRC" && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1); }
pkg_hash() { "$REF_PY" -c "import pysindy,pathlib,hashlib;r=pathlib.Path(pysindy.__file__).parent;h=hashlib.sha256()
for f in sorted(r.rglob('*.py')): h.update(str(f.relative_to(r)).encode()); h.update(f.read_bytes())
print(h.hexdigest())"; }
TREE_BEFORE=$(tree_hash); PKG_BEFORE=$(pkg_hash)
{ "$REF_PY" -c "import pysindy,sys;print('imported', pysindy.__file__, pysindy.__version__)"
  echo "src=$SRC src_tree_sha256=$TREE_BEFORE"; echo "installed_pkg_py_sha256=$PKG_BEFORE"
  echo "args=$*"; } | tee "$PROV"
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
  /usr/bin/time -v "$REF_PY" -m pytest test -p no:cacheprovider -q -rfEs --durations=40 \
  --junitxml="$OUT/upstream-tests-$TS.xml" "$@" > "$OUT/upstream-tests-$TS.log" 2>&1
RC=$?
TREE_AFTER=$(tree_hash); PKG_AFTER=$(pkg_hash)
echo "after: src_tree_sha256=$TREE_AFTER installed_pkg_py_sha256=$PKG_AFTER exit=$RC" >> "$PROV"
if [ "$TREE_BEFORE" != "$TREE_AFTER" ] || [ "$PKG_BEFORE" != "$PKG_AFTER" ]; then
  echo "TREE CHANGED DURING RUN" | tee -a "$PROV"; RC=97; fi
echo "exit=$RC log=$OUT/upstream-tests-$TS.log"
exit $RC
