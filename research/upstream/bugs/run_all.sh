#!/usr/bin/env bash
# Run every reproducer against each PySINDy build and write results.jsonl (+ logs/).
# Usage: ./run_all.sh [BUG-0001 BUG-0002 ...]   (default: all repro/BUG-*.py)
# Versions:
#   v2.1.0       pinned reference, installed in the sindy-ref env
#   main@c4421fc read-only upstream clone via PYTHONPATH (bytecode writing disabled)
#   v2.0.0       wheel unpacked under /tmp (optional; skipped if absent). Its optimizer path is
#                incompatible with the env's scikit-learn 1.9.1, so a script crash there is
#                recorded as UNTESTED rather than as a result.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
PY=/home/mars/anaconda3/envs/sindy-ref/bin/python
CLONE=/home/mars/sindy_upstream/pysindy
V200=/tmp/claude-1038/pysindy200/src
JOBS=${JOBS:-8}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1  # shared machine: one BLAS thread per job
LOGS="$HERE/logs"; mkdir -p "$LOGS"
MAIN_SHA=$(git -C "$CLONE" rev-parse --short HEAD 2>/dev/null || echo unknown)

if [ $# -gt 0 ]; then IDS=("$@"); else IDS=($(cd "$HERE/repro" && ls BUG-*.py | sed 's/\.py$//')); fi
VERSIONS=("v2.1.0|" "main@${MAIN_SHA}|$CLONE")
[ -d "$V200/pysindy" ] && VERSIONS+=("v2.0.0|$V200")

run_one() {  # $1=bug id  $2=version label  $3=PYTHONPATH (may be empty)
  local id=$1 ver=$2 pp=$3 log="$LOGS/$1__${2//[@\/]/_}.log" t0 t1 rc
  t0=$(date +%s.%N)
  ( cd /tmp && env -u PYTHONPATH ${pp:+PYTHONPATH=$pp} PYTHONDONTWRITEBYTECODE=1 \
      timeout 120 "$PY" "$HERE/repro/$id.py" ) > "$log" 2>&1
  rc=$?
  t1=$(date +%s.%N)
  "$PY" - "$id" "$ver" "$log" "$rc" "$t0" "$t1" <<'PYEOF'
import json, sys, datetime
bug, ver, log, rc, t0, t1 = sys.argv[1:]
lines = open(log, errors="replace").read().splitlines()
res = [l for l in lines if l.startswith("RESULT: ")]
hdr = next((l for l in lines if l.startswith("python ")), "")
rc = int(rc)
if rc == 0 and res:
    result = res[-1].split(": ", 1)[1].strip()
else:
    result = "UNTESTED"
rec = {"bug_id": bug, "version": ver, "result": result,
       "result_line": res[-1] if res else None, "exit_code": rc,
       "environment": hdr, "runtime_s": round(float(t1) - float(t0), 2),
       "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
       "log": log.split("/bugs/", 1)[-1]}
if result == "UNTESTED":
    tail = [l for l in lines if l.strip()][-1:] or [""]
    rec["untested_reason"] = f"script exited {rc}: {tail[0][:200]}"
print(json.dumps(rec))
PYEOF
}
export -f run_one; export HERE PY LOGS

TMP=$(mktemp)
for id in "${IDS[@]}"; do for v in "${VERSIONS[@]}"; do
  printf '%s\t%s\t%s\n' "$id" "${v%%|*}" "${v#*|}"
done; done | xargs -P "$JOBS" -d '\n' -I{} bash -c 'IFS=$'"'"'\t'"'"' read -r a b c <<< "{}"; run_one "$a" "$b" "$c"' > "$TMP"

OUT="$HERE/results.jsonl"
if [ $# -gt 0 ] && [ -f "$OUT" ]; then  # partial rerun: replace only the rerun ids
  "$PY" - "$OUT" "$TMP" <<'PYEOF'
import json, sys
old = [json.loads(l) for l in open(sys.argv[1])]
new = [json.loads(l) for l in open(sys.argv[2])]
ids = {r["bug_id"] for r in new}
rows = [r for r in old if r["bug_id"] not in ids] + new
rows.sort(key=lambda r: (r["bug_id"], r["version"]))
open(sys.argv[1], "w").write("".join(json.dumps(r) + "\n" for r in rows))
PYEOF
else
  sort "$TMP" > "$OUT"
fi
rm -f "$TMP"
"$PY" - "$OUT" <<'PYEOF'
import json, sys, collections
c = collections.Counter((r["version"], r["result"]) for r in map(json.loads, open(sys.argv[1])))
for k in sorted(c): print(*k, c[k])
PYEOF
