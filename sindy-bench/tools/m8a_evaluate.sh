#!/usr/bin/env bash
# Lead-side gate evaluation of one M8a attempt (research/m8a/M8A_PROTOCOL.md §4).
#   sindy-bench/tools/m8a_evaluate.sh <attempt-id> <candidate-worktree> <parent-worktree> <out-dir>
# G1: Full suite, contract tests, API snapshot, freeze tests, forbidden imports.
# G2: frozen baselines default/selected/history v2 run in the candidate worktree, compared bitwise
#     with the M7 v2 baselines (main checkout's results/runs).
# G3: complexity report of the candidate; paired perf vs the parent.
set -u
ID=$1; CAND=$(cd "$2" && pwd); PARENT=$(cd "$3" && pwd); OUT=$(mkdir -p "$4" && cd "$4" && pwd)
MAIN=/home/mars/sindy
PY=${SINDY_DEV_PY:-$HOME/anaconda3/envs/sindy-dev/bin/python}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0
cd "$CAND"
echo "candidate $(git rev-parse HEAD) parent $(git -C "$PARENT" rev-parse HEAD)" > "$OUT/identity.txt"
date -Iseconds > "$OUT/start.txt"

# ---- G1
./h test --suite full > "$OUT/g1_full.txt" 2>&1; echo "full_exit=$?" >> "$OUT/g1.txt"
$PY -m pytest -q -m contract > "$OUT/g1_contract.txt" 2>&1; echo "contract_exit=$?" >> "$OUT/g1.txt"
$PY -m pytest -q tests/sindy/test_api_frozen.py tests/bench/test_bench_freeze.py > "$OUT/g1_api_freeze.txt" 2>&1
echo "api_freeze_exit=$?" >> "$OUT/g1.txt"
git diff --quiet "$(git -C "$PARENT" rev-parse HEAD)" -- docs/contracts/API_v1.json; echo "api_json_unchanged_exit=$?" >> "$OUT/g1.txt"
grep -rnE "^\s*(import|from)\s+(pysindy|sklearn|cvxpy|torch)" src/sindy --include=*.py | grep -v "compat/" > "$OUT/g1_forbidden.txt"
echo "forbidden_imports=$(wc -l < "$OUT/g1_forbidden.txt")" >> "$OUT/g1.txt"

# ---- G2 (three frozen baselines concurrently; exclusive cores within this worktree's lock dir)
for s in default:candidate selected:candidate history:m6c_pilot; do
  n=${s%%:*}; a=${s##*:}
  ./h bench --protocol experiments/m7-baseline-$n-v2.yaml --adapter $a \
     --note "M8a $ID gate G2 ($n)" > "$OUT/g2_run_$n.log" 2>&1 &
  sleep 5
done
wait
declare -A M7=([default]=R20261228-044147-m7-baseline-default-v2-candidate-eb38
               [selected]=R20261228-044154-m7-baseline-selected-v2-candidate-f4e7
               [history]=R20261228-044203-m7-baseline-history-v2-m6c_pilot-d9e9)
for n in default selected history; do
  run=$(head -1 "$OUT/g2_run_$n.log" | awk '{print $2}')
  echo "$n $run" >> "$OUT/g2_runs.txt"
  $PY sindy-bench/tools/compare_runs.py --ignore-metadata --json "$OUT/g2_compare_$n.json" \
      "$MAIN/results/runs/${M7[$n]}" "results/runs/$run" > "$OUT/g2_compare_$n.txt" 2>&1
  echo "$n compare_exit=$? $(tail -1 "$OUT/g2_compare_$n.txt")" >> "$OUT/g2.txt"
done

# ---- G3
$PY sindy-bench/tools/complexity_report.py --json "$OUT/g3_complexity.json" --md "$OUT/g3_complexity.md" > /dev/null 2>&1
$PY sindy-bench/tools/m8a_paired_perf.py --parent "$PARENT" --candidate "$CAND" --out "$OUT/g3_perf" \
    --rounds 5 --cpus 70 > "$OUT/g3_perf.txt" 2>&1
date -Iseconds > "$OUT/end.txt"
echo done
