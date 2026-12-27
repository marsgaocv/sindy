#!/usr/bin/env bash
# M2 pilot driver: sequential runs (no core sharing between runs). Logs run IDs to stdout.
set -u
cd "$(dirname "$0")/.."
run() { ./h bench --protocol "experiments/$1.yaml" --adapter "$2" --note "$3" 2>&1 | head -1; }
run m1-reference-baseline-v1 proto_numpy "M2 differential vs reference (numpy prototype)"
run m1-reference-baseline-v1 proto_torch "M2 differential vs reference (torch prototype, CPU)"
run m2-pilot-cpu-v1 proto_numpy "M2 pilot CPU numpy (1st)"
run m2-pilot-cpu-v1 proto_torch "M2 pilot CPU torch"
run m2-pilot-cpu-v1 proto_numpy "M2 pilot CPU numpy (2nd, order/drift check)"
run m2-pilot-cpu-t8-v1 proto_numpy "M2 pilot CPU 8 threads numpy"
run m2-pilot-cpu-t8-v1 proto_torch "M2 pilot CPU 8 threads torch"
run m2-pilot-cpu-f32-v1 proto_numpy "M2 pilot CPU float32 numpy"
run m2-pilot-cpu-f32-v1 proto_torch "M2 pilot CPU float32 torch"
run m2-pilot-gpu-v1 proto_torch "M2 pilot GPU float64"
run m2-pilot-gpu-f32-v1 proto_torch "M2 pilot GPU float32"
echo ALL-DONE
