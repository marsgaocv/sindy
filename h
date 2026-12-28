#!/usr/bin/env bash
# Harness entry point: runs the harness in the sindy-dev environment.
# PYTHONHASHSEED=0 makes evaluator-side scoring (which iterates over sets of term names)
# deterministic to the last bit (M7 v2 rescoring check; workers already set it).
export PYTHONHASHSEED="${PYTHONHASHSEED:-0}"
exec "${SINDY_DEV_PY:-$HOME/anaconda3/envs/sindy-dev/bin/python}" -m harness "$@"
