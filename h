#!/usr/bin/env bash
# Harness entry point: runs the harness in the sindy-dev environment.
exec "${SINDY_DEV_PY:-$HOME/anaconda3/envs/sindy-dev/bin/python}" -m harness "$@"
