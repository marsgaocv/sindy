# Reproducibility and recovery

## Environments
Conda envs (outside the tree), exact `pip freeze` locks in `envs/<name>.txt`, checked by `./h doctor`.
```bash
conda create -n sindy-dev python=3.11 && ~/anaconda3/envs/sindy-dev/bin/pip install -r envs/sindy-dev.txt
conda create -n sindy-ref python=3.11 && ~/anaconda3/envs/sindy-ref/bin/pip install -r envs/sindy-ref.txt
conda create -n sindy-pilot python=3.11 && ~/anaconda3/envs/sindy-pilot/bin/pip install -r envs/sindy-pilot.txt \
    --extra-index-url https://download.pytorch.org/whl/cu121
```
Upstream reference: `/home/mars/sindy_upstream/pysindy` (full clone) and `pysindy-v2.1.0` (export of tag v2.1.0,
commit 1edf31260fc000692776b1f4259877e8b85e56e5), both write-protected. See `docs/reference/PINNED_REFERENCE.md`.

Private fixture: `mkdir -m 700 ~/sindy_private && echo HARMLESS-DUMMY-HIDDEN-FIXTURE > ~/sindy_private/dummy_hidden_case.txt`.

## Runs
Every run: `results/runs/<RUN_ID>/` with read-only `config.json` (protocol, hashes, code identity, env freeze
hash, expanded cases with task keys), `events.jsonl` (case journal), `cases/<task_key>.json` (atomic results),
`logs/`, `manifest.json` (sha256 of every file), `report.md`. Global events: `research/EXPERIMENT_LOG.jsonl`.

Task key = sha256(case, protocol hash, commit, dirty-hash of code paths, env freeze hash, adapter).

## Recovery
1. `./h status` lists `stale` (runner died) and `interrupted` (signal) runs.
2. `./h resume --run ID`: refuses if code, env or protocol changed; kills orphaned workers; marks in-flight
   attempts `case_abandoned`; reuses only results whose file hash matches the journal; reruns the rest.
   Failed and timed-out cases are final and are not retried.
3. If code changed, `./h abandon --run ID --reason ...` and start a new run. Nothing is deleted.
