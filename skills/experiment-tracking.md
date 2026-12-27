# Skill: experiment tracking (v1)
**Inputs:** any experiment, attempt or decision.
**Allowed:** append to journals via the harness (`harness/events.py`); never hand-edit past events.
**Checks:** `./h validate` passes; each attempt has parent revision + patch hash; failures go to `research/FAILURES.md`; unmeasured cells marked, never interpolated; missing telemetry recorded as `"unavailable"`.
**Output:** updated `research/NEXT.md` with one concrete next command at every handoff.
