These two case files were written by sandboxed workers after the lead stopped this run's runner
(2026-12-29 16:10, F-0026), so the run journal has no case_end for them. They were moved out of
cases/ so `./h validate` keeps treating cases/ as journal-backed; they are kept unchanged here as
evidence and are not results of this (stopped, superseded) run.
