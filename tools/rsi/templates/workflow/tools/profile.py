"""Profile a Python statement or script inside the trial (agent's own measurement tool).

    python ../workflow/tools/profile.py -s "import sindy; ..."     # cProfile a statement
    python ../workflow/tools/profile.py path/to/script.py          # cProfile a script
    python ../workflow/tools/profile.py --time -s "..." -n 7       # median wall time of n repeats

The evaluator does not use this tool; its timings come from its own frozen harness.
"""
import argparse
import cProfile
import pstats
import runpy
import statistics
import sys
import time


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("script", nargs="?")
    ap.add_argument("-s", "--statement")
    ap.add_argument("--time", action="store_true")
    ap.add_argument("-n", type=int, default=7)
    ap.add_argument("--top", type=int, default=25)
    a = ap.parse_args(argv)
    if not (a.script or a.statement):
        ap.error("give a script or -s STATEMENT")

    def run():
        if a.statement:
            exec(compile(a.statement, "<statement>", "exec"), {"__name__": "__main__"})
        else:
            runpy.run_path(a.script, run_name="__main__")

    if a.time:
        run()                                           # warm-up
        ts = []
        for _ in range(a.n):
            t0 = time.perf_counter()
            run()
            ts.append(time.perf_counter() - t0)
        print(f"median {statistics.median(ts):.6f} s over {a.n} repeats")
        return 0
    prof = cProfile.Profile()
    prof.runcall(run)
    pstats.Stats(prof, stream=sys.stdout).sort_stats("cumulative").print_stats(a.top)
    return 0


if __name__ == "__main__":
    sys.exit(main())
