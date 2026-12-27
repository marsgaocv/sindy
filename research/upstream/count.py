"""Count FEATURE_MATRIX.md rows by plan class, disposition and priority, and run consistency checks."""
import re, sys, collections
path = sys.argv[1]
rows, prs = [], []
for line in open(path):
    if not line.startswith("| "): continue
    cells = [c.strip() for c in line.strip().strip("|").split("|")]
    if not re.match(r"^[A-Z]{2,3}-M?\d+$", cells[0]): continue
    (prs if cells[0].startswith("PR-") else rows).append(cells)
ids = [r[0] for r in rows] + [r[0] for r in prs]
print("upstream rows", len(rows), "PR rows", len(prs), "dups", [i for i, c in collections.Counter(ids).items() if c > 1])
bad = [r[0] for r in rows if len(r) != 9] + [r[0] for r in prs if len(r) != 7]
print("bad column counts", bad)
cls = lambda s: s.split("(")[0].strip()
ismain = lambda r: "-M" in r[0]
for name, idx in (("CLASS", 5), ("DISP", 6), ("PRIO", 7)):
    c = collections.Counter((cls(r[idx]) if idx == 5 else r[idx], "main" if ismain(r) else "v210") for r in rows)
    print(name)
    for k in sorted({k for k, _ in c}):
        print(f"  {k}: v210={c[(k,'v210')]} main={c[(k,'main')]} tot={c[(k,'v210')]+c[(k,'main')]}")
print("areas", dict(collections.Counter(r[0].split("-")[0] for r in rows)))
print("PR prio", dict(collections.Counter(r[6] for r in prs)))
for r in rows:
    if cls(r[5]) in ("Core", "SciPath") and not r[6].startswith("native"): print("REQUIRED-nonnative", r[0], r[6])
    if r[6] == "omit-with-reason" and cls(r[5]) in ("Core", "SciPath"): print("REQUIRED-omitted", r[0])
    if r[6] == "deferred" and cls(r[5]) != "Deferred": print("DEFERRED-misuse", r[0])
