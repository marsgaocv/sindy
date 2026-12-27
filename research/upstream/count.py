import re, sys, collections
rows=[]
for line in open(sys.argv[1]):
    if not line.startswith("| "): continue
    cells=[c.strip() for c in line.strip().strip("|").split("|")]
    if not re.match(r"^[A-Z]{3}-(M?\d+)$", cells[0]): continue
    if cells[0].startswith("PR-"): continue
    rows.append(cells)
ids=[r[0] for r in rows]
dups=[i for i,c in collections.Counter(ids).items() if c>1]
print("rows",len(rows),"dups",dups)
for r in rows:
    if len(r)!=8: print("BADCOLS",r[0],len(r))
def cls(s):
    s=s.split("(")[0].strip()
    return s
main=lambda r: "-M" in r[0]
pc=collections.Counter(); dc=collections.Counter(); area=collections.Counter()
for r in rows:
    k=("main" if main(r) else "v210")
    pc[(cls(r[5]),k)]+=1; dc[(r[6].strip(),k)]+=1; area[r[0].split("-")[0]]+=1
for name,c in (("CLASS",pc),("DISP",dc)):
    print(name)
    for key in sorted(set(x for x,_ in c)):
        print(f"  {key}: v210={c[(key,'v210')]} main={c[(key,'main')]} tot={c[(key,'v210')]+c[(key,'main')]}")
print(dict(area))
print("main-only", sum(main(r) for r in rows))
# Core rows not native
for r in rows:
    if cls(r[5]) in("Core","SciPath") and not r[6].startswith("native"): print("CORE-nonnative",r[0],r[5],r[6])
for r in rows:
    if r[6]=="omit-with-reason" and cls(r[5]) in ("Core","SciPath"): print("OMIT-core",r[0])
pr=sum(1 for l in open(sys.argv[1]) if l.startswith("| PR-"))
print("PR rows",pr)
