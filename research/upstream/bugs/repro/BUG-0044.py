"""Shipped example notebooks call constructors with v1-only keyword arguments (REF-0003)."""
import inspect
import json
import os
import re
from _common import header, result, not_applicable

ps = header("BUG-0044", "example notebooks use keyword arguments that the installed API rejects")
here = os.path.dirname(os.path.abspath(ps.__file__))
if "/sindy_upstream/pysindy/" in here:
    ex = "/home/mars/sindy_upstream/pysindy/examples"
elif ps.__version__ == "2.1.0":
    ex = "/home/mars/sindy_upstream/pysindy-v2.1.0/examples"
else:
    not_applicable(f"no example tree available for pysindy {ps.__version__}")
from pysindy.deeptime import SINDyEstimator
targets = {"SINDy": ps.SINDy, "SR3": ps.SR3, "PDELibrary": ps.PDELibrary,
           "SINDyEstimator": SINDyEstimator, "WeakPDELibrary": ps.WeakPDELibrary}
pat = re.compile(r"\b(" + "|".join(targets) + r")\(\s*((?:[^()]|\([^()]*\))*)\)")
bad = {}
for fn in sorted(os.listdir(ex)):
    path = os.path.join(ex, fn)
    if not fn.endswith(".ipynb"):
        continue
    nb = json.load(open(path))
    src = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    for name, args in pat.findall(src):
        params = inspect.signature(targets[name].__init__).parameters
        if any(p.kind == p.VAR_KEYWORD for p in params.values()):
            continue
        top = args
        while re.search(r"\([^()]*\)|\[[^\[\]]*\]|\{[^{}]*\}", top):  # keep top-level kwargs only
            top = re.sub(r"\([^()]*\)|\[[^\[\]]*\]|\{[^{}]*\}", "", top)
        top = re.sub(r"(\"[^\"]*\"|'[^']*')", "", top)
        for kw in re.findall(r"(?:^|,)\s*(\w+)\s*=(?!=)", top):
            if kw not in params:  # independent check: the installed signature
                bad.setdefault(fn, set()).add(f"{name}({kw}=)")
for fn, kws in bad.items():
    print(f"{fn}: {sorted(kws)}")
print(f"{len(bad)} notebook(s) pass keyword arguments absent from the installed signatures")
result(len(bad) > 0)
