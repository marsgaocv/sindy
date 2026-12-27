import json, re, sys, os
root = sys.argv[1]
files = {
 "T-core":"test/test_pysindy.py","T-ctrl":"test/test_sindyc.py","T-lib":"test/test_feature_library.py",
 "T-diff":"test/test_differentiation.py","T-opt":"test/test_optimizers/test_optimizers.py",
 "T-trap":"test/test_optimizers/test_trapping.py","T-cplx":"test/test_optimizers_complexity.py",
 "T-dt":"test/test_scikit_time.py","T-axes":"test/utils/test_axes.py","T-utils":"test/utils/test_utils.py",
 "T-odes":"test/utils/test_odes.py","T-conf":"test/conftest.py",
 "E1":"examples/1_feature_overview/example.py","Et1":"examples/tutorial_1/example.py","Et2":"examples/tutorial_2/example.py",
 "E4":"examples/4_scikit_learn_compatibility.ipynb","E5":"examples/5_differentiation/example.py",
 "E6":"examples/6_deeptime_compatibility.ipynb","E9":"examples/9_sindypi_with_sympy.ipynb",
 "E10":"examples/10_PDEFIND_examples.ipynb","E11":"examples/11_SSR_FROLS_examples.ipynb",
 "E12":"examples/12_weakform_SINDy_examples.ipynb","E13":"examples/13_ensembling.ipynb","E15":"examples/15_pysindy_lectures.ipynb",
}
text = {}
for k,f in files.items():
    p=os.path.join(root,f)
    if f.endswith(".ipynb"):
        nb=json.load(open(p)); text[k]="\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"]=="code")
    else: text[k]=open(p).read()
    # include helper files for tutorials/5
    d=os.path.dirname(p)
    if k in("E5","Et2"):
        for h in ("utils.py","example_data.py"):
            hp=os.path.join(d,h)
            if os.path.exists(hp): text[k]+= "\n"+open(hp).read()
for line in open(sys.argv[2]):
    line=line.rstrip("\n")
    if not line or line.startswith("#"): continue
    key, pat = line.split("\t",1)
    rx=re.compile(pat)
    hits=[f"{k}({len(rx.findall(v))})" for k,v in text.items() if rx.search(v)]
    print(f"{key}\t{' '.join(hits) if hits else 'none'}")
