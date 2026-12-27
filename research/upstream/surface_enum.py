import ast, sys, os
root = sys.argv[1]
for dp, dn, fn in sorted(os.walk(os.path.join(root, "pysindy"))):
    for f in sorted(fn):
        if not f.endswith(".py"): continue
        p = os.path.join(dp, f); rel = os.path.relpath(p, root)
        tree = ast.parse(open(p).read())
        print("=====", rel)
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                bases = [ast.unparse(b) for b in node.bases]
                print(f"C {node.lineno} class {node.name}({', '.join(bases)})")
                for m in node.body:
                    if isinstance(m, (ast.FunctionDef,)):
                        if m.name.startswith("_") and m.name not in ("__init__","__call__","__add__","__mul__","__rmul__"): continue
                        deco = [ast.unparse(d) for d in m.decorator_list]
                        print(f"   M {m.lineno} {'@'+','.join(deco)+' ' if deco else ''}{m.name}({ast.unparse(m.args)})")
            elif isinstance(node, ast.FunctionDef):
                if node.name.startswith("_"): 
                    print(f"  _f {node.lineno} {node.name}")
                    continue
                print(f"F {node.lineno} def {node.name}({ast.unparse(node.args)})")
