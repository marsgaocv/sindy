import json,re,sys,glob,os,collections
root=sys.argv[1]
files=sorted(glob.glob(root+'/*.ipynb')+glob.glob(root+'/*/example.ipynb'))
pat=re.compile(r'\bps\.(\w+)|\bpysindy(?:\.\w+)*\s+import\s+([\w, ()\n]+)')
for f in files:
    nb=json.load(open(f))
    cells=nb['cells']
    code=''.join(''.join(c['source']) for c in cells if c['cell_type']=='code')
    md=[l.strip() for c in cells if c['cell_type']=='markdown' for l in ''.join(c['source']).splitlines() if l.startswith('#')]
    names=collections.Counter()
    for m in re.finditer(r'\bps\.(\w+)',code): names[m.group(1)]+=1
    for m in re.finditer(r'from pysindy[\w.]* import \(?([\w,\s]+)\)?',code):
        for n in re.split(r'[,\s]+',m.group(1)):
            if n: names[n]+=1
    data=set(re.findall(r'["\']([^"\']+\.(?:mat|npy|npz|txt|csv|h5|pkl|dat))["\']',code))
    other=set(re.findall(r'^\s*(?:import|from)\s+(\w+)',code,re.M))
    print('=='+os.path.relpath(f,root), 'cells',len(cells),'codecells',sum(c['cell_type']=='code' for c in cells))
    print('  title:', md[:1], 'headings:', ' | '.join(md[1:14]))
    print('  pysindy:', ', '.join(sorted(names)))
    print('  data:', sorted(data))
    print('  imports:', sorted(other))
