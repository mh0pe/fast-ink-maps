import re, collections, sys
sys.path.insert(0, '.'); import live80 as V
I = V.read(sys.argv[1], sys.argv[2]); D = [V.regs(s) for _, s in I]; st = [(k, s) for k, (_, s) in enumerate(I) if re.search(r'\bSTL', s)]; ld = collections.Counter(re.search(r'\[(.*?)\]', s)[1] for _, s in I if re.search(r'\bLDL', s))
print(len(I), 'instructions;', len(st), 'stores,', sum(ld.values()), 'loads'); seen = collections.defaultdict(list)
for k, s in st:
    place = re.search(r'\[(.*?)\]', s)[1]; r = [int(x) for x in re.findall(r'\bR(\d+)\b', s.split(',')[-1])]; wide = 4 if '128' in s else 2 if '64' in s else 1
    if not r: continue
    q = next((j for j in range(k - 1, -1, -1) if r[0] in D[j][0]), None); seen[place].append((k, wide, I[q][1][:58] if q is not None else '?'))
for p in sorted(seen, key=lambda x: int(x.split('0x')[-1], 16) if '0x' in x else 0): print(p, 'loaded', ld.get(p, 0), '|', ' || '.join(f'{k}{"x" + str(w) if w > 1 else ""} <- {t}' for k, w, t in seen[p][:4]), f'(+{len(seen[p]) - 4})' if len(seen[p]) > 4 else '')
