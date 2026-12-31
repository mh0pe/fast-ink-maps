"""how the ordinary instructions lie between the matrix instructions, in one stretch between barriers"""
import re, sys, collections
t = open(sys.argv[1]).read(); parts = re.split(r'Function : (\S+)', t); k = int(sys.argv[2]); seg = int(sys.argv[3])
name, body = [(a, b) for a, b in zip(parts[1::2], parts[2::2]) if 'flow' in a][k]
L = [m[1] for m in re.finditer(r'/\*[0-9a-f]{4,5}\*/\s+(.*?);', body)]; s = 0; out = []
for x in L:
    if re.search(r'\bBAR\b', x) and 'ARRIVE' not in x: s += 1
    if s == seg: out.append(x.strip())
op = lambda s: re.sub(r'^@!?U?P\w+ ', '', s).split(' ')[0]
run = []; line = []; n = 0
for x in out:
    o = op(x)
    if o.startswith('HMMA'):
        if run: line.append(f'[{len(run)}]' if len(sys.argv) < 5 else '[' + ' '.join(run) + ']'); run = []
        line.append('H'); n += 1
    else: run.append(o.split('.')[0])
s = ''.join(line); s = re.sub(r'H+', lambda m: f' H{len(m[0])} ', s); print(name[:30], len(out), 'instructions,', n, 'matrix'); print(s[:int(sys.argv[5]) if len(sys.argv) > 5 else 3500])
