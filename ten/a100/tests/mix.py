"""instructions of a kernel in the listing: how many, spills, and the mix inside the main turn (between the first and last barrier)"""
import re, sys, collections
for f in sys.argv[1:]:
    t = open(f).read(); 
    for m in re.finditer(r'\.text\.(\S*flow\S*)?\n?|Function : (\S+)', t): pass
    parts = re.split(r'Function : (\S+)', t)
    for name, body in zip(parts[1::2], parts[2::2]):
        if 'flow' not in name: continue
        L = [re.sub(r'\s+', ' ', x[1]) for x in re.finditer(r'/\*([0-9a-f]{4,5})\*/\s+(.*?);', body)]; L = [re.search(r'/\*[0-9a-f]{4,5}\*/\s+(.*?);', x.group(0))[1] for x in re.finditer(r'/\*[0-9a-f]{4,5}\*/\s+.*?;', body)]
        op = lambda s: re.sub(r'^@!?U?P\w+ ', '', s).split(' ')[0].split('.')[0]; c = collections.Counter(op(s) for s in L); regs = max([int(x) for s in L for x in re.findall(r'\bR(\d+)\b', s)] or [0])
        print(f, 'ADD' if re.search(r'Lb1E(3Any|5Known)|ELi1ELb1E', name) else 'plain', len(L), 'instr; regs', regs + 1, '; LDL', c['LDL'], 'STL', c['STL'], '| HMMA', c['HMMA'], 'LDSM', c['LDSM'], '| rest', ' '.join(f'{k}:{v}' for k, v in c.most_common(26) if k not in ('HMMA', 'LDSM')))
