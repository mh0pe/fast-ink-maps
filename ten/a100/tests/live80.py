"""how many registers are in use at each instruction of a compiled step (straight-line estimate over the control flow graph): where is the peak, and what lives there"""
import re, sys
def read(p, pick):
    L = open(p).read().split('\n'); a = [i for i, l in enumerate(L) if 'Function :' in l and pick in l][0]; b = next((i for i in range(a + 1, len(L)) if 'Function :' in L[i]), len(L)); I = []
    for k in range(a, b):
        m = re.search(r'/\*([0-9a-f]{4,5})\*/\s+(.*?);', L[k])
        if m: I.append((int(m[1], 16), re.sub(r'\s+', ' ', m[2]).strip()))
    return I
def regs(s):
    """(written, read) of one instruction, wide operands by the opcode"""
    p = re.match(r'(@!?U?P\w+ )?(\S+)\s*(.*)', s); op, rest = p[2], p[3]; o = [x.strip() for x in rest.split(',')]; w = 1; W, R = set(), set()
    n = lambda x: [int(q) for q in re.findall(r'\bR(\d+)\b', x)]
    def wide(x, k): return {r + j for r in n(x)[:1] for j in range(k)}
    if op.startswith('HMMA'): return wide(o[0], 4), wide(o[1], 4) | wide(o[2], 2) | wide(o[3], 4)
    if op.startswith('LDSM'): k = 4 if '.4' in op[-3:] or 'M88.4' in op else 2 if 'M88.2' in op else 1; return wide(o[0], k), set(n(o[1])[:1])
    if op.startswith(('LDS', 'LDG', 'LDL', 'LDC')) and 'LDGSTS' not in op: k = 4 if '128' in op else 2 if '.64' in op or 'U64' in op else 1; a = n(','.join(o[1:])); return wide(o[0], k), set(a) | ({x + 1 for x in a} if op.startswith('LDG') else set())
    if op.startswith(('ST', 'LDGSTS', 'ATOM', 'RED')): k = 4 if '128' in op else 2 if '64' in op else 1; a = n(o[0]); return set(), set(a) | {x + 1 for x in a} | {r + j for x in o[1:] for r in n(x)[:1] for j in range(k)}
    no = op.startswith(('ISETP', 'FSETP', 'PLOP3', 'BRA', 'BSYNC', 'BSSY', 'BAR', 'EXIT', 'CALL', 'RET', 'PSETP', 'UISETP', 'DSETP')); k = 2 if any(t in op for t in ('.WIDE', 'I2F.F64', 'DADD', 'DMUL', 'F2I.S64', 'F2I.U64', 'CS2R')) and 'CS2R.32' not in op else 1
    r = set(q for x in o[(0 if no else 1):] for q in n(x)); k and r.update(()) ; return (set() if no else wide(o[0], k)), r
def main(p, pick):
    I = read(p, pick); ad = {a: k for k, (a, _) in enumerate(I)}; N = len(I); nx = []; D = [regs(s) for _, s in I]
    for k, (a, s) in enumerate(I):
        m = re.search(r'\bBRA\b.*?(0x[0-9a-f]+)', s); t = ad.get(int(m[1], 16)) if m else None; pred = s.startswith('@'); g = []
        if 'EXIT' in s and not pred: pass
        elif m: g = ([t] if t is not None else []) + ([k + 1] if pred and k + 1 < N else [])
        elif k + 1 < N: g = [k + 1]
        nx.append(g)
    live = [set() for _ in I]; ch = True
    while ch:
        ch = False
        for k in range(N - 1, -1, -1):
            out = set().union(*[live[q] for q in nx[k]]) if nx[k] else set(); w, r = D[k]; new = (out if I[k][1].startswith('@') else out - w) | r
            if new != live[k]: live[k] = new; ch = True
    c = [len(x) for x in live]; print(N, 'instructions, most registers in use', max(c)); step = max(1, N // 60); print(' '.join(f'{k}:{max(c[k:k + step])}' for k in range(0, N, step)))
if __name__ == '__main__': main(sys.argv[1], sys.argv[2])
