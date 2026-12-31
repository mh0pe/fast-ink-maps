"""the launch list of a run (v5.txt) in groups: which part of the reader a launch belongs to, by the order of the launches"""
import sys, re, collections
L = [(float(l.split()[0]), l.split(' ', 1)[1].strip()) for l in open(sys.argv[1])]; kind = collections.Counter(); num = collections.Counter()
def short(n):
    m = re.match(r'(?:void )?(\w+)', n); k = m.group(1) if m else n[:20]
    if 'cudnn' in n or 'gemm' in n or 'xmma' in n: return 'library convolution'
    return re.sub(r'\(.*', '', n.replace('void ', ''))[:44]
for t, n in L: kind[short(n)] += t; num[short(n)] += 1
print(f'{sum(t for t, _ in L):.2f} ms, {len(L)} launches'); print('\n'.join(f'{t:7.3f} {num[k]:3d} {k}' for k, t in kind.most_common(60)))
