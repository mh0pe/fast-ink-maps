"""where spills lie: each stack store or load with the number of matrix instructions since the last barrier, by stretch between barriers"""
import re, sys, collections
t = open(sys.argv[1]).read(); parts = re.split(r'Function : (\S+)', t); k = int(sys.argv[2]) if len(sys.argv) > 2 else 0
name, body = [(a, b) for a, b in zip(parts[1::2], parts[2::2]) if 'flow' in a][k]
L = [m[1] for m in re.finditer(r'/\*[0-9a-f]{4,5}\*/\s+(.*?);', body)]; seg = 0; mm = 0; out = []; tot = []
for n, s in enumerate(L):
    if re.search(r'\bBAR\b', s): tot.append((seg, mm)); seg += 1; mm = 0
    if 'HMMA' in s: mm += 1
    if re.search(r'\b(STL|LDL)\b', s): out.append((seg, mm, n, s.strip()))
tot.append((seg, mm)); print(name[:40], len(L), 'instructions; stretches (matrix instructions):', tot)
c = collections.Counter((a, 'STL' if 'STL' in s else 'LDL') for a, _, _, s in out); print(sorted(c.items()))
if len(sys.argv) > 3: [print(*x) for x in out[:int(sys.argv[3])]]
