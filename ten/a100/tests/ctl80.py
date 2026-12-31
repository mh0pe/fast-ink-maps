"""the waits the compiler wrote into each instruction (sm_80): clocks to stand still, barriers set and waited for"""
import re, sys
def read(p, pick):
    L = open(p).read().split('\n'); a = [i for i, l in enumerate(L) if 'Function :' in l and pick in l][0]; b = next((i for i in range(a + 1, len(L)) if 'Function :' in L[i]), len(L)); I = []
    for k in range(a, b):
        m = re.search(r'/\*([0-9a-f]{4,5})\*/\s+(.*?);\s*/\* 0x([0-9a-f]{16}) \*/', L[k])
        if m: h = re.search(r'/\* 0x([0-9a-f]{16}) \*/', L[k + 1]); c = int(h[1], 16) >> 41; I.append((int(m[1], 16), re.sub(r'\s+', ' ', m[2]), c & 15, c >> 4 & 1, c >> 5 & 7, c >> 8 & 7, c >> 11 & 63))
    return I
if __name__ == '__main__':
    I = read(sys.argv[1], sys.argv[2]); ix = [k for k, x in enumerate(I) if 'HMMA' in x[1]]; a = ix[int(sys.argv[3]) if len(sys.argv) > 3 else 0]
    for x in I[max(0, a - 12):a + int(sys.argv[4]) if len(sys.argv) > 4 else a + 60]: print(f'{x[1][:58]:58s} stall {x[2]:2d}{" y" if not x[3] else "  "} sets {"" if x[4] == 7 else "W" + str(x[4])}{"" if x[5] == 7 else " R" + str(x[5])} waits {"".join(str(q) for q in range(6) if x[6] >> q & 1)}')
