"""makes t15's ten.py work with its own steps on Ampere cards too (A100: sm_80). python edit80.py ten.py new_ten.py; stops if a place isn't found"""
import sys
c = open(sys.argv[1]).read()
def sub(a, b, n=1):
    global c; assert c.count(a) == n, (c.count(a), a[:160]); c = c.replace(a, b)
# ---- the libraries for these cards, and which parts of the readers have steps of their own on the card at hand
sub("LR = LW = None; CL =", "LR = LW = LF = LK = LS = LQ = LV = LN = LT = None; HAS = set(); CL =")
sub("            # library: its sources; all but the first are for Blackwell cards", "            # library: its sources; all but the first are for Blackwell cards\nKITS.update(flow80=('base.h', 'flow80.cu'), known80=('base.h', 'flow80.cu', 'known80.cu'), start80=('base.h', 'ampere.h', 'start80.cu'), begin80=('base.h', 'ampere_b.h', 'begin80.cu'), down80=('base.h', 'ampere_d.h', 'down80.cu'), mid80=('base.h', 'ampere_m.h', 'mid80.cu'), small80=('base.h', 'small80.cu'), stem80=('base.h', 'ampere_m.h', 'stem80.cu'), pos80=('base.h', 'ampere_m.h', 'pos80.cu'), tail80=('base.h', 'ampere_m.h', 'tail80.cu'), rise80=('base.h', 'ampere_b.h', 'rise80.cu'), low80=('base.h', 'ampere_b.h', 'low80.cu'), flat80=('base.h', 'flat80.cu', 'flat80_3.cu', 'lean80.cu', 'strip80.cu', 'all80.cpp'))            # for Ampere cards (A100)")
sub("LM, LD, LP, LR, LW\n", "LM, LD, LP, LR, LW, LF, LK, LS, LQ, LV, LN, LT\n")
sub("    if c == (10, 3):\n", "    if c == (10, 3):\n        HAS.update('flow flat start first begin mids up down3 down4 stem5 thin small focus page rise sizes'.split())\n")
sub("    l = ready('ten', f'{c[0]}{c[1]}')\n", """    if c == (8, 0):                                                             # what has steps of its own on this card; the rest goes the general way (ten.cu and the library's convolutions)
        L2, L3, L6, LF, LK, LS, LQ, LV, L8, L5, L4, LN, LT = (ready(n, '80') for n in ('flow80', 'start80', 'down80', 'begin80', 'mid80', 'small80', 'stem80', 'pos80', 'tail80', 'rise80', 'low80', 'known80', 'flat80')); mid80.setup(LK); small80.setup(LS); pos80.setup(LV); focus_.setup(L8); LQ.stem5x.argtypes = [P] + [i] * 6 + [P] * 5; HAS.update('flow start first fall pick down3 down4 mid bottom stem5 pos tail up mids flat'.split()); LF.pickx.argtypes = [P] + [i] * 5 + [f] + [P] * 6 + [i] + [P] * 3 + [i] + [P] * 4; LT.flowx.argtypes = LN.flowx.argtypes = L2.flowx.argtypes = [P] + [i] * 12 + [f] + [P] * 11; first_.types(L3); L3.alonex.argtypes = [P] + [i] * 6 + [P] * 4; L3.twox.argtypes = [P] + [i] * 8 + [f] + [P] * 8; L3.mixx.argtypes = [P] + [i] * 5 + [P, P, f, P, P, P, f, P]; L6.downx.argtypes = [P] + [i] * 12 + [f] + [P] * 8; types_up(P, i, f); LF.fallx.argtypes = [P] + [i] * 5 + [f] + [P] * 6 + [i, P, i] + [P] * 3
    l = ready('ten', f'{c[0]}{c[1]}')
""")
sub("from start import alone_table, two_table\n", "import start as start_, down as down_, start80, begin80, down80, mid80, small80, stem80, pos80, rise80, low80, flat80\n")
sub("s.v = (alone_table(w0).cuda(), two_table(w0, w1).cuda())", "t = start80 if ampere() else start_; s.v = (t.alone_table(w0).cuda(), t.two_table(w0, w1).cuda())")
sub("""        L5.statsx.argtypes = [P] + [i] * 5 + [P] * 5; L5.joinx.argtypes = [P] + [i] * 9 + [f] * 2 + [P] * 14; L5.bentx.argtypes = [P] + [i] * 7 + [f] + [P] * 7; L5.headx.argtypes = [P] + [i] * 6 + [f] + [P] * 5 + [f, P]
        L4.choosey.argtypes = [P] + [i] * 7 + [P, P, P, P, i, f] + [P] * 5 + [i] + [P] * 9\n""", "        types_up(P, i, f)\n")
sub("def lib():\n", """def types_up(P, i, f): L5.statsx.argtypes = [P] + [i] * 5 + [P] * 5; L5.joinx.argtypes = [P] + [i] * 9 + [f] * 2 + [P] * 14; L5.bentx.argtypes = [P] + [i] * 7 + [f] + [P] * 7; L5.headx.argtypes = [P] + [i] * 6 + [f] + [P] * 5 + [f, P]; L4.lookmid.argtypes = [P] + [i] * 4 + [P] * 5; L4.choosemid.argtypes = [P] + [i] * 4 + [f] + [P] * 12; L4.choosey.argtypes = [P] + [i] * 7 + [P, P, P, P, i, f] + [P] * 5 + [i] + [P] * 9
def lib():\n""")
sub("class Stack:\n", "def ampere(): return torch.cuda.get_device_capability()[0] == 8\nclass Stack:\n")
# ---- the wide layers' weights
sub("rk = L2.flowx(None, o.half, act, 0, 1, 384, 384, D, C, CO, KD, 1, CO // N,", "rk = L2.flowx(None, o.half, act, 0, 1, 384, 384, D, C, CO, KD, 1, CO // 8 if ampere() else CO // N,")
sub("*[None] * 11); assert rk in (1, 3),", "*[None] * 11)\n        if rk & 255 == 5: N = rk >> 8; s.V = W.reshape(CO // N, N // 8, 8, CI, 2, 8, KD, 9).permute(0, 3, 7, 6, 1, 4, 2, 5).contiguous().cuda(); s.step, s.other = (LN.flowx, (L2.flowx, s.V)) if KD == 3 else (s.step, s.other); return            # Ampere: a part has N answers; the sizes the readers have in a step written for them\n        assert rk in (1, 3),")
sub("if (CO, C, KD, D, act) in ((96, 96, 3, 4, 1), (256, 256, 3, 2, 1)):", "if LD is not None and (CO, C, KD, D, act) in ((96, 96, 3, 4, 1), (256, 256, 3, 2, 1)):")
sub("if o.half and CO == C in (128, 256) and (KD, D) == (1, 1):", "if LW is not None and o.half and CO == C in (128, 256) and (KD, D) == (1, 1):")
# ---- the flat layers on Ampere: a step for each size it does (flat80.cu), otherwise the general way
sub("    def __init__(s, o, w, D, act):\n        w = o.low(w);", "    def __init__(s, o, w, D, act, H=384):\n        w = o.low(w);")
sub("        s.step, s.other = L2.flowx, None\n", """        s.step, s.other, s.side = L2.flowx, None, False
        if KD == 1 and ampere(): assert Wide.flat(o, C, CO, H, act), ('no flat step for', CO, C, H, act); s.step, s.V, s.side = LT.flowx, flat80.pack6(w).contiguous().cuda(), CO % 16 != 0; return            # side: a half-empty block of 16 channels costs more than channels side by side
""")
sub("class Sheets:\n", """    @staticmethod
    def flat(o, C, CO, H, act): return bool(o.half) and LT is not None and LT.flowx(None, 1, act, 0, 1, H, H, 1, C, CO, 1, 1, CO // 8, 1e-5, *[None] * 11) == 6            # does the card's flat step know this layer?
class Sheets:
""")
sub("y, Q = s.flow(f1, x, P, n1, n2); x, P =", "y, Q = s.flow(f1, x, P, n1, n2, last=f1.side); x, P =")
# ---- V5. s.on: the parts with steps of their own
sub("super().__init__(half); s.fl = flow = bool(flow and L2 is not None);", "super().__init__(half); s.fl = flow = bool(flow and L2 is not None); s.on = HAS if flow else set();", 2)
sub("s.res2 = lambda bs: [(n(b.net[0]), Wide(s, b.net[2].weight, 1, 1), n(b.net[3]), Wide(s, b.net[6].weight, 1, 1)) if flow else", "s.res2 = lambda bs, H: [(n(b.net[0]), Wide(s, b.net[2].weight, 1, 1, H), n(b.net[3]), Wide(s, b.net[6].weight, 1, 1, H)) if 'flat' in s.on and (not ampere() or all(Wide.flat(s, *b.net[k].weight.shape[1::-1], H, 1) for k in (2, 6))) else"); sub("else s.res2(q.blocks)", "else s.res2(q.blocks, 24 << i)")
sub("s.v3, s.v4 = (shrink(s.low(q[2].weight).cpu(), 2).contiguous().cuda() if flow else None for q in (v.down3, v.down4))", "s.v3, s.v4 = ((down80 if ampere() else down_).shrink(s.low(q[2].weight).cpu(), 2).contiguous().cuda() if k in s.on else None for k, q in (('down3', v.down3), ('down4', v.down4)))")
sub("s.W5, s.W1 = (small_.blocks(s.w5), small_.blocks(wide(v.dec5.blocks))) if flow else (None, None)", "s.W5, s.W1 = (small_.blocks(s.w5), small_.blocks(wide(v.dec5.blocks))) if 'small' in s.on else (small80.blocks(s.w5), small80.blocks(wide(v.dec5.blocks))) if 'bottom' in s.on else (None, None)")
sub("[middle_.core(a) for a in s.f]) if flow else (None, None)", "[middle_.core(a) for a in s.f]) if 'focus' in s.on else (None, None)")
sub("; s.wp, s.wv = m.w_plain, m.w_volumetric\n", """; s.wp, s.wv = m.w_plain, m.w_volumetric; s.vf = None; s.fk = [mid80.core(a) for a in s.f] if 'mid' in s.on else None; s.pos = [pos80.start(a) for a in s.f] if 'pos' in s.on else None
        if 'tail' in s.on: s.ft = [focus_.tail(a) for a in s.f]
        if 'fall' in s.on: w1, w3 = s.low(v.stem3d[0].weight).cpu()[:, 0], s.low(v.zpool1.attn_conv[0].weight).cpu()[:, :16, :, 0, 0].permute(2, 0, 1); s.vf = (start80.alone_table(w1).cuda(), begin80.fall80(w1, w3, s.low(v.down2.weight).cpu()).cuda(), s.z[0]['zb'].cpu().contiguous(), begin80.pick80(w1, w3, s.low(v.zpool1.attn_conv[3].weight).cpu().flatten(1), s.low(v.zpool1.proj[0].weight).cpu().flatten(1)).cuda())
""")
sub("            if s.fl: o['h'], o['q'] = up(s.low(q.weight).float().flatten(1)), up(pieces(pr))", "            if 'mids' in s.on: o['h'], o['q'] = up(s.low(q.weight).float().flatten(1)), up((rise80.joined80 if ampere() else pieces)(pr))")
sub("up(stat(s.low(p.stats[0].weight))), up(joined(", "up((rise80.stat80 if ampere() else stat)(s.low(p.stats[0].weight))), up((rise80.joined80 if ampere() else joined)(")
sub("o['qm'] = up(deepm(", "o['qm'] = up((low80.deep80 if ampere() else deepm)("); sub("up(headm(s.low(q.weight).cpu().flatten(1))), up(pieces(pr))", "up((torch.Tensor.float if ampere() else headm)(s.low(q.weight).cpu().flatten(1))), up((rise80.joined80 if ampere() else pieces)(pr))")            # the last depth choice: ten.cu's own step wants its own tables
sub("if p['kind'] in (1, 2) and s.fl: assert", "if p['kind'] in (1, 2) and 'mids' in s.on: assert", 2)
sub("if p['kind'] == 0 and s.fl: e = L4.choosez", "if p['kind'] == 0 and 'pick' in s.on: e = LF.pickx(s.q, s.half, B, H, W, G, eps, ptr(g), ptr(b), x.t.data_ptr(), P, s.vf[3].data_ptr(), s.vf[2].data_ptr(), Gn, gn.data_ptr(), bn.data_ptr(), T, p['pn'][0], Q, Y.data_ptr(), F_.data_ptr(), s.over.data_ptr()); assert e == 0, e            # Ampere: from the picture itself\n        elif p['kind'] == 0 and 'begin' in s.on: e = L4.choosez")
sub("(L4.choosey if s.fl and p['kind'] == 3 else L.choosex)", "(L4.choosey if 'mids' in s.on and p['kind'] == 3 else L.choosex)")
sub("        if s.fl: R = s.sums(B, p['sn'][0]);", "        if 'up' in s.on: R = s.sums(B, p['sn'][0]);")
sub("        B = len(x); Pf = None\n        if s.fl:\n", "        B = len(x); Pf = None\n        if 'begin' in s.on:\n")
sub("        else: P1 = s.first(x, s.stem, 16, s.n1); y1", """        elif 'fall' in s.on:                                                    # Ampere: the first convolution's averages, then the first look and the first step down in one
            H, W = x.shape[2:]; G, g, b, eps = s.n1; d = lambda t: t.data_ptr(); P1, T1 = s.sums(B, G), s.sums(B, 16); e = L3.alonex(s.q, s.half, B, H, W, 16, G, d(x), d(s.vf[0]), P1, d(s.over)); assert e == 0, e
            f = Sheets(s, B, 8, 48, H // 2, W // 2); Pf = s.sums(B, s.e2[0][0][0]); e = LF.fallx(s.q, s.half, B, H, W, G, eps, d(g), d(b), d(x), P1, d(s.vf[1]), d(s.vf[2]), 16, T1, s.e2[0][0][0], d(f.t), Pf, d(s.over)); assert e == 0, e; K = [Stack(x, B, 16, 16, 16)]
        else: P1 = s.first(x, s.stem, 16, s.n1); y1""")
sub("if s.fl and c is s.d3[1]:", "if 'down3' in s.on and c is s.d3[1]:"); sub("elif s.fl and c is s.d4[1]:", "elif 'down4' in s.on and c is s.d4[1]:")
sub("small_.wide(L7, s.q, s.half, x, W, s.over)) if s.fl else", "small_.wide(L7, s.q, s.half, x, W, s.over)) if 'small' in s.on else (lambda x, w, W: small80.wide(LS, s.q, s.half, x, W, s.over)) if 'bottom' in s.on else")
sub("            if s.fl: y, P = s.rise(y.t if i > 1 else y, j,", """            if 'up' in s.on and ampere():                                       # sizes the flat step doesn't do go the general way
                y, P = s.rise(y if i == 1 else y.t if r is None else y.t.add_(r.t), j, s.u[i], p, s.u[i][3][0][0])
                if isinstance(s.u[i][3][0][1], Wide): (y, P), r = s.chain(y, P, s.u[i][3], s.hd[0] if i == 4 else s.u[i][3][0][0]), None
                else: y, r = s.flat2(y, s.u[i][3], P)
            elif 'up' in s.on: y, P = s.rise(y.t if i > 1 else y, j,""")
sub("    def flat2(s, x, blocks):\n", "    def flat2(s, x, blocks, P=None):\n"); sub("        x, y = s.as2(x), None\n        for n1, w1, n2, w2 in blocks:", "        x, y = x if isinstance(x, Stack) else s.as2(x), None\n        for n1, w1, n2, w2 in blocks:"); sub("for n1, w1, n2, w2 in blocks: x, P = s.gather(x, n1, y); y = s.bend(F.conv2d(s.apply(x, P, n1, 1), w1, padding=1), n2, 1); y = s.as2(F.conv2d(y, w2, padding=1))", "for n1, w1, n2, w2 in blocks: x, P = (x, P) if P is not None else s.gather(x, n1, y); y = s.bend(F.conv2d(s.apply(x, P, n1, 1), w1, padding=1), n2, 1); y = s.as2(F.conv2d(y, w2, padding=1)); P = None")
sub("            else: y = s.larger(y.t.add_(r.t) if i > 1 else y, j, s.u[i], p['jb']);", "            elif 'flat' in s.on: y = s.as2(s.larger(y.t if i > 1 else y, j, s.u[i], p['jb'])); y, P = s.chain(y, s.gather(y, s.u[i][3][0][0])[1], s.u[i][3], s.hd[0] if i == 4 else s.u[i][3][0][0])\n            else: y = s.larger(y.t.add_(r.t) if i > 1 else y, j, s.u[i], p['jb']);")
sub("        if s.fl:\n            B, C, H, W = y.t.shape;", "        if 'flat' not in s.on or r is not None: y, P = s.gather(y, s.hd[0], r)\n        if 'up' in s.on:\n            B, C, H, W = y.t.shape;")
sub("        y, P = s.gather(y, s.hd[0], r)\n        return", "        return")
sub("own = {} if not s.fl else dict(lv=lens(", "own = {} if 'stem5' not in s.on else dict(lv=(stem80.lens if ampere() else lens)(")
sub("dv=[(shrink(s.low(a.stem[i].weight).cpu(), 1)", "dv=[((down80.shrink if ampere() else shrink)(s.low(a.stem[i].weight).cpu(), 1)")
sub("P = s.sums(B, n[0]); e = L6.stem5x(", "P = s.sums(B, n[0]); e = (LQ if ampere() else L6).stem5x(")
sub("        if s.fl:\n            f = Sheets(s, B, 21, 16,", "        if 'stem5' in s.on:\n            f = Sheets(s, B, 21, 16,")
sub("for c, n2 in () if s.fl else a['st']:", "for c, n2 in () if 'stem5' in s.on else a['st']:"); sub("P = P if s.fl else s.gather(f, n)[1];", "P = P if 'stem5' in s.on else s.gather(f, n)[1];")
sub("        for c1, n1, c2, n2 in (a['b1'], a['b2']):\n", """        if s.fk:                                                                # Ampere: the four 3D layers in four launches; the last answer, what is added to it, its averages. Then how likely each layer is, and the shift
            (y, U, P), = mid80.middle(LK, s.q, s.half, [s.fk[k]], [f.t], s.sums, s.over); dz = focus_.ends(L8, s.q, s.half, [s.ft[k]], [(y, U, P)], s.over)[0]; return s.columns(x, 0, a['D'], dz, out), dz
        for c1, n1, c2, n2 in () if s.fk else (a['b1'], a['b2']):
""")
sub("; y = s.new(B, 72, 21, h, w); y[:, 64:] = a['pc'];", "; y = None if s.pos else s.new(B, 72, 21, h, w)\n        if s.pos: f = Stack(pos80.begin(LV, s.q, s.half, s.pos[k], n, f.t, P, B), B, 21, 64, 1)            # Ampere: averages, bend, the layer's 8 numbers and the 1x1x1 in one\n        else: y[:, 64:] = a['pc'];")
# ---- the planar net
sub("s.fe = [[(Wide(s, b.conv1.conv.weight, 1, 2) if c(b.conv1)[3] == 1 else None, Wide(s, b.conv2.conv.weight, 1, 2)) for b in q.blocks] if flow and q.blocks[0].conv2.conv.weight.shape[0] in s.WIDE else None for q in e.stages]", "s.fe = [[(Wide(s, b.conv1.conv.weight, 1, 2, 384 >> k) if c(b.conv1)[3] == 1 else None, Wide(s, b.conv2.conv.weight, 1, 2, 384 >> k)) for b in q.blocks] if 'flat' in s.on and (all(Wide.flat(s, *a.conv.weight.shape[1::-1], 384 >> k, 2) for b in q.blocks for a in (b.conv1, b.conv2)[c(b.conv1)[3] != 1:]) if ampere() else q.blocks[0].conv2.conv.weight.shape[0] in s.WIDE) else None for k, q in enumerate(e.stages)]")
sub("s.fp = [page_.blocks(q) if flow and q[0][1][0].shape[0] == 320", "s.fp = [page_.blocks(q) if 'page' in s.on and q[0][1][0].shape[0] == 320")
sub("s.v0 = page_.table(s.d[0][2][0]) if flow and s.d", "s.v0 = page_.table(s.d[0][2][0]) if 'page' in s.on and s.d")
sub("sizes_.pairs(s.d[-1][2][0]).cuda()) if flow else None", "sizes_.pairs(s.d[-1][2][0]).cuda()) if 'sizes' in s.on else None")
sub("s.vl = [rise_.level(q) if flow and k in (1, 2)", "s.vl = [rise_.level(q) if 'rise' in s.on and k in (1, 2)")
sub("isinstance(q[2], tuple) and q[2][3] == 2 and s.fe[1] and s.fe[1][0][0] is None, 'another net'", "isinstance(q[2], tuple) and q[2][3] == 2 and (s.fe[1] and s.fe[1][0][0] is None or 'flat' not in s.on), 'another net'")
sub("s.st = s.e[0] = None; s.e[1][0] = ((None, None, *q[0][2:]), (None, None, *q[1][2:]), None)", "s.st = s.e[0] = None; s.e[1][0] = ((None, None, *q[0][2:]), (None, None, *q[1][2:]) if s.fe[1] else q[1], None)")
sub("            assert begun is None\n", "            if begun: (y, Q, past), begun = begun, None; (c1, c2, _), *stage = stage; x = s.cn(s.apply(Stack(y.t.permute(0, 1, 4, 2, 3).reshape(B, y.C, y.H, y.W).contiguous(memory_format=CL[4]), B, 1, y.C, 1) if isinstance(y, Sheets) else y, Q, c1[2], 2), c2, 2, past.t)            # the second convolution of the block the start has begun, the general way\n")
sub("            if s.fl and left == 0: return s.rise(", "            if s.vr is not None and left == 0: return s.rise("); sub("            if s.fl and left == 1: n = c[2];", "            if s.vr is not None and left == 1: n = c[2];")
# ---- the planar nets' way up on Ampere: every level in one step (climb80.cu), the end (lift80.cu)
rep = sub
rep('import start as start_, ', 'import lift80, start as start_, '); rep('; L = L2 = L3 = ', '; L = LU = L2 = L3 = '); rep('    global L, L2, L3, ', '    global L, LU, L2, L3, ')
rep('KITS.update(flow80=', "KITS.update(lift80=('base.h', 'ampere_l.h', 'lift80.cu'), climb80=('base.h', 'ampere_l.h', 'climb80.cu'), flow80=")
rep('mid80.setup(LK); small80.setup(LS);', "LU = lift80.setup(ready('lift80', '80')); lift80.setup_climb(ready('climb80', '80')); HAS.add('lift'); mid80.setup(LK); small80.setup(LS);")
v = "in ((320, 256), (256, 128)) else None for k, q in enumerate(s.d)]"; rep(v, v + "; s.vu = [lift80.level(q) if 'lift' in s.on and s.half else None for q in s.d]")          # levels of the way up with a step of their own on Ampere cards
rep("            if s.vl[i] is not None: x, P = rise_.up(", """            if s.vu[i] is not None:                                             # Ampere: a level in one go, from raw answers to raw answers; behind the last level the bend and the head as well
                x, P = lift80.up(LU, s.q, s.half, x, P, n, s.vu[i], k, s.sums, s.over); n = c[2]
                if left == 0: return lift80.end(LU, s.q, s.half, x, P, n, *s.hl)
                continue
            if s.vl[i] is not None: x, P = rise_.up(""")
rep("            if s.vr is not None and left == 1: n = c[2]; x, P = s.gather(", "            if (s.vr is not None and left == 1) or (left and s.vu[i + 1] is not None): n = c[2]; x, P = s.gather(")
# ---- the library's own convolutions: always the pictures of eight squares, so that the last digits don't depend on how many squares are drawn at a time (eights.py)
rep("import ctypes, os, subprocess, tempfile, zlib, torch, torch.nn.functional as F\n", "import ctypes, os, subprocess, tempfile, zlib, torch, eights as F\n")
rep("        x = x[:, 0].float().contiguous(); B, _, H, W = x.shape; s.start(B); c = s.columns(", "        x = x[:, 0].float().contiguous(); B, _, H, W = x.shape; F.eight(B); s.start(B); c = s.columns(")
rep("    def __call__(s, x): x = x[:, 0].float().contiguous(); s.start(len(x)); g = s.net(", "    def __call__(s, x): x = x[:, 0].float().contiguous(); F.eight(len(x)); s.start(len(x)); g = s.net(")
open(sys.argv[2], 'w').write(c); print('ok', len(c))
