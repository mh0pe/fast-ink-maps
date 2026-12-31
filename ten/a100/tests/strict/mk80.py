"""an A100 kernel for the checking stand-in: python mk80.py dir name.cu dst   -> dst/{name.cu, ampere.h, base.h, emu.h, strict80.h}; the assembler functions of the author's ampere.h are replaced by strict80.h's, shared-memory pointers become tracked ones"""
import re, sys, os, shutil
d, name, dst = sys.argv[1:4]; here = os.path.dirname(os.path.abspath(__file__)); os.makedirs(dst, exist_ok=True); shutil.copy(os.path.join(here, 'strict80.h'), dst); shutil.copy(os.path.join(here, '../common/emu.h'), dst); shutil.copy(os.path.join(d, 'base.h'), dst)
S = open(os.path.join(here, 'strict80.h')).read(); own = set(re.findall(r'(?m)^(?:template<[^>]*>+ )?static [\w<>]+ (\w+)[(<]', S)) | set(re.findall(r'\} static [\w<>]+ (\w+)\(', S)) | {'launch', 'units', 'fail_', 'mma', 'mma0', 'mma_from', 'mmaf', 'max2', 'add96', 'slope2', 'here', 'SHM', 'my_units', 'bell_ring', 'bell_wait', 'settled', '__syncwarp', 'warp_meet', 'grid2', 'together', 'pair', 'arrived', 'arrived1', 'sh_put2', 'sh_get2', 'two_', 'over_', 'fresh', 'where', 'mma_t', 'mma_t_from', 'any_lane', 'sh_2', 'sh_add', 'root', 'put_8', 'grid4t', 'from_lane', 'tell', 'look', 'look4', 'feeders', 'sh_at', 'put2', 'put1', 'get2', 'sh_put', 'sh_get', '__threadfence_block', 'PAUSE'}
def real(txt):
    """without the author's own stand-in: of #ifdef EMU ... #else ... #endif only the part for the card"""
    out = []; st = []
    for l in txt.split('\n'):
        t = l.strip()
        if t.startswith('#if'): st.append('emu' if re.match(r'#ifdef EMU\b', t) else 'card' if re.match(r'#ifndef EMU\b', t) else 'any'); drop = st[-1] != 'any'
        elif t.startswith('#else') and st and st[-1] in ('emu', 'card'): st[-1] = {'emu': 'card', 'card': 'emu'}[st[-1]]; drop = True
        elif t.startswith('#endif'): drop = st.pop() in ('emu', 'card')
        else: drop = 'emu' in st
        if not drop: out.append(l)
    return '\n'.join(out)
def strip(txt, what):
    out = []; skip = 0; bad = []; txt = real(txt)
    for l in txt.split('\n'):
        if skip > 0: skip += l.count('{') - l.count('}'); continue
        m = re.match(r'\s*(?:template<[^>]*>\s*)?(?:DEVX?|static)\s+(?:static\s+)?[\w<>]+[ *&]+(\w+)\s*(?:<\w+>)?\s*\(', l) or re.match(r'\s*#define (\w+)', l)
        if m and m.group(1) in own and not (m.group(1) == 'here' and 'asm' not in l): out.append('// ' + l[:60].replace('\\', '')); skip = max(0, l.count('{') - l.count('}')); continue
        if re.match(r'\s*#define MMA', l) or re.match(r'\s*template<class T> DEV (void|U4) (mma|mma0|mma_from|mmaf|max2|slope2)\(', l): continue
        if re.search(r'\basm\b', l): bad.append(l[:150])
        out.append(l)
    for b in bad: print('NOT KNOWN in', what, ':', b)
    return '\n'.join(out)
T = r'(uint4|uint2|float4|float2|float|I8|U4|U8|int)'
def track(s):
    n1 = n2 = 0; out = []
    for l in s.split('\n'):
        if not re.search(r'extern "C"|^static .*(launch|Norm )', l):
            l, k = re.subn(r'\b(const )?' + T + r'\*const (\w+)=\((const )?' + T + r'\*\)(?=\(*(?:shm|sh|ab)\b)', r'const Shp<\1\2> \3=(Shp<\4\5>)', l); n1 += k
        l = re.sub(r'\ball_groups\(', 's8_groups(', l); l = re.sub(r'(?<![\w.])line\(', 's8_line(', l)
        l = re.sub(r's8_line\(([^;]*?),(ab|\w+)\[([^\]]+)\],(\w+)\[([^\]]+)\]\)', lambda m: f's8_line({m[1]},wr({m[2]},{m[3]}),wr({m[4]},{m[5]}))' if m[2] == 'ab' else m[0], l)
        out.append(l)
    print('pointers tracked:', n1); return '\n'.join(out)
hs = [f for f in os.listdir(d) if f.endswith('.h') and f not in ('base.h', 'emu.h')]
for h in hs:
    t = open(os.path.join(d, h)).read(); u = strip(t, h)
    u = u.replace('#include "base.h"', '#include "base.h"\n#include "strict80.h"\ntemplate<class Q> static void s8_groups(Q&&sh,const I8*P,const Norm&o,int s){ for(int g=threadIdx.x;g<o.G;g+=blockDim.x){ float r,m; finish(P+((size_t)s*o.G+g)*3,o.N,o.cv,o.cm,o.eps,r,m); sh[g]=make_float2(r,m); } }\ntemplate<class Q> static void s8_line(Q&&sh,const Norm&o,int n,int c,float&a,float&b){ const float2 v=sh[c/n]; a=v.x*o.g[c]; b=__fmaf_rn(a,(o.cb?o.cb[c]:0.f)-v.y,o.b[c]); }', 1)
    open(os.path.join(dst, h), 'w').write(track(u))
s = strip(open(os.path.join(d, name)).read(), name)
if '#include "base.h"' in s:                                                    # a kernel that brings its own functions (no ampere.h)
    s = s.replace('#include "base.h"', '#include "base.h"\n#include "strict80.h"', 1); s = re.sub(r'extern __shared__ __align__\(128\) char (\w+)\[\];', r'SHM(\1)', s); s = re.sub(r'(?m)^(\s*)SHM;', r'\1char*const shm=emu_shm;', s).replace('#include "strict80.h"', '#include "strict80.h"\n#define PAUSE() emu::yield(5)', 1).replace('->uint4&{ return *(uint4*)(shm+at_); }', '{ return Ref<uint4>{(uint4*)(shm+at_)}; }').replace('((float2*)ab)[c]=', '((Shp<float2>)ab)[c]=')
for a_, b_ in (('S384', 64), ('S192', 64), ('S96', 32), ('S48', 32), ('MR256', 4)): s = re.sub(rf'(?m)^#define {a_} \d+$', f'#define {a_} {b_}', s)          # the flat layers: smaller pictures of the same kind, as in the author's stand-in
s = s.replace('->U8*{ return acc+', '->Shp<U8>{ return acc+').replace('->U4*{ return (U4*)(acc+(size_t)PT*TH*4)+', '->Shp<U4>{ return Shp<U4>(acc+(size_t)PT*TH*4)+').replace('U8*const d=slot(', 'const Shp<U8> d=slot(').replace('U4*const e=low(', 'const Shp<U4> e=low(')          # flat80: the slots of the averages
open(os.path.join(dst, name), 'w').write(track(s))
