"""mistakes planted into climb80.cu, one at a time, compiled for the stand-in: the tests must notice each. plant_climb80.py [part/of | first letters of names]"""
import subprocess, sys, os, time
H = os.path.dirname(os.path.abspath(__file__)); src = open(H + '/climb80.cu').read(); W = os.environ.get('WORK', H); LIFT = os.environ.get('LIFT', 'lift80_emu.so')          # lift80.cu for the stand-in (cc_emu.sh lift80_emu.so lift80.cu)
M = [  # name, old, new
 ('a square keeps the old averages of X', 'if(s!=sq){ sq=s;', 'if(sq<0){ sq=s;'),
 ('lines above and below swapped for the odd lines', 'a_*10+b_)*16)', 'b_*10+a_)*16)'),
 ('place across one column off', 'auto col=[&](int l){ const int q=b_+l;', 'auto col=[&](int l){ const int q=1-b_+l;'),
 ('a place outside across not zero', 'out=kf>>(5*e)&31; if(!out) ask16', 'out=0; if(!out) ask16'),
 ('a place outside below not zero', 'if(!in) v.x=v.y=0;', ''),
 ('barrier before waiting for the copies', 'if(q==QA) here<1>();', 'if(q==QX-1) here<2>();'),
 ('shifts of the next answers too early', 'shifts(og);          // the answers before have left: the shifts for these', 'shifts(more?nx.og:og);'),
 ('shift of the upper edge for every line', 'v.sb[0]=q_+(cy==0&&!a_?0:3)*NO*4;', 'v.sb[0]=q_+(!a_?0:3)*NO*4;'),
 ('shift of the lower edge forgotten', 'v.sb[2]=q_+(cy==RX-1&&a_?6:3)*NO*4;', 'v.sb[2]=q_+3*NO*4;'),
 ('left edge taken for the right one', 'const int q=wq,s=q/PER,cy=q%PER/RX,cx=q%RX,sx=b_==0&&cx==0&&i/4==0?0:b_&&cx==RX-1&&i/4==7?2:1;', 'const int q=wq,s=q/PER,cy=q%PER/RX,cx=q%RX,sx=b_==0&&cx==0&&i/4==0?2:b_&&cx==RX-1&&i/4==7?0:1;'),
 ('sums not handed over at a new square', 'if(v.s!=ts||v.c!=tc){ hand(); ts=v.s; tc=v.c; } }\n    auto slice', 'if(ts<0||v.c!=tc){ hand(); ts=v.s; tc=v.c; } }\n    auto slice'),
 ('sums kept after they were handed over', 'sh_put(z,make_uint4(0,0,0,0)); } };\n  for(int k=0', 'if(i>=16) sh_put(z,make_uint4(0,0,0,0)); } };\n  for(int k=0'),
 ('last block of answers does not leave', 'if(wq>=0){ Gone v; find(v);', 'if(wq>=0&&blockIdx.x+1<gridDim.x){ Gone v; find(v);'),
 ('sum of squares of one lane pair lost', 'v.m[4+c]=new_?y[e]*y[e]:__fmaf_rn(y[e],y[e],v.m[4+c]);', 'v.m[4+c]=new_?y[e]*y[e]:__fmaf_rn(y[e],e==3?0.f:y[e],v.m[4+c]);'),
 ('too large not marked', 'atomicAdd(over+v.s,1);', 'atomicAdd(over+0,1);'),
 ('answers of a lane pair in the other line', '(p+(e&1)*4)*LS', '(p+(~e&1)*4)*LS'),
 ('second run asked for twice', 'turn(below,N0(),N0(),N2(),N0(),og,1,0,true);', 'turn(below,N0(),N0(),N2(),N0(),og,0,0,true);'),
 ('next item bends with the old averages', 'if(more) scale(nx);', '')]
a = sys.argv[1:]; part = tuple(map(int, a[0].split('/'))) if a and '/' in a[0] else (0, 1); only = [] if part != (0, 1) else a
def go(n, a, b):
    k = src.count(a); assert k == 1 or a == b, n; f = W + '/plant_%d' % os.getpid(); open(f + '.cu', 'w').write(src.replace(a, b, 1)); r = subprocess.run(['./cc_emu.sh', f + '.so', f + '.cu'], cwd=H, capture_output=True, text=True, env={**os.environ, 'CPATH': H})
    if r.returncode: return 'does not compile: ' + r.stderr[:200]
    t = time.time(); run = lambda levels, what: subprocess.run([sys.executable, '-B', 't_climb80.py', f'{LIFT}+{f}.so+{levels}', what], cwd=H, capture_output=True, text=True, timeout=170)
    try:
        r = run('128-64,64-32', 'clean,flag,place')
        if not r.returncode: r = run('256-128', 'clean')                                   # a level with two groups of answers
        bad = sum(l.startswith('BAD') for l in r.stdout.splitlines()); how = f'{bad} tests BAD' if r.returncode == 1 and bad else 'stopped: ' + (r.stderr.strip().splitlines() or ['?'])[-1][:100] if r.returncode else 'NOT NOTICED'
    except subprocess.TimeoutExpired: how = 'stands still (noticed)'
    return how + f' ({time.time() - t:.0f} s)'
for k, (n, a, b) in enumerate([('nothing planted', 'x', 'x')] + M):
    if k % part[1] == part[0] and (not only or any(n.startswith(o) for o in only)): print(f'{n:50s} {go(n, a, b)}', flush=True)
