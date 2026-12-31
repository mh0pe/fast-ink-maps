"""mistakes planted into lift80.cu, one at a time, compiled for the stand-in: the tests must notice each. plant_lift80.py [first letters of names]"""
import subprocess, sys, os, time
H = os.path.dirname(os.path.abspath(__file__)); src = open(H + '/lift80.cu').read(); W = os.environ.get('WORK', H)
M = [  # name, old, new
 ('rise: K box one place too far at the edge', "if(y>=0&&x>=0&&y<l.H&&x<l.W) ask16(z,K+", "if(y>=0&&x>=0&&y<=l.H&&x<l.W) ask16(z,K+"),
 ('rise: line up and down not turned', "(U4)((d&1?5-n:n)*E+dx/2)*16", "(U4)(n*E+dx/2)*16"),
 ('rise: middle column with the wrong halves', "u1=pu+(e_?1:11)*16", "u1=pu+(e_?1:10)*16"),
 ('rise: place below outside the picture not zero', "const U4 z=in>>c&1?pack<T>", "const U4 z=true?pack<T>"),
 ('rise: a square keeps the old averages', "if(s!=A.sq) enter(A,s);", "if(A.sq<0) enter(A,s);"),
 ('rise: part K announced before it is there', "if(got){ here<0>(); settled(); bell_ring(kready(Z.m),256); }", "if(got){ settled(); bell_ring(kready(Z.m),256); }"),
 ('rise: next region overwrites the one in use', "if(n>0) bell_wait(uused(A.m),256); T_(10)", "T_(10)"),
 ('rise: sums of one pair of channels kept', "for(int e=0;e<8;++e) m[e]=q[e]=0;", "for(int e=0;e<7;++e) m[e]=q[e]=0;"),
 ('rise: shift of the neighbour channel', "c0[h][1]=c0[h][3]=__uint_as_float(sh_4(z+4));", "c0[h][1]=c0[h][3]=__uint_as_float(sh_4(z));"),
 ('lift: a square keeps the old averages', "if(NRM&&s!=sq){", "if(NRM&&sq<0){"),
 ('lift: upper line one off', "+2*y+ps/2)*(H/16)", "+2*y+1-ps/2)*(H/16)"),
 ('cross: lines loaded too late', "if(dy==2&&u>=5&&dx<2) line_(dx+1,u-5);", "if(dy==2&&u>=6&&dx<2) line_(dx+1,u-6);"),
 ('cross: barrier before waiting for the copies', "if(more_==2) here<2>(); else if(more_==1) here<1>(); else here<0>(); __syncthreads(); T_(0)", "__syncthreads(); if(more_==2) here<2>(); else if(more_==1) here<1>(); else here<0>(); T_(0)"),
 ('cross: sums not started afresh', "multiply(slot*QB,now.run==0,", "multiply(slot*QB,n==0,"),
 ('cross: too large not marked', "over+a.s); };", "over+0); };"),
 ('last: odd and even places swapped', "u[h]=x[(h*2+(p&1))*8];", "u[h]=x[(h*2+(~p&1))*8];")]
only = sys.argv[1:]
def go(n, a, b):
    k = src.count(a); assert k >= 1, n; f = W + '/plant_%d' % os.getpid(); open(f + '.cu', 'w').write(src.replace(a, b, 1)); r = subprocess.run(['./cc_emu.sh', f + '.so', f + '.cu'], cwd=H, capture_output=True, text=True, env={**os.environ, 'CPATH': H})
    if r.returncode: return 'does not compile: ' + r.stderr[:200]
    t = time.time()
    try: r = subprocess.run([sys.executable, '-B', 't_lift80.py', f + '.so', 'level,end,flag,place'], cwd=H, capture_output=True, text=True, timeout=150); bad = sum(l.startswith('BAD') for l in r.stdout.splitlines()); how = f'{bad} tests BAD' if r.returncode == 1 and bad else 'stopped: ' + (r.stderr.strip().splitlines() or ['?'])[-1][:100] if r.returncode else 'NOT NOTICED'
    except subprocess.TimeoutExpired: how = 'stands still (noticed)'
    return how + f' ({time.time() - t:.0f} s)'
for n, a, b in [('nothing planted', 'x', 'x')] + M:
    if not only or any(n.startswith(o) for o in only): print(f'{n:50s} {go(n, a, b)}', flush=True)
