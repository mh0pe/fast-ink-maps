"""lift80.cu made ready for the checker: arrays in shared memory through one tracked pointer each. python fit_lift80.py from to"""
import sys
s = open(sys.argv[1]).read()
def sub(a, b, n=1):
    global s
    assert s.count(a) == n, (a, s.count(a)); s = s.replace(a, b)
sub('((float*)(shm+RSU))[t]=', '((Shp<float>)(shm+RSU))[t]=')
sub('((float*)(shm+G::SB))[t]=', '((Shp<float>)(shm+G::SB))[t]=')
sub('for(int c=t;c<CI;c+=256) line(f,o,CI/o.G,c,((float*)(shm+G::AB))[c],((float*)(shm+G::AB))[CI+c]);', 'float*const ab=(float*)(shm+G::AB); for(int c=t;c<CI;c+=256) line(f,o,CI/o.G,c,ab[c],ab[CI+c]);')
sub('__shared__ float2 nm[32]; __shared__ float ab[64];', 'char*const shm=emu_shm; float2*const nm=(float2*)(shm+0); float*const ab=(float*)(shm+256);')
sub('I8*const z=tot+channel(e)*3;', 'const Shp<I8> z=tot+channel(e)*3;', 1); sub('I8*const z=tot+c*3,*const d=P+', 'const Shp<I8> z=tot+c*3; I8*const d=P+')
open(sys.argv[2], 'w').write(s)
