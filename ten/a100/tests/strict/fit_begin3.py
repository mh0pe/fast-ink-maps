"""begin's rise80.cu made ready for the checker (one pointer a declaration, shared arrays of bent and head inside the tracked memory). python fit_begin3.py from to"""
import sys
s = open(sys.argv[1]).read()
def sub(a, b, n=1):
    global s
    assert s.count(a) == n, (a, s.count(a)); s = s.replace(a, b)
sub('float4*const M=(float4*)(shm+2*NB_*16),*const S5=M+NM;', 'float4*const M=(float4*)(shm+2*NB_*16); float4*const S5=(float4*)(shm+(2*NB_+NM)*16);')
sub('const float4*const q=M+y*MX+h; float4*const o=S5+y*BX+h;', 'const Shp<float4> q=M+(y*MX+h); const Shp<float4> o=S5+(y*BX+h);')
sub('const float4*const q=S5+h*BX+bx,*const c0=M+(h+2)*MX+bx+2;', 'const Shp<float4> q=S5+(h*BX+bx); const Shp<float4> c0=M+((h+2)*MX+bx+2);')
sub('((uint2*)A)[(t+j*128)*2+1]=', '(Shp<uint2>(A))[(t+j*128)*2+1]=')
sub('((uint2*)A)[(by*BX+bx)*2]=p; ((uint4*)(A+NB_*16))[by*BX+bx]=z;', '(Shp<uint2>(A))[(by*BX+bx)*2]=p; (Shp<uint4>(A+NB_*16))[by*BX+bx]=z;')
sub('__shared__ I8 sc[2048]; float2*const nm=(float2*)sc;', 'char*const shm=emu_shm; I8*const sc=(I8*)(shm+0); float2*const nm=(float2*)(shm+0);')
sub('__shared__ float2 nm[64]; __shared__ float ab[64];', 'char*const shm=emu_shm; float2*const nm=(float2*)(shm+0); float*const ab=(float*)(shm+512);')
s = s.replace('GO(B*nb,256,q,', 's8_bytes=16384; GO(B*nb,256,q,')
open(sys.argv[2], 'w').write(s)
