"""tail80.cu made ready for the checker: one pointer a declaration, reads of 16 bytes and of the sums through tracked pointers. python fit_tail.py from to"""
import sys, re
s = open(sys.argv[1]).read()
def sub(a, b, n=1):
    global s
    assert s.count(a) == n, (a, s.count(a)); s = s.replace(a, b)
sub('float*const tt=(float*)(shm+KN),*const uu=(float*)(shm+KN+KT),*const pp=(float*)(shm+KN+KT+KU+KW);', 'float*const tt=(float*)(shm+KN); float*const uu=(float*)(shm+KN+KT); float*const pp=(float*)(shm+KN+KT+KU+KW);')
sub('float2*const sh=(float2*)(pp+(FN+1)*64);', 'float2*const sh=(float2*)(shm+KN+KT+KU+KW+(FN+1)*64*4);')
sub('float*const vv=(float*)(shm+QS),*const L=vv+576*9,*const H=L+576;', 'float*const vv=(float*)(shm+QS); float*const L=(float*)(shm+QS+576*9*4); float*const H=(float*)(shm+QS+576*10*4);')
sub('I8*const sc=(I8*)shm,*const sd=sc+576*12,*const tot=sd+24*12; float2*const rm=(float2*)(tot+12);', 'I8*const sc=(I8*)(shm+0); I8*const sd=(I8*)(shm+576*12*8); I8*const tot=(I8*)(shm+(576*12+24*12)*8); float2*const rm=(float2*)(shm+(576*12+24*12+12)*8);')
sub('*(float2*)(tt+(j*100+q)*28+v*8+l32%4*2)=make_float2(c[v][2*f],c[v][2*f+1]);', '((Shp<float2>)(tt+(j*100+q)*28+v*8+l32%4*2))[0]=make_float2(c[v][2*f],c[v][2*f+1]);')
sub('I8*const o=sc+(t*4+g)*3;', 'const Shp<I8> o=sc+(t*4+g)*3;')
sub('finish(tot+t*3,(I8)8*FP,cv,cm,n.eps1,r,m);', 'const I8 tt3[3]={tot[t*3],tot[t*3+1],tot[t*3+2]}; finish(tt3,(I8)8*FP,cv,cm,n.eps1,r,m);')
sub('l[h]=load4(H+min(max(r-1+h,0),23)*384+c);', 'l[h]=((Shp<float4>)(H+min(max(r-1+h,0),23)*384+c))[0];')
open(sys.argv[2], 'w').write(s)
