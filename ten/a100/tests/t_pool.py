"""depth pooling, enlarging and the planar reader's depth against 64-bit arithmetic: python t_pool.py ten_emu.so [part/parts]"""
import sys, ctypes, torch, math, torch.nn.functional as F
from lanes import lanes, heads
P,i,I,f=ctypes.c_void_p,ctypes.c_int,ctypes.c_int64,ctypes.c_float; bad=0
def load(so):
    L=ctypes.CDLL(so if '/' in so else './'+so); L.lookx.argtypes=[P,i,i,i,i,i,i,i,P,P,P,i,f,P,P,P,P,P,P,P]; L.choosex.argtypes=[P,i,i,i,i,i,i,i,P,P,P,P,i,f,P,P,P,P,P,i,P,P,P,P,P,P,P,P,P]; L.largerx.argtypes=[P,i,i,i,i,i,i,P,P,P,P,P,P]; L.flatx.argtypes=[P,i,i,i,i,i,P,P,f,P,P,P,f,P]; return L
p=lambda t: None if t is None else t.data_ptr()
def sums(v,G):
    """whole-number sums of (B, places, C) as the steps keep them"""
    B,N,C=v.shape; w=torch.round(v.double()*65536).to(torch.int64).view(B,N,G,C//G); return torch.stack([w.sum((1,3)),((w*w)&0xffffffff).sum((1,3)),((w*w)>>32).sum((1,3))],-1)
def ab(T,N,g,b,eps=1e-5):
    M=T[...,0].double(); Q=T[...,1].double()+T[...,2].double()*2**32; mu=M/N/65536; var=Q/N/2.**32-mu*mu; C=len(g); n=C//T.shape[1]; r=1/torch.sqrt(var+eps); r,mu=(q.repeat_interleave(n,1) for q in (r,mu)); a=r*g.double(); return a,b.double()-a*mu
def close(T,R,N):
    a,b=(ab(q,N,torch.ones(q.shape[1]),torch.zeros(q.shape[1])) for q in (T,R)); return max(float((x/y-1).abs().max()) for x,y in zip(a,b) if float(y.abs().min())>0)
silu=lambda y: y*torch.sigmoid(y)
def stack(x,m): B,D,HW,C=x.shape; return x.view(B,D//m,m,HW,C).permute(0,1,3,2,4).reshape(B,D//m,HW,m*C).contiguous()
def pool(L,half,kind,m,HW,B=2,seed=0,dev='cpu',q=None):
    global bad; DD,C,M,G,Gn,GP=((16,16,16,16,16,16),(8,48,24,16,12,16),(4,96,48,16,16,16),(2,256,128,16,16,16))[kind]; g=torch.Generator().manual_seed(seed); R=lambda *s: torch.randn(s,generator=g); dt=torch.float16 if half else torch.bfloat16; up=lambda t: t.to(dev)
    raw=(R(B,DD,HW,C)*2+R(C)*.5).to(dt); gx,bx=R(C)*.3+1,R(C)*.3; w=(R(3,M,C)/math.sqrt(3*C)).to(dt); zb=R(DD,M)*.2; gn,bn=R(M)*.3+1,R(M)*.3; h=(R(4,M)*.5).to(dt); hb=R(4)*.1; pr=(R(C,2*C)/math.sqrt(C)).to(dt)
    Tx=sums(raw.view(B,-1,C),G); bent=kind==0
    if bent: a,b=ab(Tx,DD*HW*C//G,gx,bx); x=silu(a[:,None,None]*raw.double()+b[:,None,None]).to(dt)
    else: x=raw
    X=up(stack(raw,m)); W=up(lanes(w)); T=up(torch.zeros((B,Gn,3),dtype=torch.int64)); over=up(torch.zeros(B,dtype=torch.int32)); Y=up(torch.full((B,4,HW,80),5555.).to(dt)) if kind==0 else None; z=up(zb.contiguous()); txd,gxd,bxd,gnd,bnd,hd,hbd,qd=map(up,(Tx,gx,bx,gn,bn,heads(h),hb,lanes(torch.stack([pr[:,:C],pr[:,C:]]))))
    xd=x.double(); N=sum(torch.einsum('bzpc,oc->bzpo',F.pad(xd,(0,0,0,0,1,1))[:,k:k+DD],w[k].double()) for k in range(3)); Nd=None; c1=0; ok=True; n1=-1
    if kind==3: N=N.to(dt); Nd=up(stack(N,2)); N=N.double()
    else: e=L.lookx(q,int(half),kind,B,HW,m,DD//m,0,p(X),None,p(txd),G,1e-5,p(gxd),p(bxd),p(W),p(z),p(T),p(Y),p(over)); assert e==0,e
    N=N+zb.double()[None,:,None]; Tr=sums(N.float().view(B,-1,M),Gn)
    if kind<3: c1=close(T.cpu(),Tr,DD*HW*M//Gn); ok=c1<2e-4 and int(over.sum())==0
    if kind==0:
        want=torch.zeros((B,4,HW,80),dtype=torch.double)
        for k in range(4):
            for l in range(5):
                zz=4*k-1+l
                if 0<=zz<16: want[:,k,:,l*16:l*16+16]=silu(a[:,None]*raw.double()[:,zz]+b[:,None])
        n1=int((Y.cpu()!=want.to(dt)).sum()); ok&=n1<=Y.numel()*2e-3 and float(((Y.cpu().double()-want).abs()/(want.abs()*(2.**-10 if half else 2.**-7)+4e-7)).max())<1.51
    Tq=up(Tr); P2=up(torch.zeros((B,GP,3),dtype=torch.int64)); out=up(torch.empty((B,HW,C),dtype=dt)); Fo=up(torch.empty((B,HW,8))); e=L.choosex(q,int(half),kind,B,HW,m,DD//m,0,p(Nd),p(X),None,p(txd),G,1e-5,p(gxd),p(bxd),p(W),p(z),p(Tq),Gn,p(gnd),p(bnd),p(hd),p(hbd),p(qd),p(P2),p(out),p(Fo),p(over)); assert e==0,e
    if dev=='cuda': torch.cuda.synchronize()
    a2,b2=ab(Tr,DD*HW*M//Gn,gn,bn); v=silu(a2[:,None,None]*N+b2[:,None,None]).to(dt).double(); lg=torch.einsum('bzpm,hm->bzph',v,h.double())+hb.double(); s=torch.softmax(lg,1); t=torch.linspace(-1,1,DD).double()[None,:,None,None]; mean=(s*t).sum(1); sp=(s*(t-mean[:,None])**2).sum(1); xh=xd.view(B,DD,HW,4,C//4); y=(xh*s[...,None]).sum(1).reshape(B,HW,C); mx=xd.amax(1); o=torch.einsum('bpc,oc->bpo',torch.cat([y.to(dt),mx.to(dt)],-1).double(),pr.double())
    d=(out.cpu().double()-o).abs(); u=2.**-10 if half else 2.**-7; scale=float(o.abs().mean()); e1=float(d.max())/scale; e2=float(d.mean())/scale; e3=max(float((Fo.cpu()[...,:4]-mean).abs().max()),float((Fo.cpu()[...,4:]-sp).abs().max())); c2=close(P2.cpu(),sums(out.cpu().float(),GP),HW*C//GP); good=ok and e2<u*.6 and e1<u*12 and e3<(3e-3 if not half else 1e-3) and c2<1e-9 and int(over.sum())==0; bad+=not good
    print(('ok ' if good else 'BAD'),f'pool {DD}x{C}->{M} half={int(half)} m={m} HW={HW} | averages of the depth convolution off by {c1:.1e}, laid down {n1} of {Y.numel() if Y is not None else 0} other last digits | answer off by {e2/u:.2f} steps on average, {e1/u:.1f} at most; depth mean and spread by {e3:.1e}; its averages by {c2:.1e}')
def larger(L,half,C,G,h,w,bias,B=2,seed=0,dev='cpu',q=None):
    global bad; g=torch.Generator().manual_seed(seed); dt=torch.float16 if half else torch.bfloat16; x=(torch.randn(B,h,w,C,generator=g)*2).to(dt); r=(torch.randn(B,4*h*w,C,generator=g)).to(dt); bp=torch.randn(C,generator=g)*.3 if bias else None; T=torch.zeros((B,G,3),dtype=torch.int64).to(dev); over=torch.zeros(B,dtype=torch.int32).to(dev); S=torch.empty_like(r).to(dev); xd,rd,bd=x.to(dev),r.to(dev),bp.to(dev) if bias else None
    e=L.largerx(q,int(half),B,h,w,C,G,p(xd),p(rd),p(S),p(bd),p(T),p(over)); assert e==0,e
    if dev=='cuda': torch.cuda.synchronize()
    o=F.interpolate(x.permute(0,3,1,2).double(),scale_factor=2,mode='bilinear',align_corners=False).permute(0,2,3,1).reshape(B,-1,C)+r.double()+(bp.double() if bias else 0); S=S.cpu(); st=float(((S.double()-o).abs()/(o.abs()*(2.**-10 if half else 2.**-7)+1e-6)).max()); n=int((S!=o.to(dt)).sum()); c=close(T.cpu(),sums(S.float(),G),4*h*w*C//G); good=st<1.51 and n<S.numel()*2e-3+8 and c<1e-9; bad+=not good; print(('ok ' if good else 'BAD'),f'larger half={int(half)} C={C} {h}x{w} shift={int(bias)} | {n} of {S.numel()} other last digits, most {st:.2f} steps; averages {c:.0e}')
def flat(L,half,HW,m,B=2,seed=0,dev='cpu',q=None):
    global bad; g=torch.Generator().manual_seed(seed); dt=torch.float16 if half else torch.bfloat16; k=-(-17//m); x=(torch.randn(B,17,HW,16,generator=g)*2+torch.randn(16,generator=g)).to(dt); y=torch.full((B,k*m,HW,16),777.).to(dt); y[:,:17]=x; X=stack(y,m).to(dev); T=sums(x.view(B,-1,16),16); gw,b,w=torch.randn(16,generator=g)*.3+1,torch.randn(16,generator=g)*.3,(torch.randn(16,generator=g)*.5).to(dt).float(); out=torch.empty((B,HW,32),dtype=dt).to(dev); td,gd,bd,wd=(t.to(dev) for t in (T,gw,b,w))
    e=L.flatx(q,int(half),B,HW,m,k,p(X),p(td),1e-5,p(gd),p(bd),p(wd),.25,p(out)); assert e==0,e
    if dev=='cuda': torch.cuda.synchronize()
    a,b=ab(T,17*HW,gw,b); v=a[:,None,None]*x.double()+b[:,None,None]; v=torch.where(v>0,v,v*.01).to(dt).double(); s=torch.softmax(v@w.double()+.25,1); o=torch.cat([(v*s[...,None]).sum(1),v.amax(1)],-1); d=(out.cpu().double()-o).abs(); st=float((d/(o.abs()*(2.**-10 if half else 2.**-7)+1.5e-5)).max()); n=int((out.cpu()!=o.to(dt)).sum()); good=st<1.51 and n<out.numel()*1e-2; bad+=not good; print(('ok ' if good else 'BAD'),f'flat half={int(half)} m={m} HW={HW} | {n} of {out.numel()} other last digits, most {st:.2f} steps')
def small(L,half,seed=0,dev='cpu',q=None):
    global bad; g=torch.Generator().manual_seed(seed); dt=torch.float16 if half else torch.bfloat16; B,H,W=2,20,28; f=torch.randn(B,H*W,8,generator=g).abs(); fd=f.to(dev); y=torch.empty((B,H*W,16),dtype=dt).to(dev); L.shapex.argtypes=[P,i,i,i,i,P,P]; assert L.shapex(q,int(half),B,H,W,p(fd),p(y))==0
    m=f[...,:4].double().permute(0,2,1).view(B,4,H,W); a=F.avg_pool2d(m,5,1,2,count_include_pad=True); dx=F.pad(m[...,1:]-m[...,:-1],(0,1)); dy=F.pad(m[...,1:,:]-m[...,:-1,:],(0,0,0,1)); o=torch.cat([m,f[...,4:].double().permute(0,2,1).view(B,4,H,W),(m-a).abs(),(dx*dx+dy*dy+1e-6).sqrt()],1).flatten(2).permute(0,2,1); dev=='cuda' and torch.cuda.synchronize(); d1=float(((y.cpu().double()-o).abs()/(o.abs()*2.**-7+3e-7)).max())
    L.columnsx.argtypes=[P,i,i,i,i,i,i,i,i,P,P,P]; x=torch.randn(B,21,H*W,generator=g); xd=x.to(dev); dz=torch.randn(B,H*W,generator=g)*6; dd=dz.to(dev); r=[]
    for z0,DO,mv in ((0,21,0),(2,16,0),(0,17,1),(0,16,1)):
        K=-(-DO//8)*8; y=torch.empty((B,H*W,K),dtype=dt).to(dev); assert L.columnsx(q,int(half),B,21,H*W,z0,DO,K,0,p(xd),p(dd) if mv else None,p(y))==0; dev=='cuda' and torch.cuda.synchronize(); w=torch.zeros(B,H*W,K,dtype=torch.double)
        if mv: z=(torch.arange(DO).double()[None,:,None]-.5*(DO-1)+dz.double()[:,None]+10).clamp(0,20); a=z.floor().long(); b=(a+1).clamp(max=20); u=z-a; w[...,:DO]=(x.double().gather(1,a)*(1-u)+x.double().gather(1,b)*u).permute(0,2,1)
        else: w[...,:DO]=x[:,z0:z0+DO].double().permute(0,2,1)
        r.append(float(((y.cpu().double()-w).abs()/(w.abs()*2.**(-10 if half else -7)+2e-6)).max()))
    L.shufflex.argtypes=[P,i,i,i,i,i,i,P,P,P,P]; C,K,h,w=24,16,5,7; x=torch.randn(B,h,w,4*C,generator=g).to(dt); R=torch.randn(B,4*h*w,K,generator=g).to(dt); b=torch.randn(C,generator=g); xd,Rd,bd=x.to(dev),R.to(dev),b.to(dev); y=torch.empty((B,4*h*w,C+K),dtype=dt).to(dev); assert L.shufflex(q,int(half),B,h,w,C,K,p(xd),p(bd),p(Rd),p(y))==0; dev=='cuda' and torch.cuda.synchronize(); o=(x.double().view(B,h,w,2,2,C).permute(0,1,3,2,4,5).reshape(B,4*h*w,C)+b.double()).to(dt); same=bool(torch.equal(y.cpu()[...,:C],o)) and bool(torch.equal(y.cpu()[...,C:],R))
    good=d1<1.51 and max(r)<1.51 and same; bad+=not good; print(('ok ' if good else 'BAD'),f'small steps half={int(half)} | shape {d1:.2f} steps, columns {[round(v,2) for v in r]}, shuffle the same {same}')
def every(L,dev='cpu',q=None,part=None,big=False):
    J=[]
    for h in (False,True):
        for kind,ms in ((0,(16,)),(1,(2,1)),(2,(1,4)),(3,(2,))):
            for m in ms: J+=[(pool,h,kind,m,HW) for HW in ((256,1040) if not big else (2304,))]
        J+=[(larger,h,24,12,48,48,True),(larger,h,48,16,10,14,False),(larger,h,96,16,12,12,True),(larger,h,256,16,6,6,True),(flat,h,1000,17),(flat,h,500,2),(flat,h,300,1),(small,h)]
    for n,(fn,*a) in enumerate(J):
        if part is None or n%part[1]==part[0]: fn(L,*a,seed=n,dev=dev,q=q)
    return bad
if __name__=='__main__':
    torch.set_num_threads(1); L=load(sys.argv[1]); pt=tuple(map(int,sys.argv[2].split('/'))) if len(sys.argv)>2 else None; n=every(L,part=pt); print('ALL GOOD' if not n else f'{n} BAD'); sys.exit(n>0)
