// flat80_80.so: every width is compiled on its own (in parallel, make80.sh); here one call for all of them. -1: a layer none of them does, the caller goes on with the separate steps
// lean80.cu and strip80.cu (written for few joules) do 96, 128 and 256, and 24 channels; flat80.cu the others; 64 with what goes past still comes from the first one (flat80_3.cu), which is faster there
#define ARGS void*q,int half,int act,int way,int B,int H,int W,int D,int C,int CO,int kd,int Ga,int Gb,float eps,const void*g,const void*b,const void*X,const void*R,const void*Px,const void*V,const void*S,void*Y,void*U,void*P,int*over
extern "C"{ int flat24(ARGS); int strip24(ARGS); int flat32(ARGS); int flat48(ARGS); int flat64(ARGS); int old64(ARGS); int lean96(ARGS); int lean128(ARGS); int lean256(ARGS); int flat320(ARGS);
int flowx(ARGS){ if(CO==24){ const int e=strip24(q,half,act,way,B,H,W,D,C,CO,kd,Ga,Gb,eps,g,b,X,R,Px,V,S,Y,U,P,over); if(e!=-1) return e; }
  int(*f)(ARGS)=CO==24?flat24:CO==32?flat32:CO==48?flat48:CO==64?(R?old64:flat64):CO==96?lean96:CO==128?lean128:CO==256?lean256:CO==320?flat320:nullptr; return f?f(q,half,act,way,B,H,W,D,C,CO,kd,Ga,Gb,eps,g,b,X,R,Px,V,S,Y,U,P,over):-1; } }
