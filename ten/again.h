// The unit keeps the first matrix of an instruction in a buffer of its own: unit_first() leaves it there, unit_again() uses it once more without reading shared memory again (found by lane deep: N/2 clocks instead of 32+N/4, same bits).
// Only for a block that has the whole unit (512 columns), and only straight after unit_first() or unit_again() with the SAME first matrix
#pragma once
#ifdef EMU
static U8 emu_kept=0; static bool emu_keeps=false;
DEV void unit_first(U4 c,U8 a,U8 b,U4 id,bool keep){ emu_kept=a; emu_keeps=true; unit(c,a,b,id,keep); }
DEV void unit_again(U4 c,U8 a,U8 b,U4 id,bool keep){ if(!emu_keeps||emu_kept!=a){ fprintf(stderr,"emu: the unit's buffer holds another matrix\n"); abort(); } unit(c,a,b,id,keep); }
DEV void unit_plain(U4 c,U8 a,U8 b,U4 id,bool keep){ emu_keeps=false; unit(c,a,b,id,keep); }
#else
DEV void unit_first(U4 c,U8 a,U8 b,U4 id,bool keep){ asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\ttcgen05.mma.cta_group::1.kind::f16.collector::a::fill [%0], %1, %2, %3, {%5, %5, %5, %5}, p;\n\t}\n"::"r"(c),"l"(a),"l"(b),"r"(id),"r"((U4)keep),"r"(0u)); }
DEV void unit_again(U4 c,U8 a,U8 b,U4 id,bool keep){ asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\ttcgen05.mma.cta_group::1.kind::f16.collector::a::use [%0], %1, %2, %3, {%5, %5, %5, %5}, p;\n\t}\n"::"r"(c),"l"(a),"l"(b),"r"(id),"r"((U4)keep),"r"(0u)); }
DEV void unit_plain(U4 c,U8 a,U8 b,U4 id,bool keep){ unit(c,a,b,id,keep); }
#endif
