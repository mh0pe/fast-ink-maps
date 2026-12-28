#!/bin/bash
# cut100.sh OUT VCD [JOBS]: the two libraries of the scan cutter that need no NVIDIA compiler, made with gcc and g++ alone: OUT/feed.so (fetches the scan's blocks and unpacks them) and OUT/cut_cpu.so.
# VCD: the source folder of vc-delta3d 0.3.2 (tools100.py fetches it). The commands are those of ../../cut_on_card/build.sh and of vc-delta3d's own CMake files, in the same order, so that no cmake is needed. C: the folder cut_on_card, if this one doesn't lie beside it. Wanted at run time: libssl.so.3 and libcrypto.so.3 (every Ubuntu since 22.04).
set -e; H=$(cd "$(dirname "$0")" && pwd); C=$(cd "${C:-$H/../../cut_on_card}" && pwd); mkdir -p "$1"; O=$(cd "$1" && pwd); V=$(cd "$2" && pwd); J=${3:-$(nproc)}; T=$(mktemp -d); trap 'rm -rf "$T"' EXIT; cd "$T"
A="indexed_encode indexed_decode ng/ng_native_common ng/ng_native_encode ng/ng_native_decode ng/ng_presets ng/ng_frame_encode ng/ng_frame_decode ng/ng_thresholds ng/ng_screen ng/ng_predict ng/ng_fit ng/ng_fast ng/ng_search ng/ng_medium ng/ng_stream ng/ng_select ng/ng_split ng/ng_slow ng/selector ng/header"; B="delta_filter rans legacy api"
G="-O3 -DNDEBUG -fPIC -std=gnu11 -ffp-contract=off"; I="-DVC_DELTA3D_MODERN=1 -I$V/include -I$V/src -I$V/src/ng"
{ for f in $A $B; do echo "$G $I -c $V/src/$f.c -o $(basename $f).o"; done; for d in 32 64 128 256; do echo "$G -DNG_FIXED_GEOMETRY=$d -DNG_BLOCK_DIM=$d -c $V/src/ng/ng_fixed.c -o fixed$d.o"; done; } | xargs -P "$J" -L 1 gcc
o(){ for f in "$@"; do echo "$(basename $f).o"; done; }; ar qc libvc_delta3d.a $(o $A $B) fixed32.o fixed64.o fixed128.o fixed256.o; ranlib libvc_delta3d.a
g++ -O3 -std=c++17 -shared -fPIC "$C/feed.cpp" libvc_delta3d.a -o "$O/feed.so" -l:libssl.so.3 -l:libcrypto.so.3 -lpthread -lm
g++ -O3 -std=c++17 -mavx2 -mfma -ffp-contract=off -fopenmp -shared -fPIC "$C/cut_cpu.cpp" -o "$O/cut_cpu.so"
! objdump -T "$O/feed.so" "$O/cut_cpu.so" | grep -oE 'GLIBC_2\.(3[6-9]|[4-9][0-9])' | sort -u | grep . || { echo "these libraries would not load on Ubuntu 22.04: see above"; exit 1; }
echo "feed.so and cut_cpu.so made in $SECONDS s"
