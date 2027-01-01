#!/bin/bash
# makes the libraries again: build.sh <folder of vc-delta3d 0.3.2's source> <nvcc>. The card's library is named after the checksum of cut.h, cut_api.h and cut.cu; cardcut.py looks for that name
set -e; cd "$(dirname "$0")"; V=$1; N=$2; T=$(mktemp -d); H=$(cat cut.h cut_api.h cut.cu | python3 -c "import sys,zlib; print('%08x'%zlib.crc32(sys.stdin.buffer.read()))")
cmake -S "$V" -B "$T" -DVC_DELTA3D_BUILD_TESTS=OFF -DCMAKE_BUILD_TYPE=Release -DCMAKE_POSITION_INDEPENDENT_CODE=ON >/dev/null && make -C "$T" >/dev/null
g++ -O3 -std=c++17 -shared -fPIC feed.cpp "$T/libvc_delta3d.a" -o feed.so -l:libssl.so.3 -l:libcrypto.so.3 -lpthread -lm
g++ -O3 -std=c++17 -mavx2 -mfma -ffp-contract=off -fopenmp -shared -fPIC cut_cpu.cpp -o cut_cpu.so
! objdump -T ./feed.so ./cut_cpu.so | grep -oE 'GLIBC_2\.(3[6-9]|[4-9][0-9])' | sort -u | grep . || { echo "these libraries would not load on Ubuntu 22.04: see above"; exit 1; }
for a in 100a 103a 86 80; do "$N" -O3 -std=c++17 -fmad=false -shared -Xcompiler -fPIC -gencode arch=compute_$a,code=sm_$a cut.cu -o cut_${a%a}_$H.so; done; ls -l *.so
