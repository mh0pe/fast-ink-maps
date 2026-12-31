#!/bin/bash
# make_flat80.sh out.so: every width as an object of its own, then one library. N: the folder with bin/nvcc
cd "$(dirname "$0")"; o=${1:-flat80_80.so}; N=${N:-/content/ink10/venv2/lib/python3.13/site-packages/nvidia/cu13}; export N; mkdir -p obj
printf "%s\n" "1 flat24 flat80" "1 strip24 strip80" "2 flat32 flat80" "4 flat48 flat80" "8 flat64 flat80 -DONLY=9" "16 lean96 lean80" "32 lean128 lean80" "128 flat320 flat80" "8 old64 flat80_3 -DONLY=16" "64 lean256 lean80" | xargs -P ${JOBS:-4} -L 1 nice -n 19 bash -c '$N/bin/nvcc -O3 -std=c++17 -c -Xcompiler -fPIC -w -gencode arch=compute_80,code=sm_80 -DSHAPES=$0 -DNAME=$1 $3 $2.cu -o obj/$1.o 2>&1 | grep -iE "error|undefined" | head -5'
$N/bin/nvcc -shared -O3 -Xcompiler -fPIC -w all80.cpp obj/{flat24,strip24,flat32,flat48,flat64,flat320,old64,lean96,lean128,lean256}.o -o $o 2>&1 | grep -iE 'error|undefined' | head; ls -la $o
