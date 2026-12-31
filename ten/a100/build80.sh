#!/bin/bash
# build80.sh WORK [run]: the A100's readers, from this repository alone, as one file: WORK/reader80.tgz. With the word `run` also WORK/run80.tgz: the same and every program a drawing run needs.
# WORK: a folder of its own for the build, outside the repository. What is there already and not older than its sources isn't compiled again.
# CUT, if set: the folder in which ../../cut_on_card/build.sh made the cutter's libraries (only for drawing straight from a scan; .vol files need none of them).
# KNOWN, if set: the folder with check10/sheet, the known sheet of PHerc. 841 that every run from a scan draws first (not in git); its stored files are in known80.json.
# N: the folder with bin/nvcc (CUDA 13.2; pip package nvidia-cuda-nvcc: .../site-packages/nvidia/cu13). JOBS: compilers at once (3 GB each).
set -e; H=$(cd "$(dirname "$0")" && pwd); T=$(dirname "$H"); C=$T/../cut_on_card; W=${1:?a folder for the build}; N=${N:?the folder with bin/nvcc}; export N; J=${JOBS:-3}; mkdir -p "$W"; W=$(cd "$W" && pwd); cd "$W"; mkdir -p src
put(){ for f in "$@"; do cmp -s "$f" "src/$(basename "$f")" || cp "$f" src/; done; }
put $(ls "$T"/*.py "$T"/*.h "$T"/*.cu | grep -v '/base\.h$\|/first_stage\.py$\|/ten\.py$') "$H"/*.py "$H"/*.h "$H"/*.cu "$H"/*.cpp "$H"/make_flat80.sh "$H"/tests/{first_stage,again80,joules}.py "$T"/tests/{check1,speed1}.py
python3 -I "$H/edit80.py" "$T/ten.py" ten.new; cmp -s ten.new src/ten.py || cp ten.new src/ten.py; cd src
python3 -I - > ../names <<'P'
import ast
t = ast.parse(open('ten.py').read()).body; K = next(ast.literal_eval(n.value) for n in t if isinstance(n, ast.Assign) and getattr(n.targets[0], 'id', '') == 'KITS'); u = next(n.value for n in t if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call) and getattr(n.value.func, 'attr', '') == 'update' and getattr(n.value.func.value, 'id', '') == 'KITS')
for n, s in [('ten', K['ten'])] + [(k.arg, ast.literal_eval(k.value)) for k in u.keywords]: print(n, *s)
P
old(){ local o=$1; shift; [ -f $o ] || return 0; for s in "$@"; do [ $s -nt $o ] && return 0; done; return 1; }
while read n s; do [ $n = flat80 ] || { old ${n}_80.so $s && echo $n; } || true; done < ../names | xargs -r -P $J -I{} nice -n 19 bash -c '$N/bin/nvcc -O3 -std=c++17 -shared -Xcompiler -fPIC -w -gencode arch=compute_80,code=sm_80 {}.cu -o {}_80.so.new 2>&1 | grep -i error -A4 | head -20; mv {}_80.so.new {}_80.so && echo "compiled {}"'
old flat80_80.so $(sed -n 's/^flat80 //p' ../names) && JOBS=$J bash make_flat80.sh flat80_80.so; cd ..; mkdir -p reader; find reader -maxdepth 1 -type f -delete
python3 -I - <<'P'
import zlib, shutil, os
for l in open('names'):
    n, *s = l.split(); so = f'src/{n}_80.so'; assert os.path.exists(so), 'not compiled: ' + n; c = zlib.crc32(''.join(open('src/' + f).read() for f in s).encode()); shutil.copy(so, f'reader/{n}_80_{c:08x}.so'); [shutil.copy('src/' + f, 'reader/') for f in s]
[shutil.copy('src/' + f, 'reader/') for f in os.listdir('src') if f.endswith('.py') and f not in ('edit80.py', 'names80.py')]
P
tar czf reader80.tgz -C reader .; ls -la reader80.tgz | awk '{print $5, $9}'; [ "$2" = run ] || exit 0
mkdir -p run/check10; find run -type f ! -name "map10_80_*" -delete; cp "$T"/run/*.{py,html} "$T"/run/map10.cu "$C"/{cardcut.py,cut.cu,cut.h,cut_api.h,feed.cpp} run/; python3 -I "$H/names80.py" run; cp "$H/known80.json" run/check10/maps.json; [ -z "$KNOWN" ] || cp -r "$KNOWN/check10/sheet" run/check10/; [ -z "$CUT" ] || cp "$CUT"/cut_80_*.so "$CUT"/{feed,cut_cpu}.so run/; cp reader/* run/
c=$(python3 -I -c 'import sys, zlib; print(f"{zlib.crc32(open(sys.argv[1]).read().encode()):08x}")' run/map10.cu); [ -f run/map10_80_$c.so ] || $N/bin/nvcc -O3 -std=c++17 -shared -Xcompiler -fPIC -w -gencode arch=compute_80,code=sm_80 run/map10.cu -o run/map10_80_$c.so
tar czf run80.tgz -C run .; ls -la run80.tgz | awk '{print $5, $9}'
