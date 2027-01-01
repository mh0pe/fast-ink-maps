#!/bin/bash
# build100.sh WORK [run]: the B200 or B300 readers, from this repository alone, as one file: WORK/reader100.tgz. With the word `run` also WORK/run100.tgz: the same and every program and ready-made step that a drawing run needs (WORK/run: the same, unpacked).
#   bash build100.sh /tmp/b200 run          is all that a bare Ubuntu with g++ and python3 needs. Compilers and sources that aren't there are fetched from the public package store, each with its checksum (tools100.py).
# WORK: a folder of its own for the build, outside the repository. WORK/lib keeps every compiled step under a name with the checksum of its sources: what is there isn't compiled again.
# KNOWN: the folder with check10/sheet/, three small files (x.tif, y.tif, z.tif, 94 KB): the sheet of PHerc. 841 that every run draws first. Default: check10/ beside this script.
# JOBS: compilers at once. Default: as many as cores and free memory allow (3 GB each). The longest steps come first.
# Other steps:  NEW="FOLDER ...": files there take the place of the repository's files of the same name (deep.cu, deep.py, ...) or are added; every edit_*.py there changes the copy of ten.py after edit100.py, called the same way.
#               LIB="FOLDER ...": ready-made steps with the right checksum in their name are taken from there instead of being compiled.
# Names:        SAME=1: the B300's, __v5r1g__ and __v3g__. Refused unless known100.json (same100.py makes it) says for these very steps that no map differs from the approved ones, and holds the known sheet's sums. Otherwise __v5r1k__ and __v3k__.
# N: the folder with bin/nvcc, if it needn't be fetched. Taken only if it is CUDA 13.2.86 and whole (pip packages nvidia-cuda-nvcc, -nvvm, -cuda-crt, -cuda-runtime and nvidia-cuda-cccl). CUT: the folder with feed.so and cut_cpu.so, if they needn't be made (cut100.sh). CC: another way to compile, called as CC SOURCE OUT ARCH FLAGS...
# T: the folder of ten.py, if this one doesn't lie in it.
# server.sh detects the GPU. Offline builds default to the original B200 target.
export INK_SM=${INK_SM:-100}
case "$INK_SM" in 100|103) ;; *) echo "INK_SM must be 100 (B200) or 103 (B300)" >&2; exit 2;; esac
set -e; H=$(cd "$(dirname "$0")" && pwd); T=$(cd "${T:-$H/..}" && pwd); [ -f "$T/ten.py" ] || { echo "no ten.py in $T: set T"; exit 2; }; W=${1:?a folder for the build}; mkdir -p "$W/lib"; W=$(cd "$W" && pwd); RUN=$2; T0=$(date +%s)
case "$W/" in "$(git -C "$T" rev-parse --show-toplevel 2>/dev/null || echo /nowhere)"/*) echo "WORK must not lie in the repository"; exit 2;; esac
[ -n "$KNOWN" ] || [ ! -d "$H/check10" ] || KNOWN=$H; if [ -n "$KNOWN" ]; then for d in check10/sheet sheet .; do if [ -f "$KNOWN/$d/x.tif" ]; then SHEET=$(cd "$KNOWN/$d" && pwd); break; fi; done; [ -n "$SHEET" ] || { echo "no known sheet in $KNOWN"; exit 2; }; fi
[ -n "$JOBS" ] || JOBS=$(awk -v c="$(nproc)" '/^MemAvailable/{j = int($2 / 3e6); print j < 1 ? 1 : j < c ? j : c}' /proc/meminfo); [ -z "$CUT" ] || CUT=$(cd "$CUT" && pwd)
[ -z "$N" ] || N=$(cd "$N" && pwd); FROM=$PWD; export H T W RUN NEW LIB FROM SAME SHEET CUT N CC; for d in src step kit run; do rm -rf "${W:?}/$d"; mkdir "$W/$d"; done; cd "$W"
# ---- what belongs to the pack: ten.py for this card, every module it imports, the sources of its steps; and the list of steps to compile
python3 -I - <<'P'
import ast, glob, os, re, shutil, subprocess, sys, zlib
sm = os.environ['INK_SM']
sms = ('100', '103') if sm == '100' else ('103',)
H, T, RUN = (os.environ[k] for k in ('H', 'T', 'RUN')); NEW, LIB = ([os.path.join(os.environ['FROM'], d) for d in os.environ.get(k, '').split()] for k in ('NEW', 'LIB')); C, K = T + '/../cut_on_card', T + '/../fast_kit'; used = set(); J = []
def pick(f, *D):
    a = [f'{d}/{f}' for d in NEW if os.path.exists(f'{d}/{f}')]; assert len(a) < 2, f'{f} lies in more than one folder of NEW: {a}'; used.update(a); a = a or [f'{d}/{f}' for d in D if os.path.exists(f'{d}/{f}')]; return a[0] if a else None
def edit(prog, a, b): r = subprocess.run([sys.executable, '-I', prog, a, b], capture_output=True, text=True); assert r.returncode == 0, f'{prog}: {r.stderr[-900:]}'
def modules(f): return {m.split('.')[0] for n in ast.walk(ast.parse(open(f).read())) for m in ([a.name for a in n.names] if isinstance(n, ast.Import) else [n.module or ''] if isinstance(n, ast.ImportFrom) else [])}
def follow(names, to, *D):
    """copies these programs and every module of ours that they import"""
    todo = list(names)
    while todo:
        f = todo.pop(); p = pick(f, *D)
        if p and not os.path.exists(f'{to}/{f}') and not os.path.exists('src/' + f): shutil.copy(p, f'{to}/{f}'); todo += [m + '.py' for m in modules(p)]
crc = lambda *F: zlib.crc32(b''.join(open(f, 'rb').read() for f in F))
def closed(name, F):
    """a step's name must know every file it is made of, or a change would go unnoticed"""
    for f in F:
        for x in re.findall(r'^\s*#\s*include\s*"([^"]+)"', open(f).read(), re.M): assert os.path.basename(x) in {'emu.h', *map(os.path.basename, F)}, f'{name}: {os.path.basename(f)} takes in {x}, but its list of sources doesn\'t name it'          # emu.h: only the tests without a card take it in
edit(H + '/edit100.py', pick('ten.py', T), 'src/ten.py')
for e in sorted((g for d in NEW for g in glob.glob(d + '/edit_*.py')), key=os.path.basename): edit(e, 'src/ten.py', 'ten.new'); os.replace('ten.new', 'src/ten.py'); used.add(e); print('ten.py changed by', os.path.basename(e))
follow([m + '.py' for m in modules('src/ten.py')], 'src', T); KITS = next(ast.literal_eval(n.value) for n in ast.parse(open('src/ten.py').read()).body if isinstance(n, ast.Assign) and n.targets[0].id == 'KITS')
for name, F in KITS.items():
    for f in F: p = pick(f, T); assert p, f'{name}: there is no {f}'; shutil.copy(p, 'src/')
    F = ['src/' + f for f in F]; closed(name, F)
    for s in sms:
        a = s if name == 'ten' else s + 'a'
        J.append((f'{name}_{a}_{crc(*F):08x}.so', F[-1], a))
if RUN == 'run':
    for f, D in [(f, T + '/run') for f in ('map10.cu',)]: shutil.copy(pick(f, D), 'kit/')
    for f in ('cut.cu', 'cut.h', 'cut_api.h', 'feed.cpp'): shutil.copy(f'{C}/{f}', 'kit/')          # the cutter's own files are not exchanged by NEW: cut100.sh takes them from the same place
    follow([f + '.py' for f in 'both10 sheet10 build10 cardcut both5 card_unpack v5_graphs2_t v5_last'.split()], 'kit', T + '/run', C, K); [shutil.copy(f'{H}/{f}', 'kit/') for f in ('pack100.py', 'maps100.py', 'no_compiler.sh')]
    F = ['kit/cut.h', 'kit/cut_api.h', 'kit/cut.cu']; closed('cut', F)
    for s in sms:
        J += [(f'map10_{s}_{crc("kit/map10.cu"):08x}.so', 'kit/map10.cu', s), (f'cut_{s}_{crc(*F):08x}.so', F[-1], s + 'a', '-fmad=false')]          # the cutter's library is named after the kind of card alone, as the B300's; its sums must not be drawn together
        for m, w, more in (('v5_graphs2_t', f'norms_U_{s}', ''), ('v5_last', f'v5last_U_{s}_8', '-DSPREAD=8'), ('v5_last', f'v5last_U_{s}_16', '-DSPREAD=16')):          # today's own small steps; U: the user's number, set when a run starts
            cu = next(ast.literal_eval(n.value) for n in ast.parse(open(f'kit/{m}.py').read()).body if isinstance(n, ast.Assign) and getattr(n.targets[0], 'id', '') == 'CU'); open(f'step/{m}.cu', 'w').write(cu); J.append((f'{w}_{zlib.crc32(cu.encode())}.so', f'step/{m}.cu', s, more))
idle = [f for d in NEW for f in glob.glob(d + '/*') if f.endswith(('.py', '.cu', '.h', '.html', '.cpp')) and f not in used]; assert not idle, f'in NEW, but no part of the pack: {idle}'
other = [f for f in used if not any(os.path.exists(f'{d}/{os.path.basename(f)}') and open(f'{d}/{os.path.basename(f)}', 'rb').read() == open(f, 'rb').read() for d in (T, T + '/run', C, K))]
if NEW: print('from NEW, and not as in the repository:', ' '.join(sorted(map(os.path.basename, other))) or 'nothing')
for d in LIB:
    for j in J:
        if not os.path.exists('lib/' + j[0]) and os.path.exists(f'{d}/{j[0]}'): shutil.copy(f'{d}/{j[0]}', 'lib/'); print('ready-made:', j[0])
slow = 'flow ten wide page start deep rise v5last middle begin small'.split(); J.sort(key=lambda j: next((k for k, s in enumerate(slow) if j[0].startswith(s + '_')), 99)); L = [' '.join(j).strip() + '\n' for j in J]; open('wanted', 'w').write(''.join(L)); open('todo', 'w').write(''.join(l for l in L if not os.path.exists('lib/' + l.split()[0])))
P
# ---- the cutter's part without a card, beside the compilers; then compile what isn't there
C=$T/../cut_on_card; if [ "$RUN" = run ] && [ -z "$CUT" ]; then CUT=$W/lib/cut_$(cat "$C"/{feed,cut_cpu}.cpp "$C"/{cut,cut_api}.h "$H"/{cut100.sh,tools100.py} | sha256sum | cut -c1-12); export CUT; if [ ! -f "$CUT/cut_cpu.so" ] || [ ! -f "$CUT/feed.so" ]; then { python3 -I "$H/tools100.py" tools vcd && C=$C bash "$H/cut100.sh" "$CUT.new" tools/vc_delta3d-0.3.2 "$JOBS" && rm -rf "$CUT" && mv "$CUT.new" "$CUT"; } & CUTTER=$!; fi; fi
whole(){ "$1/bin/nvcc" --version 2>/dev/null | grep -q 'V13\.2\.86' && [ -f "$1/include/nv/target" ] && [ -x "$1/nvvm/bin/cicc" ]; }          # another compiler could join multiplications and sums in another way
if [ -s todo ] && [ -z "$CC" ] && ! whole "$N"; then [ -z "$N" ] || echo "not the whole CUDA 13.2.86: $N"; python3 -I "$H/tools100.py" tools nvcc; N=$W/tools/nvidia/cu13; fi
one(){ o=$1; s=$2; a=$3; shift 3; t=$(date +%s); if [ -n "$CC" ]; then $CC "$s" "lib/$o" "$a" "$@"; else "${N:?the folder with bin/nvcc}/bin/nvcc" -O3 -std=c++17 -shared -Xcompiler -fPIC -w -gencode arch=compute_$a,code=sm_$a "$@" "$s" -o "lib/$o.new" && mv "lib/$o.new" "lib/$o"; fi || { echo "NOT COMPILED: $o from $s"; return 255; }; echo "compiled $o in $(( $(date +%s) - t )) s"; }
export -f one; [ ! -s todo ] || { echo "$(wc -l < todo) steps to compile, $JOBS at once"; xargs -P "$JOBS" -L 1 bash -c 'one "$@"' _ < todo; }; [ -z "$CUTTER" ] || wait "$CUTTER"
# ---- put it together
cp src/* run/; while read -r o s a more; do case $s in src/*) cp "lib/$o" run/;; esac; done < wanted
tar_(){ tar --sort=name --mtime=@0 --owner=0 --group=0 --numeric-owner --mode=u=rwX,go=rX -C "$1" -cf - . | gzip -n -6 > "$2.new" && mv "$2.new" "$2" && echo "$2 $(stat -c %s "$2") bytes, SHA-256 $(sha256sum < "$2" | cut -d' ' -f1)"; }
tar_ run reader100.tgz; [ "$RUN" = run ] || exit 0
cp kit/* run/; mkdir -p run/today run/check10; python3 -I "$H/names100.py" run
python3 -I - <<'P'
import ast, glob, json, os, shutil, sys, types, zlib
sm = os.environ['INK_SM']
H = os.environ['H']; SAME = os.environ.get('SAME') == '1'; SHEET, CUT = os.environ.get('SHEET'), os.environ.get('CUT'); g = lambda t: t.replace('__v5r1k__', '__v5r1g__').replace('__v3k__', '__v3g__')
for j in (l.split() for l in open('wanted')):
    if j[1].startswith('step/'): shutil.copy('lib/' + j[0], 'run/today/')
    elif j[1].startswith('kit/'): shutil.copy('lib/' + j[0], 'run/' + j[0])
sms = ('100', '103') if sm == '100' else ('103',)
f = next(n for n in ast.parse(open('run/sheet10.py').read()).body if isinstance(n, ast.FunctionDef) and n.name == 'state'); d = dict(os=os, zlib=zlib, HERE=os.path.abspath('run')); sys.modules['build10'] = types.ModuleType('build10'); exec(compile(ast.Module([f], []), 'sheet10.py', 'exec'), d); st = d['state'](); keys = [f'{st}_{s}' for s in sms]          # sheet10's own function
s = json.load(open(H + '/known100.json')) if os.path.exists(H + '/known100.json') else {}          # same100.py makes it: the known sheet's sums for each pack, and what the comparison with the approved maps said
maps = {}
if SAME:
    for key in keys:
        v = s.get(key)
        result = s.get('compared', {}).get(key, {})
        is_reference = key == '77fe66e6_103'
        compared = result.get('files', 0) >= 20 and result.get('differ') == 0
        assert is_reference or compared, f'No matching approval for {key}. See same100.py.'
        assert v and any('__v5r1g__' in t for t in v), f'No approved known-sheet hashes for {key}.'
        maps[key] = v
else:
    for key in keys:
        v = s.get(key)
        if v:
            maps[key] = {g(t).replace('__v5r1g__', '__v5r1k__').replace('__v3g__', '__v3k__'): md5 for t, md5 in v.items()}
with open('run/check10/maps.json', 'w') as f:
    json.dump(maps, f, indent=0)
if SHEET: os.makedirs('run/check10/sheet'); [shutil.copy(f'{SHEET}/{a}.tif', 'run/check10/sheet/') for a in 'xyz']
else: print('without the known sheet (no check10/ beside build100.sh, KNOWN not set): sheet10.py and maps100.py will refuse to run')
[shutil.copy(f'{CUT}/{f}', 'run/') for f in ('feed.so', 'cut_cpu.so')]
print('readers and card:', ', '.join(keys), '| names of the B300:' if SAME else '| names of its own:', *(g(t) if SAME else t for t in ('__v5r1k__', '__v3k__')), '| known sheet:', 'stored' if len(maps) == len(keys) else 'not stored yet: the first run needs the word `store`'); print(len(glob.glob('run/**/*.so', recursive=True)), 'libraries,', len(glob.glob('run/*.py')), 'programs')
P
tar_ run run100.tgz; echo "built in $(( $(date +%s) - T0 )) s"
