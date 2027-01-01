#!/bin/bash
# bash server.sh [FOLDER]: both ink readers on a B200 or B300 for the first time, one command, about 8 minutes. FOLDER (default /tmp/ink-b200): everything goes there and nowhere else; nothing is installed into the machine's Python.
# Needs: a B200 or B300, Python 3.12 or newer with torch 2.16.0+cu132 and numpy (PY=... if it isn't found), g++, the public internet; nvcc 13.2 is taken from there if it is complete (N=folder with bin/nvcc), otherwise fetched into FOLDER. No key, no weights in here: they come from their public place, every file checked by its SHA-256.
#   1. builds the readers for this card from this repository, all steps at once; beside it the weights, the readers' code and the published layers of three pieces of PHerc. 841 (testing papyrus, nothing else is read)
#   2. draws the three pieces with both readers, front and back, and compares every file with the approved maps, drawn on a B300 on 24 December 2026 (run/approved15.json: sums only)
#   3. both readers alone: milliseconds, watts, joules; and what the card is
# SETUP=1: only part 1. For an offline GPU build use PY=/path/to/python3 and INK_SM=100 or INK_SM=103.   Result: FOLDER/res/ and FOLDER/res.tar.gz (small: records, logs, sums; this card's pictures of one piece only if their numbers differ), and a summary on the screen.
H=$(cd "$(dirname "$0")" && pwd); W=${1:-/tmp/ink-b200}; mkdir -p "$W/res" "$W/work"; W=$(cd "$W" && pwd); RES=$W/res; export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 SCROLLS=841; T0=$(date +%s)
say(){ echo "$(date -u +%T) $*" | tee -a "$RES/run.txt"; }
part(){ local n=$1 s=$2 a e; shift 2; a=$(date +%s%N); timeout -k 8 "$s" "$@" > "$RES/$n.log" 2>&1; e=$?; a=$(( ($(date +%s%N) - a) / 100000000 )); [ $e = 0 ] && say "$n: done, $((a / 10)).$((a % 10)) s" || { say "$n: FAILED (exit $e), $((a / 10)).$((a % 10)) s"; tail -n 15 "$RES/$n.log" | cut -c1-500 | sed 's/^/    /' | tee -a "$RES/run.txt"; }; return $e; }
pack_up(){ ( cd "$W" && tar czf res.tar.gz res ) && say "results: $W/res.tar.gz, $(stat -c %s "$W/res.tar.gz") bytes"; }
# ---- the machine's Python and compiler
if [ -z "$PY" ]; then for p in python3 $(ls -d /work/bin/python3 /work/*/bin/python3 /work/*/*/bin/python3 /opt/*/bin/python3 /root/*/bin/python3 /home/*/*/bin/python3 2>/dev/null); do "$p" -c 'import torch, numpy; assert torch.cuda.is_available()' 2>/dev/null && { PY=$p; break; }; done; fi
[ -n "$PY" ] || { say 'no Python with torch, numpy and a card found: PY=/path/to/python3 bash server.sh'; exit 2; }; PY=$(command -v "$PY"); export PY; "$PY" -c 'import torch, numpy' || { say "$PY lacks torch or numpy"; exit 2; }
if [ "$SETUP" = 1 ] && [ -n "$INK_SM" ]; then
    case "$INK_SM" in 100|103) ;; *) say 'INK_SM must be 100 or 103'; exit 2;; esac
else
    detected=$("$PY" "$H/pack100.py") || { say 'Could not select a GPU build target'; exit 2; }
    if [ -n "$INK_SM" ]; then
        if [ "$INK_SM" = 100 ] && [ "$detected" = 103 ]; then
            : # B200 packs (INK_SM=100) include both sm_100 and sm_103 binaries.
        elif [ "$INK_SM" != "$detected" ]; then
            say "INK_SM=$INK_SM does not match the selected GPU (sm_$detected)"; exit 2
        fi
    else
        INK_SM=$detected
    fi
fi
export INK_SM
if [ -z "$N" ]; then for d in "$("$PY" -c 'import nvidia; print(list(nvidia.__path__)[0])' 2>/dev/null)/cu13" "$(dirname "$(dirname "$(command -v nvcc 2>/dev/null)")")" $(ls -d /work/*/lib/python3*/site-packages/nvidia/cu13 /work/lib/python3*/site-packages/nvidia/cu13 /work/*/*/lib/python3*/site-packages/nvidia/cu13 /usr/local/cuda 2>/dev/null); do [ -x "$d/bin/nvcc" ] && { N=$d; break; }; done; fi
[ -n "$N" ] && export N
if [ "$SETUP" = 1 ]; then
    device="offline build for sm_$INK_SM"
else
    device=$("$PY" -c 'import torch; print(torch.cuda.get_device_name(), torch.cuda.get_device_capability())')
fi
say "$("$PY" -c 'import sys, torch; print("Python", sys.version.split()[0] + ", torch", torch.__version__)') on $device; $([ -n "$N" ] && "$N/bin/nvcc" --version | grep -o 'V[0-9][0-9.]*' | head -1); $(nproc) processors; commit ${COMMIT:-$(git -C "$H" rev-parse --short HEAD 2>/dev/null)}"
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used,power.limit,clocks.max.sm,clocks.max.mem,ecc.mode.current,mig.mode.current --format=csv,noheader >> "$RES/run.txt" 2>&1
# ---- 1. everything that can run side by side
extra(){ "$PY" - > "$W/work/missing.txt" <<'P'
import importlib.util as u
for m, p in dict(cv2='opencv-python-headless==5.1.0.95', numcodecs='numcodecs==0.18.0', einops='einops==0.8.2', timm='timm==1.0.32', torchvision='torchvision==0.29.2', huggingface_hub='huggingface_hub==2.8.0', tifffile='tifffile==2026.12.12', PIL='pillow==13.0.0', yaml='PyYAML==6.0.5', safetensors='safetensors==0.8.0', tqdm='tqdm==4.70.2', packaging='packaging==26.4', requests='requests==2.34.2', urllib3='urllib3==2.8.1', certifi='certifi==2026.11.20', idna='idna==3.22', charset_normalizer='charset-normalizer==3.5.3', httpx2='httpx2==2.18.2', httpcore2='httpcore2==2.18.2', h11='h11==0.16.0', anyio='anyio==4.16.0', click='click==8.5.1', truststore='truststore==0.10.5', filelock='filelock==4.7.0', fsspec='fsspec==2026.9.0').items():
    if u.find_spec(m) is None: print(p)
P
  [ -s "$W/work/missing.txt" ] || { echo 'nothing is missing'; return 0; }; cat "$W/work/missing.txt"
  "$PY" -m pip --version > /dev/null 2>&1 && "$PY" -m pip install -q --no-deps --no-warn-script-location --disable-pip-version-check --target "$W/extra" -r "$W/work/missing.txt" && return 0
  command -v uv > /dev/null && uv pip install --python "$PY" --no-deps --target "$W/extra" -r "$W/work/missing.txt" && return 0
  python3 -m venv "$W/work/pipenv" && "$W/work/pipenv/bin/pip" install -q uv && "$W/work/pipenv/bin/uv" pip install --python "$PY" --no-deps --target "$W/extra" -r "$W/work/missing.txt"; }
build(){
    if bash "$H/build100.sh" "$W/pack" run; then
        printf '%s\n' "$W/pack/run" > "$W/work/active-pack"
    else
        echo 'Retrying with the pinned compiler'
        unset N
        mkdir -p "$W/again/lib"
        cp "$W"/pack/lib/*.so "$W/again/lib/" 2>/dev/null
        bash "$H/build100.sh" "$W/again" run || return
        printf '%s\n' "$W/again/run" > "$W/work/active-pack"
    fi
}
export -f extra build; export W H
J=$(( $(nproc) > 21 ? 21 : $(nproc) ))
part extra 180 bash -c extra & a=$!; JOBS=${JOBS:-$J} part build "${INK_BUILD_TIMEOUT:-420}" bash -c build & b=$!; part base 300 bash "$H/../base.sh" "$W/base" & c=$!; part layers 300 "$PY" "$H/run/layers.py" "$W/layers" 20260220213127 20260220214732 20260221022814 & d=$!
wait $a; ea=$?; export PYTHONPATH=$W/extra; wait $b; eb=$?; wait $c; ec=$?; wait $d; ed=$?; [ "$ea$eb$ec$ed" = 0000 ] || { say 'the set-up is not whole, nothing was drawn'; pack_up; exit 1; }
IFS= read -r P < "$W/work/active-pack" || exit 1; grep -h 'readers and card' "$RES/build.log" | tee -a "$RES/run.txt"
[ -z "$SETUP" ] || { say "the set-up is there; nothing was drawn (SETUP=1)"; pack_up; exit 0; }
# ---- 2. and 3. one after the other: only one program at a time on the card
TEST_MAPS=$(mktemp -d "$W/test-maps.XXXXXX") || exit 1
rm -f "$RES/approved.json" "$RES/ours.json" "$RES/differ841.npz"
part approved 240 "$PY" "$H/run/approved100.py" "$P" "$W/base" "$RES" "$W/layers" "$TEST_MAPS"
approved_status=$?
"$PY" - "$RES" "$TEST_MAPS" <<'P' 2>&1 | tee -a "$RES/run.txt"
import sys, os, json, glob, shutil
R, M = sys.argv[1:]; f = R + '/approved.json'
if os.path.exists(f):
    r = json.load(open(f)); print('ANSWER:', r.get('ANSWER')); c = r.get('against the approved B300 maps') or {}; print('files with other numbers:', c.get('differ')); print('drawn:', {k: v for k, v in (r.get('drawn') or {}).items() if k in ('squares', 'ready', 'drawing', 'saving', 'total', 'redrawn', 'nb', 'card_GB') or 'ms a pair' in k}); [print(k + ':', json.dumps(v)) for k, v in (r.get('readers alone') or {}).items()]
    if c.get('differ') or 'error' in c: os.makedirs(R + '/maps', exist_ok=True); [shutil.copy(p, R + '/maps/') for p in glob.glob(M + '/n[35]/pub/20260220213127__*_16.png')]
P
rm -rf -- "$TEST_MAPS"
if [ "$approved_status" -ne 0 ]; then pack_up; exit "$approved_status"; fi
pack_up > /dev/null
part card 90 "$PY" "$H/run/card100.py" "$P" "$W/base" "$RES"; part speed 90 "$PY" "$H/run/speed100.py" "$P" "$W/base" "$RES" "$W/layers"
"$PY" -c "
import json; r = json.load(open('$RES/speed.json')); [print(k + ':', json.dumps(v)) for a in ('readers alone, 1', 'readers alone, 2') for k, v in (r.get(a) or {}).items()]" 2>&1 | tee -a "$RES/run.txt"
say "end, $(( $(date +%s) - T0 )) s in all"; pack_up
