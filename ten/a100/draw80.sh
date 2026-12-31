#!/bin/bash
# draw80.sh NAME PACK CFG GB (CFG: "nb5=8, nb3=8, ahead=1"; GB: the memory this run may take, for a card that other work shares): on the Colab machine: the comparison on 841 and 814 with the readers of PACK (packrun.sh), drawn on this card alone (lock), then scored on the processor. /w and /l lead to our own folder
N=$1; CFG=$3; GB=$4; D=/content/ink10/final_$N; mkdir -p $D/kit $D/libs; tar xzf /content/ink10/$2 -C $D/kit || exit 1; cd $D/kit
export VILLA=/w/v3kit/src READER3=/w/v3kit/reader-v3.pth NORMS_DIR=$D/libs NVCC=/content/ink10/venv2/lib/python3.13/site-packages/nvidia/cu13/bin/nvcc PYTHONPATH=$D/kit:/w/speed2:/w/free:/w:/w/opt/v5 PYTHONDONTWRITEBYTECODE=1
PY=/content/ink10/venv2/bin/python; date -u +%T
flock /content/ink10/gpu.lock timeout 400 $PY -B -c "import torch, compare80 as C, sys; torch.cuda.set_per_process_memory_fraction(float(sys.argv[3]) * 1e9 / torch.cuda.get_device_properties(0).total_memory); print(C.brief(C.draw(sys.argv[1], check=False, **eval(\"dict(\" + sys.argv[2] + \")\"))))" $N "$CFG" $GB > $D/draw.log 2>&1; echo "drawn $? $(date -u +%T)"
timeout 500 $PY -B -c "import compare10 as C, sys; print(C.brief(C.score(name=sys.argv[1])))" $N > $D/score.log 2>&1; echo "scored $? $(date -u +%T)"
