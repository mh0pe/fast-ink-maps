#!/bin/sh
# stands where today's program looks for a compiler (NVCC). It asks for one before it looks whether its small steps are there already; they are, so this is never called. If it is, a step is missing in the pack
echo "nothing is compiled when a run starts: a step is not in this pack, because a source was changed after it was built (build100.sh makes it). Asked for: $*" >&2; exit 1
