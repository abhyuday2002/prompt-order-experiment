#!/bin/bash
# bash run.sh CELL SHARD/SHARDS WORKERS UNTIL_UTC   install, collect until the deadline, push results to a branch of their own
set -u; cd "$(dirname "$0")"; CELL=$1 SHARD=$2 W=$3 UNTIL=$4; BR=claude/landscape-$CELL-${SHARD/\//of}
export HF_HUB_DISABLE_XET=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1; V=/tmp/landscape-venv
[ -x $V/bin/python ] || { uv venv -q $V --python 3.12 && uv pip install -q --python $V/bin/python torch==2.16.0 transformers==4.57.6 datasets==5.0.1 numpy==2.3.5; } || exit 1
$V/bin/python -c "import study; study.load('$CELL')" || exit 1     # download once before the workers start
git checkout -q -B "$BR" || exit 1
push(){ git add results && { git diff --cached --quiet || git commit -qm "Landscape results $CELL $SHARD" -m "Co-Authored-By: Claude <noreply@anthropic.com>"; }; for i in 1 2 3 4; do git push -q -u origin "$BR" && echo "pushed $BR $(date -u +%T)" && return; sleep $((2**i)); done; echo "PUSH FAILED"; }
$V/bin/python study.py --cell $CELL --shard $SHARD --workers $W --until $UNTIL & JOB=$!
sleep 240; push
while kill -0 $JOB 2>/dev/null; do for i in $(seq 40); do kill -0 $JOB 2>/dev/null || break; sleep 15; done; push; done
wait $JOB; echo "study exit $?"; push
