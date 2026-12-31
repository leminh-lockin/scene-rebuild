#!/usr/bin/env bash
# dev_eval.sh TAG COMPLETION SCENE... : reconstruct and score from cached perception
cd "$(dirname "$0")/.."; tag=$1; comp=$2; shift 2
for s in "$@"; do (OMP_NUM_THREADS=2 .venv/bin/python -c "
from scenerebuild.perception.run import load
from scenerebuild.pipeline import build
if __name__=='__main__': build(load('runs/dev/$s${PERC:-}.npz'),'runs/dev/${s}_$tag','$s','benchmarks/rgb/$s.png',completion='$comp')" 2>&1 | grep -v LAMA) & done; wait
.venv/bin/python -m scenerebuild.evaluation.benchmark runs/dev/eval_$tag.json $(for s in "$@"; do echo $s=runs/dev/${s}_$tag; done)
