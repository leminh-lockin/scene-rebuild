#!/usr/bin/env bash
# heldout.sh TAG SCENE... : render the held-out scenes if missing, then perceive, reconstruct and score them once.
cd "$(dirname "$0")/.."; set -e
T=$1; shift; S="$*"
for s in $S; do
  [ -f benchmarks/truth/$s/truth.blend ] || SR_GPU=1 scripts/blender.sh -b --factory-startup --python-exit-code 1 -P blender/make_benchmark.py -- $s benchmarks/rgb benchmarks/truth | grep -E "BENCHMARK_OK|Error"
done
.venv/bin/python -m scenerebuild.perception.run $(for s in $S; do echo benchmarks/rgb/$s.png runs/dev/$s.npz; done) >/dev/null
scripts/dev_eval.sh "$T" generate $S
