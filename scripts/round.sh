#!/usr/bin/env bash
# round.sh SCENE NEW OLD : build, measure, compare with the last accepted ruler report, print the weakest outlines.
cd "$(dirname "$0")/.."; set -eo pipefail
S=$1; N=$2; O=$3; B=outputs/production/${S}_$N.blend; R=reports/ruler_${S}_$N.json
PY="${PRODUCTION_PYTHON:-.venv/bin/python}"
"$PY" -m production.run build production/scenes/$S -o $B --preview 2>&1 | grep -iE "_ok|error|refus|line"
"$PY" -m production.measure $B production/scenes/$S -o $R | sed -n 1,8p
"$PY" -m production.measure --compare reports/ruler_${S}_$O.json $R || true
[ -f reports/ruler_${S}_v1.json ] && echo "against v1 (drift):" && "$PY" -m production.measure --compare reports/ruler_${S}_v1.json $R | grep -E "worse|lost|differs" || true
"$PY" - $R <<'P'
import json, sys
d = json.load(open(sys.argv[1]))
o = sorted(d["objects"], key=lambda o: o["outline_iou"] or 0)
print("weakest", [(x["id"], round(x["outline_iou"] or 0, 2)) for x in o[:10]], "\nnot closed", d["closed_failures"], "\nimages outside the library", d["settings"].get("images_outside_library"))
P
