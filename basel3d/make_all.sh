#!/usr/bin/env bash
# The whole workflow, from open data to finished film.   ./make_all.sh [step ...]
# Steps: data model check film grade bridge   (default: all, in this order)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
DATA=${DATA:-data} OUT=${OUT:-out}

for step in "${@:-data model check film grade bridge}"; do
  for s in $step; do
    echo "== $s"
    case $s in
      data)  "$PY" fetch_data.py "$DATA" ;;
      model) "$PY" build_basel.py "$DATA" "$OUT" ;;
      check) "$PY" tools/test_walk.py "$OUT/basel_stadt.blend" "$DATA" ;;
      film)  "$PY" film.py "$OUT/basel_stadt.blend" "$OUT/film" --samples 4 ;;
      grade) "$PY" grade_film.py "$OUT/film" "$OUT/basel_film.mp4" ;;
      bridge) "$PY" fetch_bridge_data.py "$DATA"
              "$PY" tools/test_people.py "$DATA"
              "$PY" bridge_shot.py "$OUT/film/basel_film.blend" "$DATA" "$OUT/bridge" ;;
      *) echo "unknown step: $s" >&2; exit 2 ;;
    esac
  done
done
