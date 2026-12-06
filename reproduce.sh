#!/usr/bin/env bash
# Full pipeline on each road (plane sweep + VGGT + SAM 2 masks), then summary tables.
set -e
for R in germany_day2_7 germany_5_sw germany_13 germany_day2_11 germany_day2_1 germany_day2_3 germany_day2_10; do
  python scripts/eval_potholes.py "data/card/germany_2days/$R" --out "results/$R" --vggt --mask-dir "results/masks/$R" --make-masks
done
echo "== original roads (settings chosen here) =="
python scripts/report_potholes.py results/germany_day2_7/potholes.csv results/germany_5_sw/potholes.csv
echo "== held-out roads =="
python scripts/report_potholes.py results/germany_13/potholes.csv results/germany_day2_11/potholes.csv results/germany_day2_1/potholes.csv results/germany_day2_3/potholes.csv results/germany_day2_10/potholes.csv
