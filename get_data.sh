#!/usr/bin/env bash
# Download what the evaluation needs from CARD (gated: request access, then huggingface-cli login).
set -e
python scripts/scan_labels.py
for R in germany_day2_7 germany_5_sw germany_13 germany_day2_11 germany_day2_1 germany_day2_3 germany_day2_10; do
  python scripts/download_seq.py "$R" --max-frames 40 --context 0
  python scripts/download_more.py "$R"
  python scripts/calibrate_height.py "data/card/germany_2days/$R"
done
