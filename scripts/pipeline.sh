#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
step() { echo; echo "=== $(date +%H:%M:%S) $*"; }

step "1. train on the 90 % split (3 epochs) -> runs/dev"
python -m gec.train --out runs/dev --epochs 3

step "2. generate + score dev for every epoch"
for checkpoint in $(ls -d runs/dev/checkpoint-* | sort -t- -k2 -n); do
    echo "--- $checkpoint"
    python -m gec.predict --adapter "$checkpoint" --split dev
done
BEST_EPOCH=$(python -m gec.best_epoch runs/dev)

step "3. retrain on 100 % for $BEST_EPOCH epochs -> runs/full"
python -m gec.train --out runs/full --full --epochs "$BEST_EPOCH"

step "4. generate test with runs/full/final"
python -m gec.predict --adapter runs/full/final --split test

step "PIPELINE DONE → submission.csv"
