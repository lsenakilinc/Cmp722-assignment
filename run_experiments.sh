#!/usr/bin/env bash
# Reproduces every number in the report.  Usage:  bash run_experiments.sh [baselines|simclr|all]
set -e
cd "$(dirname "$0")"
mkdir -p logs
STAGE=${1:-all}
SIMCLR=checkpoints/simclr_backbone.pt

if [[ $STAGE == baselines || $STAGE == all ]]; then
  for seed in 0 1 2; do
    for frac in 1.0 0.1; do
      python train_classifier.py --init scratch  --label_frac $frac --seed $seed
      python train_classifier.py --init imagenet --label_frac $frac --seed $seed
      python train_classifier.py --init imagenet --label_frac $frac --seed $seed --protocol linear
    done
  done
fi

if [[ $STAGE == all ]]; then
  python pretrain_simclr.py --epochs 100          # ~3 h on an RTX 3050 laptop GPU
fi

if [[ $STAGE == simclr || $STAGE == all ]]; then
  for seed in 0 1 2; do
    for frac in 1.0 0.1; do
      python train_classifier.py --init $SIMCLR --label_frac $frac --seed $seed
      python train_classifier.py --init $SIMCLR --label_frac $frac --seed $seed --protocol linear
    done
  done
fi

python make_report_assets.py
