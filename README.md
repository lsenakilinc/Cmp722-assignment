# CMP722 – Self-Supervised Learning and Fine-Tuning on STL-10

This project compares three ways of training a ResNet-18 on STL-10: training from scratch,
SimCLR self-supervised pretraining, and fine-tuning ImageNet weights.

## Setup
```bash
pip install -r requirements.txt
```

## Run
```bash
python pretrain_simclr.py --epochs 100
python train_classifier.py --init scratch
python train_classifier.py --init imagenet
python train_classifier.py --init checkpoints/simclr_backbone.pt
```

Use `--protocol linear` for a linear probe and `--label_frac 0.1` to train with 10% of the labels.
To run all experiments at once: `bash run_experiments.sh`.
