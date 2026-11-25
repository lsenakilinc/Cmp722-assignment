# CMP722 – Self-Supervised Learning vs. Fine-Tuning on STL-10

Compares three ways of initialising the **same ResNet-18** for 10-class classification on STL-10:
training from scratch, **SimCLR** self-supervised pretraining on the STL-10 unlabeled split,
and supervised ImageNet weights (torchvision `IMAGENET1K_V1`).
Each pretrained model is evaluated with full fine-tuning and with a linear probe,
using 100% and 10% of the labeled training images (3 seeds each). Metrics: accuracy and macro-F1.

## Files
| File | Purpose |
|---|---|
| `common.py` | data loading, GPU augmentations, ResNet-18 builder, metrics, k-NN monitor |
| `pretrain_simclr.py` | SimCLR pretraining (NT-Xent loss, resumable checkpoints) |
| `train_classifier.py` | baseline / fine-tuning / linear-probe training and evaluation |
| `make_report_assets.py` | builds the results table and figures from `results/*.json` |
| `run_experiments.sh` | runs every experiment |

## Setup
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu132   # CUDA build
pip install -r requirements.txt
python -c "from torchvision.datasets import STL10; STL10('data', split='train', download=True)"
```

## Run
```bash
bash run_experiments.sh            # everything (~4 h on an RTX 3050 6 GB laptop GPU)
# or individually:
python pretrain_simclr.py --epochs 100
python train_classifier.py --init scratch
python train_classifier.py --init imagenet
python train_classifier.py --init checkpoints/simclr_backbone.pt
python train_classifier.py --init checkpoints/simclr_backbone.pt --protocol linear --label_frac 0.1
python make_report_assets.py
```
Results are written to `results/` and figures to `figures/`.

## Implementation notes
* Images stay in RAM as uint8; all augmentations (random resized crop, flip, colour jitter, grayscale,
  Gaussian blur) run batched on the GPU, so no DataLoader workers are needed.
* Mixed precision (bfloat16) and channels-last memory format; SimCLR with batch 256 uses ~1.5 GB VRAM.
* Reported numbers are from the **last epoch**; the test set is never used for model selection.
