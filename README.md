# CMP722 – Self-Supervised Learning vs. Fine-Tuning on STL-10

Compares three ways of initialising the **same ResNet-18** for 10-class classification on STL-10:

| Initialisation | Pretraining data | Labels used in pretraining |
|---|---|---|
| From scratch (baseline) | – | – |
| **SimCLR** (self-supervised, implemented here) | STL-10 unlabeled split (100k) + train images | none |
| ImageNet supervised (torchvision `IMAGENET1K_V1`) | ImageNet-1k (1.28M) | 1.28M |

Each initialisation is evaluated with **full fine-tuning** and with a **linear probe** (frozen backbone),
using 100% (5,000) and 10% (500) of the labeled training images, 3 seeds each, on the 8,000-image test set.
Metrics: accuracy and macro-F1 (plus per-class F1 and confusion matrices).

## Results (STL-10 test set, mean ± std over 3 seeds)

| Initialisation | Protocol | Acc. (5,000 labels) | Macro-F1 (5,000 labels) | Acc. (500 labels) | Macro-F1 (500 labels) |
|---|---|---|---|---|---|
| From scratch | Fine-tune | 71.67 ± 0.72 | 71.32 ± 0.73 | 42.00 ± 1.08 | 41.56 ± 1.09 |
| SimCLR (STL-10 unlabeled) | Linear probe | 81.23 ± 0.03 | 81.23 ± 0.03 | 76.50 ± 0.35 | 76.51 ± 0.48 |
| SimCLR (STL-10 unlabeled) | Fine-tune | 86.32 ± 0.07 | 86.32 ± 0.08 | 77.93 ± 0.79 | 77.98 ± 0.85 |
| ImageNet supervised | Linear probe | 86.62 ± 0.10 | 86.60 ± 0.10 | **83.23 ± 0.79** | **83.18 ± 0.78** |
| ImageNet supervised | Fine-tune | **90.97 ± 0.19** | **90.95 ± 0.19** | 80.73 ± 1.51 | 80.63 ± 1.61 |

![Fine-tuning curves](figures/learning_curves.png)
![SimCLR pretraining](figures/simclr_pretraining.png)

## Files
| File | Purpose |
|---|---|
| `common.py` | data loading, GPU augmentations, ResNet-18 builder, metrics, k-NN monitor |
| `pretrain_simclr.py` | SimCLR pretraining (NT-Xent loss, resumable checkpoints) |
| `train_classifier.py` | baseline / fine-tuning / linear-probe training and evaluation |
| `make_report_assets.py` | results table (`results/results_table.md/.tex`) and figures (`figures/`) |
| `run_experiments.sh` | runs every experiment in the report |

## Setup
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu132   # CUDA build
pip install scikit-learn matplotlib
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

## Implementation notes
* Images stay in RAM as uint8; all augmentations (random resized crop, flip, colour jitter, grayscale,
  Gaussian blur) run batched on the GPU, so no DataLoader workers are needed (fast on Windows).
* Mixed precision (bfloat16) and channels-last memory format; SimCLR with batch 256 uses ~1.5 GB VRAM.
* Reported numbers are from the **last epoch** — the test set is never used for model selection.
