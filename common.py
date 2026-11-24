"""Shared utilities: STL-10 loading, GPU augmentations, ResNet-18 builder, metrics.

All images are kept in RAM as uint8 tensors (N, 3, 96, 96). Batches are moved to the
GPU and augmented there, which avoids slow multi-process DataLoaders on Windows.
"""
import json
import math
import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

DATA_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
CLASSES = ["airplane", "bird", "car", "cat", "deer", "dog", "horse", "monkey", "ship", "truck"]
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ----------------------------------------------------------------------------- data
def load_stl10(split):
    """Returns (images uint8 tensor N x 3 x 96 x 96, labels int64 tensor or None)."""
    ds = torchvision.datasets.STL10(root=DATA_ROOT, split=split, download=False)
    x = torch.from_numpy(ds.data)  # already N, C, H, W
    y = torch.from_numpy(ds.labels.astype(np.int64)) if split != "unlabeled" else None
    return x, y


def subsample_per_class(x, y, frac, seed):
    """Keep `frac` of the labeled images, stratified by class (for label-efficiency runs)."""
    if frac >= 1.0:
        return x, y
    g = torch.Generator().manual_seed(seed)
    keep = []
    for c in range(len(CLASSES)):
        idx = (y == c).nonzero(as_tuple=True)[0]
        n = max(1, int(round(len(idx) * frac)))
        keep.append(idx[torch.randperm(len(idx), generator=g)[:n]])
    keep = torch.cat(keep)
    return x[keep], y[keep]


def iterate_batches(n, batch_size, shuffle, drop_last):
    idx = torch.randperm(n) if shuffle else torch.arange(n)
    stop = (n // batch_size) * batch_size if drop_last else n
    for i in range(0, stop, batch_size):
        yield idx[i:i + batch_size]


def to_gpu_float(x_uint8, device):
    """uint8 CPU batch -> float [0,1] GPU batch."""
    return x_uint8.pin_memory().to(device, non_blocking=True).float().div_(255.0)


def normalize(x):
    return (x - MEAN.to(x.device)) / STD.to(x.device)


# ------------------------------------------------------------------ GPU augmentations
def random_resized_crop_flip(x, scale=(0.2, 1.0), ratio=(3 / 4, 4 / 3), flip_p=0.5, out_size=96):
    """Batched RandomResizedCrop + horizontal flip with per-sample parameters (affine_grid)."""
    b, dev = x.shape[0], x.device
    area = torch.empty(b, device=dev).uniform_(*scale)
    log_r = torch.empty(b, device=dev).uniform_(math.log(ratio[0]), math.log(ratio[1]))
    r = torch.exp(log_r)
    w = torch.sqrt(area * r).clamp(max=1.0)  # fraction of full width
    h = torch.sqrt(area / r).clamp(max=1.0)
    cx = (torch.rand(b, device=dev) * 2 - 1) * (1 - w)
    cy = (torch.rand(b, device=dev) * 2 - 1) * (1 - h)
    flip = torch.where(torch.rand(b, device=dev) < flip_p, -1.0, 1.0)
    theta = torch.zeros(b, 2, 3, device=dev)
    theta[:, 0, 0] = w * flip
    theta[:, 0, 2] = cx
    theta[:, 1, 1] = h
    theta[:, 1, 2] = cy
    grid = F.affine_grid(theta, (b, 3, out_size, out_size), align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)


def _gray(x):
    return (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])


def color_jitter(x, p=0.8, brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1):
    b, dev = x.shape[0], x.device
    apply = (torch.rand(b, 1, 1, 1, device=dev) < p).float()
    out = x

    f = 1 + torch.empty(b, 1, 1, 1, device=dev).uniform_(-brightness, brightness)
    out = (out * f).clamp(0, 1)

    f = 1 + torch.empty(b, 1, 1, 1, device=dev).uniform_(-contrast, contrast)
    m = _gray(out).mean(dim=(1, 2, 3), keepdim=True)
    out = ((out - m) * f + m).clamp(0, 1)

    f = 1 + torch.empty(b, 1, 1, 1, device=dev).uniform_(-saturation, saturation)
    g = _gray(out)
    out = ((out - g) * f + g).clamp(0, 1)

    # hue shift = rotation of the chroma plane in YIQ space
    ang = torch.empty(b, device=dev).uniform_(-hue, hue) * 2 * math.pi
    to_yiq = torch.tensor([[0.299, 0.587, 0.114], [0.596, -0.274, -0.322], [0.211, -0.523, 0.312]], device=dev)
    to_rgb = torch.linalg.inv(to_yiq)
    cos, sin = torch.cos(ang), torch.sin(ang)
    rot = torch.zeros(b, 3, 3, device=dev)
    rot[:, 0, 0] = 1
    rot[:, 1, 1], rot[:, 1, 2] = cos, -sin
    rot[:, 2, 1], rot[:, 2, 2] = sin, cos
    mat = to_rgb.unsqueeze(0) @ rot @ to_yiq.unsqueeze(0)  # b x 3 x 3
    out = torch.einsum("bij,bjhw->bihw", mat, out).clamp(0, 1)

    return apply * out + (1 - apply) * x


def random_grayscale(x, p=0.2):
    apply = (torch.rand(x.shape[0], 1, 1, 1, device=x.device) < p).float()
    return apply * _gray(x).expand_as(x) + (1 - apply) * x


def random_gaussian_blur(x, p=0.5, kernel_size=9, sigma=(0.1, 2.0)):
    b, c, hgt, wid = x.shape
    dev = x.device
    s = torch.empty(b, device=dev).uniform_(*sigma)
    half = kernel_size // 2
    t = torch.arange(-half, half + 1, device=dev, dtype=x.dtype)
    k = torch.exp(-(t[None] ** 2) / (2 * s[:, None] ** 2))
    k = k / k.sum(dim=1, keepdim=True)  # b x k
    k = k.repeat_interleave(c, dim=0)  # (b*c) x k
    y = x.reshape(1, b * c, hgt, wid)
    y = F.pad(y, (half, half, half, half), mode="reflect")
    y = F.conv2d(y, k.view(b * c, 1, 1, kernel_size), groups=b * c)
    y = F.conv2d(y, k.view(b * c, 1, kernel_size, 1), groups=b * c)
    y = y.view(b, c, hgt, wid)
    apply = (torch.rand(b, 1, 1, 1, device=dev) < p).float()
    return apply * y + (1 - apply) * x


def simclr_augment(x):
    """SimCLR view: crop+flip, color jitter (p=.8), grayscale (p=.2), blur (p=.5), normalize."""
    x = random_resized_crop_flip(x, scale=(0.2, 1.0))
    x = color_jitter(x)
    x = random_grayscale(x)
    x = random_gaussian_blur(x)
    return normalize(x)


def supervised_augment(x):
    """Light augmentation for supervised training / fine-tuning."""
    return normalize(random_resized_crop_flip(x, scale=(0.35, 1.0)))


# --------------------------------------------------------------------------- model
def build_backbone(init):
    """ResNet-18 with the classification layer removed (outputs 512-d features).

    init: 'scratch' | 'imagenet' | path to a SimCLR checkpoint.
    The same architecture is used in every experiment so the comparison is fair.
    """
    if init == "imagenet":
        net = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
    else:
        net = torchvision.models.resnet18(weights=None)
    net.fc = nn.Identity()
    if init not in ("scratch", "imagenet"):
        state = torch.load(init, map_location="cpu", weights_only=False)
        net.load_state_dict(state["backbone"], strict=True)
        print(f"Loaded SimCLR backbone from {init} (epoch {state.get('epoch')})")
    return net


class Classifier(nn.Module):
    def __init__(self, backbone, num_classes=10):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Linear(512, num_classes)

    def forward(self, x):
        return self.head(self.backbone(x))


# ------------------------------------------------------------------------- metrics
@torch.no_grad()
def predict(model, x_all, device, batch_size=500):
    model.eval()
    preds = []
    for idx in iterate_batches(len(x_all), batch_size, shuffle=False, drop_last=False):
        xb = normalize(to_gpu_float(x_all[idx], device))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            preds.append(model(xb).argmax(1).cpu())
    return torch.cat(preds)


def compute_metrics(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "per_class_f1": f1_score(y_true, y_pred, average=None).tolist(),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


@torch.no_grad()
def extract_features(backbone, x_all, device, batch_size=500):
    backbone.eval()
    feats = []
    for idx in iterate_batches(len(x_all), batch_size, shuffle=False, drop_last=False):
        xb = normalize(to_gpu_float(x_all[idx], device))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            feats.append(backbone(xb).float())
    return torch.cat(feats)


@torch.no_grad()
def knn_accuracy(backbone, x_train, y_train, x_test, y_test, device, k=20, temperature=0.07):
    """Weighted k-NN classifier on L2-normalised features (standard SSL monitor)."""
    ftr = F.normalize(extract_features(backbone, x_train, device), dim=1)
    fte = F.normalize(extract_features(backbone, x_test, device), dim=1)
    ytr = y_train.to(device)
    correct = 0
    for i in range(0, len(fte), 1000):
        sim = fte[i:i + 1000] @ ftr.T
        w, nn_idx = sim.topk(k, dim=1)
        w = (w / temperature).exp()
        votes = torch.zeros(sim.shape[0], len(CLASSES), device=device)
        votes.scatter_add_(1, ytr[nn_idx], w)
        correct += (votes.argmax(1).cpu() == y_test[i:i + 1000]).sum().item()
    return correct / len(y_test)


def save_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
