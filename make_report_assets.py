"""Aggregate results/*.json into the results table (Markdown + LaTeX) and the report figures."""
import glob
import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
RES, FIG = os.path.join(ROOT, "results"), os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)

# fixed method -> colour mapping (same colour for a method in every figure)
METHODS = ["scratch", "simclr", "imagenet"]
LABEL = {"scratch": "From scratch", "simclr": "SimCLR (ours, STL-10 unlabeled)", "imagenet": "ImageNet supervised"}
SHORT = {"scratch": "Scratch", "simclr": "SimCLR", "imagenet": "ImageNet"}
COLOR = {"scratch": "#2a78d6", "simclr": "#eb6834", "imagenet": "#1baf7a"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

# Figures are drawn at their printed size (IEEE column = 3.5 in, full width = 7.16 in) so that
# the text in the figures has the same size as the caption text in the paper.
COL_W, FULL_W = 3.5, 7.16
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.titlecolor": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
    "ytick.major.size": 2.5, "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02, "lines.linewidth": 1.5,
})


def load_runs():
    runs = defaultdict(list)  # (init, protocol, frac) -> list of run dicts
    for f in glob.glob(os.path.join(RES, "*_seed*.json")):
        r = json.load(open(f))
        a = r["args"]
        runs[(r["init"], a["protocol"], a["label_frac"])].append(r)
    return runs


def ms(vals):
    vals = np.array(vals) * 100
    return vals.mean(), (vals.std(ddof=1) if len(vals) > 1 else 0.0), len(vals)


def results_table(runs):
    fracs = sorted({k[2] for k in runs}, reverse=True)
    rows_md = ["| Initialisation | Protocol | " + " | ".join(
        f"Acc ({f:.0%} labels) | Macro-F1 ({f:.0%} labels)" for f in fracs) + " |",
        "|---|---|" + "---|---|" * len(fracs)]
    rows_tex = []
    for m in METHODS:
        for proto in ["linear", "finetune"]:
            if not any((m, proto, f) in runs for f in fracs):
                continue
            cells_md, cells_tex = [], []
            for f in fracs:
                rs = runs.get((m, proto, f), [])
                for key in ["accuracy", "macro_f1"]:
                    if rs:
                        mu, sd, n = ms([r["metrics"][key] for r in rs])
                        cells_md.append(f"{mu:.2f} ± {sd:.2f} (n={n})")
                        cells_tex.append(f"{mu:.2f} $\\pm$ {sd:.2f}")
                    else:
                        cells_md.append("–")
                        cells_tex.append("--")
            pname = "Linear probe" if proto == "linear" else "Fine-tune"
            rows_md.append(f"| {LABEL[m]} | {pname} | " + " | ".join(cells_md) + " |")
            rows_tex.append(f"{SHORT[m]} & {pname} & " + " & ".join(cells_tex) + " \\\\")
    md = "\n".join(rows_md)
    open(os.path.join(RES, "results_table.md"), "w", encoding="utf-8").write(md + "\n")
    open(os.path.join(RES, "results_table.tex"), "w", encoding="utf-8").write("\n".join(rows_tex) + "\n")
    print(md)


def fig_simclr_pretrain():
    path = os.path.join(RES, "simclr_pretrain.json")
    if not os.path.exists(path):
        return
    h = json.load(open(path))["history"]
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 1.45))
    ep = [r["epoch"] for r in h]
    axes[0].plot(ep, [r["loss"] for r in h], color=COLOR["simclr"])
    axes[0].set(xlabel="Pretraining epoch", title="NT-Xent loss")
    k = [(r["epoch"], r["knn_acc"] * 100) for r in h if "knn_acc" in r]
    axes[1].plot(*zip(*k), color=COLOR["simclr"], marker="o", markersize=3)
    axes[1].annotate(f"{k[-1][1]:.1f}", k[-1], textcoords="offset points", xytext=(0, -9), ha="center",
                     color=INK, fontsize=7)
    axes[1].set(xlabel="Pretraining epoch", title="20-NN test accuracy (%)", ylim=(40, 85))
    for ax in axes:
        ax.set_xticks([0, 50, 100])
    fig.tight_layout(w_pad=1.0)
    fig.savefig(os.path.join(FIG, "simclr_pretraining.png"))
    plt.close(fig)


def fig_learning_curves(runs):
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 1.85), sharey=True)
    for ax, frac in zip(axes, [1.0, 0.1]):
        ends = []
        for m in METHODS:
            rs = runs.get((m, "finetune", frac))
            if not rs:
                continue
            ep = [h["epoch"] for h in rs[0]["history"] if "test_acc" in h]
            acc = np.array([[h["test_acc"] * 100 for h in r["history"] if "test_acc" in h] for r in rs])
            mu = acc.mean(0)
            ax.plot(ep, mu, color=COLOR[m], label=SHORT[m])
            if len(rs) > 1:
                ax.fill_between(ep, acc.min(0), acc.max(0), color=COLOR[m], alpha=0.15, linewidth=0)
            ends.append([mu[-1], mu[-1], ep[-1]])
        # end-of-line value labels, pushed apart so they never overlap
        ends.sort(key=lambda e: -e[0])
        for i in range(1, len(ends)):
            ends[i][1] = min(ends[i][1], ends[i - 1][1] - 6)
        for val, ypos, x in ends:
            ax.text(x + 2, ypos, f"{val:.1f}", va="center", color=INK, fontsize=7, clip_on=False)
        n = 5000 if frac == 1.0 else int(5000 * frac)
        ax.set(xlabel="Fine-tuning epoch", title=f"{frac:.0%} labels ({n:,} images)", ylim=(0, 100))
    axes[0].set_ylabel("Test accuracy (%)")
    axes[1].legend(loc="lower right", ncol=3)
    fig.tight_layout(w_pad=2.5)
    fig.savefig(os.path.join(FIG, "learning_curves.png"))
    plt.close(fig)


def fig_lp_vs_ft(runs, frac=0.1):
    """Linear probe (dashed) vs fine-tuning (solid) test accuracy for the two pretrained models."""
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 1.55), sharey=True)
    for ax, m in zip(axes, ["simclr", "imagenet"]):
        for proto, ls in [("finetune", "-"), ("linear", "--")]:
            rs = runs.get((m, proto, frac))
            if not rs:
                continue
            ep = [h["epoch"] for h in rs[0]["history"] if "test_acc" in h]
            acc = np.array([[h["test_acc"] * 100 for h in r["history"] if "test_acc" in h] for r in rs])
            ax.plot(ep, acc.mean(0), color=COLOR[m], linestyle=ls, label="FT" if proto == "finetune" else "LP")
            if len(rs) > 1:
                ax.fill_between(ep, acc.min(0), acc.max(0), color=COLOR[m], alpha=0.12, linewidth=0)
        ax.set(xlabel="Epoch", title=f"{SHORT[m]}, {frac:.0%} labels", ylim=(60, 90))
        ax.set_xticks([0, 50, 100])
        ax.legend(loc="lower right", handlelength=1.8)
    axes[0].set_ylabel("Test accuracy (%)")
    fig.tight_layout(w_pad=1.0)
    fig.savefig(os.path.join(FIG, "lp_vs_ft.png"))
    plt.close(fig)


def fig_per_class_f1(runs):
    rs_all = {m: runs.get((m, "finetune", 1.0)) for m in METHODS}
    rs_all = {m: r for m, r in rs_all.items() if r}
    if not rs_all:
        return
    classes = next(iter(rs_all.values()))[0]["classes"]
    x = np.arange(len(classes))
    w = 0.8 / len(rs_all)
    fig, ax = plt.subplots(figsize=(COL_W, 1.75))
    for i, (m, rs) in enumerate(rs_all.items()):
        f1 = np.mean([r["metrics"]["per_class_f1"] for r in rs], axis=0) * 100
        ax.bar(x + (i - (len(rs_all) - 1) / 2) * w, f1, w * 0.9, color=COLOR[m], label=SHORT[m])
    ax.set_xticks(x, classes, rotation=35, ha="right", rotation_mode="anchor")
    ax.tick_params(axis="x", length=0)
    ax.set(ylabel="F1 (%)", ylim=(0, 100))
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=len(rs_all), loc="lower center", bbox_to_anchor=(0.5, 1.0), handlelength=1, columnspacing=1.2)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "per_class_f1.png"))
    plt.close(fig)


def fig_confusion(runs):
    rs_all = [(m, runs.get((m, "finetune", 1.0))) for m in METHODS]
    rs_all = [(m, r) for m, r in rs_all if r]
    if not rs_all:
        return
    classes = rs_all[0][1][0]["classes"]
    fig, axes = plt.subplots(1, len(rs_all), figsize=(FULL_W, 2.45))
    axes = np.atleast_1d(axes)
    for ax, (m, rs) in zip(axes, rs_all):
        # average of the per-seed row-normalised matrices
        cm = np.mean([np.array(r["metrics"]["confusion_matrix"], float) for r in rs], axis=0)
        cm = cm / cm.sum(1, keepdims=True) * 100
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=100)
        ax.set_xticks(range(10), classes, rotation=90)
        ax.set_yticks(range(10), classes if ax is axes[0] else [])
        ax.tick_params(length=0, labelsize=6.5)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.grid(False)
        ax.set_title(f"{SHORT[m]} (acc. {np.trace(cm) / 10:.1f}%)")
        for i in range(10):
            for j in range(10):
                if cm[i, j] >= 4.5:
                    ax.text(j, i, f"{cm[i, j]:.0f}", ha="center", va="center", fontsize=5.5,
                            color="white" if cm[i, j] > 50 else INK)
        ax.set_xlabel("Predicted class")
    axes[0].set_ylabel("True class")
    fig.tight_layout(w_pad=0.5)
    fig.savefig(os.path.join(FIG, "confusion_matrices.png"))
    plt.close(fig)


if __name__ == "__main__":
    runs = load_runs()
    results_table(runs)
    fig_simclr_pretrain()
    fig_learning_curves(runs)
    fig_lp_vs_ft(runs)
    fig_per_class_f1(runs)
    fig_confusion(runs)
    print("Figures written to", FIG)
