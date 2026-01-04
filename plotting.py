import os
from typing import Dict, List
import matplotlib.pyplot as plt
import numpy as np


def plot_training(history: Dict[str, List[float]], out_dir: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    fig, ax1 = plt.subplots(figsize=(8, 4))
    ax1.plot(history.get("train_loss", []), label="train loss")
    ax1.plot(history.get("val_loss", []), label="val loss")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("loss (1 - corr)")
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    if "val_corr" in history:
        ax2 = ax1.twinx()
        ax2.plot(history["val_corr"], color="green", linestyle="--", label="val corr")
        if "val_spear" in history:
            ax2.plot(history["val_spear"], color="purple", linestyle=":", label="val spear")
        ax2.set_ylabel("corr")
        ax2.legend(loc="lower right")
    out_path = os.path.join(out_dir, "training_curves.png")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def plot_corr_distribution(corr_values: np.ndarray, out_dir: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(corr_values, bins=30, alpha=0.75, color="steelblue")
    ax.set_xlabel("Pearson correlation")
    ax.set_ylabel("count")
    ax.grid(True, alpha=0.3)
    out_path = os.path.join(out_dir, "corr_distribution.png")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def plot_sample_predictions(
    preds: np.ndarray,
    targets: np.ndarray,
    out_path: str,
    max_samples: int = 100,
) -> str:
    """Plot prediction vs target for up to max_samples examples in a grid."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    n = min(max_samples, preds.shape[0], targets.shape[0])
    if n == 0:
        return out_path
    cols = 5
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 3), sharex=False, sharey=False)
    axes = np.atleast_1d(axes).reshape(rows, cols)
    xs = np.arange(preds.shape[1])
    for i in range(rows * cols):
        ax = axes.flat[i]
        if i < n:
            p = preds[i]
            t = targets[i]
            # compute Pearson/Spearman for the single sample
            p_center = p - p.mean()
            t_center = t - t.mean()
            pearson = float(np.dot(p_center, t_center) / (np.linalg.norm(p_center) * np.linalg.norm(t_center) + 1e-8))
            spear = float(np.corrcoef(np.argsort(p), np.argsort(t))[0, 1]) if len(p) > 1 else 0.0
            ax.plot(xs, t, label="target", lw=1.2)
            ax.plot(xs, p, label="pred", lw=1.2)
            ax.set_title(f"#{i} r={pearson:.2f} ρ={spear:.2f}", fontsize=9)
            ax.grid(True, alpha=0.3)
        else:
            ax.axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=2)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(out_path, dpi=600)
    plt.close(fig)
    return out_path
