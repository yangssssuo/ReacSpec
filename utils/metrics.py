import torch
from torch import Tensor
import torch.nn.functional as F


def pearson_corr(x: Tensor, y: Tensor, eps: float = 1e-8) -> Tensor:
    """Compute Pearson correlation per batch and return mean correlation."""
    x_centered = x - x.mean(dim=1, keepdim=True)
    y_centered = y - y.mean(dim=1, keepdim=True)
    cov = (x_centered * y_centered).sum(dim=1)
    x_std = torch.sqrt((x_centered ** 2).sum(dim=1) + eps)
    y_std = torch.sqrt((y_centered ** 2).sum(dim=1) + eps)
    corr = cov / (x_std * y_std + eps)
    return corr.clamp(-1.0, 1.0)

def spearman_corr(x: Tensor, y: Tensor) -> Tensor:
    """Compute Spearman correlation per batch and return mean correlation."""
    x_rank = x.argsort(dim=1).argsort(dim=1).float()
    y_rank = y.argsort(dim=1).argsort(dim=1).float()
    return pearson_corr(x_rank, y_rank)


def pearson_loss(pred: Tensor, target: Tensor) -> Tensor:
    """Loss = 1 - mean Pearson correlation (maximize correlation)."""
    corr = pearson_corr(pred, target)
    return 1.0 - corr.mean()


def cosine_distance(pred: Tensor, target: Tensor, eps: float = 1e-8) -> Tensor:
    """1 - cosine similarity averaged over batch."""
    sim = F.cosine_similarity(pred, target, dim=1, eps=eps)
    return 1.0 - sim.mean()


def grad_l1_loss(pred: Tensor, target: Tensor) -> Tensor:
    """L1 loss on first-order differences along sequence dimension."""
    pred_grad = pred.diff(dim=1)
    target_grad = target.diff(dim=1)
    return F.l1_loss(pred_grad, target_grad)
