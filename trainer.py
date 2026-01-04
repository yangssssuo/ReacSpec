import os
from typing import Dict, List, Tuple

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from utils.metrics import pearson_loss, pearson_corr, spearman_corr, cosine_distance, grad_l1_loss
from plotting import plot_sample_predictions



class Trainer:
    def __init__(
        self,
        model: torch.nn.Module,
        device: torch.device,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        scheduler: str = "cosine",
        loss_type: str = "hybrid",
        pearson_weight: float = 0.5,
        spec_loss_type: str = "none",
        spec_loss_weight: float = 0.0,
        huber_delta: float = 1.0,
        smoothl1_beta: float = 1.0,
        noise_std: float = 0.0,
        output_dir: str = "outputs",
    ) -> None:
        self.model = model.to(device)
        self.device = device
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        self.output_dir = output_dir
        self.loss_type = loss_type
        self.pearson_weight = pearson_weight
        self.mse_loss = torch.nn.MSELoss()
        self.mae_loss = torch.nn.L1Loss()
        self.smoothl1_loss = torch.nn.SmoothL1Loss(beta=smoothl1_beta)
        self.huber_delta = huber_delta
        self.huber_loss = torch.nn.HuberLoss(delta=huber_delta)
        self.spec_loss_type = spec_loss_type
        self.spec_loss_weight = spec_loss_weight
        self.scheduler_name = scheduler
        self.scheduler = None  # will be created in fit once epochs known
        self.noise_std = noise_std
        os.makedirs(self.output_dir, exist_ok=True)

    def _run_epoch(
        self,
        loader: DataLoader,
        train: bool = True,
    ) -> Tuple[float, float]:
        self.model.train(train)
        total_loss = 0.0
        total_corr = 0.0
        total_spear = 0.0
        num_batches = 0
        for xb, yb in tqdm(loader, desc="train" if train else "eval", leave=False):
            xb = xb.to(self.device)
            yb = yb.to(self.device)
            with torch.set_grad_enabled(train):
                if train and self.noise_std > 0:
                    xb = xb + torch.randn_like(xb) * self.noise_std
                pred = self.model(xb)
                loss = self._compute_loss(pred, yb)

                corr = pearson_corr(pred, yb).mean().item()
                spear = spearman_corr(pred, yb).mean().item()
                if train:
                    self.optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)
                    self.optimizer.step()
            total_loss += loss.item()
            total_corr += corr
            total_spear += spear
            num_batches += 1
        return total_loss / max(1, num_batches), total_corr / max(1, num_batches), total_spear / max(1, num_batches)

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        test_loader: DataLoader = None,
        epochs: int = 10,
        checkpoint_every: int = 10,
    ) -> Dict[str, List[float]]:
        history: Dict[str, List[float]] = {"train_loss": [], "val_loss": [], "val_corr": [], "val_spear": []}
        best_corr = -float("inf")

        # initialize scheduler here because epochs is known
        if self.scheduler_name == "cosine":
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=epochs, eta_min=1e-5)
        elif self.scheduler_name == "plateau":
            self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, mode="min", factor=0.5, patience=10, min_lr=1e-6)
        else:
            self.scheduler = None

        for epoch in range(1, epochs + 1):
            train_loss, train_corr, train_spear = self._run_epoch(train_loader, train=True)
            val_loss, val_corr_val, val_spear = self._run_epoch(val_loader, train=False)
            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["val_corr"].append(val_corr_val)
            history["val_spear"].append(val_spear)
            print(
                f"Epoch {epoch}/{epochs} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | val_corr={val_corr_val:.4f}, val_spear={val_spear:.4f}"
            )

            # step scheduler
            if self.scheduler is not None:
                if self.scheduler_name == "plateau":
                    self.scheduler.step(val_loss)
                else:
                    self.scheduler.step()

            if val_corr_val > best_corr:
                best_corr = val_corr_val
                self._save_checkpoint(epoch, tag="best", test_loader=test_loader)
            if checkpoint_every and epoch % checkpoint_every == 0:
                self._save_checkpoint(epoch, tag=f"epoch{epoch}", test_loader=test_loader)
        return history

    def evaluate(self, loader: DataLoader) -> Dict[str, float]:
        self.model.eval()
        losses: List[float] = []
        corrs: List[torch.Tensor] = []
        spears: List[torch.Tensor] = []
        with torch.no_grad():
            for xb, yb in tqdm(loader, desc="test", leave=False):
                xb = xb.to(self.device)
                yb = yb.to(self.device)
                pred = self.model(xb)
                loss = self._compute_loss(pred, yb)
                losses.append(loss.item())
                corrs.append(pearson_corr(pred, yb))
                spears.append(spearman_corr(pred, yb))
        corr_tensor = torch.cat(corrs)
        spear_tensor = torch.cat(spears)
        return {
            "loss": float(sum(losses) / max(1, len(losses))),
            "corr_mean": float(corr_tensor.mean()),
            "corr_std": float(corr_tensor.std()),
            "corr_values": corr_tensor.cpu().numpy(),
            "spear_mean": float(spear_tensor.mean()),
            "spear_std": float(spear_tensor.std()),
            "spear_values": spear_tensor.cpu().numpy(),
        }

    def _save_checkpoint(self, epoch: int, tag: str, test_loader: DataLoader = None) -> None:
        path = os.path.join(self.output_dir, f"model_{tag}.pt")
        torch.save({"epoch": epoch, "state_dict": self.model.state_dict()}, path)
        print(f"Saved checkpoint: {path}")

        if test_loader is None:
            return
        preds, targets, perr, spear = [], [], [], []
        self.model.eval()
        with torch.no_grad():
            for xb, yb in test_loader:
                xb = xb.to(self.device)
                yb = yb.to(self.device)
                pred = self.model(xb)
                preds.append(pred.cpu())
                targets.append(yb.cpu())
                perr.append(pearson_corr(pred, yb).cpu())
                spear.append(spearman_corr(pred, yb).cpu())
                if sum(p.shape[0] for p in preds) >= 100:
                    break
        if not preds:
            return
        preds_t = torch.cat(preds)[:100]
        targets_t = torch.cat(targets)[:100]
        out_path = os.path.join(self.output_dir, "plots", f"pred_vs_true_{tag}.png")
        plot_sample_predictions(preds_t.numpy(), targets_t.numpy(), out_path, max_samples=50)

    def _compute_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self.loss_type == "pearson":
            base = pearson_loss(pred, target)
        elif self.loss_type == "mse":
            base = self.mse_loss(pred, target)
        elif self.loss_type == "mae":
            base = self.mae_loss(pred, target)
        elif self.loss_type == "smoothl1":
            base = self.smoothl1_loss(pred, target)
        elif self.loss_type == "huber":
            base = self.huber_loss(pred, target)
        else:  # hybrid
            base = self.pearson_weight * pearson_loss(pred, target) + (1 - self.pearson_weight) * self.mse_loss(pred, target)

        if self.spec_loss_type == "none" or self.spec_loss_weight <= 0:
            return base

        if self.spec_loss_type == "cosine":
            spec = cosine_distance(pred, target)
        elif self.spec_loss_type == "grad_l1":
            spec = grad_l1_loss(pred, target)
        elif self.spec_loss_type == "spectral_mse":
            spec = self.mse_loss(pred, target)
        elif self.spec_loss_type == "spectral_mae":
            spec = self.mae_loss(pred, target)
        else:
            raise ValueError(f"Unknown spec_loss_type: {self.spec_loss_type}")

        return base + self.spec_loss_weight * spec
