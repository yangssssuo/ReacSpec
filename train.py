import argparse
import json
import os
from typing import Dict

import torch
from torch.utils.data import DataLoader

from dataset import NPSequenceDataset, train_val_test_split
from models import CNN1D, TransformerRegressor, UNet1D, TransformerUNet1D
from plotting import plot_training, plot_corr_distribution
from trainer import Trainer


MODEL_REGISTRY = {
    "cnn": CNN1D,
    "transformer": TransformerRegressor,
    "unet": UNet1D,
    "transunet": TransformerUNet1D,
}


def build_model(name: str, input_len: int, target_len: int, dropout: float) -> torch.nn.Module:
    name = name.lower()
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{name}'. Choose from: {list(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[name](input_len=input_len, target_len=target_len, dropout=dropout)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train models on npy sequence dataset")
    parser.add_argument("data", type=str, help="Path to xxx.npy file")
    parser.add_argument("--model", type=str, default="cnn", choices=list(MODEL_REGISTRY.keys()))
    parser.add_argument("--input-len", type=int, default=8000)
    parser.add_argument("--target-len", type=int, default=4000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--scheduler", type=str, default="cosine", choices=["none", "cosine", "plateau"], help="LR scheduler")
    parser.add_argument("--loss-type", type=str, default="hybrid", choices=["hybrid", "pearson", "mse", "mae", "smoothl1", "huber"], help="base loss choice")
    parser.add_argument("--pearson-weight", type=float, default=0.5, help="weight of pearson in hybrid loss")
    parser.add_argument(
        "--spec-loss-type",
        type=str,
        default="none",
        choices=["none", "cosine", "grad_l1", "spectral_mse", "spectral_mae"],
        help="additional spectral-focused loss",
    )
    parser.add_argument("--spec-loss-weight", type=float, default=0.0, help="weight for spectral loss")
    parser.add_argument("--huber-delta", type=float, default=1.0, help="delta for Huber loss")
    parser.add_argument("--smoothl1-beta", type=float, default=1.0, help="beta for SmoothL1 loss")
    parser.add_argument("--dropout", type=float, default=0.2, help="model dropout")
    parser.add_argument("--noise-std", type=float, default=0.0, help="Gaussian noise std added to inputs during training only")
    parser.add_argument("--checkpoint-every", type=int, default=5, help="checkpoint saving interval (epochs)")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=str, default="outputs")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()

def main(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    os.makedirs(args.output, exist_ok=True)

    dataset = NPSequenceDataset(args.data, input_len=args.input_len, target_len=args.target_len)
    train_ds, val_ds, test_ds = train_val_test_split(dataset, train_ratio=args.train_ratio, val_ratio=args.val_ratio, seed=args.seed)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    model = build_model(args.model, input_len=args.input_len, target_len=args.target_len, dropout=args.dropout)
    device = torch.device(args.device)
    trainer = Trainer(
        model,
        device=device,
        lr=args.lr,
        weight_decay=args.weight_decay,
        scheduler=args.scheduler,
        loss_type=args.loss_type,
        pearson_weight=args.pearson_weight,
        spec_loss_type=args.spec_loss_type,
        spec_loss_weight=args.spec_loss_weight,
        huber_delta=args.huber_delta,
        smoothl1_beta=args.smoothl1_beta,
        noise_std=args.noise_std,
        output_dir=args.output,
    )

    history = trainer.fit(train_loader, val_loader, test_loader=test_loader, epochs=args.epochs, checkpoint_every=args.checkpoint_every)
    plots_dir = os.path.join(args.output, "plots")
    plot_training(history, plots_dir)

    test_metrics: Dict[str, object] = trainer.evaluate(test_loader)
    corr_values = test_metrics.pop("corr_values")
    plot_corr_distribution(corr_values, plots_dir)
    spear_values = test_metrics.pop("spear_values")
    plot_corr_distribution(spear_values, plots_dir)
    

    metrics_path = os.path.join(args.output, "metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(test_metrics, f, indent=2)
    print(f"Saved metrics to {metrics_path}")


if __name__ == "__main__":
    main(parse_args())
