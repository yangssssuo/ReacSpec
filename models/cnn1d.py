import torch
import torch.nn as nn
import torch.nn.functional as F


class CNN1D(nn.Module):
    """Lightweight 1D CNN for dual-channel (2, 4000) input."""

    def __init__(
        self,
        input_len: int = 8000,
        target_len: int = 4000,
        base_channels: int = 32,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.input_len = input_len
        self.target_len = target_len
        if input_len != target_len * 2:
            raise ValueError("CNN1D expects input_len = 2 * target_len for dual-channel input")

        self.encoder = nn.Sequential(
            nn.Conv1d(2, base_channels, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(base_channels),
            nn.ReLU(inplace=True),
            nn.Conv1d(base_channels, base_channels * 2, kernel_size=3, padding=1),
            nn.BatchNorm1d(base_channels * 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Conv1d(base_channels * 2, base_channels * 4, kernel_size=3, padding=1),
            nn.BatchNorm1d(base_channels * 4),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.head = nn.Sequential(
            nn.Conv1d(base_channels * 4, base_channels * 2, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Conv1d(base_channels * 2, 1, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 2, target_len)
        if x.dim() != 3 or x.shape[1] != 2:
            raise ValueError("CNN1D expects input shape (B, 2, target_len)")
        feats = self.encoder(x)
        out = self.head(feats).squeeze(1)
        if out.shape[-1] != self.target_len:
            out = F.interpolate(out.unsqueeze(1), size=self.target_len, mode="linear", align_corners=False).squeeze(1)
        return out
