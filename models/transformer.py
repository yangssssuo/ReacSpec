import math
import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 10000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


class TransformerRegressor(nn.Module):
    """
    Patch-based Transformer encoder for long 1D sequences.
    Input is split into patches to reduce token length.
    """

    def __init__(
        self,
        input_len: int = 8000,
        target_len: int = 4000,
        patch_size: int = 16,
        d_model: int = 128,
        nhead: int = 8,
        num_layers: int = 4,
        dim_feedforward: int = 256,
        dropout: float = 0.2,
        layer_norm_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        if input_len != 2 * target_len:
            raise ValueError("TransformerRegressor expects input_len = 2 * target_len for dual-channel input")
        if target_len % patch_size != 0:
            raise ValueError("target_len must be divisible by patch_size")
        self.patch_size = patch_size
        self.num_patches = target_len // patch_size
        self.target_len = target_len

        self.patch_embed = nn.Sequential(
            nn.Linear(patch_size * 2, d_model),
            nn.LayerNorm(d_model, eps=layer_norm_eps),
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.pos_encoding = PositionalEncoding(d_model, max_len=self.num_patches, dropout=dropout)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.LayerNorm(d_model * self.num_patches, eps=layer_norm_eps),
            nn.Dropout(dropout),
            nn.Linear(d_model * self.num_patches, target_len),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 2, target_len)
        if x.dim() != 3 or x.shape[1] != 2:
            raise ValueError("TransformerRegressor expects input shape (B, 2, target_len)")
        bsz, _, tgt_len = x.shape
        if tgt_len != self.target_len:
            raise ValueError(f"Expected target_len={self.target_len}, got {tgt_len}")
        # patch along length dimension, flatten channels
        x = x.view(bsz, 2, self.num_patches, self.patch_size)
        x = x.permute(0, 2, 1, 3).contiguous().view(bsz, self.num_patches, self.patch_size * 2)
        tokens = self.patch_embed(x)
        tokens = self.pos_encoding(tokens)
        enc = self.transformer(tokens)
        enc = self.dropout(enc)
        out = self.head(enc)
        return out
