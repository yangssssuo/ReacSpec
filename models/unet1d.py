import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def conv_block(in_ch: int, out_ch: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv1d(in_ch, out_ch, kernel_size=3, padding=1),
        nn.BatchNorm1d(out_ch),
        nn.ReLU(inplace=True),
        nn.Conv1d(out_ch, out_ch, kernel_size=3, padding=1),
        nn.BatchNorm1d(out_ch),
        nn.ReLU(inplace=True),
    )


class UNet1D(nn.Module):
    """U-Net style 1D model. Produces 8000-length output then downsamples to 4000."""

    def __init__(self, input_len: int = 8000, target_len: int = 4000, base_ch: int = 32, dropout: float = 0.1):
        super().__init__()
        self.input_len = input_len
        self.target_len = target_len
        if input_len != target_len * 2:
            raise ValueError("UNet1D expects input_len = 2 * target_len for dual-channel input")

        self.enc1 = conv_block(2, base_ch)
        self.enc2 = conv_block(base_ch, base_ch * 2)
        self.enc3 = conv_block(base_ch * 2, base_ch * 4)

        self.pool = nn.MaxPool1d(kernel_size=2)

        self.bottleneck = nn.Sequential(conv_block(base_ch * 4, base_ch * 8), nn.Dropout(dropout))

        self.up3 = nn.ConvTranspose1d(base_ch * 8, base_ch * 4, kernel_size=2, stride=2)
        self.dec3 = nn.Sequential(conv_block(base_ch * 8, base_ch * 4), nn.Dropout(dropout))
        self.up2 = nn.ConvTranspose1d(base_ch * 4, base_ch * 2, kernel_size=2, stride=2)
        self.dec2 = nn.Sequential(conv_block(base_ch * 4, base_ch * 2), nn.Dropout(dropout))
        self.up1 = nn.ConvTranspose1d(base_ch * 2, base_ch, kernel_size=2, stride=2)
        self.dec1 = nn.Sequential(conv_block(base_ch * 2, base_ch), nn.Dropout(dropout))

        self.out_conv = nn.Conv1d(base_ch, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 2, target_len)
        if x.dim() != 3 or x.shape[1] != 2:
            raise ValueError("UNet1D expects input shape (B, 2, target_len)")
        if x.shape[-1] != self.target_len:
            raise ValueError(f"Expected target_len={self.target_len}, got {x.shape[-1]}")
        e1 = self.enc1(x)
        p1 = self.pool(e1)
        e2 = self.enc2(p1)
        p2 = self.pool(e2)
        e3 = self.enc3(p2)
        p3 = self.pool(e3)

        b = self.bottleneck(p3)

        u3 = self.up3(b)
        d3 = self.dec3(torch.cat([u3, e3], dim=1))
        u2 = self.up2(d3)
        d2 = self.dec2(torch.cat([u2, e2], dim=1))
        u1 = self.up1(d2)
        d1 = self.dec1(torch.cat([u1, e1], dim=1))

        out = self.out_conv(d1).squeeze(1)
        if out.shape[-1] != self.target_len:
            out = F.interpolate(out.unsqueeze(1), size=self.target_len, mode="linear", align_corners=False).squeeze(1)
        return out


def _sinusoidal_positional_encoding(length: int, dim: int, device: torch.device) -> torch.Tensor:
    position = torch.arange(length, device=device).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, dim, 2, device=device) * (-math.log(10000.0) / dim))
    pe = torch.zeros(length, dim, device=device)
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe.unsqueeze(0)  # (1, length, dim)


class _TransformerStage(nn.Module):
    def __init__(self, dim: int, nhead: int, depth: int, dropout: float = 0.1, ff_mult: int = 4) -> None:
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=nhead,
            dim_feedforward=dim * ff_mult,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=depth)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, L)
        b, c, l = x.shape
        tokens = x.permute(0, 2, 1)  # (B, L, C)
        pos = _sinusoidal_positional_encoding(l, c, tokens.device)
        tokens = tokens + pos
        tokens = self.encoder(tokens)
        return tokens.permute(0, 2, 1)


class _DownBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, nhead: int, depth: int, dropout: float) -> None:
        super().__init__()
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size=4, stride=2, padding=1)
        self.norm = nn.BatchNorm1d(out_ch)
        self.dropout = nn.Dropout(dropout)
        self.attn = _TransformerStage(out_ch, nhead=nhead, depth=depth, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.norm(x)
        x = F.gelu(x)
        x = self.dropout(x)
        x = self.attn(x)
        return x


class _UpBlock(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int, nhead: int, depth: int, dropout: float) -> None:
        super().__init__()
        self.up = nn.ConvTranspose1d(in_ch, out_ch, kernel_size=4, stride=2, padding=1)
        self.merge = nn.Conv1d(out_ch + skip_ch, out_ch, kernel_size=1)
        self.norm = nn.BatchNorm1d(out_ch)
        self.dropout = nn.Dropout(dropout)
        self.attn = _TransformerStage(out_ch, nhead=nhead, depth=depth, dropout=dropout)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        x = torch.cat([x, skip], dim=1)
        x = self.merge(x)
        x = self.norm(x)
        x = F.gelu(x)
        x = self.dropout(x)
        x = self.attn(x)
        return x


class TransformerUNet1D(nn.Module):
    """
    Transformer-augmented 1D U-Net.
    - Input 8000 is reshaped to (B, 2, 4000) dual-channel to expose mid-split structure.
    - Down/Up paths use Transformer blocks to strengthen long-range self-attention.
    """

    def __init__(
        self,
        input_len: int = 8000,
        target_len: int = 4000,
        base_ch: int = 64,
        nhead: int = 4,
        depth: int = 1,
        bottleneck_depth: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if input_len % 2 != 0:
            raise ValueError("input_len must be even to form two channels.")
        if target_len * 2 != input_len:
            raise ValueError("Expect target_len to be half of input_len for dual-channel split.")

        self.input_len = input_len
        self.target_len = target_len

        # Stem after dual-channel reshape (B, 2, target_len)
        self.stem = nn.Sequential(
            nn.Conv1d(2, base_ch, kernel_size=3, padding=1),
            nn.BatchNorm1d(base_ch),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.stem_attn = _TransformerStage(base_ch, nhead=nhead, depth=depth, dropout=dropout)

        self.down1 = _DownBlock(base_ch, base_ch * 2, nhead=nhead, depth=depth, dropout=dropout)
        self.down2 = _DownBlock(base_ch * 2, base_ch * 4, nhead=nhead, depth=depth, dropout=dropout)

        self.bottleneck = _TransformerStage(base_ch * 4, nhead=nhead, depth=bottleneck_depth, dropout=dropout)

        self.up2 = _UpBlock(base_ch * 4, base_ch * 2, base_ch * 2, nhead=nhead, depth=depth, dropout=dropout)
        self.up1 = _UpBlock(base_ch * 2, base_ch, base_ch, nhead=nhead, depth=depth, dropout=dropout)

        self.head = nn.Sequential(
            nn.Conv1d(base_ch, base_ch // 2, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(base_ch // 2, 1, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # reshape to dual-channel (B, 2, target_len)
        b, l = x.shape
        if l != self.input_len:
            raise ValueError(f"Expected input_len={self.input_len}, got {l}")
        x = x.view(b, 2, self.target_len)

        s0 = self.stem(x)
        s0 = self.stem_attn(s0)

        s1 = self.down1(s0)
        s2 = self.down2(s1)

        bneck = self.bottleneck(s2)

        u2 = self.up2(bneck, s1)
        u1 = self.up1(u2, s0)

        out = self.head(u1).squeeze(1)
        if out.shape[-1] != self.target_len:
            out = F.interpolate(out.unsqueeze(1), size=self.target_len, mode="linear", align_corners=False).squeeze(1)
        return out
