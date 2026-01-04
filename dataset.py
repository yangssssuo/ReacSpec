import numpy as np
import torch
from torch.utils.data import Dataset, Subset
from typing import Tuple, Optional, List


class NPSequenceDataset(Dataset):
    """
    A dataset for .npy arrays where each row has length 12000.
    Uses the first `input_len` values as input and the remaining `target_len` values as target.
    """

    def __init__(
        self,
        npy_path: str,
        input_len: int = 8000,
        target_len: int = 4000,
        mmap_mode: Optional[str] = "r",
        dtype=np.float32,
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__()
        self.data = np.load(npy_path, mmap_mode=mmap_mode)
        if self.data.ndim != 2:
            raise ValueError(f"Expected 2D array, got shape {self.data.shape}")
        if self.data.shape[1] < input_len + target_len:
            raise ValueError(
                f"Row length {self.data.shape[1]} is smaller than input_len + target_len ({input_len + target_len})"
            )
        if input_len != 2 * target_len:
            raise ValueError("Expect input_len to be exactly 2 * target_len for dual-channel split")
        self.input_len = input_len
        self.target_len = target_len
        self.dtype = dtype
        self.device = device

    def __len__(self) -> int:
        return self.data.shape[0]

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        row = self.data[idx]
        x_flat = torch.tensor(row[: self.input_len], dtype=torch.float32, device=self.device)
        # reshape first 8000 -> (2, 4000) dual channel
        x = x_flat.view(2, self.target_len)
        y = torch.tensor(row[self.input_len : self.input_len + self.target_len], dtype=torch.float32, device=self.device)
        return x, y


def train_val_test_split(
    dataset: Dataset,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> Tuple[Subset, Subset, Subset]:
    total = len(dataset)
    indices = np.arange(total)
    rng = np.random.default_rng(seed)
    rng.shuffle(indices)
    train_end = int(total * train_ratio)
    val_end = int(total * (train_ratio + val_ratio))
    train_idx = indices[:train_end]
    val_idx = indices[train_end:val_end]
    test_idx = indices[val_end:]
    return Subset(dataset, train_idx), Subset(dataset, val_idx), Subset(dataset, test_idx)
