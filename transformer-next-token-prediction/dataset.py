"""Dataset preparation: load -> clean -> tokenize -> IDs -> (input, target) windows."""
from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from tokenizer import Tokenizer, clean_text, tokenize
from utils.helpers import DATA_DIR

DEFAULT_DATA_FILE = DATA_DIR / "tiny_shakespeare.txt"


def load_text(path: Path | str = DEFAULT_DATA_FILE) -> str:
    """Read a UTF-8 text file with helpful error messages."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}.\n"
            "Put a .txt file in the data/ folder, or run:  python -m utils.download_data"
        )
    text = path.read_text(encoding="utf-8", errors="ignore")
    if len(text.strip()) < 1000:
        raise ValueError(f"{path} is too small to train a language model (need at least ~1000 characters).")
    return text


class NextTokenDataset(Dataset):
    """Sliding windows over a stream of token IDs.

    For a window starting at position i:
        x = ids[i     : i + block_size]
        y = ids[i + 1 : i + block_size + 1]      (x shifted left by one token)

    so at every position t the model must predict y[t] = the token after x[t].
    """

    def __init__(self, ids: torch.Tensor, block_size: int, stride: int | None = None):
        if len(ids) <= block_size + 1:
            raise ValueError("Not enough tokens for the chosen block_size.")
        self.ids = ids
        self.block_size = block_size
        self.stride = stride or block_size
        self.num_windows = (len(ids) - block_size - 1) // self.stride + 1

    def __len__(self) -> int:
        return self.num_windows

    def __getitem__(self, idx: int):
        start = idx * self.stride
        chunk = self.ids[start : start + self.block_size + 1]
        return chunk[:-1], chunk[1:]


def prepare_data(
    data_path: Path | str = DEFAULT_DATA_FILE,
    block_size: int = 64,
    train_split: float = 0.9,
    max_vocab_size: int = 5000,
    min_freq: int = 2,
    stride: int | None = None,
):
    """Full preprocessing pipeline.

    The token stream is split chronologically (first 90% train, last 10% test),
    which avoids leaking overlapping windows between the two sets.

    Returns: tokenizer, train_dataset, val_dataset, info (dict of statistics)
    """
    raw = load_text(data_path)
    cleaned = clean_text(raw)
    tokens = tokenize(cleaned)

    tokenizer = Tokenizer.build_from_tokens(tokens, max_vocab_size=max_vocab_size, min_freq=min_freq)
    ids = torch.tensor([tokenizer.token_to_id.get(t, tokenizer.unk_id) for t in tokens], dtype=torch.long)

    split = int(len(ids) * train_split)
    train_ids, val_ids = ids[:split], ids[split:]

    train_ds = NextTokenDataset(train_ids, block_size, stride or max(1, block_size // 2))
    val_ds = NextTokenDataset(val_ids, block_size, block_size)

    unk_rate = float((ids == tokenizer.unk_id).float().mean())
    info = {
        "data_file": str(Path(data_path).name),
        "characters": len(raw),
        "total_tokens": len(ids),
        "unique_tokens_in_corpus": len(set(tokens)),
        "vocab_size": tokenizer.vocab_size,
        "unk_rate": unk_rate,
        "train_tokens": len(train_ids),
        "val_tokens": len(val_ids),
        "train_windows": len(train_ds),
        "val_windows": len(val_ds),
        "block_size": block_size,
    }
    return tokenizer, train_ds, val_ds, info


def make_dataloaders(train_ds: Dataset, val_ds: Dataset, batch_size: int = 32):
    """Wrap the datasets in DataLoaders (num_workers=0 is the safest choice on Windows)."""
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, drop_last=False, num_workers=0)
    return train_loader, val_loader


if __name__ == "__main__":
    tok, tr, va, info = prepare_data()
    for k, v in info.items():
        print(f"{k:>24}: {v}")
    x, y = tr[0]
    print("\nExample input :", tok.decode(x[:12].tolist()).replace("\n", " / "))
    print("Example target:", tok.decode(y[:12].tolist()).replace("\n", " / "))
