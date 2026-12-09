"""Matplotlib plotting helpers (uses the non-interactive Agg backend)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # works on machines without a display
import matplotlib.pyplot as plt
import pandas as pd


def make_training_figure(history: pd.DataFrame):
    """Return a matplotlib Figure with loss and accuracy curves.

    `history` needs the columns: epoch, train_loss, val_loss, train_acc, val_acc.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))

    axes[0].plot(history["epoch"], history["train_loss"], marker="o", label="Training loss", color="#6C63FF")
    axes[0].plot(history["epoch"], history["val_loss"], marker="s", label="Validation loss", color="#FF6584")
    axes[0].set_title("Cross-Entropy Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(history["epoch"], history["train_acc"] * 100, marker="o", label="Training accuracy", color="#6C63FF")
    axes[1].plot(history["epoch"], history["val_acc"] * 100, marker="s", label="Validation accuracy", color="#FF6584")
    axes[1].set_title("Next-Token Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    return fig


def plot_training_curves(history: pd.DataFrame, save_dir: Path) -> None:
    """Save `loss_curve.png`, `accuracy_curve.png` and a combined figure."""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    fig = make_training_figure(history)
    fig.savefig(save_dir / "training_curves.png", dpi=150)
    plt.close(fig)

    # Separate loss graph (explicitly requested in the project brief)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(history["epoch"], history["train_loss"], marker="o", label="Training loss", color="#6C63FF")
    ax.plot(history["epoch"], history["val_loss"], marker="s", label="Validation loss", color="#FF6584")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-entropy loss")
    ax.set_title("Training vs Validation Loss")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_dir / "loss_curve.png", dpi=150)
    plt.close(fig)
