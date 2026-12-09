"""Train the mini GPT on next-token prediction.

Examples:
    python train.py                         # default settings (CPU friendly)
    python train.py --epochs 20 --d_model 192
    python train.py --data data/my_corpus.txt
"""
from __future__ import annotations

import argparse
import json
import math
import time

import pandas as pd
import torch
import torch.nn as nn

from dataset import DEFAULT_DATA_FILE, make_dataloaders, prepare_data
from model import MiniGPT, ModelConfig
from utils.helpers import MODELS_DIR, OUTPUTS_DIR, count_parameters, ensure_dirs, get_device, set_seed
from utils.plotting import plot_training_curves

CHECKPOINT_PATH = MODELS_DIR / "mini_gpt.pt"
VOCAB_PATH = MODELS_DIR / "vocab.json"
HISTORY_PATH = OUTPUTS_DIR / "training_history.csv"
METRICS_PATH = OUTPUTS_DIR / "metrics.json"
DATASET_INFO_PATH = OUTPUTS_DIR / "dataset_info.json"
RESUME_PATH = MODELS_DIR / "last_state.pt"   # optimizer + progress, only needed to resume training


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a mini GPT next-token predictor")
    p.add_argument("--data", type=str, default=str(DEFAULT_DATA_FILE), help="path to a .txt corpus")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-3, help="peak learning rate")
    p.add_argument("--block_size", type=int, default=64, help="context length in tokens")
    p.add_argument("--d_model", type=int, default=128)
    p.add_argument("--n_heads", type=int, default=4)
    p.add_argument("--n_layers", type=int, default=3)
    p.add_argument("--d_ff", type=int, default=512)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--max_vocab", type=int, default=5000)
    p.add_argument("--min_freq", type=int, default=2)
    p.add_argument("--train_split", type=float, default=0.9)
    p.add_argument("--max_minutes", type=float, default=0.0, help="stop early after this many minutes (0 = no limit)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true", help="continue from models/last_state.pt (use the same settings)")
    return p.parse_args()


@torch.no_grad()
def evaluate(model: nn.Module, loader, device: torch.device) -> dict:
    """Average loss, top-1 accuracy and top-5 accuracy over a data loader."""
    model.eval()
    total_loss, correct1, correct5, count = 0.0, 0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits, loss, _ = model(x, y)
        n = y.numel()
        total_loss += loss.item() * n
        top5 = logits.topk(5, dim=-1).indices                      # (B, T, 5)
        correct1 += (top5[..., 0] == y).sum().item()
        correct5 += (top5 == y.unsqueeze(-1)).any(dim=-1).sum().item()
        count += n
    return {"loss": total_loss / count, "acc": correct1 / count, "top5": correct5 / count}


def main() -> None:
    args = parse_args()
    ensure_dirs()
    set_seed(args.seed)
    device = get_device()
    print(f"Device: {device}")

    # ---------------------------------------------------------------- data
    print("Preparing data ...")
    tokenizer, train_ds, val_ds, info = prepare_data(
        args.data, args.block_size, args.train_split, args.max_vocab, args.min_freq
    )
    train_loader, val_loader = make_dataloaders(train_ds, val_ds, args.batch_size)
    tokenizer.save(VOCAB_PATH)
    DATASET_INFO_PATH.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"  tokens: {info['total_tokens']:,} | vocab: {info['vocab_size']:,} | "
          f"train windows: {info['train_windows']:,} | val windows: {info['val_windows']:,}")

    # --------------------------------------------------------------- model
    cfg = ModelConfig(
        vocab_size=tokenizer.vocab_size, block_size=args.block_size, d_model=args.d_model,
        n_heads=args.n_heads, n_layers=args.n_layers, d_ff=args.d_ff, dropout=args.dropout,
    )
    model = MiniGPT(cfg).to(device)
    n_params = count_parameters(model)
    print(f"Model parameters: {n_params:,}")

    criterion_note = "CrossEntropyLoss (inside model.forward)"
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.98))
    total_steps = args.epochs * len(train_loader)
    warmup = max(1, int(0.05 * total_steps))

    def lr_at(step: int) -> float:
        """Linear warm-up followed by cosine decay."""
        if step < warmup:
            return args.lr * (step + 1) / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 0.1 * args.lr + 0.9 * args.lr * 0.5 * (1 + math.cos(math.pi * progress))

    # ------------------------------------------------------------ training
    history, best_val, step, start_epoch, prior_seconds = [], float("inf"), 0, 1, 0.0
    if args.resume:
        if not RESUME_PATH.exists():
            raise FileNotFoundError("Nothing to resume: models/last_state.pt does not exist. Run without --resume.")
        state = torch.load(RESUME_PATH, map_location=device, weights_only=False)
        model.load_state_dict(state["model_state"])
        optimizer.load_state_dict(state["optimizer_state"])
        history, best_val, step = state["history"], state["best_val"], state["step"]
        start_epoch, prior_seconds = state["epoch"] + 1, history[-1]["seconds"] if history else 0.0
        print(f"Resuming from epoch {state['epoch']}")
    start = time.time() - prior_seconds
    print(f"Training for {args.epochs} epochs using {criterion_note} + Adam\n")

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        running_loss, running_correct, running_count = 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            for group in optimizer.param_groups:
                group["lr"] = lr_at(step)

            logits, loss, _ = model(x, y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            step += 1

            n = y.numel()
            running_loss += loss.item() * n
            running_correct += (logits.argmax(-1) == y).sum().item()
            running_count += n

            if step % 50 == 0:
                print(f"  step {step:5d}/{total_steps} | loss {loss.item():.4f}", end="\r")

        train_loss, train_acc = running_loss / running_count, running_correct / running_count
        val = evaluate(model, val_loader, device)
        elapsed = time.time() - start
        history.append({
            "epoch": epoch, "train_loss": train_loss, "val_loss": val["loss"],
            "train_acc": train_acc, "val_acc": val["acc"], "val_top5_acc": val["top5"],
            "val_perplexity": math.exp(val["loss"]), "seconds": elapsed,
        })
        print(f"Epoch {epoch:2d}/{args.epochs} | train loss {train_loss:.4f} acc {train_acc*100:5.2f}% | "
              f"val loss {val['loss']:.4f} acc {val['acc']*100:5.2f}% top5 {val['top5']*100:5.2f}% | "
              f"{elapsed/60:.1f} min")

        if val["loss"] < best_val:                                   # keep the best model
            best_val = val["loss"]
            torch.save({"model_state": model.state_dict(), "config": cfg.to_dict(), "epoch": epoch,
                        "val_loss": best_val}, CHECKPOINT_PATH)

        pd.DataFrame(history).to_csv(HISTORY_PATH, index=False)
        torch.save({"model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(), "epoch": epoch,
                    "history": history, "best_val": best_val, "step": step}, RESUME_PATH)
        if args.max_minutes and elapsed > args.max_minutes * 60:
            print(f"\nStopping early: reached the {args.max_minutes} minute limit.")
            break

    # ------------------------------------------------------ final reporting
    hist_df = pd.DataFrame(history)
    plot_training_curves(hist_df, OUTPUTS_DIR)

    # Reload the best checkpoint for the final test numbers
    ckpt = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    final = evaluate(model, val_loader, device)
    metrics = {
        "best_epoch": ckpt["epoch"], "test_loss": final["loss"], "test_accuracy": final["acc"],
        "test_top5_accuracy": final["top5"], "test_perplexity": math.exp(final["loss"]),
        "parameters": n_params, "training_minutes": (time.time() - start) / 60, "config": cfg.to_dict(),
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("\n================ Final results (best epoch) ================")
    print(f"Test loss       : {final['loss']:.4f}")
    print(f"Perplexity      : {math.exp(final['loss']):.2f}")
    print(f"Top-1 accuracy  : {final['acc']*100:.2f}%")
    print(f"Top-5 accuracy  : {final['top5']*100:.2f}%")
    print(f"Model saved to  : {CHECKPOINT_PATH}")
    print(f"Plots saved to  : {OUTPUTS_DIR}")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError) as err:
        print(f"\nError: {err}")
        raise SystemExit(1)
