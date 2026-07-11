"""
Train the GRU model on CEEMDAN-denoised EEG windows.

Usage
-----
python -m train.train_gru \
    --data_path ./data/datasets_raw/csv/ \
    --subjects sub-01 \
    --n_epochs 30 \
    --batch_size 32
"""

import argparse
import datetime
import json
import os

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

from models.gru_model import EEGGRUModel, CEEMDANGRUWrapper
from preprocessing.ceemdan import CEEMDANDenoiser
from train.dataset import EEGDataset, EEGDatasetTorch


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_path", default="./data/datasets_raw/csv/")
    p.add_argument("--subjects", nargs="+", default=["sub-01"])
    p.add_argument("--time_window", type=float, default=1.0)
    p.add_argument("--overlap", type=float, default=0.1)
    p.add_argument("--balance", type=float, default=1.0)
    p.add_argument("--n_epochs", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--hidden_size", type=int, default=128)
    p.add_argument("--n_layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.3)
    # CEEMDAN options
    p.add_argument("--high_cutoff", type=float, default=40.0)
    p.add_argument("--low_cutoff", type=float, default=1.0)
    p.add_argument("--ensemble_size", type=int, default=50)
    return p.parse_args()


# ──────────────────────────────────────────────────────────────────────────────

def denoise_dataset(X: np.ndarray, denoiser: CEEMDANDenoiser) -> np.ndarray:
    """Run CEEMDAN on the full dataset once before training (offline mode)."""
    print(f"Denoising {X.shape[0]} windows with CEEMDAN…")
    return denoiser.transform(X)


def train_epoch(model, loader, loss_fn, optimizer, device):
    model.train()
    total_loss, correct, n = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = loss_fn(logits, y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item() * len(y)
        correct += (logits.argmax(1) == y).sum().item()
        n += len(y)
    return total_loss / n, correct / n


@torch.no_grad()
def eval_epoch(model, loader, loss_fn, device):
    model.eval()
    total_loss, correct, n = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        total_loss += loss_fn(logits, y).item() * len(y)
        correct += (logits.argmax(1) == y).sum().item()
        n += len(y)
    return total_loss / n, correct / n


# ──────────────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # ── load & window data ──
    ds = EEGDataset(args.data_path, args.subjects, test_split=0.2)
    X_train, y_train, X_test, y_test = ds.get_dataset(
        time_window=args.time_window,
        overlap=args.overlap,
        balance=args.balance,
    )
    print(f"Train: {X_train.shape}  Test: {X_test.shape}")

    # ── CEEMDAN denoising (offline, once) ──
    denoiser = CEEMDANDenoiser(
        high_cutoff_hz=args.high_cutoff,
        low_cutoff_hz=args.low_cutoff,
        ensemble_size=args.ensemble_size,
    )
    X_train_clean = denoise_dataset(X_train, denoiser)
    X_test_clean  = denoise_dataset(X_test,  denoiser)

    # ── build torch datasets ──
    train_ds = EEGDatasetTorch(X_train_clean, y_train)
    test_ds  = EEGDatasetTorch(X_test_clean,  y_test)

    val_len   = int(0.15 * len(train_ds))
    train_len = len(train_ds) - val_len
    train_ds, val_ds = random_split(train_ds, [train_len, val_len])

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader  = DataLoader(test_ds,  batch_size=args.batch_size, shuffle=False, num_workers=0)

    n_channels = X_train.shape[1]
    n_classes  = len(np.unique(y_train))
    print(f"n_channels={n_channels}  n_classes={n_classes}")

    # ── model ──
    model = EEGGRUModel(
        n_channels=n_channels,
        n_classes=n_classes,
        hidden_size=args.hidden_size,
        n_layers=args.n_layers,
        dropout=args.dropout,
    ).to(device)
    print(model)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.n_epochs)
    loss_fn   = nn.CrossEntropyLoss()

    best_val_acc = 0.0
    ckpt_dir = f"checkpoints/gru/{datetime.datetime.now():%Y%m%d_%H%M%S}"
    os.makedirs(ckpt_dir, exist_ok=True)

    for epoch in range(1, args.n_epochs + 1):
        tr_loss, tr_acc = train_epoch(model, train_loader, loss_fn, optimizer, device)
        vl_loss, vl_acc = eval_epoch(model,   val_loader,   loss_fn, device)
        scheduler.step()

        print(f"Epoch {epoch:03d}  "
              f"train loss={tr_loss:.4f} acc={tr_acc:.3f}  "
              f"val   loss={vl_loss:.4f} acc={vl_acc:.3f}")

        if vl_acc > best_val_acc:
            best_val_acc = vl_acc
            torch.save(model.state_dict(), os.path.join(ckpt_dir, "best_model.pth"))

    # ── test eval ──
    model.load_state_dict(torch.load(os.path.join(ckpt_dir, "best_model.pth"), map_location=device))
    ts_loss, ts_acc = eval_epoch(model, test_loader, loss_fn, device)
    print(f"\nTest accuracy: {ts_acc:.4f}")

    # save config
    cfg = vars(args)
    cfg.update({"n_channels": n_channels, "n_classes": n_classes, "test_acc": ts_acc})
    with open(os.path.join(ckpt_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    print(f"Saved to {ckpt_dir}")


if __name__ == "__main__":
    main()
