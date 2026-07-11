"""
Train the CatBoost model with CEEMDAN-denoised EEG features.

Usage
-----
python -m train.train_catboost \
    --data_path ./data/datasets_raw/csv/ \
    --subjects sub-01 \
    --time_window 1.0 \
    --overlap 0.1
"""

import argparse
import datetime
import os
import pickle

import numpy as np
from sklearn import metrics

from models.catboost_model import CatBoostEEGModel
from train.dataset import EEGDataset


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_path", default="./data/datasets_raw/csv/")
    p.add_argument("--subjects", nargs="+", default=["sub-01"])
    p.add_argument("--time_window", type=float, default=1.0)
    p.add_argument("--overlap", type=float, default=0.1)
    p.add_argument("--balance", type=float, default=1.0)
    p.add_argument("--iterations", type=int, default=500)
    p.add_argument("--depth", type=int, default=6)
    p.add_argument("--lr", type=float, default=0.05)
    # CEEMDAN options
    p.add_argument("--high_cutoff", type=float, default=40.0)
    p.add_argument("--low_cutoff", type=float, default=1.0)
    p.add_argument("--ensemble_size", type=int, default=50,
                   help="CEEMDAN ensemble size (lower = faster, noisier)")
    return p.parse_args()


def main():
    args = parse_args()

    ds = EEGDataset(args.data_path, args.subjects, test_split=0.2)
    X_train, y_train, X_test, y_test = ds.get_dataset(
        time_window=args.time_window,
        overlap=args.overlap,
        balance=args.balance,
    )
    print(f"Train: {X_train.shape}  Test: {X_test.shape}")
    print("Classes:", np.unique(y_train, return_counts=True))

    ceemdan_kwargs = dict(
        high_cutoff_hz=args.high_cutoff,
        low_cutoff_hz=args.low_cutoff,
        ensemble_size=args.ensemble_size,
    )
    model = CatBoostEEGModel(
        iterations=args.iterations,
        depth=args.depth,
        learning_rate=args.lr,
        ceemdan_kwargs=ceemdan_kwargs,
    )

    print("Extracting features and training CatBoost...")
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = metrics.accuracy_score(y_test, y_pred)
    print(f"\nTest accuracy: {acc:.4f}")
    print(metrics.classification_report(y_test, y_pred))

    ckpt_dir = f"checkpoints/catboost/{datetime.datetime.now():%Y%m%d_%H%M%S}"
    os.makedirs(ckpt_dir, exist_ok=True)
    with open(os.path.join(ckpt_dir, "model.pkl"), "wb") as f:
        pickle.dump(model, f)
    print(f"Saved to {ckpt_dir}")


if __name__ == "__main__":
    main()
