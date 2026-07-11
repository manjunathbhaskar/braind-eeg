"""
Epoch-based dataset builder for EEG BCI.

Instead of sliding windows labeled by what falls inside them, this builds:
  - Positive class: 1-second window ENDING at the press (captures pre-movement signal)
  - Negative class: 1-second window from at least 2s after the press (clean rest)

This matches the neuroscience: the theta rise + alpha suppression happens
500-1500ms BEFORE the voluntary movement, not during it.
"""

import numpy as np
import pandas as pd
import os
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import Dataset


SFREQ = 250


def load_epochs(data_dir, subjects, pre_press_sec=1.0, rest_offset_sec=2.0,
                min_rest_gap_sec=1.5):
    """
    Build pre-press epochs (positive) and inter-press rest epochs (negative).

    Parameters
    ----------
    data_dir        : path to datasets_raw/csv/
    pre_press_sec   : length of pre-press window in seconds (default 1.0)
    rest_offset_sec : how far after a press to start sampling rest (default 2.0)
    min_rest_gap_sec: minimum gap to nearest press for a rest window (default 1.5)
    """
    win = int(SFREQ * pre_press_sec)
    ch_cols = [f'ch{i}' for i in range(1, 9)]

    X_pos, X_neg = [], []

    for sub in subjects:
        sub_dir = os.path.join(data_dir, sub)
        for fname in sorted(os.listdir(sub_dir)):
            if not fname.endswith('.csv'):
                continue
            df = pd.read_csv(os.path.join(sub_dir, fname))
            sig = df[ch_cols].values                     # (n_samples, 8)
            stim = df['stimulus'].values

            # find press indices (stimulus == 8 = space_press after LabelEncoder maps 0→0, 8→1)
            # raw stimulus value is 8 for space_press
            press_idxs = np.where(stim == 8)[0]

            if len(press_idxs) == 0:
                continue

            # ── positive: window ending at each press ──
            for idx in press_idxs:
                start = idx - win
                if start < 0:
                    continue
                X_pos.append(sig[start:idx])             # (win, 8)

            # ── negative: rest windows well away from any press ──
            press_set = set(press_idxs)
            gap = int(SFREQ * min_rest_gap_sec)
            step = win // 2

            i = int(SFREQ * rest_offset_sec)
            while i + win < len(sig):
                start, end = i, i + win
                # check no press within gap of this window
                nearby = any(
                    abs(p - start) < gap or abs(p - end) < gap
                    for p in press_idxs
                    if abs(p - (start + win // 2)) < gap + win
                )
                if not nearby:
                    X_neg.append(sig[start:end])
                i += step

    X_pos = np.array(X_pos)
    X_neg = np.array(X_neg)

    # balance: match negative count to positive
    n = min(len(X_pos), len(X_neg))
    rng = np.random.default_rng(42)
    X_pos = X_pos[rng.choice(len(X_pos), n, replace=False)]
    X_neg = X_neg[rng.choice(len(X_neg), n, replace=False)]

    X = np.concatenate([X_pos, X_neg], axis=0)   # (2n, win, 8)
    y = np.array([1]*n + [0]*n)

    # transpose to (n_samples, n_channels, n_times)
    X = X.transpose(0, 2, 1)

    print(f"Epochs: {n} pre-press  +  {n} rest  =  {len(X)} total")
    return X, y


class EpochDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]
