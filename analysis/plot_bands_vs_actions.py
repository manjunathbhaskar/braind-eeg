"""
Plot rolling band power against recorded key actions for any run.

Works on the existing hackathon CSV data — no headset needed.

Usage:
    python -m analysis.plot_bands_vs_actions \
        --run 005 \
        --subject sub-01 \
        --window 1.0 \
        --step 0.25 \
        --save plots/run005_bands.png

Also produces a JSON summary of band-power ratios (pre-action vs rest)
that can be used to evaluate which approach to build a product around.
"""

import argparse
import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.signal import welch

SFREQ  = 250
BANDS  = {"delta":(1,4), "theta":(4,8), "alpha":(8,13), "beta":(13,30), "gamma":(30,45)}
COLORS = {"delta":"#888780", "theta":"#7F77DD", "alpha":"#1D9E75",
          "beta":"#D85A30",  "gamma":"#BA7517"}
_trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz", np.trapezoid)

# Actions we care about (from event_ids2.json)
ACTION_COLORS = {
    "space_press": "#e63946",
    "up_press":    "#457b9d",
    "down_press":  "#2a9d8f",
    "left_press":  "#e9c46a",
    "right_press": "#f4a261",
}


def load_eeg(path):
    df = pd.read_csv(path)
    ch_cols = [c for c in df.columns if c.startswith("ch")]
    return df["sys_time"].values, df[ch_cols].values, ch_cols


def load_keys(path):
    df = pd.read_csv(path)
    return df[df["key"].isin(ACTION_COLORS.keys())]


def rolling_band_power(timestamps, signal, win_samples, step_samples):
    """Return (t_centers, powers_dict) with one value per band per window."""
    t_out, bp = [], {b: [] for b in BANDS}
    for i in range(0, len(signal) - win_samples, step_samples):
        seg = signal[i : i + win_samples]
        f, pxx = welch(seg, fs=SFREQ, nperseg=min(win_samples, SFREQ), axis=0)
        # average across channels
        pxx_mean = pxx.mean(axis=1)
        for b, (lo, hi) in BANDS.items():
            mask = (f >= lo) & (f <= hi)
            bp[b].append(float(_trapz(pxx_mean[mask], f[mask])) if mask.any() else 0.0)
        t_out.append(timestamps[i + win_samples // 2])
    return np.array(t_out), {b: np.array(v) for b, v in bp.items()}


def normalize(arr):
    """Normalize to baseline (first 20% of the recording)."""
    baseline_end = max(1, len(arr) // 5)
    baseline = np.median(arr[:baseline_end])
    return arr / (baseline + 1e-12)


def band_ratio_summary(t, bp_norm, key_df):
    """Compute ratio pre-action / rest for each band × action."""
    summary = {}
    win_pre = int(SFREQ * 1.0)  # 1 s before action

    for action in ACTION_COLORS:
        events = key_df[key_df["key"] == action]["timestamp"].values
        if len(events) == 0:
            continue
        pre_vals = {b: [] for b in BANDS}
        rest_vals = {b: [] for b in BANDS}
        for ts in events:
            idx = np.searchsorted(t, ts)
            idx_pre = max(0, idx - 4)   # ~1 s before (at step=0.25)
            idx_rest = max(0, idx - 12) # ~3 s before
            if idx_pre < 0 or idx_rest < 0:
                continue
            for b in BANDS:
                pre_vals[b].append(bp_norm[b][idx_pre] if idx_pre < len(bp_norm[b]) else None)
                rest_vals[b].append(bp_norm[b][idx_rest] if idx_rest < len(bp_norm[b]) else None)
        ratios = {}
        for b in BANDS:
            pre  = [v for v in pre_vals[b]  if v is not None]
            rest = [v for v in rest_vals[b] if v is not None]
            if pre and rest:
                ratios[b] = round(float(np.mean(pre)) / float(np.mean(rest)), 4)
        summary[action] = ratios
    return summary


def plot(t, bp_norm, key_df, save_path, run_id):
    t0 = t[0]
    t_rel = t - t0
    total_min = t_rel[-1] / 60

    fig, axes = plt.subplots(
        len(BANDS), 1,
        figsize=(16, 3.2 * len(BANDS)),
        sharex=True,
        facecolor="#fafafa",
    )
    fig.suptitle(
        f"Band power vs actions — sub-01 run-{run_id}  "
        f"({total_min:.1f} min  {len(key_df)} events)",
        fontsize=14, fontweight="bold", y=1.002,
    )

    for ax, (band, color) in zip(axes, COLORS.items()):
        vals = bp_norm[band]
        ax.plot(t_rel[:len(vals)], vals, color=color, linewidth=0.9, alpha=0.85, label=band)
        ax.axhline(1.0, color="#aaa", linewidth=0.6, linestyle="--")
        ax.set_ylabel(f"{band}\n(norm)", fontsize=10)
        ax.set_ylim(0.4, 2.0)
        ax.grid(axis="x", linewidth=0.4, alpha=0.4)
        ax.spines[["top", "right"]].set_visible(False)

        # overlay action lines
        for _, row in key_df.iterrows():
            rel_t = row["timestamp"] - t0
            if rel_t < 0 or rel_t > t_rel[-1]:
                continue
            ax.axvline(
                rel_t,
                color=ACTION_COLORS[row["key"]],
                linewidth=0.9,
                alpha=0.6,
                ymin=0.05, ymax=0.95,
            )

    axes[-1].set_xlabel("time (s)", fontsize=11)

    # legend for actions
    patches = [mpatches.Patch(color=c, label=k.replace("_press", ""))
               for k, c in ACTION_COLORS.items() if k in key_df["key"].values]
    fig.legend(handles=patches, loc="upper right", ncol=len(patches),
               fontsize=9, title="actions", framealpha=0.7,
               bbox_to_anchor=(1.0, 1.01))

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"[plot] saved → {save_path}")
    plt.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run",     default="005")
    p.add_argument("--subject", default="sub-01")
    p.add_argument("--window",  type=float, default=1.0, help="window size in seconds")
    p.add_argument("--step",    type=float, default=0.25, help="step size in seconds")
    p.add_argument("--save",    default=None)
    p.add_argument("--data_dir", default="./data")
    p.add_argument("--t_start", type=float, default=60,  help="start second for zoom plot")
    p.add_argument("--t_end",   type=float, default=180, help="end second for zoom plot")
    args = p.parse_args()

    eeg_path = (f"{args.data_dir}/eeg_raw_recordings/{args.subject}/"
                f"{args.subject}_run-{args.run}_eeg_raw_log.csv")
    key_path = (f"{args.data_dir}/key_recordings/{args.subject}/"
                f"{args.subject}_run-{args.run}_key_log.csv")

    save_path = args.save or f"plots/{args.subject}_run-{args.run}_bands.png"

    print(f"[load] EEG  {eeg_path}")
    print(f"[load] keys {key_path}")

    timestamps, signal, ch_cols = load_eeg(eeg_path)
    key_df = load_keys(key_path)
    print(f"       {len(timestamps)} samples  {len(ch_cols)} channels  "
          f"{len(key_df)} relevant key events")

    win  = int(SFREQ * args.window)
    step = int(SFREQ * args.step)
    print(f"[compute] rolling band power  window={args.window}s  step={args.step}s…")
    t, bp = rolling_band_power(timestamps, signal, win, step)
    bp_norm = {b: normalize(v) for b, v in bp.items()}

    print("[plot] rendering full run…")
    plot(t, bp_norm, key_df, save_path, args.run)

    # zoom plot
    zoom_path = save_path.replace(".png", f"_zoom_{int(args.t_start)}-{int(args.t_end)}s.png")
    t0 = t[0]
    zoom_mask = (t - t0 >= args.t_start) & (t - t0 <= args.t_end)
    t_zoom  = t[zoom_mask]
    bp_zoom = {b: v[zoom_mask] for b, v in bp_norm.items()}
    key_zoom = key_df[
        (key_df["timestamp"] - t0 >= args.t_start) &
        (key_df["timestamp"] - t0 <= args.t_end)
    ]
    print(f"[plot] zoom {args.t_start}–{args.t_end}s ({len(key_zoom)} events)…")
    plot(t_zoom, bp_zoom, key_zoom, zoom_path, args.run + f" [{int(args.t_start)}–{int(args.t_end)}s]")

    summary = band_ratio_summary(t, bp_norm, key_df)
    summary_path = save_path.replace(".png", "_ratios.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[summary] band-power ratios saved → {summary_path}")

    print("\n=== Pre-action / rest ratios (>1 = rises before action) ===")
    for action, ratios in summary.items():
        print(f"\n  {action}:")
        for b, r in ratios.items():
            arrow = "↑" if r > 1.05 else ("↓" if r < 0.95 else "~")
            print(f"    {b:8s}  {r:.3f}  {arrow}")


if __name__ == "__main__":
    main()
