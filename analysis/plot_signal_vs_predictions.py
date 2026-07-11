"""
Plot original EEG signal alongside the patterns the model detected.

For every test window shows:
  Row 1 — raw EEG (all 8 channels, stacked)
  Row 2 — theta-filtered signal (4-8 Hz) on C4
  Row 3 — alpha-filtered signal (8-13 Hz) on C4
  Row 4 — Hjorth activity envelope per channel (bar)
  Row 5 — model jump probability vs true label

Run:
    python -m analysis.plot_signal_vs_predictions
"""

import sys; sys.path.insert(0, '.')
import numpy as np, pickle, os
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.signal import butter, filtfilt, welch
from sklearn.model_selection import train_test_split

from train.dataset_epochs import load_epochs
from features.features import statistical_features

SFREQ      = 250
CH_NAMES   = ['Fz','C3','Cz','C4','Pz','PO7','Oz','PO8']
C4         = 3
MODEL_PATH = "checkpoints/catboost/sub01_final/model.pkl"
SAVE_DIR   = "plots"
_trapz     = getattr(np, "trapezoid", None) or getattr(np, "trapz", np.trapezoid)

PAL = dict(
    raw    = "#378ADD",
    theta  = "#7F77DD",
    alpha  = "#1D9E75",
    hjorth = "#D85A30",
    prob   = "#7F77DD",
    true   = "#D85A30",
    rest   = "#e8f4f8",
    press  = "#fdf0f0",
    thresh = "#e63946",
)


def bandpass(sig, lo, hi, fs=SFREQ, order=4):
    b, a = butter(order, [lo/(fs/2), hi/(fs/2)], btype='band')
    return filtfilt(b, a, sig)


def hjorth_activity_envelope(sig, win=25):
    """Rolling variance (Hjorth activity) as an envelope."""
    out = np.zeros(len(sig))
    for i in range(win, len(sig)):
        out[i] = np.var(sig[i-win:i])
    return out


def theta_power_scalar(sig):
    f, pxx = welch(sig, fs=SFREQ, nperseg=SFREQ)
    mask = (f >= 4) & (f <= 8)
    return float(_trapz(pxx[mask], f[mask]))


def plot_window(win, lbl, prob, idx, save_dir):
    """Plot one EEG window: raw + filtered bands + hjorth + prediction."""
    t = np.linspace(0, 1, SFREQ)

    # remove DC offset per channel so variation is visible
    win = win - win.mean(axis=1, keepdims=True)

    bg = PAL["press"] if lbl == 1 else PAL["rest"]
    title_lbl = "PRE-PRESS  (model should trigger)" if lbl == 1 else "REST  (model should wait)"
    pred = int(prob >= 0.5)
    correct = pred == lbl

    fig = plt.figure(figsize=(14, 11), facecolor=bg)
    fig.patch.set_facecolor(bg)

    title_col = PAL["thresh"] if lbl == 1 else "#555"
    fig.suptitle(
        f"Window {idx+1:02d}  —  {title_lbl}\n"
        f"Model probability: {prob:.3f}   Prediction: {'★ TRIGGER' if pred else 'waiting'}   "
        f"{'✓ correct' if correct else '✗ wrong'}",
        fontsize=12, fontweight="bold", color=title_col, y=1.01,
    )

    gs = gridspec.GridSpec(5, 1, figure=fig, hspace=0.55)

    # ── Row 1: raw EEG all channels (stacked, offset) ────────────────────────
    ax1 = fig.add_subplot(gs[0])
    offset_scale = (win.max() - win.min()) * 0.15
    for ch in range(win.shape[0]):
        offset = (win.shape[0] - 1 - ch) * offset_scale
        color  = PAL["thresh"] if ch == C4 else PAL["raw"]
        alpha  = 1.0 if ch == C4 else 0.45
        lw     = 1.6 if ch == C4 else 0.8
        ax1.plot(t, win[ch] + offset, color=color, lw=lw, alpha=alpha)
        ax1.text(-0.01, win[ch, SFREQ//2] + offset, CH_NAMES[ch],
                 ha='right', va='center', fontsize=8,
                 color=PAL["thresh"] if ch == C4 else "#888")
    ax1.set_title("Raw EEG — all 8 channels  (C4 highlighted in red)", fontsize=10)
    ax1.set_ylabel("amplitude (a.u.)"); ax1.set_xlim(0, 1)
    ax1.set_xticks([]); ax1.spines[["top","right","bottom"]].set_visible(False)
    ax1.set_facecolor(bg)

    # ── Row 2: theta-filtered C4 ─────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[1])
    theta_sig = bandpass(win[C4], 4, 8)
    ax2.plot(t, theta_sig, color=PAL["theta"], lw=1.8)
    ax2.fill_between(t, theta_sig, alpha=0.15, color=PAL["theta"])
    ax2.axhline(0, color="#ccc", lw=0.5)
    tp = theta_power_scalar(win[C4])
    ax2.set_title(f"Theta band (4–8 Hz) on C4   [power = {tp:.1f}]", fontsize=10)
    ax2.set_ylabel("µV (filtered)"); ax2.set_xlim(0, 1)
    ax2.set_xticks([]); ax2.spines[["top","right"]].set_visible(False)
    ax2.set_facecolor(bg)

    # ── Row 3: alpha-filtered C4 ─────────────────────────────────────────────
    ax3 = fig.add_subplot(gs[2])
    alpha_sig = bandpass(win[C4], 8, 13)
    ax3.plot(t, alpha_sig, color=PAL["alpha"], lw=1.8)
    ax3.fill_between(t, alpha_sig, alpha=0.15, color=PAL["alpha"])
    ax3.axhline(0, color="#ccc", lw=0.5)
    ax3.set_title("Alpha band (8–13 Hz) on C4   [suppresses before movement]", fontsize=10)
    ax3.set_ylabel("µV (filtered)"); ax3.set_xlim(0, 1)
    ax3.set_xticks([]); ax3.spines[["top","right"]].set_visible(False)
    ax3.set_facecolor(bg)

    # ── Row 4: Hjorth activity per channel (bar) ──────────────────────────────
    ax4 = fig.add_subplot(gs[3])
    activities = [float(np.var(win[ch])) for ch in range(win.shape[0])]
    bar_colors = [PAL["thresh"] if ch == C4 else PAL["hjorth"] for ch in range(win.shape[0])]
    bars = ax4.bar(CH_NAMES, activities, color=bar_colors, alpha=0.8, edgecolor="white", linewidth=0.5)
    for bar, val in zip(bars, activities):
        ax4.text(bar.get_x() + bar.get_width()/2, val * 1.02,
                 f"{val:.0f}", ha='center', va='bottom', fontsize=7.5, color="#444")
    ax4.set_title("Hjorth activity (variance) per channel   [top feature for model]", fontsize=10)
    ax4.set_ylabel("variance"); ax4.spines[["top","right"]].set_visible(False)
    ax4.set_facecolor(bg)

    # ── Row 5: single probability bar ────────────────────────────────────────
    ax5 = fig.add_subplot(gs[4])
    bar_color = PAL["thresh"] if prob >= 0.5 else "#aaa"
    ax5.barh([""], [prob], color=bar_color, height=0.4, alpha=0.85)
    ax5.barh([""], [1.0], color="#eee", height=0.4, alpha=0.5, zorder=0)
    ax5.axvline(0.5, color=PAL["thresh"], lw=1.5, ls=":", label="threshold")
    ax5.set_xlim(0, 1); ax5.set_xlabel("jump probability")
    ax5.set_title(
        f"CatBoost output: {prob:.3f}   →   "
        f"{'★ JUMP TRIGGERED' if prob >= 0.5 else 'waiting…'}",
        fontsize=10, color=bar_color, fontweight="bold"
    )
    ax5.spines[["top","right","left"]].set_visible(False)
    ax5.set_yticks([])
    ax5.text(prob + 0.02, 0, f"{prob:.3f}", va='center', fontsize=11,
             fontweight='bold', color=bar_color)
    ax5.set_facecolor(bg)

    plt.tight_layout()
    fname = os.path.join(save_dir, f"window_{idx+1:02d}_{'press' if lbl==1 else 'rest'}.png")
    plt.savefig(fname, dpi=130, bbox_inches="tight", facecolor=bg)
    plt.close()
    return fname


def plot_overview(X_te, y_te, probs, save_dir):
    """
    One summary figure: all test windows' theta power, hjorth-C4, and model prob,
    coloured by true label.
    """
    n = len(X_te)
    idx = np.arange(n)

    theta_pw  = [theta_power_scalar(X_te[i, C4]) for i in range(n)]
    hjorth_c4 = [float(np.var(X_te[i, C4]))      for i in range(n)]

    press_mask = y_te == 1
    rest_mask  = y_te == 0

    fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True, facecolor="#fafafa")
    fig.suptitle("All test windows — signal patterns vs model predictions", fontsize=13, fontweight="bold")

    # theta power
    ax = axes[0]
    ax.bar(idx[rest_mask],  np.array(theta_pw)[rest_mask],  color=PAL["raw"],   alpha=0.7, label="rest")
    ax.bar(idx[press_mask], np.array(theta_pw)[press_mask], color=PAL["theta"], alpha=0.85, label="pre-press")
    ax.set_ylabel("theta power"); ax.set_title("Theta power (4–8 Hz) on C4", fontsize=11)
    ax.legend(fontsize=9); ax.spines[["top","right"]].set_visible(False)

    # hjorth C4
    ax = axes[1]
    ax.bar(idx[rest_mask],  np.array(hjorth_c4)[rest_mask],  color=PAL["raw"],    alpha=0.7, label="rest")
    ax.bar(idx[press_mask], np.array(hjorth_c4)[press_mask], color=PAL["hjorth"], alpha=0.85, label="pre-press")
    ax.set_ylabel("variance"); ax.set_title("Hjorth activity on C4 (top model feature)", fontsize=11)
    ax.legend(fontsize=9); ax.spines[["top","right"]].set_visible(False)

    # model probability
    ax = axes[2]
    ax.bar(idx[rest_mask],  probs[rest_mask],  color=PAL["raw"],   alpha=0.7,  label="rest (true)")
    ax.bar(idx[press_mask], probs[press_mask], color=PAL["prob"],  alpha=0.85, label="pre-press (true)")
    ax.axhline(0.5, color=PAL["thresh"], lw=1.2, ls="--", label="threshold")
    # mark errors
    errors = np.where(((probs >= 0.5).astype(int) != y_te))[0]
    ax.scatter(errors, probs[errors], marker='x', s=80, color="black", zorder=5, label="error")
    ax.set_ylabel("probability"); ax.set_title("Model jump probability per window", fontsize=11)
    ax.set_xlabel("test window index"); ax.set_ylim(0, 1.1)
    ax.legend(fontsize=9); ax.spines[["top","right"]].set_visible(False)

    plt.tight_layout()
    path = os.path.join(save_dir, "overview_all_windows.png")
    plt.savefig(path, dpi=140, bbox_inches="tight")
    plt.close()
    print(f"Overview → {path}")
    return path


# ── main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    os.makedirs(SAVE_DIR, exist_ok=True)

    print("Loading data & model...")
    X, y = load_epochs('./data/datasets_raw/csv/', ['sub-01'])
    _, X_te, _, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)

    feats = statistical_features(X_te, sfreq=SFREQ)
    probs = model.predict_proba(feats)[:, 1]

    acc = ((probs >= 0.5).astype(int) == y_te).mean()
    print(f"Test accuracy: {acc:.1%}  ({len(X_te)} windows)\n")

    # overview plot
    plot_overview(X_te, y_te, probs, SAVE_DIR)

    # per-window plots (first 16 for speed — rest + press pairs)
    rest_idx  = np.where(y_te == 0)[0]
    press_idx = np.where(y_te == 1)[0]
    n = min(len(rest_idx), len(press_idx), 8)
    to_plot = sorted(list(rest_idx[:n]) + list(press_idx[:n]))

    print(f"Generating {len(to_plot)} per-window plots...")
    for rank, i in enumerate(to_plot):
        fname = plot_window(X_te[i], y_te[i], probs[i], i, SAVE_DIR)
        label = "pre-press" if y_te[i] == 1 else "rest"
        print(f"  [{rank+1:02d}] window {i+1:02d} ({label})  prob={probs[i]:.3f}  → {fname}")

    print(f"\nAll plots saved to ./{SAVE_DIR}/")
