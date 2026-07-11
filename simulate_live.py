"""
Offline BCI simulation using real held-out EEG epochs.

Streams actual pre-press and rest windows through the CatBoost pipeline,
showing live predictions exactly as they'd look with a real headset.

Run:
    python simulate_live.py
"""

import sys, pickle, time
sys.path.insert(0, '.')

import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from scipy.signal import welch
from sklearn.model_selection import train_test_split

from train.dataset_epochs import load_epochs
from features.features import statistical_features

# ── config ────────────────────────────────────────────────────────────────────
MODEL_PATH  = "checkpoints/catboost/sub01_final/model.pkl"
THRESHOLD   = 0.50
STEP_SEC    = 0.25        # pause between windows (simulates 250 ms real-time step)
HIST        = 40          # number of windows to show in history plots
SFREQ       = 250
_trapz      = getattr(np, "trapezoid", None) or getattr(np, "trapz", np.trapezoid)

CH_NAMES = ['Fz','C3','Cz','C4','Pz','PO7','Oz','PO8']
C4_IDX   = 3              # ch4 = C4 = motor cortex

COLORS = dict(theta="#7F77DD", alpha="#1D9E75", pred="#7F77DD",
              true="#D85A30",  thresh="#e63946", c4="#378ADD")

# ── load real data ─────────────────────────────────────────────────────────────
print("Loading real EEG epochs...")
X, y = load_epochs('./data/datasets_raw/csv/', ['sub-01'],
                   pre_press_sec=1.0, rest_offset_sec=2.0)

# hold-out split identical to training (same seed)
_, X_test, _, y_test = train_test_split(X, y, test_size=0.2,
                                         random_state=42, stratify=y)
print(f"Test set: {X_test.shape[0]} windows  "
      f"({(y_test==1).sum()} pre-press, {(y_test==0).sum()} rest)\n")

# ── load model ────────────────────────────────────────────────────────────────
print(f"Loading model...")
with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)
print(f"Model loaded  ({model.tree_count_} trees)\n")

# ── interleave rest + pre-press for a clear demo ──────────────────────────────
rest_idx  = np.where(y_test == 0)[0]
press_idx = np.where(y_test == 1)[0]
n         = min(len(rest_idx), len(press_idx))
order     = np.empty(n * 2, dtype=int)
# interleave: rest, press, rest, press …
order[0::2] = rest_idx[:n]
order[1::2] = press_idx[:n]

X_stream = X_test[order]
y_stream = y_test[order]

# ── live plot setup ────────────────────────────────────────────────────────────
plt.ion()
fig = plt.figure(figsize=(14, 9), facecolor="#f8f8f8")
fig.suptitle("CatBoost BCI — Real EEG Simulation", fontsize=13, fontweight="bold")
gs = fig.add_gridspec(3, 2, hspace=0.50, wspace=0.35)

ax_c4     = fig.add_subplot(gs[0, :])
ax_theta  = fig.add_subplot(gs[1, 0])
ax_hjorth = fig.add_subplot(gs[1, 1])
ax_prob   = fig.add_subplot(gs[2, :])

t_axis = np.linspace(0, 1, SFREQ)
x_hist = np.arange(HIST)

prob_h   = [0.0] * HIST
true_h   = [0.0] * HIST
theta_h  = [0.0] * HIST
hjorth_h = [0.0] * HIST

# C4 waveform
line_c4, = ax_c4.plot(t_axis, np.zeros(SFREQ), color=COLORS["c4"], lw=1.2)
ax_c4.set_title(f"Channel C4 (ch4) — motor cortex", fontsize=11)
ax_c4.set_xlabel("time (s)"); ax_c4.set_ylabel("raw EEG (a.u.)")
ax_c4.spines[["top","right"]].set_visible(False)
ax_c4.axhline(0, color="#ccc", lw=0.5)

# Theta power history
line_theta, = ax_theta.plot(x_hist, theta_h, color=COLORS["theta"], lw=2)
ax_theta.set_title("Theta power (4–8 Hz) — ch1", fontsize=11)
ax_theta.set_xlim(0, HIST); ax_theta.set_xlabel("window"); ax_theta.set_ylabel("power")
ax_theta.spines[["top","right"]].set_visible(False)

# Hjorth activity history
line_hjorth, = ax_hjorth.plot(x_hist, hjorth_h, color=COLORS["alpha"], lw=2)
ax_hjorth.set_title("Hjorth activity — C4 (ch4)", fontsize=11)
ax_hjorth.set_xlim(0, HIST); ax_hjorth.set_xlabel("window"); ax_hjorth.set_ylabel("variance")
ax_hjorth.spines[["top","right"]].set_visible(False)

# Probability timeline
line_prob, = ax_prob.plot(x_hist, prob_h, color=COLORS["pred"], lw=2.5, label="jump probability")
line_true, = ax_prob.plot(x_hist, true_h, color=COLORS["true"], lw=1.5,
                          ls="--", alpha=0.75, label="true label")
ax_prob.axhline(THRESHOLD, color=COLORS["thresh"], lw=1, ls=":", label=f"threshold {THRESHOLD}")
ax_prob.set_title("Model prediction vs true label", fontsize=11)
ax_prob.set_ylim(-0.05, 1.15); ax_prob.set_xlim(0, HIST)
ax_prob.set_xlabel("window"); ax_prob.set_ylabel("probability")
ax_prob.legend(loc="upper left", fontsize=9, framealpha=0.6)
ax_prob.spines[["top","right"]].set_visible(False)

trigger_txt = ax_prob.text(0.99, 0.88, "", transform=ax_prob.transAxes,
                            ha="right", fontsize=13, fontweight="bold",
                            color=COLORS["thresh"])
plt.tight_layout()

# ── streaming loop ─────────────────────────────────────────────────────────────
print(f"{'Win':>4}  {'True':>5}  {'Prob':>6}  {'Pred':>5}  {'OK':>3}  Status")
print("─" * 45)

correct = 0
try:
    for i, (win, lbl) in enumerate(zip(X_stream, y_stream)):
        # win shape: (n_channels, n_times)

        # ── inference (real pipeline) ──────────────────────────────────────
        feat      = statistical_features(win[np.newaxis], sfreq=SFREQ)
        jump_prob = float(model.predict_proba(feat)[0][1])
        pred      = int(jump_prob >= THRESHOLD)
        correct  += int(pred == lbl)

        # ── diagnostic scalars ─────────────────────────────────────────────
        f, pxx  = welch(win[0], fs=SFREQ, nperseg=SFREQ)
        theta_pw  = float(_trapz(pxx[(f>=4)&(f<=8)], f[(f>=4)&(f<=8)]))
        hjorth_c4 = float(np.var(win[C4_IDX]))

        # ── update histories ───────────────────────────────────────────────
        prob_h.pop(0);   prob_h.append(jump_prob)
        true_h.pop(0);   true_h.append(float(lbl))
        theta_h.pop(0);  theta_h.append(theta_pw)
        hjorth_h.pop(0); hjorth_h.append(hjorth_c4)

        # ── update plot ────────────────────────────────────────────────────
        c4_sig = win[C4_IDX]
        line_c4.set_ydata(c4_sig)
        ax_c4.set_ylim(c4_sig.min() * 1.05, c4_sig.max() * 1.05)

        line_theta.set_ydata(theta_h)
        ax_theta.set_ylim(0, max(max(theta_h) * 1.3, 1))

        line_hjorth.set_ydata(hjorth_h)
        ax_hjorth.set_ylim(0, max(max(hjorth_h) * 1.3, 1))

        line_prob.set_ydata(prob_h)
        line_true.set_ydata(true_h)

        if jump_prob >= THRESHOLD:
            trigger_txt.set_text("★  JUMP TRIGGERED")
            ax_prob.set_facecolor("#fff0f0")
        else:
            trigger_txt.set_text("waiting…")
            ax_prob.set_facecolor("#f8f8f8")

        acc = correct / (i + 1)
        lbl_name = "PRE-PRESS" if lbl == 1 else "REST     "
        fig.suptitle(
            f"CatBoost BCI — Real EEG Simulation   "
            f"[{i+1}/{len(X_stream)}]   running accuracy: {acc:.0%}",
            fontsize=12, fontweight="bold"
        )

        fig.canvas.draw()
        fig.canvas.flush_events()

        ok  = "✓" if pred == lbl else "✗"
        tag = "★ TRIGGER" if jump_prob >= THRESHOLD else "waiting"
        print(f"{i+1:>4}  {lbl_name}  {jump_prob:>6.3f}  {pred:>5}  {ok:>3}  {tag}")

        time.sleep(STEP_SEC)

except KeyboardInterrupt:
    print("\nStopped.")

print(f"\nFinal accuracy: {correct}/{len(X_stream)} = {correct/len(X_stream):.1%}")
plt.ioff()
plt.show()
