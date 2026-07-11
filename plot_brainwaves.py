"""
Live brainwave dashboard — real data, real model, real patterns.

Shows:
  - CEEMDAN-cleaned EEG waveform (demeaned so waves are visible)
  - Theta / Alpha / Beta band power bars updating every 100ms
  - CatBoost jump-probability meter
  - Background flashes red when model predicts jump intent

CEEMDAN runs ONCE on the full signal before playback starts (it's too slow
for frame-by-frame use). The streaming loop then reads the pre-cleaned signal.

Run:
    python plot_brainwaves.py
"""

import sys, time, pickle
sys.path.insert(0, '.')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from scipy.signal import welch

from preprocessing.ceemdan import CEEMDANDenoiser
from features.features import statistical_features

# ── config ────────────────────────────────────────────────────────────────────
EEG_PATH   = 'data/eeg_raw_recordings/sub-01/sub-01_run-005_eeg_raw_log.csv'
KEY_PATH   = 'data/key_recordings/sub-01/sub-01_run-005_key_log.csv'
MODEL_PATH = 'checkpoints/catboost/sub01_final/model.pkl'
SFREQ      = 250
WIN        = 250          # 1-second window
STEP       = 25           # advance 100ms per frame
TARGET_CH  = 3            # ch4 = C4 = motor cortex (0-indexed)
CH_NAME    = 'C4'
BANDS      = {'Theta\n4–8 Hz': (4, 8), 'Alpha\n8–13 Hz': (8, 13), 'Beta\n13–30 Hz': (13, 30)}
THRESHOLD  = 0.50
_trapz     = getattr(np, 'trapezoid', None) or getattr(np, 'trapz', np.trapezoid)

# ── load data ─────────────────────────────────────────────────────────────────
print("Loading EEG data...")
eeg_df = pd.read_csv(EEG_PATH)
key_df = pd.read_csv(KEY_PATH)

ch_cols       = [f'ch{i}' for i in range(1, 9)]
raw_all       = eeg_df[ch_cols].values.T          # (8, n_samples)
eeg_ts        = eeg_df['sys_time'].values
press_ts      = key_df[key_df['key'] == 'space_press']['timestamp'].values

print(f"  {raw_all.shape[1]} samples  {raw_all.shape[0]} channels  "
      f"{len(press_ts)} jump events")

# ── CEEMDAN: denoise full signal once ─────────────────────────────────────────
# Use a 60-second slice to keep it fast (change end_sample to len for full run)
start_sample = int(SFREQ * 60)          # skip first 60 s (often noisy setup)
end_sample   = start_sample + int(SFREQ * 120)   # 2 minutes of data
chunk        = raw_all[:, start_sample:end_sample]   # (8, 30000)

print(f"\nRunning CEEMDAN on {(end_sample-start_sample)/SFREQ:.0f}s of EEG "
      f"({end_sample-start_sample} samples × 8 channels)...")
print("  This takes ~1–2 minutes. Grab a coffee ☕")
t0 = time.time()

denoiser  = CEEMDANDenoiser(ensemble_size=20)   # smaller ensemble = faster
# transform expects (n_samples, n_channels, n_times) → pass each second individually
# for speed, we denoise in 5-second blocks
block     = int(SFREQ * 5)
n_blocks  = (end_sample - start_sample) // block
clean_all = np.zeros_like(chunk)

for b in range(n_blocks):
    s = b * block
    e = s + block
    seg = chunk[:, s:e]                        # (8, 1250)
    seg_3d = seg.T[np.newaxis]                 # (1, 1250, 8) → wrong, fix:
    seg_3d = seg[np.newaxis]                   # (1, 8, 1250)
    clean_all[:, s:e] = denoiser.transform(seg_3d)[0]
    pct = int((b + 1) / n_blocks * 100)
    print(f"\r  denoising... {pct}%  ({time.time()-t0:.0f}s)", end="", flush=True)

print(f"\n  Done in {time.time()-t0:.1f}s")

# ── load model ────────────────────────────────────────────────────────────────
print(f"\nLoading CatBoost model...")
with open(MODEL_PATH, 'rb') as f:
    model = pickle.load(f)
print(f"  {model.tree_count_} trees loaded")

# ── build plot ────────────────────────────────────────────────────────────────
plt.ion()
fig = plt.figure(figsize=(13, 9), facecolor='#111')
fig.suptitle("Live Brainwave Dashboard — sub-01 run-005", color='white',
             fontsize=13, fontweight='bold')

gs = fig.add_gridspec(3, 2, hspace=0.55, wspace=0.35)
ax_wave  = fig.add_subplot(gs[0, :])
ax_bands = fig.add_subplot(gs[1, 0])
ax_prob  = fig.add_subplot(gs[1, 1])
ax_hist  = fig.add_subplot(gs[2, :])

t_axis   = np.linspace(0, 1, WIN)
hist_len = 80
prob_hist = [0.0] * hist_len
rest_col  = '#1a1a2e'
jump_col  = '#2d0000'

# waveform
line_raw,   = ax_wave.plot(t_axis, np.zeros(WIN), color='#378ADD', lw=1.2,
                            alpha=0.5, label='raw (demeaned)')
line_clean, = ax_wave.plot(t_axis, np.zeros(WIN), color='#00e5ff', lw=1.6,
                            label='CEEMDAN cleaned')
ax_wave.set_facecolor(rest_col)
ax_wave.set_title(f'{CH_NAME} — motor cortex', color='white', fontsize=11)
ax_wave.set_xlabel('time (s)', color='#aaa'); ax_wave.set_ylabel('µV', color='#aaa')
ax_wave.tick_params(colors='#aaa'); ax_wave.spines[:].set_color('#333')
ax_wave.legend(loc='upper right', fontsize=9, facecolor='#222', labelcolor='white')
trigger_txt = ax_wave.text(0.02, 0.88, '', transform=ax_wave.transAxes,
                            color='yellow', fontsize=12, fontweight='bold',
                            bbox=dict(facecolor='black', alpha=0.7, pad=4))

# band power bars
band_labels = list(BANDS.keys())
bar_colors  = ['#7F77DD', '#1D9E75', '#D85A30']
bars = ax_bands.bar(band_labels, [0, 0, 0], color=bar_colors, alpha=0.85,
                    edgecolor='#333', linewidth=0.5)
ax_bands.set_facecolor('#161616')
ax_bands.set_title('Band power', color='white', fontsize=11)
ax_bands.set_ylabel('PSD', color='#aaa'); ax_bands.tick_params(colors='#aaa')
ax_bands.spines[:].set_color('#333')
band_vals_txt = [ax_bands.text(i, 0, '', ha='center', va='bottom',
                               fontsize=9, color='white') for i in range(3)]

# probability meter
ax_prob.set_facecolor('#161616')
ax_prob.set_title('Jump probability', color='white', fontsize=11)
ax_prob.set_xlim(0, 1); ax_prob.set_ylim(-0.1, 1.1)
ax_prob.axhline(THRESHOLD, color='#e63946', lw=1, ls='--')
ax_prob.tick_params(colors='#aaa'); ax_prob.spines[:].set_color('#333')
prob_bar = ax_prob.bar([''], [0], color='#888', width=0.5)[0]
prob_val_txt = ax_prob.text(0, 0.02, '0.000', ha='center', va='bottom',
                             fontsize=16, fontweight='bold', color='white')

# probability history line
line_hist, = ax_hist.plot(np.zeros(hist_len), color='#7F77DD', lw=2)
ax_hist.axhline(THRESHOLD, color='#e63946', lw=1, ls='--', label='threshold')
ax_hist.fill_between(range(hist_len), THRESHOLD, 1.1, alpha=0.06, color='#e63946')
ax_hist.set_facecolor('#161616'); ax_hist.set_ylim(-0.05, 1.15)
ax_hist.set_xlim(0, hist_len); ax_hist.set_xlabel('window', color='#aaa')
ax_hist.set_title('Jump probability history', color='white', fontsize=11)
ax_hist.tick_params(colors='#aaa'); ax_hist.spines[:].set_color('#333')
ax_hist.legend(fontsize=9, facecolor='#222', labelcolor='white')

plt.tight_layout()

# ── streaming loop ────────────────────────────────────────────────────────────
raw_ch    = chunk[TARGET_CH]        # raw single channel
clean_ch  = clean_all[TARGET_CH]    # CEEMDAN-cleaned single channel
ts_chunk  = eeg_ts[start_sample:end_sample]

print(f"\nStreaming {(end_sample-start_sample)/SFREQ:.0f}s of EEG — "
      f"close window or Ctrl-C to stop\n")

triggers = 0
try:
    for idx in range(0, len(clean_ch) - WIN, STEP):
        raw_win   = raw_ch[idx: idx + WIN]
        clean_win = clean_ch[idx: idx + WIN]
        cur_time  = ts_chunk[idx + WIN]

        # demean for display
        raw_display   = raw_win   - raw_win.mean()
        clean_display = clean_win - clean_win.mean()

        # band power on cleaned signal
        f, pxx = welch(clean_display, fs=SFREQ, nperseg=WIN)
        bp = []
        for lo, hi in BANDS.values():
            mask = (f >= lo) & (f <= hi)
            bp.append(float(_trapz(pxx[mask], f[mask])) if mask.any() else 0.0)

        # CatBoost: use all 8 channels for this window
        win_8ch = clean_all[:, idx: idx + WIN][np.newaxis]   # (1, 8, 250)
        feat    = statistical_features(win_8ch, sfreq=SFREQ)
        prob    = float(model.predict_proba(feat)[0][1])

        # upcoming real press within 1s?
        real_jump = any((press_ts >= cur_time) & (press_ts <= cur_time + 1.0))

        # ── update plots ──────────────────────────────────────────────────────
        line_raw.set_ydata(raw_display)
        line_clean.set_ydata(clean_display)
        ylim = max(abs(clean_display).max() * 1.4, 50)
        ax_wave.set_ylim(-ylim, ylim)

        if prob >= THRESHOLD:
            ax_wave.set_facecolor(jump_col)
            trigger_txt.set_text('★  JUMP INTENT DETECTED')
            triggers += 1
        else:
            ax_wave.set_facecolor(rest_col)
            trigger_txt.set_text('waiting…')

        # band bars
        max_bp = max(bp) if max(bp) > 0 else 1
        ax_bands.set_ylim(0, max_bp * 1.4)
        for bar, val, txt in zip(bars, bp, band_vals_txt):
            bar.set_height(val)
            txt.set_position((txt.get_position()[0], val))
            txt.set_text(f'{val:.1f}')

        # prob meter
        bar_col = '#e63946' if prob >= THRESHOLD else '#555'
        prob_bar.set_height(prob)
        prob_bar.set_color(bar_col)
        prob_val_txt.set_text(f'{prob:.3f}')
        prob_val_txt.set_y(prob + 0.03)

        # prob history
        prob_hist.pop(0); prob_hist.append(prob)
        line_hist.set_ydata(prob_hist)

        fig.suptitle(
            f"Live Brainwave Dashboard — sub-01 run-005   "
            f"t={cur_time - eeg_ts[start_sample]:.1f}s   "
            f"triggers={triggers}",
            color='white', fontsize=12, fontweight='bold'
        )

        fig.canvas.draw()
        fig.canvas.flush_events()
        time.sleep(0.04)

except KeyboardInterrupt:
    print("\nStopped.")

print(f"\nTotal triggers fired: {triggers}")
plt.ioff()
plt.show()
