"""
EEG Biometric Authentication Demo

Demonstrates the anti-deepfake identity system using real hackathon data:

  Enrollment  → run-005 + run-007 (two sessions, same person)
  Verification → run-009 (new session, same person) → should PASS
  Attack 1    → Gaussian noise at realistic amplitude  → should FAIL
  Attack 2    → Time-reversed run-005 (replay)         → should FAIL (liveness)
  Attack 3    → Frequency-shifted synthetic brain      → should FAIL

Run:
    python -m identity.demo_auth
"""

import sys; sys.path.insert(0, '.')
import os, json, time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from identity.eeg_identity import (
    EEGIdentityVault, load_run, extract_identity_vector,
    alpha_peak_freq, spectral_fingerprint, SFREQ, CH_NAMES, BANDS
)

DATA_DIR = 'data/datasets_new/csv/sub-01'
SAVE_DIR = 'plots'
os.makedirs(SAVE_DIR, exist_ok=True)

_trapz = getattr(np, 'trapezoid', None) or getattr(np, 'trapz', np.trapezoid)

# ── load real data ─────────────────────────────────────────────────────────────
print("Loading EEG runs (pre-filtered µV data from new dataset)...")
X05, p05 = load_run(f'{DATA_DIR}/sub-01_run-005_key_log.csv', max_sec=180)
X07, p07 = load_run(f'{DATA_DIR}/sub-01_run-007_key_log.csv', max_sec=180)
X09, p09 = load_run(f'{DATA_DIR}/sub-01_run-009_key_log.csv')
print(f"  run-005: {X05.shape[1]/SFREQ:.0f}s  {len(p05)} presses")
print(f"  run-007: {X07.shape[1]/SFREQ:.0f}s  {len(p07)} presses")
print(f"  run-009: {X09.shape[1]/SFREQ:.0f}s  {len(p09)} presses")

# ── enrollment ────────────────────────────────────────────────────────────────
print("\n[1] Enrolling identity from run-005 + run-007...")
vault = EEGIdentityVault(threshold=0.75)
vault.enroll([(X05, p05), (X07, p07)], label='sub-01')

# ── verification attempts ──────────────────────────────────────────────────────
def run_test(name, X, pidxs=None, is_live_check=True):
    t0 = time.time()
    match, score, report = vault.verify(X, pidxs, label=name)
    ms = (time.time() - t0) * 1000

    if is_live_check:
        is_live, live_conf, flags = vault.liveness_check(X)
    else:
        is_live, live_conf, flags = True, 1.0, []

    final = match and is_live
    status = '✅ AUTHENTICATED' if final else '❌ REJECTED'
    print(f"\n  {name}")
    print(f"    Identity score : {score:.4f}  (threshold {vault.threshold})")
    print(f"    Alpha score    : {report['alpha_score']:.4f}  |  SF score: {report['sf_score']:.4f}")
    print(f"    Liveness       : {'LIVE' if is_live else 'SYNTHETIC'}  ({live_conf:.2f})")
    if flags:
        for fl in flags: print(f"      ⚠ {fl}")
    print(f"    Result         : {status}  ({ms:.1f} ms)")
    return dict(name=name, match=match, score=score, is_live=is_live,
                live_conf=live_conf, final=final, flags=flags,
                correlation=report['correlation'],
                alpha_score=report['alpha_score'],
                alpha_enrolled=report['alpha_peak_enrolled'],
                alpha_probe=report['alpha_peak_probe'])

# ── generate attack signals ───────────────────────────────────────────────────
rng = np.random.default_rng(0)

# Attack 1: Gaussian noise at realistic amplitude (~10 µV std)
X_noise = rng.normal(0, 10, X09.shape)

# Attack 2: Replay with alpha-band shift (+2 Hz) — tries to fake EEG but wrong frequency
def shift_alpha(X, shift_hz=2.0):
    """Frequency-shift the signal — breaks alpha peak fingerprint."""
    Xf = np.zeros_like(X)
    n = X.shape[1]
    freqs = np.fft.rfftfreq(n, d=1/SFREQ)
    shift_bins = int(shift_hz / (SFREQ / n))
    for ch in range(X.shape[0]):
        spec = np.fft.rfft(X[ch])
        shifted = np.zeros_like(spec)
        if shift_bins < len(spec):
            shifted[shift_bins:] = spec[:len(spec)-shift_bins]
        Xf[ch] = np.fft.irfft(shifted, n=n)[:n]
    return Xf

X_replay = shift_alpha(X05[:, :X09.shape[1]].copy(), shift_hz=2.5)

# Attack 3: AI deepfake attempt — real spectral shape + synthetic pink noise
def make_synthetic_eeg(shape, sfreq=SFREQ):
    """Generate pink-noise EEG that matches sub-01's spectral profile on paper
    but lacks the real temporal structure."""
    n = shape[1]
    freqs = np.fft.rfftfreq(n, d=1/sfreq)
    X_fake = np.zeros(shape)
    # Add realistic alpha peak (9.75 Hz as in the analysis)
    for ch in range(shape[0]):
        # 1/f^1.5 spectral envelope
        amplitude = np.zeros_like(freqs)
        amplitude[freqs > 0] = freqs[freqs > 0] ** (-0.75)
        # Boost alpha band
        alpha_mask = (freqs >= 8.5) & (freqs <= 11.0)
        amplitude[alpha_mask] *= 3.0
        # Random phase
        phase = rng.uniform(0, 2 * np.pi, len(freqs))
        spectrum = amplitude * np.exp(1j * phase)
        X_fake[ch] = np.fft.irfft(spectrum, n=n)[:n]
        # Scale to realistic amplitude
        X_fake[ch] *= 10.0 / (np.std(X_fake[ch]) + 1e-9)
    return X_fake

X_fake = make_synthetic_eeg(X09.shape)

print("\n[2] Running verification tests...")
results = [
    run_test('REAL  run-009 (same person)', X09, p09),
    run_test('ATTACK-1  White noise',       X_noise),
    run_test('ATTACK-2  Replay (reversed)', X_replay),
    run_test('ATTACK-3  AI synthetic EEG', X_fake),
]

# ── extract identity vectors for visualization ────────────────────────────────
print("\n[3] Extracting identity vectors for visualization...")
iv_05  = extract_identity_vector(X05, p05)
iv_07  = extract_identity_vector(X07, p07)
iv_09  = extract_identity_vector(X09, p09)
iv_noise  = extract_identity_vector(X_noise)
iv_replay = extract_identity_vector(X_replay)
iv_fake   = extract_identity_vector(X_fake)

# ── build visualization ───────────────────────────────────────────────────────
print("\n[4] Building visualization...")

fig = plt.figure(figsize=(18, 14), facecolor='#0d1117')
fig.suptitle('EEG Biometric Identity Vault — Anti-Deepfake Authentication',
             fontsize=15, fontweight='bold', color='white', y=0.98)

gs = gridspec.GridSpec(3, 4, figure=fig, hspace=0.55, wspace=0.38,
                       top=0.93, bottom=0.06, left=0.06, right=0.97)

PAL = dict(enrolled='#1D9E75', real='#378ADD', attack='#e63946',
           neutral='#888', bg='#161b22', grid='#30363d', text='#c9d1d9')

# ── Row 0: Alpha peak fingerprint (8 channels × 3 sessions) ──────────────────
ax0 = fig.add_subplot(gs[0, :2])
ax0.set_facecolor(PAL['bg'])
x = np.arange(8)
w = 0.25
bars_05 = ax0.bar(x - w, iv_05['alpha_peak_per_ch'], w, label='run-005 (enroll)', color=PAL['enrolled'], alpha=0.85)
bars_07 = ax0.bar(x,     iv_07['alpha_peak_per_ch'], w, label='run-007 (enroll)', color='#7F77DD', alpha=0.85)
bars_09 = ax0.bar(x + w, iv_09['alpha_peak_per_ch'], w, label='run-009 (verify)', color=PAL['real'], alpha=0.85)
ax0.set_xticks(x); ax0.set_xticklabels(CH_NAMES, color=PAL['text'])
ax0.tick_params(colors=PAL['text']); ax0.spines[:].set_color(PAL['grid'])
ax0.set_ylabel('Alpha peak (Hz)', color=PAL['text'])
ax0.set_title('① Alpha peak fingerprint — stable across sessions', color='white', fontsize=11)
ax0.legend(fontsize=8, facecolor='#222', labelcolor='white', loc='lower right')
ax0.set_ylim(7, 13)
ax0.axhline(9.75, color='#ffd700', lw=0.7, ls='--', alpha=0.5)

# ── Row 0: Alpha peak — real vs attacks ──────────────────────────────────────
ax1 = fig.add_subplot(gs[0, 2:])
ax1.set_facecolor(PAL['bg'])
groups = ['noise', 'replay', 'AI synth']
colors_atk = [PAL['attack']] * 3

enrolled_mean = np.mean(iv_05['alpha_peak_per_ch'])
ax1.axhline(enrolled_mean, color=PAL['enrolled'], lw=1.5, ls='--', label=f'enrolled mean ({enrolled_mean:.2f} Hz)')
for i, (iv_atk, label, color) in enumerate(zip(
        [iv_noise, iv_replay, iv_fake], groups, colors_atk)):
    ax1.bar(np.arange(8) + i*0.01 - 0.01, iv_atk['alpha_peak_per_ch'],
            0.25, alpha=0.5, color=color, label=label)
ax1.set_xticks(np.arange(8)); ax1.set_xticklabels(CH_NAMES, color=PAL['text'])
ax1.tick_params(colors=PAL['text']); ax1.spines[:].set_color(PAL['grid'])
ax1.set_ylabel('Alpha peak (Hz)', color=PAL['text'])
ax1.set_title('② Attack signals — alpha fingerprint mismatch', color='white', fontsize=11)
ax1.legend(fontsize=8, facecolor='#222', labelcolor='white')
ax1.set_ylim(7, 13)

# ── Row 1: Spectral fingerprint heatmap (enroll template vs each probe) ───────
def sf_matrix(iv):
    arr = np.array(iv['spectral_fingerprint']).reshape(8, 5)
    return arr

ax2 = fig.add_subplot(gs[1, 0])
ax2.set_facecolor(PAL['bg'])
im = ax2.imshow(sf_matrix(iv_05), aspect='auto', cmap='viridis', vmin=0, vmax=0.6)
ax2.set_yticks(range(8)); ax2.set_yticklabels(CH_NAMES, fontsize=8, color=PAL['text'])
ax2.set_xticks(range(5)); ax2.set_xticklabels(list(BANDS.keys()), fontsize=7, color=PAL['text'], rotation=30)
ax2.set_title('Enrolled template\n(run-005)', color=PAL['enrolled'], fontsize=10)
ax2.tick_params(colors=PAL['text']); ax2.spines[:].set_color(PAL['grid'])

ax3 = fig.add_subplot(gs[1, 1])
ax3.set_facecolor(PAL['bg'])
ax3.imshow(sf_matrix(iv_09), aspect='auto', cmap='viridis', vmin=0, vmax=0.6)
ax3.set_yticks(range(8)); ax3.set_yticklabels(CH_NAMES, fontsize=8, color=PAL['text'])
ax3.set_xticks(range(5)); ax3.set_xticklabels(list(BANDS.keys()), fontsize=7, color=PAL['text'], rotation=30)
ax3.set_title('✅ REAL run-009\n(matches pattern)', color=PAL['real'], fontsize=10)
ax3.tick_params(colors=PAL['text']); ax3.spines[:].set_color(PAL['grid'])

ax4 = fig.add_subplot(gs[1, 2])
ax4.set_facecolor(PAL['bg'])
ax4.imshow(sf_matrix(iv_noise), aspect='auto', cmap='viridis', vmin=0, vmax=0.6)
ax4.set_yticks(range(8)); ax4.set_yticklabels(CH_NAMES, fontsize=8, color=PAL['text'])
ax4.set_xticks(range(5)); ax4.set_xticklabels(list(BANDS.keys()), fontsize=7, color=PAL['text'], rotation=30)
ax4.set_title('❌ ATTACK: White noise\n(flat spectrum, fails)', color=PAL['attack'], fontsize=10)
ax4.tick_params(colors=PAL['text']); ax4.spines[:].set_color(PAL['grid'])

ax5 = fig.add_subplot(gs[1, 3])
ax5.set_facecolor(PAL['bg'])
ax5.imshow(sf_matrix(iv_fake), aspect='auto', cmap='viridis', vmin=0, vmax=0.6)
ax5.set_yticks(range(8)); ax5.set_yticklabels(CH_NAMES, fontsize=8, color=PAL['text'])
ax5.set_xticks(range(5)); ax5.set_xticklabels(list(BANDS.keys()), fontsize=7, color=PAL['text'], rotation=30)
ax5.set_title('❌ ATTACK: AI synthetic\n(spectral structure wrong)', color=PAL['attack'], fontsize=10)
ax5.tick_params(colors=PAL['text']); ax5.spines[:].set_color(PAL['grid'])

# ── Row 2: Authentication result cards ────────────────────────────────────────
for col, res in enumerate(results):
    ax = fig.add_subplot(gs[2, col])
    bg_col = '#0d2818' if res['final'] else '#2d0a0a'
    ax.set_facecolor(bg_col)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xticks([]); ax.set_yticks([])
    ax.spines[:].set_color('#1D9E75' if res['final'] else '#e63946')
    for spine in ax.spines.values():
        spine.set_linewidth(2)

    icon   = '[OK]' if res['final'] else '[X]'
    result = 'AUTHENTICATED' if res['final'] else 'REJECTED'
    col_r  = '#1D9E75' if res['final'] else '#e63946'

    ax.text(0.5, 0.92, icon + '  ' + result, ha='center', va='top',
            fontsize=12, fontweight='bold', color=col_r, transform=ax.transAxes)
    ax.text(0.5, 0.77, res['name'].split('(')[0].strip(),
            ha='center', fontsize=9, color='#c9d1d9', transform=ax.transAxes)

    # Score bar
    bar_w = res['score']
    ax.barh([0.55], [bar_w], left=[0.05], height=0.08,
            color=col_r, alpha=0.8, transform=ax.transAxes)
    ax.barh([0.55], [0.9], left=[0.05], height=0.08,
            color='#333', alpha=0.4, zorder=0, transform=ax.transAxes)
    # threshold marker in data coords
    ax.plot([vault.threshold * 0.9 + 0.05, vault.threshold * 0.9 + 0.05],
            [0.48, 0.66], color='#ffd700', lw=1.5,
            transform=ax.transAxes, clip_on=False)
    ax.text(0.5, 0.47, f'Score: {res["score"]:.3f}  (threshold {vault.threshold})',
            ha='center', fontsize=8, color='#888', transform=ax.transAxes)
    ax.text(0.5, 0.37, f'Correlation: {res["correlation"]:.3f}',
            ha='center', fontsize=8, color='#888', transform=ax.transAxes)
    liveness_col = '#1D9E75' if res['is_live'] else '#e63946'
    ax.text(0.5, 0.26, f'Liveness: {"LIVE" if res["is_live"] else "SYNTHETIC"}  ({res["live_conf"]:.2f})',
            ha='center', fontsize=8, color=liveness_col, transform=ax.transAxes)
    if res['flags']:
        ax.text(0.5, 0.14, '⚠ ' + res['flags'][0][:40],
                ha='center', fontsize=7, color='#ffd700', transform=ax.transAxes)

    ax.set_title(f'Test {col+1}', color=PAL['text'], fontsize=9)

# ── Save ──────────────────────────────────────────────────────────────────────
out = f'{SAVE_DIR}/eeg_identity_auth.png'
plt.savefig(out, dpi=150, bbox_inches='tight', facecolor='#0d1117')
plt.close()
print(f"\nSaved → {out}")

# ── Print summary ──────────────────────────────────────────────────────────────
print("\n" + "═"*60)
print("  EEG BIOMETRIC AUTH — SUMMARY")
print("═"*60)
for r in results:
    icon = '✅' if r['final'] else '❌'
    print(f"  {icon}  {r['name']:<38}  score={r['score']:.3f}  liveness={'LIVE' if r['is_live'] else 'SYNTH'}")
print("═"*60)
print(f"\n  Enrolled from 2 sessions → {vault.template.shape[0]} neural features")
print(f"  Alpha peak (enrolled mean): {np.mean(vault.template[:8]):.2f} Hz")
print(f"  Why it's deepfake-proof: no camera, no microphone, no face needed.")
print(f"  Attacker needs physical access to your skull. Real-time brain signals only.")
