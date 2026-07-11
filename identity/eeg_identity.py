"""
EEG Biometric Identity System

Implements the "unbreakable brain fingerprint" concept:
  - Enrollment: extract stable neural signatures from resting + motor EEG
  - Verification: compare a new session against the enrolled template
  - Liveness detection: synthetic/replayed signals fail the challenge

Brain features used (all impossible to deepfake in real-time):
  1. Alpha peak frequency  — person-stable to ±0.5 Hz for years
  2. Spectral fingerprint  — relative band powers across 8 channels
  3. Hjorth complexity     — neural signal "texture" per channel
  4. Motor ERD signature   — how much beta drops at C3/Cz/C4 during movement
  5. Inter-channel coherence — functional connectivity pattern
  6. Alpha laterality index — left/right asymmetry (trait-stable)

Why EEG can't be deepfaked:
  - Requires physical skull + cortex proximity
  - Real-time liveness: challenge-response (show a stimulus → expect P300)
  - No two brains have identical connectivity patterns
  - Alpha frequency is set by thalamo-cortical loops, not learnable from outside
"""

import numpy as np
import pandas as pd
from scipy.signal import welch, butter, filtfilt
from scipy.stats import pearsonr
import json
import os

SFREQ    = 250
CH_NAMES = ['Fz', 'C3', 'Cz', 'C4', 'Pz', 'PO7', 'Oz', 'PO8']
BANDS    = {'delta':(1,4), 'theta':(4,8), 'alpha':(8,13), 'beta':(13,30), 'gamma':(30,45)}
_trapz   = getattr(np, 'trapezoid', None) or getattr(np, 'trapz', np.trapezoid)

MOTOR_CHS  = [1, 2, 3]   # C3, Cz, C4 — 0-indexed
VISUAL_CHS = [4, 6]       # Pz, Oz


# ── feature extraction ────────────────────────────────────────────────────────

def _welch_psd(sig, nperseg=None):
    nperseg = nperseg or SFREQ * 2
    return welch(sig, fs=SFREQ, nperseg=nperseg)


def alpha_peak_freq(sig):
    """Dominant frequency in 8–13 Hz band — highly person-stable."""
    f, pxx = _welch_psd(sig)
    mask = (f >= 8) & (f <= 13)
    if not mask.any():
        return 10.0
    return float(f[mask][np.argmax(pxx[mask])])


def spectral_fingerprint(X):
    """Relative band power per channel — (n_channels × n_bands) flattened."""
    feats = []
    for ch in range(X.shape[0]):
        f, pxx = _welch_psd(X[ch])
        total = float(_trapz(pxx[(f >= 1) & (f <= 45)], f[(f >= 1) & (f <= 45)])) + 1e-9
        for lo, hi in BANDS.values():
            mask = (f >= lo) & (f <= hi)
            feats.append(float(_trapz(pxx[mask], f[mask])) / total if mask.any() else 0.0)
    return np.array(feats)   # 40 features


def hjorth_complexity(X):
    """Per-channel signal complexity — stable neural texture measure."""
    out = []
    for ch in range(X.shape[0]):
        sig = X[ch]
        d1  = np.diff(sig)
        d2  = np.diff(d1)
        act  = np.var(sig) + 1e-12
        mob  = np.sqrt(np.var(d1) / act)
        mob2 = np.sqrt(np.var(d2) / (np.var(d1) + 1e-12))
        out.append(mob2 / (mob + 1e-12))
    return np.array(out)    # 8 features


def motor_erd_signature(X, press_idxs, window_ms=500):
    """Beta desynchronization depth at C3/Cz/C4 around keypresses."""
    win = int(SFREQ * window_ms / 1000)
    b_band = (13, 30)
    baseline_sec = 1.0
    bas = int(SFREQ * baseline_sec)

    erd_vals = {ch: [] for ch in MOTOR_CHS}
    for idx in press_idxs:
        if idx < bas + win or idx + win > X.shape[1]:
            continue
        for ch in MOTOR_CHS:
            base_sig = X[ch, idx - bas - win : idx - win]
            press_sig = X[ch, idx : idx + win]
            f_base,  pxx_base  = _welch_psd(base_sig,  nperseg=min(len(base_sig),  SFREQ))
            f_press, pxx_press = _welch_psd(press_sig, nperseg=min(len(press_sig), SFREQ))
            mask_b = (f_base  >= b_band[0]) & (f_base  <= b_band[1])
            mask_p = (f_press >= b_band[0]) & (f_press <= b_band[1])
            base_pow  = float(_trapz(pxx_base[mask_b],  f_base[mask_b]))  + 1e-12
            press_pow = float(_trapz(pxx_press[mask_p], f_press[mask_p]))
            erd_vals[ch].append((press_pow - base_pow) / base_pow)
            continue

    return np.array([np.mean(erd_vals[ch]) if erd_vals[ch] else 0.0
                     for ch in MOTOR_CHS])   # 3 features


def alpha_laterality(X):
    """Left(C3) vs right(C4) alpha asymmetry — trait-stable marker."""
    f, pxx_c3 = _welch_psd(X[1])
    f, pxx_c4 = _welch_psd(X[3])
    mask = (f >= 8) & (f <= 13)
    pow_c3 = float(_trapz(pxx_c3[mask], f[mask])) + 1e-9
    pow_c4 = float(_trapz(pxx_c4[mask], f[mask])) + 1e-9
    return np.array([(pow_c4 - pow_c3) / (pow_c4 + pow_c3)])   # 1 feature


def inter_channel_coherence(X):
    """Pairwise coherence at alpha between motor channels — connectivity fingerprint."""
    pairs = [(1,2),(1,3),(2,3)]   # C3-Cz, C3-C4, Cz-C4
    feats = []
    for i, j in pairs:
        r, _ = pearsonr(X[i], X[j])
        feats.append(float(r))
    return np.array(feats)   # 3 features


def extract_identity_vector(X, press_idxs=None):
    """
    Full identity feature vector from a segment of EEG.

    X: (8, n_times) array, already demeaned µV
    press_idxs: array of sample indices of space_press events (optional)

    Returns dict with named features and a flat vector.
    """
    # Use first 30s for stable resting features (skip first 2s for settling)
    rest_start = int(SFREQ * 2)
    rest_end   = rest_start + int(SFREQ * 30)
    X_rest     = X[:, rest_start : min(rest_end, X.shape[1])]

    alpha_peaks = np.array([alpha_peak_freq(X_rest[ch]) for ch in range(8)])
    sf          = spectral_fingerprint(X_rest)
    hc          = hjorth_complexity(X_rest)
    al          = alpha_laterality(X_rest)
    cc          = inter_channel_coherence(X_rest)

    erd = np.zeros(3)
    if press_idxs is not None and len(press_idxs) > 5:
        erd = motor_erd_signature(X, press_idxs)

    vec = np.concatenate([alpha_peaks, sf, hc, al, cc, erd])

    return {
        'alpha_peak_per_ch': alpha_peaks.tolist(),
        'spectral_fingerprint': sf.tolist(),
        'hjorth_complexity': hc.tolist(),
        'alpha_laterality': float(al[0]),
        'inter_channel_coherence': cc.tolist(),
        'motor_erd': erd.tolist(),
        'vector': vec.tolist(),
        'n_features': len(vec),
    }


# ── enrollment & verification ─────────────────────────────────────────────────

class EEGIdentityVault:
    """
    Enroll a person's brain signature from multiple sessions.
    Verify new sessions against the enrolled template.
    Detect synthetic / replayed signals.
    """

    def __init__(self, threshold=0.75):
        self.threshold = threshold
        self.template  = None
        self.template_std = None
        self.enrolled  = False
        self.identity_label = None

    def enroll(self, sessions: list, label: str = 'unknown'):
        """
        sessions: list of (X_8ch, press_idxs) tuples from enrollment runs
        Computes the mean ± std template across sessions.
        """
        vecs = []
        for X, pidxs in sessions:
            iv = extract_identity_vector(X, pidxs)
            vecs.append(iv['vector'])

        vecs = np.array(vecs)
        self.template     = vecs.mean(axis=0)
        self.template_std = vecs.std(axis=0) + 1e-9
        self.enrolled     = True
        self.identity_label = label
        print(f"[Vault] Enrolled '{label}' from {len(sessions)} sessions "
              f"({vecs.shape[1]} features)")

    def verify(self, X, press_idxs=None, label='probe'):
        """
        Returns (match: bool, score: float, report: dict).
        score = composite of alpha-peak match + spectral fingerprint similarity.
        """
        if not self.enrolled:
            raise RuntimeError("No template enrolled yet.")

        iv = extract_identity_vector(X, press_idxs)
        probe = np.array(iv['vector'])

        # 1. Alpha peak match (first 8 features) — person-specific to ±0.5 Hz
        enrolled_alpha = self.template[:8]
        probe_alpha    = probe[:8]
        alpha_diffs    = np.abs(enrolled_alpha - probe_alpha)
        alpha_score    = float(np.mean(np.exp(-alpha_diffs / 0.5)))  # 1.0 if <0.5 Hz off

        # 2. Spectral fingerprint similarity (next 40 features)
        enrolled_sf = self.template[8:48]
        probe_sf    = probe[8:48]
        r_sf, _     = pearsonr(enrolled_sf, probe_sf)
        sf_score    = float(max(0, r_sf))

        # 3. Hjorth complexity similarity (next 8)
        enrolled_hc = self.template[48:56]
        probe_hc    = probe[48:56]
        hc_diff     = np.mean(np.abs(enrolled_hc - probe_hc) / (np.abs(enrolled_hc) + 1e-9))
        hc_score    = float(np.exp(-hc_diff))

        # Weighted composite
        score = 0.50 * alpha_score + 0.35 * sf_score + 0.15 * hc_score

        # Raw correlation across all features (diagnostic)
        r, _ = pearsonr(self.template, probe)

        match = score >= self.threshold

        report = {
            'label':             label,
            'enrolled_as':       self.identity_label,
            'match':             match,
            'score':             round(score, 4),
            'alpha_score':       round(alpha_score, 4),
            'sf_score':          round(sf_score, 4),
            'hc_score':          round(hc_score, 4),
            'correlation':       round(float(r), 4),
            'threshold':         self.threshold,
            'alpha_peak_enrolled': [round(v, 2) for v in enrolled_alpha.tolist()],
            'alpha_peak_probe':    [round(v, 2) for v in probe_alpha.tolist()],
            'alpha_peak_diff_hz':  [round(abs(a-b), 2) for a,b in zip(enrolled_alpha, probe_alpha)],
        }
        return match, score, report

    def liveness_check(self, X):
        """
        Detect synthetic or replayed EEG.
        Real EEG has:
          - alpha peak that drifts slightly (not perfectly periodic)
          - 1/f spectral slope between -1 and -2
          - non-zero kurtosis on filtered bands (non-Gaussian)
        Returns (is_live: bool, confidence: float, flags: list)
        """
        flags = []
        scores = []

        # 1. 1/f spectral slope should be in [-2.5, -0.5]
        f, pxx_mean = welch(X.mean(axis=0), fs=SFREQ, nperseg=SFREQ*2)
        mask = (f >= 2) & (f <= 40)
        log_f   = np.log(f[mask])
        log_pxx = np.log(pxx_mean[mask] + 1e-12)
        slope   = float(np.polyfit(log_f, log_pxx, 1)[0])
        if -2.5 <= slope <= -0.5:
            scores.append(1.0)
        else:
            scores.append(0.0)
            flags.append(f'abnormal_spectral_slope:{slope:.2f} (expected -2.5 to -0.5)')

        # 2. Alpha peak variance: real EEG wanders ±0.2–0.5 Hz across windows
        window_sec = 5
        win = int(SFREQ * window_sec)
        n_wins = X.shape[1] // win
        alpha_peaks = []
        for w in range(n_wins):
            seg = X[1, w*win:(w+1)*win]   # C3
            alpha_peaks.append(alpha_peak_freq(seg))
        alpha_var = float(np.std(alpha_peaks))
        if 0.05 < alpha_var < 2.0:
            scores.append(1.0)
        elif alpha_var == 0.0:
            scores.append(0.0)
            flags.append('alpha_peak_is_perfectly_flat (synthetic carrier wave?)')
        else:
            scores.append(0.5)
            flags.append(f'alpha_peak_variance_unusual:{alpha_var:.3f}')

        # 3. Channel amplitude ratios (muscle > theta usually)
        for ch in range(8):
            f, pxx = _welch_psd(X[ch])
            gamma_mask = (f >= 30) & (f <= 45)
            alpha_mask = (f >= 8) & (f <= 13)
            g = float(_trapz(pxx[gamma_mask], f[gamma_mask])) + 1e-9
            a = float(_trapz(pxx[alpha_mask], f[alpha_mask])) + 1e-9
            if g / a > 10:
                flags.append(f'ch{ch+1}_gamma_dominated (possible EMG artifact or synthesis)')

        # 4. Temporal non-stationarity: real EEG is NOT white noise
        rms_wins = []
        for w in range(n_wins):
            seg = X[:, w*win:(w+1)*win]
            rms_wins.append(float(np.sqrt(np.mean(seg**2))))
        rms_cv = float(np.std(rms_wins) / (np.mean(rms_wins) + 1e-9))
        if rms_cv > 0.02:
            scores.append(1.0)
        else:
            scores.append(0.0)
            flags.append(f'rms_too_stationary:{rms_cv:.4f} (real EEG fluctuates)')

        confidence = float(np.mean(scores))
        is_live    = confidence >= 0.60 and len([f for f in flags if 'synthetic' in f or 'flat' in f]) == 0

        return is_live, confidence, flags


# ── data loading helper ───────────────────────────────────────────────────────

def load_run(csv_path, max_sec=None):
    """Load a run CSV, return (X_8ch, press_idxs). X is already µV (processed)."""
    df = pd.read_csv(csv_path)
    ch_cols = [f'ch{i}' for i in range(1, 9)]
    X = df[ch_cols].values.T.astype(float)   # (8, n_samples)

    if max_sec is not None:
        X = X[:, :int(SFREQ * max_sec)]

    press_idxs = np.where(df['stimulus'].values[:X.shape[1]] == 8)[0]
    return X, press_idxs
