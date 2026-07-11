"""
CEEMDAN-based EEG denoiser.

Pipeline per window (n_samples, n_channels, n_times):
  1. Decompose each channel into IMFs via CEEMDAN
  2. Classify IMFs into early (high-freq artefact), middle (brain), late (low-freq artefact)
  3. Adaptive threshold early/late IMFs to suppress spikes
  4. Reconstruct: sum cleaned IMFs back to a single time-series

Boundary choice for early/late IMFs
-------------------------------------
We use the instantaneous mean frequency of each IMF estimated via the zero-crossing rate.
  - early IMFs  : mean_freq > high_cutoff_hz   (default 40 Hz — above gamma, muscle noise)
  - late  IMFs  : mean_freq < low_cutoff_hz    (default  1 Hz — below delta, slow drift)
  - middle IMFs : kept intact

This is data-adaptive and requires no hard IMF index thresholds.
"""

import numpy as np

try:
    from PyEMD import CEEMDAN as _CEEMDAN
    _HAS_CEEMDAN = True
except ImportError:
    _HAS_CEEMDAN = False


# ──────────────────────────────────────────────────────────────────────────────
# Fallback: pure-numpy EMD (no PyEMD dependency) — slower, fewer IMFs
# ──────────────────────────────────────────────────────────────────────────────

def _sift(signal, max_iter=100, tol=0.05):
    """One sifting iteration to extract a single IMF."""
    from scipy.interpolate import CubicSpline

    h = signal.copy()
    for _ in range(max_iter):
        # find local maxima / minima
        maxima = np.where((np.diff(np.sign(np.diff(h))) < 0))[0] + 1
        minima = np.where((np.diff(np.sign(np.diff(h))) > 0))[0] + 1

        if len(maxima) < 2 or len(minima) < 2:
            break

        t = np.arange(len(h))
        upper = CubicSpline(maxima, h[maxima])(t)
        lower = CubicSpline(minima, h[minima])(t)
        mean_env = (upper + lower) / 2.0

        prev = h.copy()
        h = h - mean_env

        # stoppage criterion: SD between iterations
        sd = np.sum((prev - h) ** 2) / (np.sum(prev ** 2) + 1e-12)
        if sd < tol:
            break

    return h


def _numpy_emd(signal, n_imfs=8):
    """Minimal EMD — does NOT add noise ensembles (no CEEMDAN)."""
    residue = signal.copy()
    imfs = []
    for _ in range(n_imfs):
        imf = _sift(residue)
        imfs.append(imf)
        residue = residue - imf
        if np.std(residue) < 1e-8:
            break
    imfs.append(residue)
    return np.array(imfs)


# ──────────────────────────────────────────────────────────────────────────────
# IMF frequency estimator (zero-crossing rate)
# ──────────────────────────────────────────────────────────────────────────────

def _imf_mean_freq(imf, sfreq):
    """Estimate dominant frequency of an IMF via zero-crossing rate."""
    zero_crossings = np.where(np.diff(np.sign(imf)))[0]
    if len(zero_crossings) < 2:
        return 0.0
    n_half_cycles = len(zero_crossings)
    duration = len(imf) / sfreq
    return (n_half_cycles / 2.0) / duration


# ──────────────────────────────────────────────────────────────────────────────
# Adaptive threshold (VisuShrink-style on the IMF)
# ──────────────────────────────────────────────────────────────────────────────

def _adaptive_threshold(imf, mode="soft"):
    """Apply adaptive threshold to suppress spikes inside a noisy IMF."""
    sigma = np.median(np.abs(imf)) / 0.6745          # robust noise estimate
    n = len(imf)
    threshold = sigma * np.sqrt(2 * np.log(n + 1))   # universal threshold

    if mode == "soft":
        return np.sign(imf) * np.maximum(np.abs(imf) - threshold, 0.0)
    else:  # hard
        out = imf.copy()
        out[np.abs(out) < threshold] = 0.0
        return out


# ──────────────────────────────────────────────────────────────────────────────
# Main class
# ──────────────────────────────────────────────────────────────────────────────

class CEEMDANDenoiser:
    """
    CEEMDAN-based artefact removal for EEG windows.

    Parameters
    ----------
    sfreq : float
        Sampling frequency in Hz (default 250).
    high_cutoff_hz : float
        IMFs whose mean freq exceeds this are treated as high-freq noise (default 40 Hz).
    low_cutoff_hz : float
        IMFs whose mean freq is below this are treated as low-freq drift (default 1 Hz).
    threshold_mode : str
        'soft' or 'hard' thresholding on noisy IMFs (default 'soft').
    n_imfs : int
        Number of IMFs requested from the decomposition (default 8).
    ensemble_size : int
        CEEMDAN ensemble size — only used when PyEMD is available (default 100).
    noise_std : float
        Std of added white noise for CEEMDAN (default 0.2 * signal std is applied
        inside PyEMD; this parameter is passed directly).
    """

    def __init__(
        self,
        sfreq: float = 250.0,
        high_cutoff_hz: float = 40.0,
        low_cutoff_hz: float = 1.0,
        threshold_mode: str = "soft",
        n_imfs: int = 8,
        ensemble_size: int = 100,
        noise_std: float = 0.2,
    ):
        self.sfreq = sfreq
        self.high_cutoff_hz = high_cutoff_hz
        self.low_cutoff_hz = low_cutoff_hz
        self.threshold_mode = threshold_mode
        self.n_imfs = n_imfs
        self.ensemble_size = ensemble_size
        self.noise_std = noise_std

        if _HAS_CEEMDAN:
            self._ceemdan = _CEEMDAN(
                trials=ensemble_size,
                noise_std=noise_std,
            )
        else:
            import warnings
            warnings.warn(
                "PyEMD not installed — falling back to a basic numpy EMD "
                "(no ensemble noise averaging). Install with: pip install EMD-signal",
                stacklevel=2,
            )
            self._ceemdan = None

    # ------------------------------------------------------------------
    def _decompose(self, signal: np.ndarray) -> np.ndarray:
        """Decompose 1-D signal into IMFs. Returns array (n_imfs, n_times)."""
        if self._ceemdan is not None:
            imfs = self._ceemdan.ceemdan(signal, max_imf=self.n_imfs)
        else:
            imfs = _numpy_emd(signal, n_imfs=self.n_imfs)
        return imfs  # (n_imfs, n_times)

    def _classify_imf(self, imf: np.ndarray) -> str:
        """Return 'early', 'middle', or 'late' for an IMF."""
        freq = _imf_mean_freq(imf, self.sfreq)
        if freq > self.high_cutoff_hz:
            return "early"
        if freq < self.low_cutoff_hz:
            return "late"
        return "middle"

    def _denoise_channel(self, signal: np.ndarray) -> np.ndarray:
        """Denoise a single 1-D channel signal."""
        imfs = self._decompose(signal)
        cleaned_imfs = []
        for imf in imfs:
            kind = self._classify_imf(imf)
            if kind == "middle":
                cleaned_imfs.append(imf)
            else:
                cleaned_imfs.append(_adaptive_threshold(imf, mode=self.threshold_mode))
        return np.sum(cleaned_imfs, axis=0)

    # ------------------------------------------------------------------
    # Public API — matches the FeatureExtractor transform shape convention
    # ------------------------------------------------------------------

    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Denoise a batch of EEG windows.

        Parameters
        ----------
        X : np.ndarray, shape (n_samples, n_channels, n_times)

        Returns
        -------
        X_clean : np.ndarray, shape (n_samples, n_channels, n_times)
        """
        n_samples, n_channels, n_times = X.shape
        X_clean = np.empty_like(X)
        for i in range(n_samples):
            for c in range(n_channels):
                X_clean[i, c] = self._denoise_channel(X[i, c])
        return X_clean

    def fit(self, X: np.ndarray):
        """No fitting required — returns self for sklearn compatibility."""
        return self

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.transform(X)

    # ------------------------------------------------------------------
    # Diagnostic helpers
    # ------------------------------------------------------------------

    def get_imfs(self, signal: np.ndarray):
        """
        Return IMFs and their frequency/category for a single channel signal.
        Useful for inspection / plotting.

        Returns
        -------
        imfs   : np.ndarray (n_imfs, n_times)
        freqs  : list[float]
        labels : list[str]  — 'early' | 'middle' | 'late'
        """
        imfs = self._decompose(signal)
        freqs = [_imf_mean_freq(imf, self.sfreq) for imf in imfs]
        labels = [self._classify_imf(imf) for imf in imfs]
        return imfs, freqs, labels
