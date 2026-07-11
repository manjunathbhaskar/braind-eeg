import numpy as np
from sklearn.discriminant_analysis import _cov
from mne.filter import filter_data
from scipy.signal import welch



def channel_covariance(X: np.ndarray) -> np.ndarray:
    """ Compute the covariance matrix over channels.

    Args:
        X (np.ndarray): Input data of shape (n_samples, n_channels, n_times).

    Returns:
        np.ndarray: Covariance matrix of shape (n_samples, n_channels, n_channels).
    """
    cov = [_cov(x.T, shrinkage='auto') for x in X]
    cov = np.array(cov)  # shape (n_samples, n_channels, n_channels)
    return cov


def power_spectra(X: np.ndarray, sfreq=250, f_max=40, chan_aggr='mean') -> np.ndarray:
    """ Compute the power spectra using Welch's method.

    Args:
        X (np.ndarray): Input data of shape (n_samples, n_channels, n_times).
        sfreq (int, optional): Sampling frequency in Hz. Defaults to 250.
        f_max (int, optional): Maximum frequency to consider. Defaults to 40.
        chan_aggr (str, optional): Channel aggregation method. Defaults to 'mean'.

    Returns:
        tuple: Tuple containing:
            - np.ndarray: PSD of shape (n_samples, n_frequencies) or (n_samples, n_channels, n_frequencies).
            - np.ndarray: Frequencies corresponding to the PSD.
    """
    psds = []
    freqs = None

    # compute frequency components for each time-series
    for sample in X:
        sample_psds = []
        for channel in sample:
            f, pxx = welch(channel, sfreq, nperseg=sfreq*2)
            if freqs is None:
                freqs = f[f <= f_max]
            sample_psds.append(pxx[f <= f_max])
        psds.append(sample_psds)
    psds = np.array(psds)  # shape (n_samples, n_channels, n_frequencies)

    if chan_aggr == 'mean':
        psds = np.mean(psds, axis=1)  # shape (n_samples, n_frequencies)
    elif chan_aggr == 'median':
        psds = np.median(psds, axis=1)  # shape (n_samples, n_frequencies)
    elif chan_aggr == 'flatten':
        psds = psds.reshape(psds.shape[0], -1)  # shape (n_samples, n_channels * n_frequencies)

    return psds, freqs


def split_fbands(X: np.ndarray, fbands=[(4,8), (8,13), (13,30), (30,40)], sfreq=250) -> np.ndarray:
    """ Split signal into frequency bands.

    Args:
        X (np.ndarray): Input data of shape (n_samples, n_channels, n_times).
        fbands (list, optional): List of frequency bands. Defaults to [(4,8), (8,13), (13,30), (30,40)].

    Returns:
        np.ndarray: Array of shape (n_samples, n_bands, n_channels, n_frequencies) containing the filtered data.
    """
    
    X_bands = []
    for i in range(X.shape[0]):
        x_band = []
        for j in range(X.shape[1]):
            x_band.append(filter_data(X[i, j], sfreq=sfreq, l_freq=None, h_freq=None))
        X_bands.append(x_band)

    return np.array(X_bands)



# ──────────────────────────────────────────────────────────────────────────────
# Statistical features for CatBoost branch
# ──────────────────────────────────────────────────────────────────────────────

# EEG band definitions (Hz)
BANDS = {
    "delta": (1, 4),
    "theta": (4, 8),
    "alpha": (8, 13),
    "beta":  (13, 30),
    "gamma": (30, 45),
}


def band_power(X: np.ndarray, sfreq: float = 250.0) -> np.ndarray:
    """
    Compute absolute band power per channel per EEG band via Welch PSD.

    Args:
        X: (n_samples, n_channels, n_times)
        sfreq: sampling frequency in Hz

    Returns:
        np.ndarray: (n_samples, n_channels * n_bands)  — flattened
    """
    n_samples, n_channels, n_times = X.shape
    n_bands = len(BANDS)
    out = np.zeros((n_samples, n_channels, n_bands))

    nperseg = min(n_times, int(sfreq * 2))
    for i, sample in enumerate(X):
        for c, ch in enumerate(sample):
            f, pxx = welch(ch, fs=sfreq, nperseg=nperseg)
            for b, (lo, hi) in enumerate(BANDS.values()):
                mask = (f >= lo) & (f <= hi)
                _trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz")
                out[i, c, b] = _trapz(pxx[mask], f[mask]) if mask.any() else 0.0

    return out.reshape(n_samples, -1)


def hjorth_params(X: np.ndarray) -> np.ndarray:
    """
    Compute Hjorth activity, mobility, and complexity per channel.

    Args:
        X: (n_samples, n_channels, n_times)

    Returns:
        np.ndarray: (n_samples, n_channels * 3)
    """
    n_samples, n_channels, _ = X.shape
    out = np.zeros((n_samples, n_channels, 3))

    for i, sample in enumerate(X):
        for c, ch in enumerate(sample):
            d1 = np.diff(ch)
            d2 = np.diff(d1)
            activity   = np.var(ch)
            mob_x      = np.var(d1) / (activity + 1e-12)
            mob_d1     = np.var(d2) / (np.var(d1) + 1e-12)
            mobility   = np.sqrt(mob_x)
            complexity = np.sqrt(mob_d1) / (np.sqrt(mob_x) + 1e-12)
            out[i, c] = [activity, mobility, complexity]

    return out.reshape(n_samples, -1)


def zero_crossing_rate(X: np.ndarray) -> np.ndarray:
    """
    Number of zero crossings per channel, normalised by signal length.

    Args:
        X: (n_samples, n_channels, n_times)

    Returns:
        np.ndarray: (n_samples, n_channels)
    """
    signs = np.sign(X)
    crossings = np.diff(signs, axis=-1) != 0          # (n_samples, n_channels, n_times-1)
    return crossings.sum(axis=-1) / X.shape[-1]


def statistical_features(X: np.ndarray, sfreq: float = 250.0) -> np.ndarray:
    """
    Concatenate all statistical features for CatBoost input.

    Returns:
        np.ndarray: (n_samples, n_features)
            - band_power       : n_channels × 5 bands
            - hjorth_params    : n_channels × 3 params
            - zero_crossing    : n_channels
            - channel_cov triu : n_channels*(n_channels-1)/2
    """
    bp   = band_power(X, sfreq)                      # (n_samples, ch*5)
    hj   = hjorth_params(X)                          # (n_samples, ch*3)
    zcr  = zero_crossing_rate(X)                     # (n_samples, ch)

    cov  = channel_covariance(X)                     # (n_samples, ch, ch)
    idx  = np.triu_indices(cov.shape[-1], k=1)
    cov_flat = cov[:, idx[0], idx[1]]               # (n_samples, ch*(ch-1)/2)

    return np.concatenate([bp, hj, zcr, cov_flat], axis=1)

