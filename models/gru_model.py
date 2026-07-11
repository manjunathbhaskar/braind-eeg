"""
GRU-based EEG classifier for smooth, continuous control.

Architecture
------------
Input : CEEMDAN-cleaned EEG  (batch, n_channels, n_times)
        → transpose to        (batch, n_times, n_channels)   [GRU expects seq-first]
GRU   : bidirectional, stacked
Head  : linear → n_classes logits

The model accepts raw (cleaned) EEG windows so it can learn temporal patterns
across the full sequence — suited for continuous directional control rather than
discrete jump triggers.
"""

import torch
import torch.nn as nn


class EEGGRUModel(nn.Module):
    """
    Bidirectional stacked GRU for EEG sequence classification.

    Parameters
    ----------
    n_channels  : int   — EEG channels (input features at each timestep)
    n_classes   : int   — number of output classes
    hidden_size : int   — GRU hidden units per direction (default 128)
    n_layers    : int   — number of stacked GRU layers (default 2)
    dropout     : float — dropout between GRU layers (default 0.3)
    """

    def __init__(
        self,
        n_channels: int,
        n_classes: int,
        hidden_size: int = 128,
        n_layers: int = 2,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes

        # layer-norm on input channels
        self.input_norm = nn.LayerNorm(n_channels)

        self.gru = nn.GRU(
            input_size=n_channels,
            hidden_size=hidden_size,
            num_layers=n_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if n_layers > 1 else 0.0,
        )

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 2, hidden_size),   # *2 for bidirectional
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : (batch, n_channels, n_times)

        Returns
        -------
        logits : (batch, n_classes)
        """
        x = x.permute(0, 2, 1)          # (batch, n_times, n_channels)
        x = self.input_norm(x)
        out, _ = self.gru(x)             # (batch, n_times, hidden*2)
        # use the last timestep hidden state
        out = out[:, -1, :]              # (batch, hidden*2)
        return self.classifier(out)


# ──────────────────────────────────────────────────────────────────────────────
# Convenience wrapper that applies CEEMDAN before passing to the GRU
# ──────────────────────────────────────────────────────────────────────────────

class CEEMDANGRUWrapper(nn.Module):
    """
    Thin wrapper: denoise in numpy then classify with the GRU.

    CEEMDANDenoiser runs on CPU (numpy) — this wrapper keeps the torch
    forward() clean by accepting already-cleaned tensors OR raw numpy arrays
    at inference time via the .predict() helper.
    """

    def __init__(self, gru: EEGGRUModel, sfreq: float = 250.0, **ceemdan_kwargs):
        super().__init__()
        from preprocessing.ceemdan import CEEMDANDenoiser
        self.denoiser = CEEMDANDenoiser(sfreq=sfreq, **ceemdan_kwargs)
        self.gru = gru

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x is expected to be already denoised (torch.Tensor)."""
        return self.gru(x)

    @torch.no_grad()
    def predict(self, X_np, device="cpu"):
        """
        Full inference from raw numpy EEG.

        Parameters
        ----------
        X_np : np.ndarray (n_samples, n_channels, n_times)

        Returns
        -------
        np.ndarray : (n_samples,) predicted class indices
        """
        import numpy as np
        X_clean = self.denoiser.transform(X_np)
        x = torch.tensor(X_clean, dtype=torch.float32).to(device)
        logits = self.gru(x)
        return logits.argmax(dim=-1).cpu().numpy()
