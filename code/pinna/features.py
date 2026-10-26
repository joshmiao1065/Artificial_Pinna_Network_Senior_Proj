"""Input features: the frequency-differenced Welch spectrum, 2-20 kHz (191 numbers per window at the default FFT size).

1. STFT: Hann window of NFFT samples, hop NFFT / 2 (default 512 / 256: 10.7 ms frames, 94 Hz bins at 48 kHz).
2. Keep the bins from 2 to 20 kHz: below 2 kHz this pinna barely changes the spectrum with direction.
3. Average the power over all frames (Welch estimate) and take log10.
4. Subtract the mean over bins: removes the overall level, so loudness does not matter.
5. Difference neighbouring bins: removes smooth source slopes and keeps the pinna's peaks and notches.

A smaller FFT (256, 128) gives coarser bins (188, 375 Hz) but more frames in a short window, so a less noisy
average; `nfft` selects it. The window length itself is set by the caller (the length of the waves).
"""
import numpy as np
import torch

from .config import SR

NFFT, HOP = 512, 256
F_LO, F_HI = 2000.0, 20000.0


def band_mask(nfft=NFFT):
    """Boolean mask of the rFFT bins from F_LO to F_HI."""
    f = np.fft.rfftfreq(nfft, 1 / SR)
    return (f >= F_LO) & (f <= F_HI)


def freqs(nfft=NFFT):
    """Centre frequency of each kept bin (Hz)."""
    return np.fft.rfftfreq(nfft, 1 / SR)[band_mask(nfft)]


def n_features(nfft=NFFT):
    return int(band_mask(nfft).sum()) - 1


BAND = band_mask(NFFT)
FREQS = freqs(NFFT)
N_FEATURES = n_features(NFFT)  # 191

_cache = {}


def _consts(nfft, device):
    key = (nfft, str(device))
    if key not in _cache:
        _cache[key] = (torch.hann_window(nfft, device=device), torch.as_tensor(band_mask(nfft), device=device))
    return _cache[key]


def stft_power(w, nfft=NFFT):
    """|STFT|^2 of waves (B, n) in the 2-20 kHz band -> (B, bins, frames). Needs n > nfft / 2 (reflect padding)."""
    win, band = _consts(nfft, w.device)
    S = torch.stft(w, nfft, nfft // 2, nfft, win, center=True, pad_mode="reflect", return_complex=True)
    return S[:, band].abs() ** 2


def steps(w, nfft=NFFT):
    """The intermediate results of each step, for plots: dict of (B, ...) tensors."""
    P = stft_power(w, nfft)
    welch = torch.log10(P.mean(-1) + 1e-12)
    level_removed = welch - welch.mean(-1, keepdim=True)
    return {"power": P, "welch_db": 10 * welch, "level_removed_db": 10 * level_removed,
            "features": level_removed[:, 1:] - level_removed[:, :-1]}


def features(w, nfft=NFFT):
    """Waves (B, n) at 48 kHz -> features (B, n_features(nfft))."""
    wr = torch.log10(stft_power(w, nfft).mean(-1) + 1e-12)
    wr = wr - wr.mean(-1, keepdim=True)
    return wr[:, 1:] - wr[:, :-1]
