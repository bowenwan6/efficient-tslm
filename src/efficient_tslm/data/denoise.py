"""Wavelet soft-threshold denoising (Donoho, IEEE Trans. Inf. Theory 41(3), 1995).

Technique 2, arm B: each channel is denoised before it is cut into 60-sample patches.
The noise level is estimated from the finest detail coefficients (median absolute value /
0.6745) and the threshold defaults to the universal value sigma * sqrt(2 ln n).
"""

from __future__ import annotations

import numpy as np
import pywt


def denoise_1d(
    x: np.ndarray,
    wavelet: str = "db4",
    level: int | None = None,
    threshold_scale: float = 1.0,
) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[0]
    max_level = pywt.dwt_max_level(n, pywt.Wavelet(wavelet).dec_len)
    if max_level < 1:
        return x.copy()
    level = max_level if level is None else min(level, max_level)
    coeffs = pywt.wavedec(x, wavelet, mode="periodization", level=level)
    sigma = np.median(np.abs(coeffs[-1])) / 0.6745
    if sigma == 0:
        return x.copy()
    thr = threshold_scale * sigma * np.sqrt(2.0 * np.log(n))
    coeffs = [coeffs[0]] + [pywt.threshold(c, thr, mode="soft") for c in coeffs[1:]]
    return pywt.waverec(coeffs, wavelet, mode="periodization")[:n]


def wavelet_denoise(
    window: np.ndarray,
    wavelet: str = "db4",
    level: int | None = None,
    threshold_scale: float = 1.0,
    segment_len: int | None = None,
) -> np.ndarray:
    """Denoise a [time, channels] window channel by channel.

    ``segment_len`` handles stitched inputs (stages 3-4: ten 60-step cuts from different
    cycles): each segment is denoised on its own so no wavelet crosses a cut.
    """
    window = np.asarray(window)
    out = np.empty_like(window, dtype=np.float64)
    steps = window.shape[0]
    seg = segment_len or steps
    for start in range(0, steps, seg):
        stop = min(start + seg, steps)
        for c in range(window.shape[1]):
            out[start:stop, c] = denoise_1d(window[start:stop, c], wavelet, level, threshold_scale)
    return out.astype(window.dtype, copy=False)
