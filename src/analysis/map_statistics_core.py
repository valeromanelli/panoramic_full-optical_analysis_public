"""Numerical summaries of finite pixels inside an optional cardiac mask.

The display color limits never affect these calculations.
"""
from __future__ import annotations
import numpy as np

def summarize_map(values, *, mask=None, multiplier=1.0):
    """Return mean, median and population SD of valid 2D pixels, or None.

    In particular, 0 is valid for activation timing. Invalid/background pixels
    are excluded via the camera heart mask (when dimensions match), or by NaNs
    already present in the widget's export-ready ``value_map``. No image data
    are modified. ``multiplier`` converts activation frames to milliseconds.
    """
    if values is None:
        return None
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or values.size == 0:
        return None
    valid = np.isfinite(values)
    if mask is not None:
        mask = np.asarray(mask)
        if mask.shape == values.shape:
            valid &= mask.astype(bool)
    pixels = values[valid]
    if pixels.size == 0 or not np.isfinite(multiplier) or multiplier <= 0:
        return None
    pixels = pixels * float(multiplier)
    return tuple(float(x) for x in (
        np.mean(pixels), np.median(pixels), np.std(pixels, ddof=0)))

