"""Frequency-domain utilities used to estimate the dominant pacing frequency."""

import numpy as np
from scipy.fft import fft, fftfreq
import matplotlib.pyplot as plt


def compute_signal_frequency(signal):
    """Estimate the dominant non-DC frequency of a sampled fluorescence signal.
    
    The mean is removed, a Hamming window is applied, and the positive-frequency
    FFT magnitude spectrum is searched for its maximum.
    
    Returns
    -------
    tuple
        Dominant frequency in hertz, positive frequency bins, and FFT magnitudes.
    """
    sampling_rate = 996.3

    # Remove the direct-current component.
    signal_detrended = signal - np.mean(signal)

    # Apply a Hamming window to reduce spectral leakage.
    n = len(signal)
    windowed = signal_detrended * np.hamming(n)

    # Compute the one-sided FFT magnitude spectrum.
    fft_vals = fft(windowed)
    fft_magnitudes = np.abs(fft_vals)[:n // 2]
    freqs = fftfreq(n, d=1 / sampling_rate)[:n // 2] # frequenze in Hz

    # Select the frequency with the largest magnitude.
    principal_index = np.argmax(fft_magnitudes)
    principal_frequency = freqs[principal_index]

    return principal_frequency, freqs, fft_magnitudes


def plot_fft(freqs, fft_magnitudes, principal_frequency):
    """Plot an FFT magnitude spectrum and mark the detected dominant frequency."""
    plt.figure(figsize=(10, 5))
    plt.plot(freqs, fft_magnitudes, color='blue', label='FFT Magnitudes')
    plt.axvline(principal_frequency, color='red', linestyle='--', label=f'Principal Frequency: {principal_frequency:.2f} Hz')
    plt.title('FFT of Signal')
    plt.xlabel('Frequency (Hz)')
    plt.ylabel('Magnitude')
    plt.legend()
    plt.grid()
    plt.show()


