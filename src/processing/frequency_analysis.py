import numpy as np
from scipy.fft import fft, fftfreq
import matplotlib.pyplot as plt


def compute_signal_frequency(signal):
    sampling_rate = 996.3

    # Rimuovo la componente continua
    signal_detrended = signal - np.mean(signal)

    # Applico la finestra di Hamming
    n = len(signal)
    windowed = signal_detrended * np.hamming(n)

    # calcolo la FFT
    fft_vals = fft(windowed)
    fft_magnitudes = np.abs(fft_vals)[:n // 2]
    freqs = fftfreq(n, d=1 / sampling_rate)[:n // 2] # frequenze in Hz

    # Determino la frequenza del segnale
    principal_index = np.argmax(fft_magnitudes)
    principal_frequency = freqs[principal_index]

    return principal_frequency, freqs, fft_magnitudes


def plot_fft(freqs, fft_magnitudes, principal_frequency):
    plt.figure(figsize=(10, 5))
    plt.plot(freqs, fft_magnitudes, color='blue', label='FFT Magnitudes')
    plt.axvline(principal_frequency, color='red', linestyle='--', label=f'Principal Frequency: {principal_frequency:.2f} Hz')
    plt.title('FFT of Signal')
    plt.xlabel('Frequency (Hz)')
    plt.ylabel('Magnitude')
    plt.legend()
    plt.grid()
    plt.show()


if __name__ == "__main__":
    path_signal1 = "C:/Users/User/Desktop/Dati Lorenzo/segnale1_CTRL_HO_1.csv"
    path_signal2 = "C:/Users/User/Desktop/Dati Lorenzo/segnale2_CTRL_HO_1.csv"

    value1 = np.loadtxt(path_signal1, delimiter=',')
    t1 = value1[:, 0]
    signal1 = value1[:, 1]

    value2 = np.loadtxt(path_signal2, delimiter=',')
    t2 = value2[:, 0]
    signal2 = value2[:, 1]

    frequency1, freqs1, magnitudes1 = compute_signal_frequency(signal1)
    frequency2, freqs2, magnitudes2 = compute_signal_frequency(signal2)

    plot_fft(freqs1, magnitudes1, frequency1)
