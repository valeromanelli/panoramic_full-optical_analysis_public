"""Extraction of activation, TTP, APA, and APD maps from processed optical-mapping stacks."""

import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal
from scipy.ndimage import gaussian_filter
from scipy.signal import find_peaks
from scipy.stats import mode
from collections.abc import Iterable
from scipy.signal import correlate
from scipy.interpolate import interp1d


class ExtractApaApdThread(QThread):
    """Worker that computes 2D electrophysiological maps for all four camera views.
    
    The thread smooths each processed stack inside its mask, extracts TTP, APA,
    and APD maps, and estimates beat-wise activation delays from a common
    reference signal.
    """
    extracting_finished_signal = pyqtSignal(object, object, object, object)
    def __init__(self, parent=None):
        """Initialize the parameter-extraction worker with the main application as parent."""
        super().__init__(parent)
        self.parent = parent

    def run(self):
        """Compute the four-camera parameter maps and emit them to the GUI.
        
        The spatial Gaussian scale is adapted to the selected binning factor. A
        phase-specific peak-distance threshold is selected when separate values are
        available for pre-, during-, and post-stimulation data.
        """
        filter_size_value = int(2 - 0.25 * self.parent.s_bin_factor)

        stack1_smoothed = masked_gaussian_filter(self.parent.processed_data[0], self.parent.masks[0], sigma_temporal=1, sigma_spatial=filter_size_value)
        stack2_smoothed = masked_gaussian_filter(self.parent.processed_data[1], self.parent.masks[1], sigma_temporal=1, sigma_spatial=filter_size_value)
        stack3_smoothed = masked_gaussian_filter(self.parent.processed_data[2], self.parent.masks[2], sigma_temporal=1, sigma_spatial=filter_size_value)
        stack4_smoothed = masked_gaussian_filter(self.parent.processed_data[3], self.parent.masks[3], sigma_temporal=1, sigma_spatial=filter_size_value)

        if is_list_like(self.parent.h_threshold_value):
            if self.parent.phase == "pre stim":
                h_threshold_value = self.parent.h_threshold_value[0]
            elif self.parent.phase == "stim":
                h_threshold_value = self.parent.h_threshold_value[1]
            else:
                h_threshold_value = self.parent.h_threshold_value[2]
        else:
            h_threshold_value = self.parent.h_threshold_value

        ttp_im1, apa_im1, apd_im1, pe_im1 = extract_maps_from_stack(stack1_smoothed, h_threshold_value, self.parent.frame_rate, self.parent.apd_percentage)
        ttp_im2, apa_im2, apd_im2, pe_im2 = extract_maps_from_stack(stack2_smoothed, h_threshold_value, self.parent.frame_rate, self.parent.apd_percentage)
        ttp_im3, apa_im3, apd_im3, pe_im3 = extract_maps_from_stack(stack3_smoothed, h_threshold_value, self.parent.frame_rate, self.parent.apd_percentage)
        ttp_im4, apa_im4, apd_im4, pe_im4 = extract_maps_from_stack(stack4_smoothed, h_threshold_value, self.parent.frame_rate, self.parent.apd_percentage)

        ttp_imms = [ttp_im1, ttp_im2, ttp_im3, ttp_im4]
        apa_imms = [apa_im1, apa_im2, apa_im3, apa_im4]
        apd_imms = [apd_im1, apd_im2, apd_im3, apd_im4]

        stack1_smoothed_nan = np.where(self.parent.masks[0][None, :, :] == 1, stack1_smoothed, np.nan)
        stack2_smoothed_nan = np.where(self.parent.masks[1][None, :, :] == 1, stack2_smoothed, np.nan)
        stack3_smoothed_nan = np.where(self.parent.masks[2][None, :, :] == 1, stack3_smoothed, np.nan)
        stack4_smoothed_nan = np.where(self.parent.masks[3][None, :, :] == 1, stack4_smoothed, np.nan)

        stack_smoothed_nan = np.concatenate((stack1_smoothed_nan, stack2_smoothed_nan, stack3_smoothed_nan, stack4_smoothed_nan), axis=2)

        #act_map_imms = compute_activation_times(stack_smoothed_nan, self.parent.proc_signal_im1)
        act_map_imms = compute_activation_times(stack_smoothed_nan, self.parent.activation_ref_signal)

        self.extracting_finished_signal.emit(ttp_imms, apa_imms, apd_imms, act_map_imms)

        self.quit()


def masked_gaussian_filter(stack, mask_2d, sigma_temporal, sigma_spatial):
    """Apply spatiotemporal Gaussian smoothing without mixing foreground and background.
    
    The filtered signal is divided by a correspondingly filtered mask, which
    normalizes values close to the mask boundary. Pixels outside the mask remain
    zero.
    """
    stack = np.asarray(stack, dtype=np.float32)
    mask_3d = mask_2d.astype(np.float32)[None, :, :]

    num = gaussian_filter(stack * mask_3d, sigma=(sigma_temporal, sigma_spatial, sigma_spatial), mode="nearest")
    den = gaussian_filter(mask_3d, sigma=(0.0, sigma_spatial, sigma_spatial), mode="nearest")

    y = num / (den + 1e-8)
    y[:, (den[0] <= 1e-8)] = 0
    y[:, mask_2d == 0] = 0

    return y


def is_list_like(x):
    """Return ``True`` for iterable non-string objects."""
    return isinstance(x, Iterable) and not isinstance(x, (str, bytes))


def compute_local_maximum(signal, h_threshold_value):
    """Detect action-potential peaks using an adaptive height and minimum distance.
    
    The peak-height threshold is halfway between the signal mean and maximum;
    ``h_threshold_value`` controls the minimum spacing in frames.
    """
    mean_value = np.mean(signal)
    max_value = np.max(signal)
    v_threshold_value = (max_value + mean_value) / 2

    peaks, _ = find_peaks(signal, height=v_threshold_value, distance=h_threshold_value)

    return peaks


def compute_local_maximum_plane(signal, h_threshold_value):
    """Detect peaks in a planar or unwrapped signal using the signal mean as height threshold."""
    mean_value = np.mean(signal)
    peaks, _ = find_peaks(signal, height=mean_value, distance=h_threshold_value)

    return peaks


def compute_single_ttp(signal, peaks, frame_rate):
    """Compute mean time-to-peak from threshold crossing to detected peak.
    
    For each peak, the preceding sample below 10% of the peak amplitude is found.
    The mean frame delay is converted to milliseconds using ``frame_rate``.
    """
    ttp_values = []
    for peak in peaks:
        threshold = signal[peak] - 0.9 * signal[peak]
        for i in range(peak, 0, -1):
            if signal[i] < threshold:
                ttp_values.append(peak - i)
                break
    ttp_values = np.array(ttp_values)

    if len(ttp_values) > 1:
        ttp_value = np.mean(ttp_values)
    elif len(ttp_values) == 1:
        ttp_value = ttp_values[0]
    else:
        return 0

    return (ttp_value / frame_rate) * 1000


def compute_single_apa(signal, peaks):
    """Return the mean signal amplitude at the detected action-potential peaks."""
    apa_values = []
    for peak in peaks:
        apa_values.append(signal[peak])
    apa_values = np.array(apa_values)

    if len(peaks) > 1:
        apa_value = np.mean(apa_values)
    elif len(peaks) == 1:
        apa_value = apa_values[0]
    else:
        return 0

    return apa_value


def compute_single_apd(signal, peaks, apd_percentage, frame_rate):
    """Compute mean action-potential duration at the requested repolarization level.
    
    For each peak, the first subsequent sample below the percentage-derived
    threshold is found and the delay is converted from frames to milliseconds.
    """
    apd_values = []
    for peak in peaks:
        threshold = signal[peak] - apd_percentage * signal[peak]
        for i in range(peak, len(signal)):
            if signal[i] < threshold:
                apd_values.append(i - peak)
                break
    apd_values = np.array(apd_values)

    if len(apd_values) > 1:
        apd_value = np.mean(apd_values)
    elif len(apd_values) == 1:
        apd_value = apd_values[0]
    else:
        return 0

    return (apd_value / frame_rate) * 1000


def pad_sublists_with_zeros(liste):
    """Right-pad one-dimensional sequences with zeros to the maximum sequence length."""
    max_len = max(len(subl) for subl in liste)

    padded = []
    for lista in liste:
        if len(lista) < max_len:
            padding = np.zeros((max_len - len(lista)))
            lista_padded = np.hstack((lista, padding))
        else:
            lista_padded = lista
        padded.append(lista_padded)

    return padded


def remove_outlier_values(img):
    """Replace extreme non-zero values in a parameter map with the valid-value mean.
    
    Values more than ten standard deviations above the mean are treated as
    outliers. Zero-valued background pixels are excluded from the statistics.
    """
    non_zero_values = img[img != 0]

    mean = np.mean(non_zero_values)
    std = np.std(non_zero_values)

    threshold = 10
    outlier_mask = (img != 0) & (img > mean + threshold * std)
    outlier_coords = np.argwhere(outlier_mask)

    img_cleaned = img.copy()

    if outlier_coords.shape[1] == 1:
        for y in outlier_coords:
            img_cleaned[y] = mean
    else:
        for y, x in outlier_coords:
            img_cleaned[y, x] = mean
    return img_cleaned


def extract_maps_from_stack(stack, h_threshold_value, frame_rate, apd_percentage):
    """Compute TTP, APA, APD, and representative pacing events for a 3D camera stack.
    
    Each pixel signal is inverted, peak-detected, and summarized across beats.
    Pixels without a usable signal remain zero. Event locations are aggregated by
    mode across the image.
    """
    height, width = stack.shape[1], stack.shape[2]

    pacing_events = []
    ttp_maps = []
    apa_maps = []
    apd_maps = []
    for i in range(height):
        pacing_events_row = []
        ttp_row = []
        apa_row = []
        apd_row = []

        for j in range(width):
            pixel_signal = 1 - stack[:, i, j]

            if np.all(pixel_signal == 1):
                ttp_row.append(0)
                apa_row.append(0)
                apd_row.append(0)
                continue

            peaks = compute_local_maximum(pixel_signal, h_threshold_value=h_threshold_value)
            if len(peaks) == 0:
                ttp_row.append(0)
                apa_row.append(0)
                apd_row.append(0)
                continue
            pacing_events_row.append(peaks)

            ttp_value = compute_single_ttp(pixel_signal, peaks, frame_rate)
            apa_value = compute_single_apa(pixel_signal, peaks)
            apd_value = compute_single_apd(pixel_signal, peaks, apd_percentage, frame_rate)
            ttp_row.append(ttp_value)
            apa_row.append(apa_value)
            apd_row.append(apd_value)

        if len(pacing_events_row) > 0:
            pacing_events_row_padded = pad_sublists_with_zeros(pacing_events_row)

            pacing_events_row = np.array(pacing_events_row_padded)
            moda = mode(pacing_events_row, axis=0)
            pacing_events.append(moda.mode)

        ttp_maps.append(ttp_row)
        apa_maps.append(apa_row)
        apd_maps.append(apd_row)

    pacing_events_padded = pad_sublists_with_zeros(pacing_events)
    pacing_events = np.array(pacing_events_padded)
    moda = mode(pacing_events, axis=0)
    pacing_events_final = moda.mode

    ttp_maps = np.array(ttp_maps)
    apa_maps = np.array(apa_maps)
    apd_maps = np.array(apd_maps)

    ttp_maps_no_out = remove_outlier_values(ttp_maps)
    apa_maps_no_out = remove_outlier_values(apa_maps)
    apd_maps_no_out = remove_outlier_values(apd_maps)

    return ttp_maps_no_out.astype(np.float32), apa_maps_no_out.astype(np.float32), apd_maps_no_out.astype(np.float32), pacing_events_final


def extract_maps_from_stack_plane(stack, h_threshold_value, frame_rate, apd_percentage):
    """Compute electrophysiological maps for an unwrapped stack containing NaN background.
    
    The calculation mirrors ``extract_maps_from_stack`` but preserves fully NaN
    pixels as invalid rather than treating them as zero-valued background.
    """
    height, width = stack.shape[1], stack.shape[2]

    pacing_events = []
    ttp_maps = []
    apa_maps = []
    apd_maps = []
    for i in range(height):
        pacing_events_row = []
        ttp_row = []
        apa_row = []
        apd_row = []

        for j in range(width):

            if np.all(np.isnan(stack[:, i, j])):
                ttp_row.append(np.nan)
                apa_row.append(np.nan)
                apd_row.append(np.nan)
                continue

            else:
                pixel_signal = 1 - stack[:, i, j]

                if np.all(pixel_signal == 1):
                    ttp_row.append(0)
                    apa_row.append(0)
                    apd_row.append(0)
                    continue

            peaks = compute_local_maximum_plane(pixel_signal, h_threshold_value=h_threshold_value)
            if len(peaks) == 0:
                ttp_row.append(0)
                apa_row.append(0)
                apd_row.append(0)
                continue
            pacing_events_row.append(peaks)

            ttp_value = compute_single_ttp(pixel_signal, peaks, frame_rate)
            apa_value = compute_single_apa(pixel_signal, peaks)
            apd_value = compute_single_apd(pixel_signal, peaks, apd_percentage, frame_rate)
            ttp_row.append(ttp_value)
            apa_row.append(apa_value)
            apd_row.append(apd_value)

        if len(pacing_events_row) > 0:
            pacing_events_row_padded = pad_sublists_with_zeros(pacing_events_row)

            pacing_events_row = np.array(pacing_events_row_padded)
            moda = mode(pacing_events_row, axis=0)
            pacing_events.append(moda.mode)

        ttp_maps.append(ttp_row)
        apa_maps.append(apa_row)
        apd_maps.append(apd_row)

    pacing_events_padded = pad_sublists_with_zeros(pacing_events)
    pacing_events = np.array(pacing_events_padded)
    moda = mode(pacing_events, axis=0)
    pacing_events_final = moda.mode

    ttp_maps = np.array(ttp_maps)
    apa_maps = np.array(apa_maps)
    apd_maps = np.array(apd_maps)

    ttp_maps_no_out = remove_outlier_values(ttp_maps)
    apa_maps_no_out = remove_outlier_values(apa_maps)
    apd_maps_no_out = remove_outlier_values(apd_maps)

    return ttp_maps_no_out.astype(np.float32), apa_maps_no_out.astype(np.float32), apd_maps_no_out.astype(np.float32), pacing_events_final


def remove_outliers_percentile(x, low=1, high=99):

    """Replace values outside a configurable percentile interval with ``NaN``."""
    x = x.astype(float)

    p_low, p_high = np.nanpercentile(x, [low, high])

    mask = (x < p_low) | (x > p_high)
    x[mask] = np.nan

    return x


def compute_activation_times_planestack(stacks, reference_signal):

    """Estimate beat-wise activation-delay maps for an unwrapped planar stack.
    
    Activation is computed by cross-correlation within a beat-centred temporal
    window and shifted so the earliest valid pixel has delay zero.
    """
    T = stacks.shape[0]
    window = 60
    pacing_events1 = compute_local_maximum(reference_signal, 70)
    events = pacing_events1[pacing_events1 > 0]

    if len(events) >= 2:
        frame_interval = np.mean(np.diff(events))
    elif len(events) == 1:
        frame_interval = T
    else:
        frame_interval = np.nan

    act_map_dict = {}
    for t in pacing_events1:
        start_cross = int(max(0, t - window))
        end_cross = int(min(T, t + frame_interval - window))

        if end_cross - start_cross < 6:  # Require enough samples for stable interpolation.
            continue

        activation_map = compute_activation_cross(reference_signal[start_cross:end_cross], stacks[start_cross:end_cross])
        #activation_map = remove_outliers_percentile(activation_map, low=2, high=99)
        activation_map -= np.nanmin(activation_map)
        act_map_dict[t] = activation_map

    return act_map_dict


def compute_activation_times(stacks, reference_signal):
    """Estimate beat-wise activation delays for the concatenated four-camera image plane.
    
    Each activation map is divided into four equal-width camera regions and
    returned as four dictionaries indexed by the detected beat frame.
    """
    T = stacks.shape[0]
    dim = stacks.shape[1]
    window = 30
    events = compute_local_maximum(reference_signal, 70)

    if len(events) >= 2:
        frame_interval = np.mean(np.diff(events))
    elif len(events) == 1:
        frame_interval = T
    else:
        frame_interval = np.nan

    act_1 = {}
    act_2 = {}
    act_3 = {}
    act_4 = {}

    for t in events:
        start_cross = int(max(0, t - window))
        end_cross = int(min(T, t + frame_interval - window))

        if end_cross - start_cross < 6:  # Require enough samples for stable interpolation.
            continue

        activation_map = compute_activation_cross(reference_signal[start_cross:end_cross], stacks[start_cross:end_cross])
        # act_map_filt = remove_outliers_percentile(activation_map, low=1, high=99)
        act_map_filt = activation_map.copy()
        act_map_filt -= np.nanmin(act_map_filt)
        """# SCRIVERE ACT MAP FILT COME QUELLA IN 3D!!!!
        activation_values = np.array(activation_map)
        activation_rounded = np.round(activation_values, decimals=1)
        activation_values -= np.nanmin(activation_rounded)

        activation_values_sorted = np.sort(activation_values)
        diffs = np.diff(activation_values_sorted)
        threshold_index = np.where(diffs > 1.5)
        threshold_index_0 = threshold_index[0]
        threshold = activation_values_sorted[threshold_index_0]

        if len(threshold > 0):
            if threshold_index_0[0] > 10000:  # atenzione che ho cambiato
                act_map_filt = np.where(activation_values > threshold[0], np.nan, activation_values)
            else:
                act_map_filt = np.where(activation_values < threshold[0], np.nan, activation_values)
        else:
            act_map_filt = activation_values.copy()"""

        act_1[t] = np.round((act_map_filt[:, 0:dim]), 1)
        act_2[t] = np.round((act_map_filt[:, dim:2*dim]), 1)
        act_3[t] = np.round((act_map_filt[:, 2*dim:3*dim]), 1)
        act_4[t] = np.round((act_map_filt[:, 3*dim:4*dim]), 1)

    act_times = [act_1, act_2, act_3, act_4]

    return act_times


def compute_activation_cross(ref, stack_4cam):

    """Estimate pixelwise delay relative to a reference signal by fine-grid cross-correlation.
    
    Signals are linearly interpolated at 0.1-frame spacing and searched within a
    limited lag interval. Invalid background pixels remain ``NaN``.
    """
    activation_4cam = np.full(stack_4cam[0].shape, np.nan)
    mask_valid = ~np.isnan(stack_4cam[0])
    coords = np.argwhere(mask_valid)
    #dim = stack_4cam.shape[1]
    dt = 1.0
    dt_fine = 0.1
    max_lag_ms = 30 #
    ref_signal = ref
    t = np.arange(len(ref_signal)) * dt
    t_fine = np.arange(t[0], t[-1], dt_fine)
    ref_interp = interp1d(t, ref_signal, kind="linear")(t_fine)
    max_lag_samples = int(max_lag_ms / dt_fine)

    for y, x in coords:
        signal = 1 - stack_4cam[:, y, x]
        sig_interp = interp1d(t, signal, kind="linear")(t_fine)
        corr = correlate(sig_interp, ref_interp, mode="full")
        lags = np.arange(-len(ref_interp) + 1, len(sig_interp)) * dt_fine
        center = len(corr) // 2

        corr_range = corr[center - max_lag_samples : center + max_lag_samples + 1]
        lags_range = lags[center - max_lag_samples : center + max_lag_samples + 1]

        best_lag = lags_range[np.argmax(corr_range)]
        activation_4cam[y, x] = best_lag

    return activation_4cam


def compute_mean_activation(activation_dict):
    """Average all beat-specific activation maps while ignoring ``NaN`` values."""
    stacked = []

    for pacing_time in activation_dict.keys():
        stacked.append(activation_dict[pacing_time])
    stacked = np.stack(stacked, axis=0)
    mean_stacked = np.nanmean(stacked, axis=0)

    return mean_stacked


