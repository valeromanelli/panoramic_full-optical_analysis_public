
import numpy as np
import matplotlib.pyplot as plt
from PyQt6.QtCore import QThread, pyqtSignal
from scipy.ndimage import gaussian_filter
from scipy.signal import find_peaks
from scipy.stats import mode
from collections.abc import Iterable
from scipy.signal import correlate
from scipy.interpolate import interp1d


class MapParameterExtractionWorker(QThread):
    extracting_finished_signal = pyqtSignal(object, object, object, object)
    def __init__(self, parent=None):
        super().__init__(parent)
        self.parent = parent

    def run(self):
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


class APDRecalculationWorker(QThread):
    """APD-only re-extraction, with the same filtering/peaks/APD as the full run.

    No other map is recomputed, and no filtered 4-camera video stack is cached
    between runs (which would otherwise require substantial extra RAM).
    """
    apd_ready_signal = pyqtSignal(object, float)
    apd_error_signal = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.source_processed_data = None

    def configure(self, *, processed_data, masks, bin_factor,
                  h_threshold_value, phase, frame_rate, apd_percentage):
        if self.isRunning():
            raise RuntimeError('The APD worker is already running.')
        if processed_data is None or masks is None or len(processed_data) != 4 or len(masks) != 4:
            raise ValueError('Four processed stacks and four masks are required.')
        if not (0.0 < float(apd_percentage) <= 1.0):
            raise ValueError('APD repolarization must be between 0 and 100%.')
        self.source_processed_data = processed_data
        self._stacks = tuple(processed_data)
        self._masks = tuple(masks)
        self._bin_factor = int(bin_factor)
        self._h_threshold_value = h_threshold_value
        self._phase = phase
        self._frame_rate = float(frame_rate)
        self._apd_percentage = float(apd_percentage)

    def run(self):
        try:
            # Exactly the phase selection used by ExtractApaApdThread.run().
            h_threshold = self._h_threshold_value
            if is_list_like(h_threshold):
                if self._phase == 'pre stim':
                    h_threshold = h_threshold[0]
                elif self._phase == 'stim':
                    h_threshold = h_threshold[1]
                else:
                    h_threshold = h_threshold[2]

            filter_size_value = int(2 - 0.25 * self._bin_factor)
            apd_maps = []
            for stack, mask in zip(self._stacks, self._masks):
                smoothed = masked_gaussian_filter(
                    stack, mask, sigma_temporal=1,
                    sigma_spatial=filter_size_value)
                apd_maps.append(extract_apd_map_from_stack(
                    smoothed, h_threshold, self._frame_rate,
                    self._apd_percentage))
                # Release the filtered stack before working on the next camera.
                del smoothed
            self.apd_ready_signal.emit(apd_maps, self._apd_percentage)
        except Exception as exc:
            self.apd_error_signal.emit(str(exc))


def masked_gaussian_filter(stack, mask_2d, sigma_temporal, sigma_spatial):
    stack = np.asarray(stack, dtype=np.float32)
    mask_3d = mask_2d.astype(np.float32)[None, :, :]

    num = gaussian_filter(stack * mask_3d, sigma=(sigma_temporal, sigma_spatial, sigma_spatial), mode="nearest")
    den = gaussian_filter(mask_3d, sigma=(0.0, sigma_spatial, sigma_spatial), mode="nearest")

    y = num / (den + 1e-8)
    y[:, (den[0] <= 1e-8)] = 0
    y[:, mask_2d == 0] = 0

    return y


def is_list_like(x):
    return isinstance(x, Iterable) and not isinstance(x, (str, bytes))


def compute_local_maximum(signal, h_threshold_value):
    mean_value = np.mean(signal)
    max_value = np.max(signal)
    v_threshold_value = (max_value + mean_value) / 2

    peaks, _ = find_peaks(signal, height=v_threshold_value, distance=h_threshold_value)

    return peaks


def compute_local_maximum_plane(signal, h_threshold_value):
    mean_value = np.mean(signal)
    peaks, _ = find_peaks(signal, height=mean_value, distance=h_threshold_value)

    return peaks


def compute_single_ttp(signal, peaks, frame_rate):
    ttp_values = []
    for peak in peaks:
        threshold = signal[peak] - 0.93 * signal[peak]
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


def extract_apd_map_from_stack(stack, h_threshold_value, frame_rate, apd_percentage):
    """Calculate only APD while reproducing extract_maps_from_stack APD values.

    The original threshold, peak detector, missing-value convention and
    outlier filtering are all preserved. APA/TTP/activation stay untouched.
    """
    height, width = stack.shape[1], stack.shape[2]
    apd_maps = []
    for i in range(height):
        apd_row = []
        for j in range(width):
            pixel_signal = 1 - stack[:, i, j]
            if np.all(pixel_signal == 1):
                apd_row.append(0)
                continue
            peaks = compute_local_maximum(
                pixel_signal, h_threshold_value=h_threshold_value)
            if len(peaks) == 0:
                apd_row.append(0)
                continue
            apd_row.append(compute_single_apd(
                pixel_signal, peaks, apd_percentage, frame_rate))
        apd_maps.append(apd_row)
    apd_maps_no_out = remove_outlier_values(np.array(apd_maps))
    return apd_maps_no_out.astype(np.float32)


def extract_maps_from_stack(stack, h_threshold_value, frame_rate, apd_percentage):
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

    x = x.astype(float)

    p_low, p_high = np.nanpercentile(x, [low, high])

    mask = (x < p_low) | (x > p_high)
    x[mask] = np.nan

    return x


def compute_activation_times_planestack(stacks, reference_signal):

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

        if end_cross - start_cross < 6:  # perchè 6?
            continue

        activation_map = compute_activation_cross(reference_signal[start_cross:end_cross], stacks[start_cross:end_cross])
        #activation_map = remove_outliers_percentile(activation_map, low=2, high=99)
        activation_map -= np.nanmin(activation_map)
        act_map_dict[t] = activation_map

    return act_map_dict


def compute_activation_times(stacks, reference_signal):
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

        if end_cross - start_cross < 6: #perchè 6?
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
    stacked = []

    for pacing_time in activation_dict.keys():
        stacked.append(activation_dict[pacing_time])
    stacked = np.stack(stacked, axis=0)
    mean_stacked = np.nanmean(stacked, axis=0)

    return mean_stacked


def gaussian_nan_filter(T, sigma=1):

    mask_nan = np.isnan(T)

    T_filled = np.where(mask_nan, 0.0, T)
    valid_mask = (~mask_nan).astype(float)

    smooth_values = gaussian_filter(T_filled, sigma=sigma)
    smooth_weights = gaussian_filter(valid_mask, sigma=sigma)

    T_smooth = smooth_values / np.maximum(smooth_weights, 1e-8)

    # Mantiene NaN dove non c'erano dati validi
    T_smooth[smooth_weights < 1e-8] = np.nan

    return T_smooth


def gradient_diagonal_3x3(T, dx, dy, min_valid_neighbors=6):

    Ny, Nx = T.shape

    dTdx = np.full_like(T, np.nan, dtype=float)
    dTdy = np.full_like(T, np.nan, dtype=float)

    # Operatori Sobel normalizzati.
    # La normalizzazione /8 rende il gradiente corretto su una rampa lineare.
    Kx = np.array([
        [-1, 0, 1],
        [-2, 0, 2],
        [-1, 0, 1]
    ], dtype=float) / 8.0

    Ky = np.array([
        [ 1,  2,  1],
        [ 0,  0,  0],
        [ -1, -2, -1]
    ], dtype=float) / 8.0

    for iy in range(1, Ny - 1):
        for ix in range(1, Nx - 1):

            if np.isnan(T[iy, ix]):
                continue

            W = T[iy - 1:iy + 2, ix - 1:ix + 2]
            valid_mask = ~np.isnan(W)

            if np.sum(valid_mask) < min_valid_neighbors:
                continue

            # Applica i kernel solo sui pixel validi
            Kx_valid = Kx * valid_mask
            Ky_valid = Ky * valid_mask

            # Se la maschera elimina troppi coefficienti positivi/negativi,
            # il gradiente può diventare instabile
            if np.sum(np.abs(Kx_valid)) == 0 or np.sum(np.abs(Ky_valid)) == 0:
                continue

            W_filled = np.where(valid_mask, W, 0.0)

            dTdx[iy, ix] = np.sum(W_filled * Kx_valid) / dx
            dTdy[iy, ix] = np.sum(W_filled * Ky_valid) / dy

    return dTdx, dTdy


def compute_conduction_velocity_sobel(
    activation,
    dx_pixel,
    dy_pixel,
    sigma_smooth,
    step_reduced=2,
    min_valid_neighbors=6,
    min_grad_norm=1e-8):

    # 1. Sottocampionamento
    T = activation[::step_reduced, ::step_reduced]

    # 2. Smoothing opzionale con gestione dei NaN
    if sigma_smooth is not None:
        T = gaussian_nan_filter(T, sigma=sigma_smooth)

    # 3. Spaziatura effettiva dopo sottocampionamento
    dx_eff = dx_pixel * step_reduced
    dy_eff = dy_pixel * step_reduced

    # 4. Gradiente spaziale della activation map
    dTdx, dTdy = gradient_diagonal_3x3(
        T,
        dx=dx_eff,
        dy=dy_eff,
        min_valid_neighbors=min_valid_neighbors
    )

    # 5. Norma del gradiente
    grad_norm_sq = dTdx**2 + dTdy**2
    grad_norm = np.sqrt(grad_norm_sq)

    # Evita divisioni instabili
    invalid = (grad_norm < min_grad_norm) | np.isnan(grad_norm)

    # 6. Magnitudine della conduction velocity
    cv_mag = np.full_like(grad_norm, np.nan, dtype=float)
    cv_mag[~invalid] = 1.0 / grad_norm[~invalid]

    # 7. Componenti vettoriali della conduction velocity
    # Il segno meno indica la direzione di propagazione verso tempi di attivazione minori
    cv_x = np.full_like(grad_norm, np.nan, dtype=float)
    cv_y = np.full_like(grad_norm, np.nan, dtype=float)

    cv_x[~invalid] = -dTdx[~invalid] / grad_norm_sq[~invalid]
    cv_y[~invalid] = -dTdy[~invalid] / grad_norm_sq[~invalid]

    return cv_mag, cv_x, cv_y, dTdx, dTdy


if __name__ == "__main__":
    image = np.load('stack_image.npy')
    starting_frame = 4
    ending_frame = 1411
    apd_percentage = 0.5
    selected_frames = image[starting_frame:ending_frame, :, :]

    apa_values, apd_values = extract_apa_apd_from_image(selected_frames, apd_percentage)

    """plt.figure(figsize=(6, 6))
    plt.imshow(apa_values, cmap='viridis', origin='lower')  # Puoi cambiare 'viridis' con 'hot', 'plasma', etc.
    plt.colorbar(label='APA value')
    plt.title('APA Map')
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.tight_layout()
    plt.show()"""

    plt.figure(figsize=(6, 6))
    plt.imshow(apd_values, cmap='hot', origin='lower')  # Puoi cambiare 'viridis' con 'hot', 'plasma', etc.
    plt.colorbar(label='APD value')
    plt.title('APD Map')
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.tight_layout()
    plt.show()








# Legacy class names retained for compatibility with existing callers.
ExtractApaApdThread = MapParameterExtractionWorker
ExtractApdOnlyThread = APDRecalculationWorker
