import numpy as np
import panoramic.analysis.map_parameters as extimpar
from scipy.signal import correlate
from scipy.interpolate import interp1d
import pyvista as pv
import pickle as pkl
from scipy.stats import mode
from collections.abc import Iterable
import os
import warnings
from collections import defaultdict


def mesh_with_values(mesh, dicts, pixel_intensities_tot, frames_number):
    vert_3d = list(mesh.points)
    rounded_vertices = [(x, y, round(z)) for x, y, z in vert_3d]
    values = []
    values_rounded = []

    for index, v3d in enumerate(vert_3d):
        rounded_v3d = rounded_vertices[index]
        weighted_sum = np.zeros(frames_number, dtype=np.float32)
        total_weight = 0.0

        for i, cam_dict in enumerate(dicts):
            if rounded_v3d in cam_dict:
                pixel_index = cam_dict[rounded_v3d]['pixel']
                pixel_dictionary_i = pixel_intensities_tot[i]
                pixel_values = np.array(pixel_dictionary_i[pixel_index], dtype=np.float32)

                if np.all(pixel_values[0:2] == 0):
                    weight = 0.0
                elif np.all(np.isnan(pixel_values[0:3])):
                    weight = 0.0
                    pixel_values = np.zeros(frames_number, dtype=np.float32)

                else:
                    weight = float(cam_dict[rounded_v3d]['weight'])
            else:
                pixel_values = np.zeros(frames_number, dtype=np.float32)
                weight = 0.0

            weighted_sum += weight * pixel_values
            total_weight += weight

        if total_weight > 0:
            vert_value = weighted_sum / total_weight
        else:
            vert_value = np.zeros(frames_number, dtype=np.float32)

        values.append(vert_value)

    values_rounded = [[round(v, 2) for v in sublist] for sublist in values]

    return values, values_rounded


def compute_activation_times_3d(values, reference_signal):
    values = np.array(values)
    T = values.shape[1]
    window = 40
    events = extimpar.compute_local_maximum(reference_signal, 70)

    if len(events) >= 2:
        frame_interval = np.mean(np.diff(events))
    elif len(events) == 1:
        frame_interval = T
    else:
        frame_interval = np.nan

    act = {}
    if not np.isfinite(frame_interval):
        return act
    for t in events:
        start_cross = int(max(0, t - window))
        end_cross = int(min(T, t + frame_interval - window))

        if end_cross - start_cross < 6: #perchè 6?
            continue

        dt = 1.0
        dt_fine = 0.1
        max_lag_ms = 40
        time = np.arange(len(reference_signal)) * dt
        time_fine = np.arange(time[0], time[-1], dt_fine)
        ref_interp = interp1d(time, reference_signal, kind="linear")(time_fine)
        max_lag_samples = int(max_lag_ms / dt_fine)

        activation_values = np.full(values.shape[0], np.nan)
        for i in range(values.shape[0]):
            signal = 1 - values[i, :]
            if not np.all(np.isfinite(signal)):
                continue
            signal_interp = interp1d(time, signal, kind="linear")(time_fine)
            corr = correlate(signal_interp, ref_interp, mode="full")
            lags = np.arange(-len(ref_interp) + 1, len(signal_interp)) * dt_fine
            center = len(corr) // 2

            corr_range = corr[center - max_lag_samples: center + max_lag_samples + 1]
            lags_range = lags[center - max_lag_samples: center + max_lag_samples + 1]

            best_lag = lags_range[np.argmax(corr_range)]
            activation_values[i] = best_lag

        valid = np.isfinite(activation_values)
        if not valid.any():
            act[t] = activation_values
            continue
        activation_values -= np.nanmin(np.round(activation_values[valid], decimals=1))
        # Keep the original outlier policy, but exclude unobserved vertices
        # from the sorted sequence used to identify large timing gaps.
        activation_values_sorted = np.sort(activation_values[valid])
        diffs = np.diff(activation_values_sorted)
        threshold_index_0 = np.where(diffs > 1.5)[0]
        if len(threshold_index_0):
            threshold = activation_values_sorted[threshold_index_0[0]]
            if threshold_index_0[0] > 10000:
                act_filt = np.where(activation_values > threshold, np.nan, activation_values)
            else:
                act_filt = np.where(activation_values < threshold, np.nan, activation_values)
        else:
            act_filt = activation_values.copy()

        act[t] = act_filt

    return act


def ap_video(values, mesh, n_frames, video_dir):
    values_array = np.array(values)

    for t in range(n_frames):
        val = values_array[:, t]
        mesh_frame = mesh.copy()
        mesh_frame.point_data["signal"] = val
        output_path =  os.path.join(video_dir, f"mesh_{t:04d}.vtk")
        mesh_frame.save(output_path)


def extract_maps_from_3d(stack_2d, h_threshold_value, frame_rate, apd_percentage):
    stack = np.array(stack_2d)
    n_signals, n_frames = stack.shape

    pacing_events = []
    ttp_map = []
    apa_map = []
    apd_map = []

    for i in range(n_signals):
        row = stack[i, :]

        # tutto NaN
        if np.all(np.isnan(row)):
            ttp_map.append(np.nan)
            apa_map.append(np.nan)
            apd_map.append(np.nan)
            continue

        pixel_signal = 1 - row

        # tutto 1
        if np.all(pixel_signal == 1):
            ttp_map.append(np.nan)
            apa_map.append(np.nan)
            apd_map.append(np.nan)
            continue

        peaks = extimpar.compute_local_maximum_plane(pixel_signal, h_threshold_value=h_threshold_value)
        if len(peaks) == 0:
            ttp_map.append(np.nan)
            apa_map.append(np.nan)
            apd_map.append(np.nan)
            continue

        pacing_events.append(peaks)

        ttp_map.append(extimpar.compute_single_ttp(pixel_signal, peaks, frame_rate))
        apa_map.append(extimpar.compute_single_apa(pixel_signal, peaks))
        apd_map.append(extimpar.compute_single_apd(pixel_signal, peaks, apd_percentage, frame_rate))

    # Moda dei pacing events tra tutte le righe
    if len(pacing_events) > 0:
        pacing_events_padded = extimpar.pad_sublists_with_zeros(pacing_events)
        pacing_events_arr = np.array(pacing_events_padded)
        pacing_events_final = mode(pacing_events_arr, axis=0).mode
    else:
        pacing_events_final = np.array([])

    ttp_map = np.array(ttp_map)
    apa_map = np.array(apa_map)
    apd_map = np.array(apd_map)

    # Rimozione outlier come prima
    ttp_no_out = extimpar.remove_outlier_values(ttp_map)
    apa_no_out = extimpar.remove_outlier_values(apa_map)
    apd_no_out = extimpar.remove_outlier_values(apd_map)

    ttp_final = np.round(ttp_no_out, 2).astype(np.float32)
    apa_final = np.round(apa_no_out, 2).astype(np.float32)
    apd_final = np.round(apd_no_out, 2).astype(np.float32)

    return ttp_final, apa_final, apd_final, pacing_events_final


def is_list_like(x):
    return isinstance(x, Iterable) and not isinstance(x, (str, bytes))


def get_h_threshold_value(h_threshold_value, phase):
    if is_list_like(h_threshold_value):
        if phase == "pre stim":
            h_threshold_value = h_threshold_value[0]
        elif phase == "stim":
            h_threshold_value = h_threshold_value[1]
        else:
            h_threshold_value = h_threshold_value[2]
    else:
        h_threshold_value = h_threshold_value

    return h_threshold_value


def vertex_adjacency(mesh):
    adjacency = defaultdict(set)

    faces = mesh.faces.reshape(-1, mesh.faces[0] + 1)

    for face in faces:
        verts = face[1:]
        nv = len(verts)

        for i in range(nv):
            for j in range(i + 1, nv):
                v1 = verts[i]
                v2 = verts[j]
                adjacency[v1].add(v2)
                adjacency[v2].add(v1)

    return adjacency


def mean_filter_vertex_values(adjacency, values): #one-ring mneighobors
    filtered = np.zeros_like(values)

    for v in range(len(values)):
        neigh = adjacency[v]  # neigh sta per neighbors
        group = [np.array(values[v])] + [np.array(values[n]) for n in neigh]  # (in questa riga più se stesso)
        filtered[v] = np.mean(group, axis=0)

    return filtered


def two_ring_neighbors(adjacency, v):
    one = adjacency[v]
    two = set()

    for n in one:
        two.update(adjacency[n])

    # rimuovi il vertice centrale e i vicini diretti
    two.discard(v)
    two -= one

    return two


def median_filter_vertex_values_two_ring(adjacency, values, *, ignore_nan=False):
    filtered = np.zeros_like(values)

    for v in range(len(values)):
        one = adjacency[v]
        two = two_ring_neighbors(adjacency, v)

        # unisci 1‑ring e 2‑ring
        neigh = list(one | two)

        # crea array 2D: (num_neighbors+1, T)
        group = np.array([values[v]] + [values[n] for n in neigh])

        if ignore_nan:
            # Invalid vertices cannot be treated as zero-valued fluorescence.
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', category=RuntimeWarning)
                filtered[v] = np.nanmedian(group, axis=0)
        else:
            filtered[v] = np.median(group, axis=0)

    return filtered


def median_filter_3d(mesh, *, ignore_nan=False): # two-ring
    adj = vertex_adjacency(mesh)
    values = mesh.point_data['values']
    invalid_samples = ~np.isfinite(values) if ignore_nan else None
    filtered_values = median_filter_vertex_values_two_ring(
        adj, values, ignore_nan=ignore_nan)
    if invalid_samples is not None:
        # Filtering must not invent a signal at a vertex/time with no observation.
        filtered_values[invalid_samples] = np.nan
    mesh.point_data['values'] = filtered_values

    return mesh


if __name__ == '__main__':
    # fai un round e un gaussian nel tempo con finestra buona e ritrova il codice del video
    base_path = '/Volumes/vale1TB/good_data/2025-07-29/Experiment 1/3drec'
    dicts_path = [os.path.join(base_path, 'dict1.pkl'), os.path.join(base_path,'dict2.pkl'), os.path.join(base_path, 'dict3.pkl'), os.path.join(base_path, 'dict4.pkl')]
    dicts_cams = []
    for path in dicts_path:
        with open(path, 'rb') as f:
            dicts_cams.append(pkl.load(f))

    mesh = pv.read(os.path.join(base_path, 'mesh.vtk'))
    vert_3d = list(mesh.points)

    with open(os.path.join(base_path, 'pixel_intensities_tot.pkl'), 'rb') as f:
        pixel_intensities_tot = pkl.load(f)

    ref_sig = np.load(os.path.join(base_path, 'proc_signal_im1.npy'))
    h_threshold_value = np.load(os.path.join(base_path, 'h_threshold_value.npy'))
    with open(os.path.join(base_path,"phase.txt", "r")) as f:
        phase = f.read()

    frames_num = len(ref_sig)
    fluorescence_values = mesh_with_values(mesh, dicts_cams, pixel_intensities_tot, frames_num)

    # se vuoi il video esegui questo
    video_path = os.path.join(base_path, "video_frames")
    os.makedirs(video_path, exist_ok=True)
    ap_video(fluorescence_values, mesh, frames_num, video_path)

    act_dict = compute_activation_times_3d(fluorescence_values, ref_sig)
    act_val = extimpar.compute_mean_activation(act_dict)

    if isinstance(h_threshold_value, np.ndarray):
        if h_threshold_value.ndim == 0:  # scalare numpy (0-dimensional array)
            h_threshold_value = float(h_threshold_value.item())
        elif h_threshold_value.size > 1:  # array multi-elemento
            if phase.strip() == "pre stim":
                h_threshold_value = float(h_threshold_value[0])
            elif phase.strip() == "stim":
                h_threshold_value = float(h_threshold_value[1])
            else:
                h_threshold_value = float(h_threshold_value[2])
        else:  # array con un singolo elemento
            h_threshold_value = float(h_threshold_value.item())
    # Se già è uno scalare Python, mantienilo così

    ttp_map, apa_map, apd_map, pacing_events = extract_maps_from_3d(fluorescence_values, h_threshold_value, frame_rate=996.3, apd_percentage=0.9)

    mesh.point_data['activation'] = act_val
    mesh.point_data['ttp'] = ttp_map
    mesh.point_data['apa'] = apa_map
    mesh.point_data['apd'] = apd_map

    mesh.save(os.path.join(base_path, 'mesh_with_maps.vtk'))
    print('hi')