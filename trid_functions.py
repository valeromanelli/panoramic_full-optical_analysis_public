"""Numerical operations for fusing camera signals and computing maps on reconstructed meshes."""

import numpy as np
import ftn_extract_image_parameters as extimpar
from scipy.signal import correlate
from scipy.interpolate import interp1d
from scipy.stats import mode
from collections.abc import Iterable
import os
from collections import defaultdict


def mesh_with_values(mesh, dicts, pixel_intensities_tot, frames_number):
    """Fuse temporal pixel signals from four cameras into one signal per mesh vertex.
    
    Camera contributions are combined using the visibility weights stored in the
    point-to-pixel dictionaries. Vertices without valid contributions receive a
    zero-valued temporal sequence.
    """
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
    """Estimate beat-wise activation delays for all mesh vertices by cross-correlation.
    
    Vertex signals are inverted, interpolated at 0.1-frame resolution, and aligned
    to the reference signal within a bounded lag range. A discontinuity-based
    heuristic removes one side of extreme delay outliers.
    """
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
    for t in events:
        start_cross = int(max(0, t - window))
        end_cross = int(min(T, t + frame_interval - window))

        if end_cross - start_cross < 6:  # Require enough samples for stable interpolation.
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
            signal_interp = interp1d(time, signal, kind="linear")(time_fine)
            corr = correlate(signal_interp, ref_interp, mode="full")
            lags = np.arange(-len(ref_interp) + 1, len(signal_interp)) * dt_fine
            center = len(corr) // 2

            corr_range = corr[center - max_lag_samples: center + max_lag_samples + 1]
            lags_range = lags[center - max_lag_samples: center + max_lag_samples + 1]

            best_lag = lags_range[np.argmax(corr_range)]
            activation_values[i] = best_lag

        activation_values = np.array(activation_values)
        activation_rounded = np.round(activation_values, decimals=1)
        activation_values -= np.nanmin(activation_rounded)
        # Detect a large gap in the sorted delays and use it as an outlier boundary.
        activation_values_sorted = np.sort(activation_values)
        diffs = np.diff(activation_values_sorted)
        threshold_index = np.where(diffs > 1.5)
        threshold_index_0 = threshold_index[0]
        threshold = activation_values_sorted[threshold_index_0]

        if threshold.size > 0:
            if threshold_index_0[0] > 10000:
                act_filt = np.where(activation_values > threshold[0], np.nan, activation_values)
            else:
                act_filt = np.where(activation_values < threshold[0], np.nan, activation_values)
        else:
            act_filt = activation_values.copy()

        act[t] = act_filt

    return act


def ap_video(values, mesh, n_frames, video_dir):
    """Save one VTK mesh per frame with the corresponding vertex signal values attached."""
    values_array = np.array(values)

    for t in range(n_frames):
        val = values_array[:, t]
        mesh_frame = mesh.copy()
        mesh_frame.point_data["signal"] = val
        output_path =  os.path.join(video_dir, f"mesh_{t:04d}.vtk")
        mesh_frame.save(output_path)


def extract_maps_from_3d(stack_2d, h_threshold_value, frame_rate, apd_percentage):
    """Compute TTP, APA, and APD for every temporal mesh-vertex signal.
    
    Rows containing only invalid or constant data remain ``NaN``. Detected pacing
    events are aggregated by mode and map outliers are removed before rounding.
    """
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
    """Return ``True`` for iterable non-string objects."""
    return isinstance(x, Iterable) and not isinstance(x, (str, bytes))


def get_h_threshold_value(h_threshold_value, phase):
    """Select the phase-specific peak-distance threshold when multiple values are supplied."""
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
    """Build an undirected vertex-neighbour mapping from the polygon faces of a mesh."""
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
    """Average every vertex sequence with the sequences of its one-ring neighbours."""
    filtered = np.zeros_like(values)

    for v in range(len(values)):
        neigh = adjacency[v]  # neigh sta per neighbors
        group = [np.array(values[v])] + [np.array(values[n]) for n in neigh]  # Include the central vertex.
        filtered[v] = np.mean(group, axis=0)

    return filtered


def two_ring_neighbors(adjacency, v):
    """Return vertices exactly two edges away from a specified mesh vertex."""
    one = adjacency[v]
    two = set()

    for n in one:
        two.update(adjacency[n])

    # Exclude the central vertex and direct neighbours from the second ring.
    two.discard(v)
    two -= one

    return two


def median_filter_vertex_values_two_ring(adjacency, values):
    """Median-filter each vertex sequence over itself and its one- and two-ring neighbours."""
    filtered = np.zeros_like(values)

    for v in range(len(values)):
        one = adjacency[v]
        two = two_ring_neighbors(adjacency, v)

        # Merge first- and second-ring neighbourhoods.
        neigh = list(one | two)

        # Shape: (number of neighbours + central vertex, time points).
        group = np.array([values[v]] + [values[n] for n in neigh])

        filtered[v] = np.median(group, axis=0)

    return filtered


def median_filter_3d(mesh): #two-ring
    """Apply the two-ring temporal median filter to the mesh ``values`` point-data array."""
    adj = vertex_adjacency(mesh)
    values = mesh.point_data['values']
    filtered_values = median_filter_vertex_values_two_ring(adj, values)
    mesh.point_data['values'] = filtered_values

    return mesh


