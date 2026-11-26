import numpy as np
import cv2
from PyQt6.QtCore import QThread, pyqtSignal
import pyvista as pv
import matplotlib.pyplot as plt
import panoramic.analysis.map_parameters as extimpar
from collections.abc import Iterable
from scipy import ndimage
import panoramic.reconstruction.mesh_signal_maps as tridftn
import panoramic.reconstruction.calibrated_surface as calrec
from panoramic.analysis.activation_alignment import resolve_activation_maps, assert_common_activation_events
from panoramic.calibration.camera_geometry import MultiCameraCalibration


def is_list_like(x):
    return isinstance(x, Iterable) and not isinstance(x, (str, bytes))


def circular_kernel(radius):
    y, x = np.ogrid[-radius:radius+1, -radius:radius+1]
    return x**2 + y**2 <= radius**2


def processing_4plane(stack, mask, bin_factor, radius = 8):
    if bin_factor != 1:
        mask = mask / 255
        stack = ndimage.median_filter(stack, (3, 5, 5), mode="nearest")
        masked_data = stack * mask[np.newaxis]
    else:
        mask = mask / 255
        stack = ndimage.median_filter(stack, (3, 5, 5), mode="nearest")
        masked_data = stack * mask[np.newaxis]

    return masked_data

def get_edge_coordinates(img):
    # Taking a matrix of size 5 as the kernel
    kernel = np.ones((7, 7), np.uint8)

    # finding the edges
    img_eroded = cv2.erode(img, kernel, iterations=1)

    edges = img - img_eroded

    # Trova le coordinate dei pixel di bordo
    edge_coords = np.column_stack(np.where(edges == 255))

    # Sort the coordinates by y value
    sorted_edge_coords = edge_coords[np.argsort(edge_coords[:, 0])]

    # Convert coordinates to list of tuples (x, y)
    sorted_edge_coords = [(coord[1], coord[0]) for coord in sorted_edge_coords]

    grouped_coords = {}
    for x, y in sorted_edge_coords:
        if y not in grouped_coords:
            grouped_coords[y] = []
        grouped_coords[y].append(x)

    min_coords = [(y, min(x_coords)) for y, x_coords in grouped_coords.items()]
    max_coords = [(y, max(x_coords)) for y, x_coords in grouped_coords.items()]

    CAM = [min_coords, max_coords]

    return CAM


def match_lengths(a, b):
    len_a = len(a)
    len_b = len(b)

    if len_a == len_b:
        return a, b

    if len_a < len_b:
        a.extend(b[len_a:])  # Aggiungi da b solo gli elementi mancanti
    else:
        b.extend(a[len_b:])

    return a, b


def pad_edges_front(min_list, max_list, target_len):
    current_len = len(min_list)
    delta = target_len - current_len

    if delta <= 0:
        return min_list, max_list  # già della giusta lunghezza

    # Prendi il primo elemento esistente
    y_min, x_min = min_list[0]
    y_max, x_max = max_list[0]

    # Costruisci padding (da inserire all'inizio)
    min_padding = [(y_min - i, x_min + i) for i in range(delta, 0, -1)]
    max_padding = [(y_max - i, x_max - i) for i in range(delta, 0, -1)]

    # Aggiungi all’inizio
    min_padded = min_padding + min_list
    max_padded = max_padding + max_list

    return min_padded, max_padded


def ellipses_generation(min_i_z, max_i_z, min_ii_z, max_ii_z):
    # sono nel formato (x,y)
    point_1 = (min_i_z[1], min_ii_z[1])

    x_dim = max_i_z[1] - min_i_z[1]
    y_dim = max_ii_z[1] - min_ii_z[1]

    x_c = point_1[0] + x_dim / 2
    y_c = point_1[1] + y_dim / 2

    if x_dim > y_dim:  # semiasse maggiore lungo x
        # calcola ellisse passante per i 4 punti
        a = x_dim / 2
        b = y_dim / 2
        orientation = "x"
    else:  # semiasse maggiore lungo y o circonferenza
        a = y_dim / 2
        b = x_dim / 2
        orientation = "y"

    params = [x_c, y_c, a, b, orientation]

    return params


def generate_ellipses_points(ellipses_param):
    points_3d = []

    for z, (xc, yc, a, b, orientation) in enumerate(ellipses_param):
        num_punti = int(2 * np.pi * max(a, b))
        t = np.linspace(0, 2 * np.pi, num_punti, endpoint=True)

        if orientation == "x":
            x = xc + a * np.cos(t)
            y = yc + b * np.sin(t)
        else:  # orientation == "y"
            x = xc + b * np.cos(t)
            y = yc + a * np.sin(t)

        z_vals = np.full_like(x, z)

        points_3d.extend(zip(x, y, z_vals))

    return points_3d


def mesh_3D(points_3d):
    cloud = pv.PolyData(points_3d)  # lo considera come un mesh type che ha solo vertici
    surf = cloud.reconstruct_surface()
    surf = surf.clean()                 #.triangulate()
    surf = surf.fill_holes(hole_size=1000.0)
    surf = surf.compute_normals(auto_orient_normals=True, consistent_normals=True)
    surf = surf.subdivide(1, subfilter="linear")
    # surf_sm = surf.smooth(n_iter=30, relaxation_factor=0.01,boundary_smoothing=False)

    return surf


def stack_to_list(stack):
    frames_data = []

    for frame in stack:
        frame_rows = []

        for row in frame:
            frame_rows.append(row.tolist())

        frames_data.append(frame_rows)

    return frames_data


def create_pixel_value_dict(stack):

    pixel_value_dict = {}

    if stack.ndim == 3:
        frames_data = stack_to_list(stack)
        # Ottieni le dimensioni dell'immagine (da come è strutturato il contenuto dei frames)
        num_frames = len(frames_data)
        num_rows = len(frames_data[0])
        num_cols = len(frames_data[0][0])

        # Itera su ogni pixel
        for y in range(num_rows):
            for x in range(num_cols):
                pixel_values = []

                # Itera su ogni frame per ottenere il valore del pixel (y, x)
                for frame_idx in range(num_frames):
                    pixel_value = frames_data[frame_idx][y][x]
                    pixel_values.append(pixel_value)

                # Aggiungi al dizionario con chiave (y, x)
                pixel_value_dict[(y, x)] = pixel_values

    else: # caso stack 2D (1 frame)
        num_frames = 1
        num_rows = stack.shape[0]
        num_cols = stack.shape[1]

        for y in range(num_rows):
            for x in range(num_cols):
                pixel_value = stack[y][x]
                pixel_value_dict[(y, x)] = [pixel_value]  # lista con un solo elemento

    return pixel_value_dict, num_frames


def points_to_pixels(z_values, z_points, param_ellipses, img_dim):
    dict_3 = {}
    dict_4 = {}
    dict_1 = {}
    dict_2 = {}

    for i in range(len(z_values)):
        z = z_values[i]
        pt_defined_z = z_points[i]
        pt_defined_z = [tuple(val) for val in pt_defined_z]

        x_c = param_ellipses[z][0]
        y_c = param_ellipses[z][1]

        pt_CAM_3 = [pt for pt in pt_defined_z if pt[1] < y_c]  # con y < y_c
        pt_CAM_4 = [pt for pt in pt_defined_z if pt[0] > x_c]
        pt_CAM_1 = [pt for pt in pt_defined_z if pt[1] > y_c]
        pt_CAM_2 = [pt for pt in pt_defined_z if pt[0] < x_c]

        for p in pt_CAM_3:
            tan = (np.abs(p[0] - x_c) / (y_c - p[1]))
            if tan <= np.tan(np.radians(85)):  # Angolo <= 65°
                w = np.float32(1)
            else:  # Angolo > 70°
                w = np.float32(0)

            dict_3[p] = {'pixel': (img_dim - z, int(round(p[0]))), 'weight': w}

        for p in pt_CAM_4:
            tan = (np.abs(y_c - p[1]) / (p[0] - x_c))
            if tan <= np.tan(np.radians(85)):  # Angolo <= 45°
                w = np.float32(1)
            else:
                w = np.float32(0)

            dict_4[p] = {'pixel': (img_dim - z, int(round(p[1]))), 'weight': w}

        for p in pt_CAM_1:
            tan = (np.abs(p[0] - x_c) / (p[1] - y_c))
            if tan <= np.tan(np.radians(85)):  # Angolo <= 45°
                w = np.float32(1)
            else:
                w = np.float32(0)

            dict_1[p] = {'pixel': (img_dim - z, img_dim - int(round(p[0]))), 'weight': w}

        for p in pt_CAM_2:
            tan = (np.abs(p[1] - y_c) / (x_c - p[0]))
            if tan <= np.tan(np.radians(85)):  # Angolo <= 45°
                w = np.float32(1)
            else:
                w = np.float32(0)
            dict_2[p] = {'pixel': (img_dim - z, img_dim - int(round(p[1]))), 'weight': w}

    return dict_1, dict_2, dict_3, dict_4


def save_plot_ellipses(ellipses_param, img_dim):
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')

    for i, (h, k, a, b, orient) in enumerate(ellipses_param):

        theta = np.linspace(0, 2 * np.pi, 300)

        if orient == "x":
            x = h + a * np.cos(theta)
            y = k + b * np.sin(theta)
            z = np.full_like(theta, i)  # Altezza fissa per ogni ellisse
        elif orient == "y":
            x = h + b * np.cos(theta)
            y = k + a * np.sin(theta)
            z = np.full_like(theta, i)  # Altezza fissa per ogni ellisse
        else:  # orient =="none"
            continue

        ax.plot(x, y, z)
        ax.plot(x, y, z)

        # opzionale: limiti coerenti con immagine
        ax.set_xlim(0, img_dim)
        ax.set_ylim(0, img_dim)
        ax.set_zlabel("index")

        # salva la figura
        fig.savefig('ellissi in 3d', dpi=300, bbox_inches="tight")

        plt.close(fig)


class MeshReconstructionWorker(QThread):
    ready_mesh_signal = pyqtSignal(object, object)
    def __init__(self, parent=None):
        super().__init__(parent)
        self.parent = parent
        self.rotated_preview = None

    def run(self):
        self.rotated_preview = None
        if getattr(self.parent, 'cam_rig', None) is not None:
            try:
                native_masks = self.parent.reconstruction_masks
                cameras = self.parent.cam_rig.at_shapes([m.shape for m in native_masks])
                local_rig = MultiCameraCalibration(cameras)
                if getattr(self, 'reconstruction_mode', 4) == 8:
                    from panoramic.reconstruction.eight_view import reconstruct_eight
                    config = self.rotated_config
                    if not config:
                        raise ValueError('Rotated TIFF folder and direction not selected')
                    mesh, metadata, self.rotated_preview = reconstruct_eight(
                        self.parent.cam_rig, native_masks,
                        rotated_folder=config['folder'],
                        direction=config['direction'],
                        binning=self.parent.s_bin_factor)
                else:
                    mesh, metadata = calrec.reconstruct_ellipses(local_rig, native_masks)
                    metadata['silhouette_iou'] = calrec.projected_silhouette_iou(
                        mesh, cameras, native_masks)
                self.ready_mesh_signal.emit(mesh, metadata)
            except Exception as exc:
                self.ready_mesh_signal.emit(None, {'error': str(exc)})
            return
        # Geometry masks must NOT overwrite the 2D physiological masks.
        geometry_masks = self.parent.legacy_reconstruction_masks
        if geometry_masks is None or len(geometry_masks) != 4:
            self.ready_mesh_signal.emit(None, {'error': 'Missing legacy geometry masks'})
            return
        mask_dim = geometry_masks[0].shape[0]
        CAM_edges_3 = get_edge_coordinates(geometry_masks[2])
        CAM_edges_4 = get_edge_coordinates(geometry_masks[3])

        min_3, max_3 = match_lengths(CAM_edges_3[0], CAM_edges_3[1])
        min_4, max_4 = match_lengths(CAM_edges_4[0], CAM_edges_4[1])

        len_3 = len(min_3)
        len_4 = len(min_4)
        if len_3 < len_4:
            min_3, max_3 = pad_edges_front(min_3, max_3, len_4)
        elif len_4 < len_3:
            min_4, max_4 = pad_edges_front(min_4, max_4, len_3)

        or_params = []
        for n in range(len(min_3)):
            ell_params = ellipses_generation(min_3[n], max_3[n], min_4[n], max_4[n])
            or_params.append(ell_params)

        or_params_flipped = list(reversed(or_params))

        height = len(or_params_flipped)
        #zeros_up = 192 - (height + self.parent.y0)
        zeros_up = mask_dim - self.parent.legacy_reconstruction_y0

        zeros_1 = []
        z_top = mask_dim - (zeros_up + height)
        #for i in range(0, self.parent.y0, 1):
        for i in range(0, z_top, 1):
            zeros_1.append((0, 0, 0, 0, "none"))
        zeros_2 = []
        for i in range(0, zeros_up):
            zeros_2.append((0, 0, 0, 0, "none"))

        #e_p_list = zeros_1 + or_params_flipped + zeros_2
        e_p_list = zeros_2 + or_params_flipped + zeros_1
        points_3d_space = generate_ellipses_points(e_p_list)
        #save_plot_ellipses(e_p_list, mask_dim // self.parent.oversampling_factor)
        # Non-calibrated: exact historical mesh retained as opt-in.
        # LOFT corresponds to the validated standalone toolkit alternate mesher.
        mesher = getattr(self, 'legacy_mesh_mode', 'loft_very_strong')
        if mesher == 'historical':
            mesh = mesh_3D(points_3d_space)
        else:
            from panoramic.reconstruction.uncalibrated_loft import ellipse_loft
            smooth_preset = 'very-strong' if mesher == 'loft_very_strong' else 'none'
            mesh = ellipse_loft(e_p_list, smooth_preset=smooth_preset)
        #mesh = mesh.scale([1.0 / self.parent.oversampling_factor, 1.0 / self.parent.oversampling_factor, 1.0 / self.parent.oversampling_factor], inplace=False)
        self.ready_mesh_signal.emit(mesh, e_p_list)
        self.quit()


class MeshProjectionWorker(QThread):
    blender_files_ready_signal = pyqtSignal()
    def __init__(self):
        super().__init__()


class CalibratedProjectionWorker(QThread):
    """Create visibility-aware calibrated vertex/pixel maps off the GUI thread."""
    projection_finished_signal = pyqtSignal(object, object, object, object)
    projection_error_signal = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.parent = parent

    def run(self):
        try:
            p = self.parent
            mesh = p.geometry_mesh.copy(deep=True)
            stacks = p.resized_data
            masks = p.reconstruction_masks
            cams = p.cam_rig.at_shapes([s.shape[1:] for s in stacks])
            settings = getattr(p, '_projection_settings', {}).get('calibrated')
            from panoramic.reconstruction.projection_fusion import (
                DEFAULTS, PreparedProjector, normalized_camera_offsets,
                shift_camera_mappings, tune_mapping)
            if settings is None or not getattr(p, '_projection_user_accepted', False):
                base = calrec.vertex_camera_mapping(mesh, cams, masks)
                dictionaries = base
                current_angle, current_fade = DEFAULTS['calibrated']
            else:
                base = calrec.vertex_camera_mapping(mesh, cams, masks,
                                                     min_incidence_cos=0.0)
                current_angle, current_fade = settings
                dictionaries = tune_mapping(
                    base, max_angle_deg=current_angle, fade_deg=current_fade,
                    mode='calibrated')
            offsets = normalized_camera_offsets(
                getattr(p, '_projection_camera_offsets', None)
                if getattr(p, '_projection_user_accepted', False) else None)
            shifted = any(azimuth or meridional for azimuth, meridional in offsets)
            # Only 2D maps can be resampled continuously at fractional pixels.
            # Signal-derived maps still require integer source pixel indices;
            # retain their historical path rather than silently modifying them.
            smooth_maps = shifted and p._calibrated_projection_mode == 'maps2d'
            if shifted and not smooth_maps:
                dictionaries = shift_camera_mappings(
                    mesh, dictionaries, offsets, mode='calibrated',
                    metadata=getattr(p, 'calibrated_mesh_metadata', None))
            smooth_projector = (PreparedProjector(
                mesh, base, 'calibrated',
                metadata=getattr(p, 'calibrated_mesh_metadata', None))
                if smooth_maps else None)
            # Preserve manual QC adjustments as mesh provenance even for
            # 3D signal processing, not just the 2D scalar map projection.
            mesh.field_data['manual_camera_offsets_deg'] = np.asarray(offsets, dtype=float)
            covered_vertices = len(set().union(*(set(x) for x in dictionaries)))
            if covered_vertices < 0.05 * mesh.n_points:
                raise ValueError('Less than 5% of mesh vertices are visible in '
                                 'the four calibrated masks. Check calibration, '
                                 'camera labels and ellipse geometry.')
            # Export inspectable per-camera incidence and total visibility.
            calrec.visibility_diagnostics(mesh, dictionaries, attach=True)
            mode = p._calibrated_projection_mode
            if mode == 'signals':
                processed = [processing_4plane(s, m, p.s_bin_factor)
                             for s, m in zip(stacks, masks)]
                values = calrec.timeseries_on_mesh(mesh, processed, dictionaries)
                mesh.point_data['values'] = values
                self.projection_finished_signal.emit(mode, mesh, dictionaries,
                                                     int(values.shape[1]))
            else:
                for tag, attr in [('ttp','ttp_images'), ('apa','apa_images'),
                                  ('apd','apd_images'), ('activation','mean_activation_stack')]:
                    images = getattr(p, attr, None)
                    if images is None or len(images) != 4:
                        raise ValueError(f'Missing computed 2D maps: {attr}. '
                                         'Extract all four camera maps first.')
                    if tag == 'activation':
                        assert_common_activation_events(p.activation_images)
                        if p.map_value == 4:
                            images = resolve_activation_maps(
                                p.activation_images, p._selected_beat_frame, p.start)
                    for idx, (im, expected_mask) in enumerate(zip(images, masks)):
                        if np.asarray(im).shape != np.asarray(expected_mask).shape:
                            raise ValueError(
                                f'{tag} CAM{idx + 1}: stale 2D map dimensions. '
                                'Recompute maps after changing the source TIFFs or binning.')
                    if smooth_maps:
                        mesh.point_data[tag] = smooth_projector.project(
                            images, current_angle, current_fade,
                            zero_is_invalid=tag in ('ttp', 'apa', 'apd'),
                            camera_offsets=offsets)
                    else:
                        mesh.point_data[tag] = calrec.map_on_mesh(
                            mesh, images, dictionaries,
                            zero_is_invalid=tag in ('ttp', 'apa', 'apd'))
                if smooth_maps:
                    # Offset coverage, not pre-offset visibility. Preserve
                    # dictionary schema used by the downstream UI diagnostics.
                    sampled = smooth_projector._shift_cache_projector.camera
                    dictionaries = []
                    for ids, rr, cc, weights, _angles in sampled:
                        dictionaries.append({
                            tuple(mesh.points[int(idx)]): {
                                'pixel': (int(round(row)), int(round(col))),
                                'weight': float(weight)}
                            for idx, row, col, weight in zip(ids, rr, cc, weights)
                            if weight > 0})
                    calrec.visibility_diagnostics(mesh, dictionaries, attach=True)
                self.projection_finished_signal.emit(mode, mesh, dictionaries, 0)
        except Exception as exc:
            self.projection_error_signal.emit(str(exc))


class TridMapsThread(QThread):
    maps_3d_generated_signal = pyqtSignal()
    maps_3d_error_signal = pyqtSignal(str)
    def __init__(self, parent=None):
        super().__init__(parent)
        self.parent = parent

    def run(self):
        try:
            self._calculate_maps()
        except Exception as exc:
            self.maps_3d_error_signal.emit(str(exc))

    def _calculate_maps(self):
        print('Inizio con le mappe 3d, tieniti forte')
        h_threshold = tridftn.get_h_threshold_value(self.parent.h_threshold_value, self.parent.phase)
        fluorescence_values = self.parent.mesh.point_data['values']

        act_dict = tridftn.compute_activation_times_3d(fluorescence_values, self.parent.proc_signal_im1)
        if act_dict:
            act_val = extimpar.compute_mean_activation(act_dict)
        else:
            # Signal time series may be present even if no activation is
            # measurable in the selected time interval.
            act_val = np.full(self.parent.mesh.n_points, np.nan, dtype=np.float32)

        if self.parent.step == 1:
            act_val_discrete = np.floor(act_val)  # passo 1
        elif self.parent.step == 0.5:
            act_val_discrete = np.floor(act_val * 2) / 2
        else:
            step = max(float(self.parent.step), 1e-6)
            act_val_discrete = np.floor(act_val / step) * step

        act = np.where(np.isfinite(act_val), act_val_discrete, np.nan)
        if np.isfinite(act).any():
            actmin = np.nanmin(act)
            if actmin != 0:
                act = act - actmin

        ttp_map, apa_map, apd_map, pacing_events = tridftn.extract_maps_from_3d(fluorescence_values, h_threshold,
                                                                                self.parent.frame_rate, self.parent.apd_percentage)

        apd_discrete = np.floor(apd_map)
        apd = np.where(np.isfinite(apd_map), apd_discrete, np.nan)

        self.parent.mesh.point_data.pop('values', None) #rimuove tutti i valori di fluorescenza
        self.parent.mesh.point_data['activation'] = act
        self.parent.mesh.point_data['ttp'] = ttp_map
        self.parent.mesh.point_data['apa'] = apa_map
        self.parent.mesh.point_data['apd'] = apd
        # fase stim ottimizza la questione patter per aggiungee direttamente il pattern alla mesh

        self.maps_3d_generated_signal.emit()
        self.quit()


class PlaneStackThread(QThread):
    generation_finished_signal = pyqtSignal(object)
    def __init__(self, parent=None):
        super().__init__(parent)
        self.parent = parent

    def run(self):
        uv_dictionary = {}

        for index, v3d in enumerate(self.parent.vert_3d):

            rounded_v3d = self.parent.rounded_vertices[index]
            v2d = self.parent.blender_dict[v3d]
            v2d = np.array(v2d)  # garantisce array numpy

            # Se è 1D → trasformalo in 2D con una riga
            if v2d.ndim == 1:
                v2d = v2d.reshape(1, -1)  # da [u,v] → [[u,v]]

            weighted_sum = np.zeros(self.parent.frames_number, dtype=np.float32)
            total_weight = 0.0

            for uv_pair in v2d:  # loop su tutte le coppie UV associate
                uv_pair = np.ravel(uv_pair)  # garantisce [u,v] 1D

                """weighted_sum = np.zeros(self.parent.frames_number, dtype=np.float32)
                total_weight = 0.0"""

                for i, cam_dict in enumerate(self.parent.dicts):

                    if rounded_v3d in cam_dict:
                        pixel_index = cam_dict[rounded_v3d]['pixel']
                        pixel_dictionary_i = self.parent.pixel_intensities_tot[i]
                        pixel_values = np.array(pixel_dictionary_i[pixel_index], dtype=np.float32)

                        """if np.all(pixel_values[0:2] == 0):
                            weight = 0.0
                        elif np.all(np.isnan(pixel_values[0:3])):
                            #weight = 0.0
                            continue
                        else:
                            weight = float(cam_dict[rounded_v3d]['weight'])
                    else:
                        continue"""

                        # ---------- PROVA ---------- #
                        if np.all(pixel_values[0:2] == 0):
                            weight = 0.0
                            print('ho assegnato peso 0')
                        elif np.all(np.isnan(pixel_values[0:3])):
                            weight = 0.0
                            pixel_values = np.zeros(self.parent.frames_number, dtype=np.float32)
                            print("I primi tre elementi sono tutti NaN")
                        else:
                            weight = float(cam_dict[rounded_v3d]['weight'])
                        # --------------------------- #

                    else:
                        pixel_values = np.zeros(self.parent.frames_number, dtype=np.float32)
                        weight = 0.0

                    weighted_sum += weight * pixel_values
                    total_weight += weight

                if total_weight > 0:
                    uv_value = weighted_sum / total_weight
                else:
                    #uv_value = np.full(self.parent.frames_number, np.nan, dtype=np.float32)
                    uv_value = np.zeros(self.parent.frames_number, dtype=np.float32)

                # salva nel dizionario: chiave string senza parentesi
                key_str = ','.join(f'{x:.6f}' for x in uv_pair)
                uv_dictionary[key_str] = uv_value.tolist()

        uv_dict_float = {tuple(round(float(x), 6) for x in k.split(',')): np.array(v, dtype=np.float32) for k, v in
                         uv_dictionary.items()}
        faces = self.parent.mesh_unwrapped.faces.reshape(-1, 4)[:, 1:]
        uv_coords = self.parent.mesh_unwrapped.point_data.active_texture_coordinates

        uv_to_px = {}
        for i, uv in enumerate(uv_coords):
            key = tuple(round(float(x), 6) for x in uv)
            px = int(np.clip(uv[0] * (192 - 1), 0, 192 - 1))
            py = int(np.clip((1 - uv[1]) * (192 - 1), 0, 192 - 1))  # capovolgi Y
            uv_to_px[key] = (px, py)

        # --- Creazione stack e lista UV a zero ---
        #stack = np.full((self.parent.frames_number, 192, 192), np.nan, dtype=np.float32)
        stack = np.zeros((self.parent.frames_number, 192, 192), dtype=np.float32)

        for poly in faces:
            px_coords = []
            vert_values = []
            uv_keys_face = []

            for vi in poly:
                uv_key = tuple(round(float(x), 6) for x in uv_coords[vi])
                px = uv_to_px.get(uv_key)
                if px is None:
                    continue
                px_coords.append(px)
                uv_keys_face.append(uv_key)

                val = uv_dict_float.get(uv_key)
                if val is not None:
                    vert_values.append(val)

            vert_values = np.array(vert_values, dtype=np.float32)
            masked = np.where(vert_values == 0, np.nan, vert_values)

            """if np.all(np.isnan(masked)):
                avg_values = np.zeros(self.parent.frames_number, dtype=np.float32) #FIXME
            else:
                avg_values = np.nanmean(masked, axis=0)
                if avg_values[0] > 0 and avg_values[0] < np.float32(0.85):
                    print('bugo')"""

            if vert_values.size == 0 or np.all(np.isnan(masked)):
                avg_values = np.full(self.parent.frames_number, np.nan, dtype=np.float32)
            else:
                avg_values = np.nanmean(masked, axis=0)

            pts = np.array(px_coords, dtype=np.int32)
            for f in range(self.parent.frames_number):
                """val = float(avg_values[f])
                if val == 0:
                    continue"""

                mask = np.zeros((192, 192), dtype=np.uint8)
                cv2.fillConvexPoly(mask, pts, 255)

                val = avg_values[f]
                if not np.isfinite(val):
                    continue
                stack[f][mask == 255] = float(val)
                #stack[f][mask == 255] = val
                #a = stack[0]

        stack_f = stack.astype(np.float32, copy=False)
        thr = 0.85
        out = np.where(stack_f > thr, stack_f, np.nan).astype(np.float32, copy=False)
        stack = out

        self.generation_finished_signal.emit(stack)
        self.quit()


class TridActMapThread(QThread):
    map_generated_signal = pyqtSignal(object)
    def __init__(self, parent=None):
        super().__init__(parent)
        self.parent = parent

    def run(self):
        ref_sig = self.parent.proc_signal_im1
        base = self.parent.plane_stack[0]
        mask = np.isfinite(base)
        data = np.where(mask[np.newaxis, :, :], self.parent.plane_stack, 0)

        data_nan = np.where(mask[np.newaxis, :, :], self.parent.plane_stack, np.nan)
        #data_nan = generic_filter(data_nan_nofilter, function=np.nanmedian, size=(3, 3, 3), mode="constant", cval=np.nan)
        if is_list_like(self.parent.h_threshold_value):
            if self.parent.phase == "pre stim":
                h_threshold_value = self.parent.h_threshold_value[0]
            elif self.parent.phase == "stim":
                h_threshold_value = self.parent.h_threshold_value[1]
            else:
                h_threshold_value = self.parent.h_threshold_value[2]
        else:
            h_threshold_value = self.parent.h_threshold_value

        if self.parent.map_value == 1:
            _, apa_map, _, _ = extimpar.extract_maps_from_stack_plane(data, h_threshold_value, self.parent.frame_rate, self.parent.apd_percentage)
            maps = apa_map
        elif self.parent.map_value == 2:
            _, _, apd_map, _ = extimpar.extract_maps_from_stack_plane(data, h_threshold_value, self.parent.frame_rate, self.parent.apd_percentage)
            maps = apd_map
        elif self.parent.map_value == 3:
            ttp_map, _, _, _ = extimpar.extract_maps_from_stack_plane(data, h_threshold_value, self.parent.frame_rate, self.parent.apd_percentage)
            maps = ttp_map
        else:
            act_map = extimpar.compute_activation_times_planestack(data_nan, ref_sig)
            act_m = {}
            for key, value in act_map.items():
                value = np.round(value, 2)
                #act_map_nozero = np.where(~np.isnan(value), value, np.nan)
                act_m[key] = value

            if self.parent.map_value == 4:
                # TODO: qui è un dizionario e deve prendere il valore che è nella checkbox dei pixelwise
                # Inoltre ricorda di scalarlo in base a dove prende il segnale
                maps = act_m
            else:
                mean_activation_map = extimpar.compute_mean_activation(act_m)
                maps = np.round(mean_activation_map).astype(np.float32)  # discreti ma float
                #maps[~np.isfinite(mean_activation_map)] = np.nan

        self.map_generated_signal.emit(maps)
        self.quit()


class McRewrapThread(QThread):
    rewrap_done_signal = pyqtSignal()
    def __init__(self, parent=None):
        super().__init__(parent)
        self.parent = parent

    def run(self):
        img = self.parent.computed_map
        h, w = img.shape

        # prova
        """img_1 = img.copy()  # .astype(np.uint8)
        #img_1_clean = np.nan_to_num(img_1, nan=0.0)
        img = img_1.astype(np.uint8)"""

        values = np.full(self.parent.mesh_unwrapped.n_points, np.nan, dtype=np.float32)
        uv = self.parent.mesh_unwrapped.point_data.active_texture_coordinates

        for i, (u, v) in enumerate(uv):
            px = int(np.clip(u * (w - 1), 0, w - 1))
            py = int(np.clip((1 - v) * (h - 1), 0, h - 1))  # inverti asse Y
            values[i] = img[py, px]

        # --- ASSEGNA SCALAR FIELD ---
        #self.parent.mesh_unwrapped.point_data["valid"] = np.isfinite(values).astype(np.uint8)
        self.parent.mesh_unwrapped.point_data["gray_value"] = values

        self.rewrap_done_signal.emit()
        self.quit()







# Legacy class names retained for compatibility with existing callers.
CreateMeshThread = MeshReconstructionWorker
BlenderThread = MeshProjectionWorker
CalibratedProjectionThread = CalibratedProjectionWorker
