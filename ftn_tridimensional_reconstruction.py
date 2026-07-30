"""Three-dimensional mesh construction, camera-to-mesh mapping, and planar unwrapping workers."""

import numpy as np
import cv2
from PyQt6.QtCore import QThread, pyqtSignal
import pyvista as pv
import matplotlib.pyplot as plt
import ftn_extract_image_parameters as extimpar
from collections.abc import Iterable
from scipy import ndimage
import trid_functions as tridftn


def is_list_like(x):
    """Return ``True`` for iterable non-string objects."""
    return isinstance(x, Iterable) and not isinstance(x, (str, bytes))


def circular_kernel(radius):
    """Create a Boolean disk with the requested integer radius."""
    y, x = np.ogrid[-radius:radius+1, -radius:radius+1]
    return x**2 + y**2 <= radius**2


def processing_4plane(stack, mask, bin_factor, radius = 8):
    """Median-filter a camera stack and zero all pixels outside its foreground mask."""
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
    """Extract row-wise left and right boundary coordinates from a binary mask.
    
    The mask is eroded and subtracted from the original to obtain its boundary.
    For each occupied row, the minimum and maximum x positions are returned.
    """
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
    """Extend the shorter of two mutable coordinate lists using values from the longer list."""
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
    """Prepend extrapolated boundary coordinates until both edge lists reach ``target_len``."""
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
    """Estimate one cross-sectional ellipse from orthogonal camera boundaries.
    
    The returned parameters contain the centre, major and minor semiaxes, and the
    axis along which the larger semiaxis lies.
    """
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
    """Sample perimeter points from a z-ordered sequence of ellipse parameters.
    
    Entries marked with orientation ``"none"`` generate no useful geometry; all
    other entries are sampled proportionally to their approximate circumference.
    """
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
    """Reconstruct a cleaned, closed, and normal-oriented surface from a point cloud.
    
    PyVista surface reconstruction is followed by cleaning, hole filling, normal
    calculation, and one linear subdivision step.
    """
    cloud = pv.PolyData(points_3d)  # lo considera come un mesh type che ha solo vertici
    surf = cloud.reconstruct_surface()
    surf = surf.clean()                 #.triangulate()
    surf = surf.fill_holes(hole_size=1000.0)
    surf = surf.compute_normals(auto_orient_normals=True, consistent_normals=True)
    surf = surf.subdivide(1, subfilter="linear")
    # surf_sm = surf.smooth(n_iter=30, relaxation_factor=0.01,boundary_smoothing=False)

    return surf


def stack_to_list(stack):
    """Convert a NumPy stack into nested Python lists while preserving frame and row order."""
    frames_data = []

    for frame in stack:
        frame_rows = []

        for row in frame:
            frame_rows.append(row.tolist())

        frames_data.append(frame_rows)

    return frames_data


def create_pixel_value_dict(stack):

    """Map each ``(row, column)`` pixel to its complete temporal value sequence.
    
    Two-dimensional input is treated as a single-frame stack.
    
    Returns
    -------
    tuple
        Pixel-value dictionary and number of frames.
    """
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
    """Associate reconstructed 3D surface points with source pixels in four camera views.
    
    Points are assigned to cameras according to their position relative to the
    ellipse centre. Each mapping stores the projected pixel and a binary angular
    visibility weight.
    """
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
    """Save a diagnostic 3D rendering of the generated ellipse sequence."""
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


class CreateMeshThread(QThread):
    """Worker that builds the heart surface mesh from the aligned camera masks."""
    ready_mesh_signal = pyqtSignal(object, object)
    def __init__(self, parent=None):
        """Initialize the mesh-construction worker with the main application as parent."""
        super().__init__(parent)
        self.parent = parent

    def run(self):
        """Derive cross-sectional ellipses from CAM 3 and CAM 4 masks and reconstruct a mesh.
        
        The boundary sequences are equalized, padded to the image coordinate system,
        converted to 3D points, and emitted together with the ellipse parameters.
        """
        mask_dim = self.parent.masks[0].shape[0]
        CAM_edges_3 = get_edge_coordinates(self.parent.masks[2])
        CAM_edges_4 = get_edge_coordinates(self.parent.masks[3])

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
        zeros_up = mask_dim - self.parent.y0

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
        mesh = mesh_3D(points_3d_space)
        #mesh = mesh.scale([1.0 / self.parent.oversampling_factor, 1.0 / self.parent.oversampling_factor, 1.0 / self.parent.oversampling_factor], inplace=False)
        self.ready_mesh_signal.emit(mesh, e_p_list)
        self.quit()


class BlenderThread(QThread):
    """Reserved QThread subclass for a future Blender-based mesh workflow."""
    blender_files_ready_signal = pyqtSignal()
    def __init__(self):
        """Initialize the currently inactive Blender worker."""
        super().__init__()


class TridMapsThread(QThread):
    """Worker that computes activation, TTP, APA, and APD values on the 3D mesh."""
    maps_3d_generated_signal = pyqtSignal()
    def __init__(self, parent=None):
        """Initialize the mesh-map worker with the main application as parent."""
        super().__init__(parent)
        self.parent = parent

    def run(self):
        """Compute scalar electrophysiological maps from temporal mesh fluorescence values.
        
        Activation delays are discretized using the selected step, shifted to start at
        zero, and stored with TTP, APA, and APD as mesh point-data arrays.
        """
        h_threshold = tridftn.get_h_threshold_value(self.parent.h_threshold_value, self.parent.phase)
        fluorescence_values = self.parent.mesh.point_data['values']

        act_dict = tridftn.compute_activation_times_3d(fluorescence_values, self.parent.proc_signal_im1)
        act_val = extimpar.compute_mean_activation(act_dict)

        if self.parent.step == 1:
            act_val_discrete = np.floor(act_val)  # passo 1
        elif self.parent.step == 0.5:
            act_val_discrete = np.floor(act_val * 2) / 2  # passo 0.5

        act = act_val_discrete
        actmin = np.nanmin(act)
        if actmin != 0:
            act = act - actmin

        ttp_map, apa_map, apd_map, pacing_events = tridftn.extract_maps_from_3d(fluorescence_values, h_threshold,
                                                                                self.parent.frame_rate, self.parent.apd_percentage)

        apd_discrete = np.floor(apd_map)
        apd = apd_discrete

        self.parent.mesh.point_data.pop('values', None)  # Remove temporal fluorescence values before storing scalar maps.
        self.parent.mesh.point_data['activation'] = act
        self.parent.mesh.point_data['ttp'] = ttp_map
        self.parent.mesh.point_data['apa'] = apa_map
        self.parent.mesh.point_data['apd'] = apd

        self.maps_3d_generated_signal.emit()
        self.quit()


class PlaneStackThread(QThread):
    """Worker that rasterizes an unwrapped mesh and its temporal values into a 2D stack."""
    generation_finished_signal = pyqtSignal(object)
    def __init__(self, parent=None):
        """Initialize the mesh-unwrapping rasterization worker."""
        super().__init__(parent)
        self.parent = parent

    def run(self):
        """Fuse camera-derived vertex signals in UV space and fill the unwrapped mesh faces.
        
        UV coordinates are converted to a 192 x 192 image grid. Each polygon receives
        the mean valid vertex signal for every frame, and low-valued pixels are set to
        ``NaN`` before the completed stack is emitted.
        """
        uv_dictionary = {}

        for index, v3d in enumerate(self.parent.vert_3d):

            rounded_v3d = self.parent.rounded_vertices[index]
            v2d = self.parent.blender_dict[v3d]
            v2d = np.array(v2d)  # Ensure a NumPy representation.

            # Se è 1D → trasformalo in 2D con una riga
            if v2d.ndim == 1:
                v2d = v2d.reshape(1, -1)  # da [u,v] → [[u,v]]

            weighted_sum = np.zeros(self.parent.frames_number, dtype=np.float32)
            total_weight = 0.0

            for uv_pair in v2d:  # loop su tutte le coppie UV associate
                uv_pair = np.ravel(uv_pair)  # Flatten each UV coordinate to a one-dimensional pair.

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

                        if np.all(pixel_values[0:2] == 0):
                            weight = 0.0
                        elif np.all(np.isnan(pixel_values[0:3])):
                            weight = 0.0
                            pixel_values = np.zeros(self.parent.frames_number, dtype=np.float32)
                        else:
                            weight = float(cam_dict[rounded_v3d]['weight'])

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

                # Use a stable string representation as the dictionary key.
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
            py = int(np.clip((1 - uv[1]) * (192 - 1), 0, 192 - 1))  # Convert UV coordinates to image coordinates by flipping the y-axis.
            uv_to_px[key] = (px, py)

        # Initialise the rasterised planar stack.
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

            if vert_values.size == 0 or np.all(np.isnan(masked)):
                avg_values = np.full(self.parent.frames_number, np.nan, dtype=np.float32)
            else:
                avg_values = np.nanmean(masked, axis=0)

            pts = np.array(px_coords, dtype=np.int32)
            for f in range(self.parent.frames_number):

                mask = np.zeros((192, 192), dtype=np.uint8)
                cv2.fillConvexPoly(mask, pts, 255)

                val = avg_values[f]
                if not np.isfinite(val):
                    continue
                stack[f][mask == 255] = float(val)

        stack_f = stack.astype(np.float32, copy=False)
        thr = 0.85
        out = np.where(stack_f > thr, stack_f, np.nan).astype(np.float32, copy=False)
        stack = out

        self.generation_finished_signal.emit(stack)
        self.quit()


class TridActMapThread(QThread):
    """Worker that computes a selected scalar or activation map on the planar unwrapped stack."""
    map_generated_signal = pyqtSignal(object)
    def __init__(self, parent=None):
        """Initialize the planar-map worker with the main application as parent."""
        super().__init__(parent)
        self.parent = parent

    def run(self):
        """Compute the map selected by ``parent.map_value`` and emit it.
        
        Values 1, 2, and 3 select APA, APD, and TTP. Value 4 returns beat-indexed
        pixelwise activation maps; other values return the mean activation map.
        """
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
                # Preserve the beat-indexed maps for pixelwise activation display.
                maps = act_m
            else:
                mean_activation_map = extimpar.compute_mean_activation(act_m)
                maps = np.round(mean_activation_map).astype(np.float32)  # discreti ma float
                #maps[~np.isfinite(mean_activation_map)] = np.nan

        self.map_generated_signal.emit(maps)
        self.quit()


class McRewrapThread(QThread):
    """Worker that transfers a computed planar map back to the unwrapped 3D mesh vertices."""
    rewrap_done_signal = pyqtSignal()
    def __init__(self, parent=None):
        """Initialize the UV-to-mesh rewrapping worker."""
        super().__init__(parent)
        self.parent = parent

    def run(self):
        """Sample the planar map at every mesh UV coordinate and store the values on the mesh.
        
        The sampled array is attached as point data and the completion signal is
        emitted after all vertices have been processed.
        """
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
            py = int(np.clip((1 - v) * (h - 1), 0, h - 1))  # Convert UV coordinates to image coordinates by flipping the y-axis.
            values[i] = img[py, px]

        # --- ASSEGNA SCALAR FIELD ---
        #self.parent.mesh_unwrapped.point_data["valid"] = np.isfinite(values).astype(np.uint8)
        self.parent.mesh_unwrapped.point_data["gray_value"] = values

        self.rewrap_done_signal.emit()
        self.quit()






