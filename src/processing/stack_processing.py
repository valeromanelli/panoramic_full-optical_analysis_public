from PyQt6.QtCore import QThread, pyqtSignal
import cv2
import numpy as np
import panoramic.processing.frequency_analysis as freq
import math
import tifffile as tiff
from panoramic.processing.mask_io import validate_compatibility


class StackProcessingWorker(QThread):
    processing_finished_signal = pyqtSignal(int, object, object, object, object, object, object)
    def __init__(self, parent=None):
        super().__init__(parent)
        self.parent = parent

    def run(self):
        # EVENTUALE BINNING
        imm1 = apply_binning(self.parent.data[0], self.parent.s_bin_factor)
        imm2 = apply_binning(self.parent.data[1], self.parent.s_bin_factor)
        imm3 = apply_binning(self.parent.data[2], self.parent.s_bin_factor)
        imm4 = apply_binning(self.parent.data[3], self.parent.s_bin_factor)
        data = [imm1, imm2, imm3, imm4]

        # A valid temporal signal is optional: geometric reconstruction requires
        # silhouettes and calibration, not physiological activity.
        signal = np.asarray(roi_intensities(imm1, center=True), dtype=float)

        def detect_period(segment):
            segment = np.asarray(segment, dtype=float)
            if (segment.size < 5 or not np.all(np.isfinite(segment)) or
                    np.ptp(segment) <= 0):
                return None
            try:
                frequency, _, _ = freq.compute_signal_frequency(segment)
                frequency = float(frequency)
                if not (np.isfinite(frequency) and frequency > 0):
                    return None
                divisor = math.ceil(frequency)
                if divisor < 1 or not np.isfinite(self.parent.frame_rate):
                    return None
                period = float(self.parent.frame_rate) // divisor
                return period if period >= 1 else None
            except (ValueError, TypeError, IndexError, OverflowError,
                    ZeroDivisionError, FloatingPointError):
                return None

        has_stim_phases = (
            bool(getattr(self.parent, 'is_opt_stim', False))
            and isinstance(getattr(self.parent, 'data_infos', None), dict)
            and self.parent.data_infos.get('stimulation frames', 0) > 20
        )
        if has_stim_phases:
            phases = np.asarray(getattr(self.parent, 'frame_phase', []))
            if phases.shape == (signal.size,):
                periods = [detect_period(signal[phases == k]) for k in (0, 1, 2)]
                h_threshold_value = periods if all(p is not None for p in periods) else None
            else:
                h_threshold_value = None
        else:
            h_threshold_value = detect_period(signal)

        temporal_valid = h_threshold_value is not None
        if not temporal_valid:
            print('[Stack processing] No valid cardiac frequency; '
                  'continuing with calibrated geometry.', flush=True)

        rig = getattr(self.parent, 'cam_rig', None)
        saved_bundle = getattr(self.parent, '_mask_import_override', None)
        self.parent._mask_import_override = None  # one-shot, including failure
        if saved_bundle is not None:
            try:
                validate_compatibility(
                    saved_bundle, self.parent.data, self.parent.s_bin_factor,
                    rig is not None)
                # TIFF masks are already in aligned, binned coordinates.
                # Do NOT run segmentation/align_masks_apex again.
                masks_aligned = [mask.copy() for mask in saved_bundle.masks]
                translations = [list(pair) for pair in saved_bundle.translations]
                y0 = saved_bundle.y0
                if rig is not None:
                    rig.mask_refinement_report = None  # no new segmentation report
                    rig.set_processing_translations(
                        translations, [camera_stack.shape[1:] for camera_stack in data])
            except Exception as exc:
                self.processing_finished_signal.emit(
                    -2, None, None, 'Saved mask application failed: ' + str(exc),
                    None, None, None)
                return
        elif rig is not None:
            # Calibrated acquisition: segment EACH CAMERA independently in its
            # own native pixel coordinates. No mirror, paired average, forced
            # apex matching, image warping or cross-camera mask intersection.
            try:
                masks_aligned, report = independent_silhouette_masks(
                    [camera_stack[0] for camera_stack in data])
                translations = [[0, 0] for _ in range(4)]
                y0 = None  # Legacy apex offset is not used by calibrated geometry.
                rig.set_processing_translations(
                    translations, [camera_stack.shape[1:] for camera_stack in data])
                rig.mask_refinement_report = report
                for name, row in report['cameras'].items():
                    print('[Independent masks] {}: Otsu={:.0f}, area={} px, '
                          'components={}, touches_border={}'.format(
                              name, row['otsu_threshold'], row['foreground_pixels'],
                              row['retained_components'], row['touches_frame_border']),
                          flush=True)
            except Exception as exc:
                rig.mask_refinement_report = None
                self.processing_finished_signal.emit(
                    -2, None, None,
                    'Independent calibrated segmentation failed: ' + str(exc),
                    None, None, None)
                return
        else:
            # Non-calibrated legacy workflow left untouched.
            try:
                mask1, mask3, translation1 = create_masks(data[0][0], data[2][0])
                mask2, mask4, translation2 = create_masks(data[1][0], data[3][0])
                masks = [mask1, mask2, mask3, mask4]
                translations = [translation1, translation2, [0, 0], [0, 0]]
                aligned = align_masks_apex(
                    masks, translations, self.parent.s_bin_factor)
                if len(aligned) != 7:
                    raise ValueError('Legacy align_masks_apex returned an invalid tuple')
                ret, m1, m2, m3, m4, translations, y0 = aligned
                if ret < 0:
                    self.processing_finished_signal.emit(
                        -1, None, None, 'Legacy apex alignment rejected masks',
                        None, None, None)
                    return
                masks_aligned = [m1, m2, m3, m4]
            except Exception as exc:
                self.processing_finished_signal.emit(
                    -2, None, None, 'Mask segmentation failed: ' + str(exc),
                    None, None, None)
                return

        mask_data = []
        raw_data = []
        #processed_data = []
        for idx, stack in enumerate(data):
            mask = masks_aligned[idx] / 255.0
            mask_data.append(mask)

            # In a calibrated *normal* acquisition, preserve the original
            # unwarped signal path. For imported masks, use the saved dx/dy
            # once on the original stack, even if a rig is attached.
            translated_stack = (np.asarray(stack, dtype=np.float32)
                                if rig is not None and saved_bundle is None else
                                translate_stack(stack, translations[idx]))
            # The original spike correction needs >=5 temporal frames and must
            # not modify single/static-frame geometric acquisitions.
            corrected_stack = (remove_spikes(translated_stack)
                               if temporal_valid and len(translated_stack) >= 5
                               else translated_stack)

            masked_raw_stack = corrected_stack * mask[np.newaxis]
            raw_data.append(masked_raw_stack.astype(np.float32))

        self.processing_finished_signal.emit(1, mask_data, raw_data, h_threshold_value, masks_aligned, y0, translations)

        self.quit()


def independent_silhouette_masks(frames, *, min_component_fraction=0.01,
                                 median_kernel=3):
    """Independent camera masks with two data-driven Otsu thresholds.

    The first (linear-intensity) Otsu threshold identifies confident bright
    foreground seeds. A second Otsu threshold on log(1+intensity) also accepts
    dimmer portions of the same physical object. Connected components of the
    second mask are retained ONLY when they overlap a confident seed.

    No opposite-camera registration, mirroring, assumed symmetry, enforced
    connection, or 3D cross-view mask pruning is performed. No pixels are
    added across an entirely dark gap: connectivity must exist in the image.
    """
    if len(frames) != 4:
        raise ValueError('Expected exactly 4 camera frames')
    if median_kernel != 0 and (median_kernel < 3 or median_kernel % 2 != 1):
        raise ValueError('Median kernel must be odd >=3, or 0 to disable')
    if not 0 <= min_component_fraction < 1:
        raise ValueError('Component fraction must be between 0 and 1')

    masks = []
    report = {
        'method': 'independent_linear_and_log_otsu_seeded_hysteresis',
        'no_paired_masks': True,
        'no_mirroring': True,
        'no_apex_alignment': True,
        'no_cross_view_mask_pruning': True,
        'image_translation_xy_pixels': [[0, 0] for _ in range(4)],
        'median_kernel': int(median_kernel),
        'min_component_fraction_of_largest': float(min_component_fraction),
        'cameras': {},
    }

    for idx, original in enumerate(frames, start=1):
        name = f'CAM{idx}'
        frame = np.asarray(original)
        if frame.ndim != 2 or min(frame.shape) < 4:
            raise ValueError(f'{name}: expected a 2D grayscale frame')
        if frame.dtype not in (np.dtype('uint8'), np.dtype('uint16')):
            raise ValueError(f'{name}: expected uint8 or uint16 TIFF, got {frame.dtype}')
        if int(frame.max()) <= int(frame.min()):
            raise ValueError(f'{name}: uniform image, cannot identify a silhouette')

        # Linear Otsu supplies high-confidence foreground seeds.
        high_threshold, high_native = cv2.threshold(
            frame, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        high = (high_native > 0).astype(np.uint8) * 255
        if median_kernel:
            high = cv2.medianBlur(high, median_kernel)
        nh, high_labels, high_stats, _ = cv2.connectedComponentsWithStats(
            high, connectivity=8)
        if nh <= 1:
            raise ValueError(f'{name}: no high-confidence silhouette')
        largest_seed = int(np.max(high_stats[1:, cv2.CC_STAT_AREA]))
        minimum_seed_area = max(12, int(np.ceil(largest_seed * min_component_fraction)))
        seed_ids = [i for i in range(1, nh)
                    if high_stats[i, cv2.CC_STAT_AREA] >= minimum_seed_area]
        if not seed_ids:
            raise ValueError(f'{name}: no valid Otsu seed components')
        seeds = np.isin(high_labels, seed_ids)

        # A second Otsu, in logarithmic intensity space, is sensitive to the
        # dim connector/shoulder regions that linear Otsu tends to reject.
        logs = np.log1p(frame.astype(np.float32))
        log_min, log_max = float(logs.min()), float(logs.max())
        scaled = np.rint(255.0 * (logs - log_min) /
                         (log_max - log_min)).astype(np.uint8)
        log_threshold_8bit, _ = cv2.threshold(
            scaled, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        low_threshold = min(float(high_threshold), float(np.expm1(
            log_min + (float(log_threshold_8bit) / 255.0) *
            (log_max - log_min))))
        low = (frame > low_threshold).astype(np.uint8) * 255
        if median_kernel:
            low = cv2.medianBlur(low, median_kernel)

        # Retain each dim component only if attached to a sufficiently large
        # confident foreground seed. Independent per view; no forced bridges.
        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            low, connectivity=8)
        selected = np.zeros(frame.shape, dtype=np.uint8)
        kept = 0
        min_overlap = max(12, int(np.ceil(np.count_nonzero(seeds) * 0.005)))
        for component in range(1, count):
            if int(stats[component, cv2.CC_STAT_AREA]) < minimum_seed_area:
                continue
            area = labels == component
            if np.count_nonzero(area & seeds) < min_overlap:
                continue
            selected[area] = 255
            kept += 1

        if kept == 0:
            raise ValueError(f'{name}: no connected foreground after log-Otsu growth')

        # Only fill enclosed holes (dark texture inside the object's silhouette).
        # This does not bridge disconnected objects across empty background.
        contours, _ = cv2.findContours(
            selected, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filled = np.zeros_like(selected)
        cv2.drawContours(filled, contours, -1, 255, cv2.FILLED)
        selected = filled

        ys, xs = np.nonzero(selected)
        touches = bool((xs == 0).any() or (ys == 0).any() or
                       (xs == frame.shape[1] - 1).any() or
                       (ys == frame.shape[0] - 1).any())
        foreground = int(len(xs))
        original_pixels = int(np.count_nonzero(seeds))
        report['cameras'][name] = {
            'otsu_threshold': float(high_threshold),
            'log_otsu_threshold': float(low_threshold),
            'image_shape_hw': list(map(int, frame.shape)),
            'input_dtype': str(frame.dtype),
            'foreground_pixels': foreground,
            'seed_pixels': original_pixels,
            'grown_pixels': int(foreground - original_pixels),
            'candidate_components': int(count - 1),
            'retained_components': int(kept),
            'min_retained_component_area_px': int(minimum_seed_area),
            'bbox_xyxy': [int(xs.min()), int(ys.min()),
                          int(xs.max()), int(ys.max())],
            'touches_frame_border': touches,
        }
        masks.append(selected)
    return masks, report


def apply_binning(image, spatial_binning=1):
    # Serve a ridurne la risoluzione se binning != 1
    if spatial_binning == 1:
        return image

    new_width = image.shape[1] // spatial_binning
    new_height = image.shape[2] // spatial_binning

    binned = []
    for idx in range(image.shape[0]):
        bin = cv2.resize(image[idx], (new_height, new_width), interpolation=cv2.INTER_AREA)
        binned.append(bin)
    binned = np.array(binned)

    return binned


def create_masks(img_a, img_b, oversampling_factor=1):
    if oversampling_factor != 1:
        new_size = (img_a.shape[1] * oversampling_factor, img_a.shape[0] * oversampling_factor)
        img_a = cv2.resize(img_a, new_size, interpolation=cv2.INTER_CUBIC)
        img_b = cv2.resize(img_b, new_size, interpolation=cv2.INTER_CUBIC)
    img_a_uint8 = (img_a / 256).astype(np.uint8)
    img_a_flip = cv2.flip(img_a_uint8, 1)  # flippo orizzontalmente la prima immagine perchè le CAM sono speculari

    img_b_uint8 = (img_b / 256).astype(np.uint8)

    # ALLINEAMENTO: di quanti pixel devo traslare img_a per ottenere il miglior allineamento possibile
    rows = []
    for dx in range(-30*oversampling_factor, 31*oversampling_factor):
        for dy in range(-30*oversampling_factor, 31*oversampling_factor):
            M = np.float32([[1, 0, dx],
                            [0, 1, dy]])  # sposta l'immagine di dx e dy
            img = cv2.warpAffine(img_a_flip, M, (img_a.shape[0], img_a.shape[1]))
            result = cv2.matchTemplate(img, img_b_uint8, cv2.TM_CCORR_NORMED)
            row = [dx, dy, float(result[0][0])]
            rows.append(row)

    # Trovo il valore massimo di correlazione e uso il suo indice per trovare la coppia (dx, dy) che ha correlazione
    # massima
    matrix = np.array(rows)
    idx_max = np.argmax(matrix[:, 2])  # prendo l'indice del valore massimo
    transl = matrix[idx_max, :2]
    transl = list(transl)

    # Traslo l'immagine uno sulla base del risultato
    M = np.float32([[1, 0, transl[0]],
                    [0, 1, transl[1]]])
    img_a_new = cv2.warpAffine(img_a_flip, M, (img_a.shape[0], img_a.shape[1]))

    # CREAZIONE MASCHERE
    mean = np.mean(np.stack([img_b_uint8, img_a_new]), axis=0).astype(np.uint8)

    threshold = 0
    _, mask = cv2.threshold(mean, threshold, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # ottengo un'immagine binaria dove il cuore è bianco e il fondo è nero

    # Pulizia della maschera: rimuovo il rumore con kernel 11x11 e restringo leggermente la regione bianca per separare
    # le forme
    mask_c = cv2.medianBlur(mask, 11)
    mask_b = cv2.erode(mask_c, np.ones((3, 3), np.uint8), iterations=1)

    # Estraggo i contorni dall'immagine binaria e seleziono quello più grande (presumibilmente il cuore)
    cont, _ = cv2.findContours(mask_b, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnt = max(cont, key=cv2.contourArea)
    cont_list = cnt.reshape(-1, 2)  # converto il contorno in una lista di coordinate

    # Trovo l'altezza del cuore
    min_y = min(y for _, y in cont_list)
    max_y = max(y for _, y in cont_list)
    heart_len = max_y - min_y

    # Definisco i limiti delle tre regioni:
    # - Regione superiore: tutta parte nera sopra e 20% del bianco
    # - Regione centrale: tutto il resto del bianco
    # - Regione inferiore: 20% del bianco sotto e parte nera sotto
    id_up = min_y + int(0.25 * heart_len)
    id_down = max_y - int(0.25 * heart_len)

    mask_b_up = mask_b[:id_up, :]
    mask_b_cent = mask_b[id_up:id_down, :]
    mask_b_down = mask_b[id_down:, :]

    # MIGLIORO LA QUALITA' DELLA MASCHERA
    # Calcolo Convex Hull, cioè la forma convessa più piccola che contiene il contorno
    # REGIONE SUPERIORE
    contours, _ = cv2.findContours(mask_b_up, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    output_up = np.zeros_like(mask_b_up)
    for cnt in contours:
        hull = cv2.convexHull(cnt)
        cv2.fillPoly(output_up, [hull], 255)
    # ottengo un convex hull con bianco sull'immagine

    # REGIONE INFERIORE
    countours_d, _ = cv2.findContours(mask_b_down, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    output_down = np.zeros_like(mask_b_down)
    for cnt in countours_d:
        hull = cv2.convexHull(cnt)
        cv2.fillPoly(output_down, [hull], 255)

    # UNIONE
    mask_b_final = np.concatenate((output_up, mask_b_cent, output_down), axis=0)
    mask_a = cv2.flip(mask_b_final, 1)

    transl = [-transl[0], transl[1]]
    return mask_a, mask_b_final, transl


def align_masks(masks, transl, spatial_binning):
    # Serve per correggere e allineare le quattro maschere, tenendo conto della dimensione e posizione vertical del cuore
    masks_to_check = [masks[2], masks[3]]

    # Calcolo della coordinata y più alta (parte superiore del cuore) e dell'altezza del cuore
    min_ys = []
    heights = []
    min_xs_at_min_y = []  # x corrispondente al fondo

    for m in masks_to_check:
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnt = max(contours, key=cv2.contourArea)  # prende il contorno più grande
        cont_list = cnt.reshape(-1, 2)

        min_y = min(y for _, y in cont_list)
        max_y = max(y for _, y in cont_list)
        heart_h = max_y - min_y
        xs_at_min_y = [x for (x, y) in cont_list if y == min_y]
        mean_x_at_min_y = int(np.mean(xs_at_min_y))

        min_ys.append(min_y)
        heights.append(heart_h)
        min_xs_at_min_y.append(mean_x_at_min_y)

    # Faccio un check sulla differenza in altezza tra i due oggetti in termini di pixel definendo due soglie
    diff = heights[0] - heights[1]
    mean_h = np.mean(heights) * spatial_binning
    var_2 = int(mean_h * 0.02)
    var_10 = int(mean_h * 0.10)

    var = np.abs(diff)

    if var <= var_2:  # se la differenza in altezza è minore del 2% dell'altezza media

        it = var // 2
        if diff < 0:  # la tre vede un cuore più piccolo e anche la 1
            mask_3 = masks[2]
            mask_1 = masks[0]
            mask_4 = cv2.erode(masks[3], np.ones((3, 3), np.uint8), iterations=it)
            mask_2 = cv2.erode(masks[1], np.ones((3, 3), np.uint8), iterations=it)
        elif diff > 0:
            mask_3 = cv2.erode(masks[2], np.ones((3, 3), np.uint8), iterations=it)
            mask_1 = cv2.erode(masks[0], np.ones((3, 3), np.uint8), iterations=it)
            mask_4 = masks[3]
            mask_2 = masks[1]
        else:
            mask_3 = masks[2]
            mask_1 = masks[0]
            mask_4 = masks[3]
            mask_2 = masks[1]

    elif var <= var_10:  # se la differenza in altezza è minore del 5% dell'altezza media
        it = var // 4

        if diff < 0:  # la tre vede un cuore più basso e anche la 1
            mask_3 = cv2.dilate(masks[2], np.ones((3, 3), np.uint8), iterations=it)
            mask_1 = cv2.dilate(masks[0], np.ones((3, 3), np.uint8), iterations=it)
            mask_4 = cv2.erode(masks[3], np.ones((3, 3), np.uint8), iterations=it)
            mask_2 = cv2.erode(masks[1], np.ones((3, 3), np.uint8), iterations=it)
        elif diff > 0:
            mask_3 = cv2.erode(masks[2], np.ones((3, 3), np.uint8), iterations=it)
            mask_1 = cv2.erode(masks[0], np.ones((3, 3), np.uint8), iterations=it)
            mask_4 = cv2.dilate(masks[3], np.ones((3, 3), np.uint8), iterations=it)
            mask_2 = cv2.dilate(masks[1], np.ones((3, 3), np.uint8), iterations=it)
    else:
        return -1, None, None, None, None, None

    # Correzione della traslazione verticale
    diff_y_min = min_ys[0] - min_ys[1]

    # #c'è un problema qui controlla
    if diff_y_min <= 0:  # se la maschera 3 è più in alto
        M = np.float32([[1, 0, 0],
                        [0, 1, diff_y_min]])
        mask_3 = cv2.warpAffine(masks[2], M, (masks[2].shape[0], masks[2].shape[1]))
        mask_1 = cv2.warpAffine(masks[0], M, (masks[2].shape[0], masks[2].shape[1]))
        transl[0][1] += int(diff_y_min)
        transl[2][1] += int(diff_y_min)
        y_0 = min_ys[1]

    elif diff_y_min > 0:  # se la maschera 4 è più in alto la trasliamo in basso
        M = np.float32([[1, 0, 0],
                        [0, 1, diff_y_min]])
        mask_4 = cv2.warpAffine(masks[3], M, (masks[2].shape[0], masks[2].shape[1]))
        mask_2 = cv2.warpAffine(masks[1], M, (masks[2].shape[0], masks[2].shape[1]))
        transl[3][1] += int(diff_y_min)
        transl[1][1] += int(diff_y_min)
        y_0 = min_ys[0]

        # ---- correzione traslazione orizzontale ----
    diff_x_max = min_xs_at_min_y[0] - min_xs_at_min_y[1]

    if diff_x_max < 0:  # mask_3 più a sinistra → la sposto a destra
        M = np.float32([[1, 0, -diff_x_max], [0, 1, 0]])
        M1 = np.float32([[1, 0, diff_x_max], [0, 1, 0]])
        mask_3 = cv2.warpAffine(mask_3, M, (mask_3.shape[1], mask_3.shape[0]))
        mask_1 = cv2.warpAffine(mask_1, M1, (mask_1.shape[1], mask_1.shape[0]))
        transl[0][0] -= np.abs(diff_x_max)
        transl[2][0] += np.abs(diff_x_max)

    elif diff_x_max > 0:  # mask_4 più a sinistra → la sposto a destra
        M = np.float32([[1, 0, diff_x_max], [0, 1, 0]])
        M1 = np.float32([[1, 0, -diff_x_max], [0, 1, 0]])
        mask_4 = cv2.warpAffine(mask_4, M, (mask_4.shape[1], mask_4.shape[0]))
        mask_2 = cv2.warpAffine(mask_2, M1, (mask_2.shape[1], mask_2.shape[0]))
        transl[1][0] -= diff_x_max
        transl[3][0] += diff_x_max

    #print(transl)
    masks = [mask_1, mask_2, mask_3, mask_4]
    """for i, mask in enumerate(masks):
        tiff.imwrite(f'mask_{i+1}.tif', mask)"""

    return 1, mask_1, mask_2, mask_3, mask_4, transl, y_0


def align_masks_apex(masks, transl, spatial_binning):
    # Serve per correggere e allineare le quattro maschere, tenendo conto della dimensione e posizione vertical del cuore
    masks_to_check = [masks[2], masks[3]]

    # Calcolo della coordinata y più alta (parte superiore del cuore) e dell'altezza del cuore
    max_ys = []
    heights = []

    min_xs_at_max_y = []

    for m in masks_to_check:
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnt = max(contours, key=cv2.contourArea)  # prende il contorno più grande
        cont_list = cnt.reshape(-1, 2)

        min_y = min(y for _, y in cont_list)
        max_y = max(y for _, y in cont_list)

        heart_h = max_y - min_y
        xs_at_max_y = [x for (x, y) in cont_list if y == max_y]
        mean_x_at_max_y = int(np.mean(xs_at_max_y))

        max_ys.append(max_y)
        heights.append(heart_h)
        min_xs_at_max_y.append(mean_x_at_max_y)

    # Faccio un check sulla differenza in altezza tra i due oggetti in termini di pixel definendo due soglie
    diff = heights[0] - heights[1]
    mean_h = np.mean(heights) #* spatial_binning #???????????????????
    var_2 = int(mean_h * 0.02)
    var_10 = int(mean_h * 0.10)

    var = np.abs(diff)

    if var <= var_2:  # se la differenza in altezza è minore del 2% dell'altezza media

        it = var // 2
        if diff < 0:  # la tre vede un cuore più piccolo e anche la 1
            mask_3 = masks[2]
            mask_1 = masks[0]
            mask_4 = cv2.erode(masks[3], np.ones((3, 3), np.uint8), iterations=it)
            mask_2 = cv2.erode(masks[1], np.ones((3, 3), np.uint8), iterations=it)
        elif diff > 0:
            mask_3 = cv2.erode(masks[2], np.ones((3, 3), np.uint8), iterations=it)
            mask_1 = cv2.erode(masks[0], np.ones((3, 3), np.uint8), iterations=it)
            mask_4 = masks[3]
            mask_2 = masks[1]
        else:
            mask_3 = masks[2]
            mask_1 = masks[0]
            mask_4 = masks[3]
            mask_2 = masks[1]

    elif var <= var_10:  # se la differenza in altezza è minore del 5% dell'altezza media
        it = var // 4

        if diff < 0:  # la tre vede un cuore più basso e anche la 1
            mask_3 = cv2.dilate(masks[2], np.ones((3, 3), np.uint8), iterations=it)
            mask_1 = cv2.dilate(masks[0], np.ones((3, 3), np.uint8), iterations=it)
            mask_4 = cv2.erode(masks[3], np.ones((3, 3), np.uint8), iterations=it)
            mask_2 = cv2.erode(masks[1], np.ones((3, 3), np.uint8), iterations=it)
        elif diff > 0:
            mask_3 = cv2.erode(masks[2], np.ones((3, 3), np.uint8), iterations=it)
            mask_1 = cv2.erode(masks[0], np.ones((3, 3), np.uint8), iterations=it)
            mask_4 = cv2.dilate(masks[3], np.ones((3, 3), np.uint8), iterations=it)
            mask_2 = cv2.dilate(masks[1], np.ones((3, 3), np.uint8), iterations=it)
    else:
        # Seven fields are required by every caller, also on failure.
        return -1, None, None, None, None, None, None

    # Correzione della traslazione verticale
    diff_y_max = max_ys[1] - max_ys[0]

    # #c'è un problema qui controlla
    if diff_y_max <= 0:  # se la maschera 3 è più in alto
        M = np.float32([[1, 0, 0],
                        [0, 1, diff_y_max]])
        mask_3 = cv2.warpAffine(masks[2], M, (masks[2].shape[0], masks[2].shape[1]))
        mask_1 = cv2.warpAffine(masks[0], M, (masks[2].shape[0], masks[2].shape[1]))
        transl[0][1] += int(diff_y_max)
        transl[2][1] += int(diff_y_max)
        y_0 = max_ys[1]

    elif diff_y_max > 0:  # se la maschera 4 è più in alto la trasliamo in basso
        M = np.float32([[1, 0, 0],
                        [0, 1, diff_y_max]])
        mask_4 = cv2.warpAffine(masks[3], M, (masks[2].shape[0], masks[2].shape[1]))
        mask_2 = cv2.warpAffine(masks[1], M, (masks[2].shape[0], masks[2].shape[1]))
        transl[3][1] += int(diff_y_max)
        transl[1][1] += int(diff_y_max)
        y_0 = max_ys[0]

        # ---- correzione traslazione orizzontale ----
    diff_x_max = min_xs_at_max_y[0] - min_xs_at_max_y[1]

    if diff_x_max < 0:  # mask_3 più a sinistra → la sposto a destra
        M = np.float32([[1, 0, -diff_x_max], [0, 1, 0]])
        M1 = np.float32([[1, 0, diff_x_max], [0, 1, 0]])
        mask_3 = cv2.warpAffine(mask_3, M, (mask_3.shape[1], mask_3.shape[0]))
        mask_1 = cv2.warpAffine(mask_1, M1, (mask_1.shape[1], mask_1.shape[0]))
        transl[0][0] -= np.abs(diff_x_max)
        transl[2][0] += np.abs(diff_x_max)

    elif diff_x_max > 0:  # mask_4 più a sinistra → la sposto a destra
        M = np.float32([[1, 0, diff_x_max], [0, 1, 0]])
        M1 = np.float32([[1, 0, -diff_x_max], [0, 1, 0]])
        mask_4 = cv2.warpAffine(mask_4, M, (mask_4.shape[1], mask_4.shape[0]))
        mask_2 = cv2.warpAffine(mask_2, M1, (mask_2.shape[1], mask_2.shape[0]))
        transl[1][0] -= diff_x_max
        transl[3][0] += diff_x_max

    return 1, mask_1, mask_2, mask_3, mask_4,  transl, y_0


def translate_stack(stack, translation):
    dx, dy = translation  # traslazione lungo x e y
    rows, cols = stack.shape[1:3]  # altezza e larghezza di ogni frame
    M = np.float32([
        [1, 0, dx],
        [0, 1, dy]
    ])
    translated_frames = []
    for frame in stack:
        # Applica la traslazione al singolo frame
        translated_frame = cv2.warpAffine(frame, M, (cols, rows))
        translated_frames.append(translated_frame)

    translated_stack = np.array(translated_frames)

    return translated_stack.astype(np.float32)


def extract_roi(frame, roi_size, center, roi_coords):
    # Funzione per estrarre una roi da un frame
    x = roi_coords[0]
    y = roi_coords[1]

    if center == True:
        # Calcola il centro del frame
        center_x, center_y = frame.shape[1] // 2, frame.shape[0] // 2
        half_size = roi_size // 4

        # Estrai la regione
        region = frame[center_y - half_size:center_y + half_size, center_x - half_size:center_x + half_size]

    else:
        # valuta se le coordinate sono il centro o il vertice in alto a sx
        region = frame[y:y + roi_size[1], x:x + roi_size[0]]

    return region


def roi_intensities(stack, center, roi_coords=(96, 96), roi_size=10):
    # Funzione per calcolare l'intensità media per ogni frame di uno stack
    intensities = []

    for frame in stack:
        if center:
            roi_size = stack[0].shape[0]
            region = extract_roi(frame, roi_size, center, roi_coords)
        else:
            region = extract_roi(frame, roi_size, center, roi_coords)

        mean_intensity = np.mean(region)
        intensities.append(mean_intensity)

    return intensities


def remove_spikes(stack):
    signal = roi_intensities(stack, center=True)
    spikes_idx = []

    for idx, pt in enumerate(signal):
        if idx == 0:
            mean = np.mean([signal[idx + 1], signal[idx + 2], signal[idx + 3], signal[idx + 4]])
        elif idx == 1:
            mean = np.mean([signal[idx - 1], signal[idx + 1], signal[idx + 2], signal[idx + 3]])
        elif idx == len(signal) - 2:
            mean = np.mean([signal[idx + 1], signal[idx - 1], signal[idx - 2], signal[idx - 3]])
        elif idx == len(signal) - 1:
            mean = np.mean([signal[idx - 1], signal[idx - 2], signal[idx - 3], signal[idx - 4]])
        else:
            mean = np.mean([signal[idx + 1], signal[idx + 2], signal[idx - 1], signal[idx - 2]])

        if pt - mean > 0.006 * mean:
            spikes_idx.append(idx)

    corrected_stack = stack.copy()
    for idx in spikes_idx:
        if idx == 0:
            corrected_stack[idx] = corrected_stack[idx + 1]
        elif idx == len(stack) - 1:
            corrected_stack[idx] = corrected_stack[idx - 1]
        else:
            corrected_stack[idx] = ((corrected_stack[idx - 1] + corrected_stack[idx + 1]) / 2)

    return corrected_stack


def compute_roi_coords(roi_pos, roi_size):
    x_roi = round(roi_pos.x())
    y_roi = round(roi_pos.y())
    w_roi = round(roi_size.x())
    h_roi = round(roi_size.y())

    return x_roi, y_roi, w_roi, h_roi









# Legacy class names retained for compatibility with existing callers.
StackProcessThread = StackProcessingWorker
