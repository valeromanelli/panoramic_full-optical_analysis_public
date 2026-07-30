"""Preprocessing, mask generation, spatial registration, and ROI utilities for four-camera stacks."""

from PyQt6.QtCore import QThread, pyqtSignal
import cv2
import numpy as np
import ftn_frequency_analysis as freq
import math


class StackProcessThread(QThread):
    """Worker that preprocesses, masks, and spatially aligns four camera stacks."""
    processing_finished_signal = pyqtSignal(int, object, object, object, object, object, object)
    def __init__(self, parent=None):
        """Initialize the preprocessing worker with access to the main application state."""
        super().__init__(parent)
        self.parent = parent

    def run(self):
        # Apply optional spatial binning.
        """Execute the complete four-camera preprocessing pipeline.
        
        The method applies spatial binning, estimates the pacing-dependent peak
        spacing, generates paired heart masks, aligns the four views at the apex,
        translates the stacks, removes temporal spikes, and emits masked float32 data.
        """
        imm1 = apply_binning(self.parent.data[0], self.parent.s_bin_factor)
        imm2 = apply_binning(self.parent.data[1], self.parent.s_bin_factor)
        imm3 = apply_binning(self.parent.data[2], self.parent.s_bin_factor)
        imm4 = apply_binning(self.parent.data[3], self.parent.s_bin_factor)
        data = [imm1, imm2, imm3, imm4]

        signal = roi_intensities(imm1, center=True)
        signal = np.asarray(signal)
        if self.parent.is_opt_stim and self.parent.data_infos["stimulation frames"] > 20:
            pre_signal = signal[self.parent.frame_phase == 0]
            stim_signal = signal[self.parent.frame_phase == 1]
            post_signal = signal[self.parent.frame_phase == 2]
            pre_frequency = (
                freq.compute_signal_frequency(np.asarray(pre_signal))[0]
                if pre_signal.size > 0
                else np.nan
            )
            stim_frequency = freq.compute_signal_frequency(np.asarray(stim_signal))[0]
            post_frequency = (
                freq.compute_signal_frequency(np.asarray(post_signal))[0]
                if post_signal.size > 0
                else np.nan
            )
            h_thresh_pre = self.parent.frame_rate // math.ceil(pre_frequency) if pre_frequency else np.nan
            h_thresh_stim = self.parent.frame_rate // math.ceil(stim_frequency) if stim_frequency else np.nan
            h_thresh_post = self.parent.frame_rate // math.ceil(post_frequency) if post_frequency else np.nan
            h_threshold_value = [h_thresh_pre, h_thresh_stim, h_thresh_post]
        else:
            signal_frequency, _, _ = freq.compute_signal_frequency(signal)
            h_threshold_value = self.parent.frame_rate // math.ceil(signal_frequency)

        # Generate paired foreground masks.
        mask1, mask3, translation1 = create_masks(data[0][0], data[2][0])
        mask2, mask4, translation2 = create_masks(data[1][0], data[3][0])
        masks = [mask1, mask2, mask3, mask4]
        translations = [translation1, translation2, [0, 0], [0, 0]]

        # Align and regularise the four masks.
        ret, mask1_aligned, mask2_aligned, mask3_aligned, mask4_aligned, translations, y0 = align_masks_apex(masks,
                                                                                                        translations,
                                                                                                        self.parent.s_bin_factor)
        masks_aligned = [mask1_aligned, mask2_aligned, mask3_aligned, mask4_aligned]
        if ret < 0:
            self.processing_finished_signal.emit(-1, None, None, None, None, None, None)
            self.quit()
            return

        mask_data = []
        raw_data = []
        for idx, stack in enumerate(data):
            mask = masks_aligned[idx] / 255.0
            mask_data.append(mask)

            translated_stack = translate_stack(stack, translations[idx])
            corrected_stack = remove_spikes(translated_stack)

            masked_raw_stack = corrected_stack * mask[np.newaxis]
            raw_data.append(masked_raw_stack.astype(np.float32))

        self.processing_finished_signal.emit(1, mask_data, raw_data, h_threshold_value, masks_aligned, y0, translations)

        self.quit()


def apply_binning(image, spatial_binning=1):
    # Preserve the original stack when no spatial binning is requested.
    """Downsample every frame by an integer spatial-binning factor using area interpolation."""
    if spatial_binning == 1:
        return image

    new_width = image.shape[1] // spatial_binning
    new_height = image.shape[2] // spatial_binning

    binned = []
    for idx in range(image.shape[0]):
        binned_frame = cv2.resize(
            image[idx], (new_height, new_width), interpolation=cv2.INTER_AREA
        )
        binned.append(binned_frame)
    binned = np.array(binned)

    return binned


def create_masks(img_a, img_b, oversampling_factor=1):
    """Register a mirrored camera pair and generate matched foreground masks.
    
    Translations are selected by exhaustive normalized template correlation. Otsu
    thresholding, median filtering, erosion, and local convex hulls are then used
    to obtain smooth heart masks for the two views.
    """
    if oversampling_factor != 1:
        new_size = (img_a.shape[1] * oversampling_factor, img_a.shape[0] * oversampling_factor)
        img_a = cv2.resize(img_a, new_size, interpolation=cv2.INTER_CUBIC)
        img_b = cv2.resize(img_b, new_size, interpolation=cv2.INTER_CUBIC)
    img_a_uint8 = (img_a / 256).astype(np.uint8)
    img_a_flip = cv2.flip(img_a_uint8, 1)  # Mirror the first camera because paired views are acquired symmetrically.

    img_b_uint8 = (img_b / 256).astype(np.uint8)

    # ALLINEAMENTO: di quanti pixel devo traslare img_a per ottenere il miglior allineamento possibile
    rows = []
    for dx in range(-30*oversampling_factor, 31*oversampling_factor):
        for dy in range(-30*oversampling_factor, 31*oversampling_factor):
            M = np.float32([[1, 0, dx],
                            [0, 1, dy]])  # Translate the image by dx and dy pixels.
            img = cv2.warpAffine(img_a_flip, M, (img_a.shape[0], img_a.shape[1]))
            result = cv2.matchTemplate(img, img_b_uint8, cv2.TM_CCORR_NORMED)
            row = [dx, dy, float(result[0][0])]
            rows.append(row)

    # Select the translation that maximises normalised cross-correlation.
    matrix = np.array(rows)
    idx_max = np.argmax(matrix[:, 2])
    transl = matrix[idx_max, :2]
    transl = list(transl)

    # Apply the estimated translation.
    M = np.float32([[1, 0, transl[0]],
                    [0, 1, transl[1]]])
    img_a_new = cv2.warpAffine(img_a_flip, M, (img_a.shape[0], img_a.shape[1]))

    # Create a binary foreground mask.
    mean = np.mean(np.stack([img_b_uint8, img_a_new]), axis=0).astype(np.uint8)

    threshold = 0
    _, mask = cv2.threshold(mean, threshold, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # The heart foreground is white and the background is black.

    # Remove isolated noise and slightly contract the foreground region.
    mask_c = cv2.medianBlur(mask, 11)
    mask_b = cv2.erode(mask_c, np.ones((3, 3), np.uint8), iterations=1)

    # Select the largest external contour as the heart region.
    cont, _ = cv2.findContours(mask_b, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnt = max(cont, key=cv2.contourArea)
    cont_list = cnt.reshape(-1, 2)

    # Measure the vertical extent of the heart contour.
    min_y = min(y for _, y in cont_list)
    max_y = max(y for _, y in cont_list)
    heart_len = max_y - min_y

    # Divide the mask into upper, central, and lower regions.
    # The upper and lower regions are convexified independently.
    
    
    id_up = min_y + int(0.25 * heart_len)
    id_down = max_y - int(0.25 * heart_len)

    mask_b_up = mask_b[:id_up, :]
    mask_b_cent = mask_b[id_up:id_down, :]
    mask_b_down = mask_b[id_down:, :]

    # Regularise the upper and lower contours with convex hulls.
    
    # Upper region.
    contours, _ = cv2.findContours(mask_b_up, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    output_up = np.zeros_like(mask_b_up)
    for cnt in contours:
        hull = cv2.convexHull(cnt)
        cv2.fillPoly(output_up, [hull], 255)
    

    # Lower region.
    countours_d, _ = cv2.findContours(mask_b_down, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    output_down = np.zeros_like(mask_b_down)
    for cnt in countours_d:
        hull = cv2.convexHull(cnt)
        cv2.fillPoly(output_down, [hull], 255)

    # Reassemble the complete mask.
    mask_b_final = np.concatenate((output_up, mask_b_cent, output_down), axis=0)
    mask_a = cv2.flip(mask_b_final, 1)

    transl = [-transl[0], transl[1]]
    return mask_a, mask_b_final, transl


def align_masks(masks, transl, spatial_binning):
    # Align mask pairs according to heart dimensions and landmark positions.
    """Align four camera masks using the upper boundary of the paired lateral views.
    
    Small height differences are compensated by erosion or dilation. The masks
    are then translated vertically and horizontally, and the translation vectors
    are updated accordingly.
    """
    masks_to_check = [masks[2], masks[3]]

    # Extract contour landmarks and heart heights from cameras 3 and 4.
    min_ys = []
    heights = []
    min_xs_at_min_y = []  # x corrispondente al fondo

    for m in masks_to_check:
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnt = max(contours, key=cv2.contourArea)
        cont_list = cnt.reshape(-1, 2)

        min_y = min(y for _, y in cont_list)
        max_y = max(y for _, y in cont_list)
        heart_h = max_y - min_y
        xs_at_min_y = [x for (x, y) in cont_list if y == min_y]
        mean_x_at_min_y = int(np.mean(xs_at_min_y))

        min_ys.append(min_y)
        heights.append(heart_h)
        min_xs_at_min_y.append(mean_x_at_min_y)

    # Compare heart heights using two relative tolerance levels.
    diff = heights[0] - heights[1]
    mean_h = np.mean(heights) * spatial_binning
    var_2 = int(mean_h * 0.02)
    var_10 = int(mean_h * 0.10)

    var = np.abs(diff)

    if var <= var_2:  # Small differences are corrected by eroding the larger mask.

        it = var // 2
        if diff < 0:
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

    elif var <= var_10:  # Moderate differences use balanced dilation and erosion.
        it = var // 4

        if diff < 0:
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

    # Correct vertical alignment.
    diff_y_min = min_ys[0] - min_ys[1]

    
    if diff_y_min <= 0:
        M = np.float32([[1, 0, 0],
                        [0, 1, diff_y_min]])
        mask_3 = cv2.warpAffine(masks[2], M, (masks[2].shape[0], masks[2].shape[1]))
        mask_1 = cv2.warpAffine(masks[0], M, (masks[2].shape[0], masks[2].shape[1]))
        transl[0][1] += int(diff_y_min)
        transl[2][1] += int(diff_y_min)
        y_0 = min_ys[1]

    elif diff_y_min > 0:
        M = np.float32([[1, 0, 0],
                        [0, 1, diff_y_min]])
        mask_4 = cv2.warpAffine(masks[3], M, (masks[2].shape[0], masks[2].shape[1]))
        mask_2 = cv2.warpAffine(masks[1], M, (masks[2].shape[0], masks[2].shape[1]))
        transl[3][1] += int(diff_y_min)
        transl[1][1] += int(diff_y_min)
        y_0 = min_ys[0]

        # Correct horizontal alignment at the selected landmark.
    diff_x_max = min_xs_at_min_y[0] - min_xs_at_min_y[1]

    if diff_x_max < 0:
        M = np.float32([[1, 0, -diff_x_max], [0, 1, 0]])
        M1 = np.float32([[1, 0, diff_x_max], [0, 1, 0]])
        mask_3 = cv2.warpAffine(mask_3, M, (mask_3.shape[1], mask_3.shape[0]))
        mask_1 = cv2.warpAffine(mask_1, M1, (mask_1.shape[1], mask_1.shape[0]))
        transl[0][0] -= np.abs(diff_x_max)
        transl[2][0] += np.abs(diff_x_max)

    elif diff_x_max > 0:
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
    # Align mask pairs according to heart dimensions and landmark positions.
    """Align four camera masks using the apex position of the paired lateral views.
    
    The function adjusts mask height by morphology, aligns the lowest contour
    points, updates camera translations, and returns the common apex coordinate.
    """
    masks_to_check = [masks[2], masks[3]]

    # Extract contour landmarks and heart heights from cameras 3 and 4.
    max_ys = []
    heights = []

    min_xs_at_max_y = []

    for m in masks_to_check:
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnt = max(contours, key=cv2.contourArea)
        cont_list = cnt.reshape(-1, 2)

        min_y = min(y for _, y in cont_list)
        max_y = max(y for _, y in cont_list)

        heart_h = max_y - min_y
        xs_at_max_y = [x for (x, y) in cont_list if y == max_y]
        mean_x_at_max_y = int(np.mean(xs_at_max_y))

        max_ys.append(max_y)
        heights.append(heart_h)
        min_xs_at_max_y.append(mean_x_at_max_y)

    # Compare heart heights using two relative tolerance levels.
    diff = heights[0] - heights[1]
    mean_h = np.mean(heights) #* spatial_binning #???????????????????
    var_2 = int(mean_h * 0.02)
    var_10 = int(mean_h * 0.10)

    var = np.abs(diff)

    if var <= var_2:  # Small differences are corrected by eroding the larger mask.

        it = var // 2
        if diff < 0:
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

    elif var <= var_10:  # Moderate differences use balanced dilation and erosion.
        it = var // 4

        if diff < 0:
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

    # Correct vertical alignment.
    diff_y_max = max_ys[1] - max_ys[0]

    
    if diff_y_max <= 0:
        M = np.float32([[1, 0, 0],
                        [0, 1, diff_y_max]])
        mask_3 = cv2.warpAffine(masks[2], M, (masks[2].shape[0], masks[2].shape[1]))
        mask_1 = cv2.warpAffine(masks[0], M, (masks[2].shape[0], masks[2].shape[1]))
        transl[0][1] += int(diff_y_max)
        transl[2][1] += int(diff_y_max)
        y_0 = max_ys[1]

    elif diff_y_max > 0:
        M = np.float32([[1, 0, 0],
                        [0, 1, diff_y_max]])
        mask_4 = cv2.warpAffine(masks[3], M, (masks[2].shape[0], masks[2].shape[1]))
        mask_2 = cv2.warpAffine(masks[1], M, (masks[2].shape[0], masks[2].shape[1]))
        transl[3][1] += int(diff_y_max)
        transl[1][1] += int(diff_y_max)
        y_0 = max_ys[0]

        # Correct horizontal alignment at the selected landmark.
    diff_x_max = min_xs_at_max_y[0] - min_xs_at_max_y[1]

    if diff_x_max < 0:
        M = np.float32([[1, 0, -diff_x_max], [0, 1, 0]])
        M1 = np.float32([[1, 0, diff_x_max], [0, 1, 0]])
        mask_3 = cv2.warpAffine(mask_3, M, (mask_3.shape[1], mask_3.shape[0]))
        mask_1 = cv2.warpAffine(mask_1, M1, (mask_1.shape[1], mask_1.shape[0]))
        transl[0][0] -= np.abs(diff_x_max)
        transl[2][0] += np.abs(diff_x_max)

    elif diff_x_max > 0:
        M = np.float32([[1, 0, diff_x_max], [0, 1, 0]])
        M1 = np.float32([[1, 0, -diff_x_max], [0, 1, 0]])
        mask_4 = cv2.warpAffine(mask_4, M, (mask_4.shape[1], mask_4.shape[0]))
        mask_2 = cv2.warpAffine(mask_2, M1, (mask_2.shape[1], mask_2.shape[0]))
        transl[1][0] -= diff_x_max
        transl[3][0] += diff_x_max

    return 1, mask_1, mask_2, mask_3, mask_4,  transl, y_0


def translate_stack(stack, translation):
    """Apply one fixed ``(dx, dy)`` translation to every frame of a stack."""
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
    """Extract a centered or explicitly positioned rectangular region from one frame."""
    x = roi_coords[0]
    y = roi_coords[1]

    if center == True:
        # Calcola il centro del frame
        center_x, center_y = frame.shape[1] // 2, frame.shape[0] // 2
        half_size = roi_size // 4

        # Extract the requested region.
        region = frame[center_y - half_size:center_y + half_size, center_x - half_size:center_x + half_size]

    else:
        # Interpret coordinates as the ROI origin when centre mode is disabled.
        region = frame[y:y + roi_size[1], x:x + roi_size[0]]

    return region


def roi_intensities(stack, center, roi_coords=(96, 96), roi_size=10):
    # Compute mean ROI intensity for every frame.
    """Return the mean intensity of the selected ROI for every frame in a stack."""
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
    """Replace abrupt global-intensity spike frames using adjacent frames.
    
    A frame is marked as a spike when its mean intensity exceeds a local
    four-neighbour estimate by more than 0.6%.
    """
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
    """Convert floating-point PyQtGraph ROI geometry to integer pixel coordinates."""
    x_roi = round(roi_pos.x())
    y_roi = round(roi_pos.y())
    w_roi = round(roi_size.x())
    h_roi = round(roi_size.y())

    return x_roi, y_roi, w_roi, h_roi








