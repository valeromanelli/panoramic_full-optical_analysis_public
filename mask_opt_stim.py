import os
import numpy as np
import tifffile as tif
from skimage import exposure
import cv2


def extract_roi(frame, roi_size, center, roi_coords):
    x, y = roi_coords

    if center:
        center_x, center_y = frame.shape[1] // 2, frame.shape[0] // 2
        half_size = roi_size // 4
        region = frame[
            center_y - half_size:center_y + half_size,
            center_x - half_size:center_x + half_size
        ]
    else:
        region = frame[y:y + roi_size[1], x:x + roi_size[0]]

    return region


def roi_intensities(stack, center, roi_coords=(96, 96), roi_size=10):
    intensities = []

    for frame in stack:
        if center:
            roi_size = stack[0].shape[0]
        region = extract_roi(frame, roi_size, center, roi_coords)
        intensities.append(np.mean(region))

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
            corrected_stack[idx] = (corrected_stack[idx - 1] + corrected_stack[idx + 1]) / 2

    return corrected_stack


def create_masks(img_a, img_b):
    img_a_uint8 = (img_a / 256).astype(np.uint8)
    img_a_flip = cv2.flip(img_a_uint8, 1)

    img_b_uint8 = (img_b / 256).astype(np.uint8)

    rows = []
    for dx in range(-30, 31):
        for dy in range(-30, 31):
            M = np.float32([[1, 0, dx], [0, 1, dy]])
            shifted = cv2.warpAffine(img_a_flip, M, (img_a.shape[1], img_a.shape[0]))
            result = cv2.matchTemplate(shifted, img_b_uint8, cv2.TM_CCORR_NORMED)
            rows.append([dx, dy, float(result[0][0])])

    matrix = np.array(rows)
    idx_max = np.argmax(matrix[:, 2])
    transl = list(matrix[idx_max, :2])

    M = np.float32([[1, 0, transl[0]], [0, 1, transl[1]]])
    img_a_new = cv2.warpAffine(img_a_flip, M, (img_a.shape[1], img_a.shape[0]))

    mean = np.mean(np.stack([img_b_uint8, img_a_new]), axis=0).astype(np.uint8)

    _, mask = cv2.threshold(mean, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    mask_c = cv2.medianBlur(mask, 11)
    mask_b = cv2.erode(mask_c, np.ones((3, 3), np.uint8), iterations=1)

    cont, _ = cv2.findContours(mask_b, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnt = max(cont, key=cv2.contourArea)
    cont_list = cnt.reshape(-1, 2)

    min_y = min(y for _, y in cont_list)
    max_y = max(y for _, y in cont_list)
    heart_len = max_y - min_y

    id_up = min_y + int(0.25 * heart_len)
    id_down = max_y - int(0.25 * heart_len)

    mask_b_up = mask_b[:id_up, :]
    mask_b_cent = mask_b[id_up:id_down, :]
    mask_b_down = mask_b[id_down:, :]

    contours_up, _ = cv2.findContours(mask_b_up, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    output_up = np.zeros_like(mask_b_up)
    for cnt in contours_up:
        hull = cv2.convexHull(cnt)
        cv2.fillPoly(output_up, [hull], 255)

    contours_down, _ = cv2.findContours(mask_b_down, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    output_down = np.zeros_like(mask_b_down)
    for cnt in contours_down:
        hull = cv2.convexHull(cnt)
        cv2.fillPoly(output_down, [hull], 255)

    mask_b_final = np.concatenate((output_up, mask_b_cent, output_down), axis=0)
    mask_a = cv2.flip(mask_b_final, 1)

    transl = [-transl[0], transl[1]]

    return mask_a, mask_b_final, transl


def align_masks_apex(masks, transl, spatial_binning):
    masks_to_check = [masks[2], masks[3]]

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

    diff = heights[0] - heights[1]
    mean_h = np.mean(heights) * spatial_binning
    var_2 = int(mean_h * 0.02)
    var_10 = int(mean_h * 0.10)
    var = np.abs(diff)

    if var <= var_2:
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
            mask_1, mask_2, mask_3, mask_4 = masks[0], masks[1], masks[2], masks[3]

    elif var <= var_10:
        it = var // 4
        if diff < 0:
            mask_3 = cv2.dilate(masks[2], np.ones((3, 3), np.uint8), iterations=it)
            mask_1 = cv2.dilate(masks[0], np.ones((3, 3), np.uint8), iterations=it)
            mask_4 = cv2.erode(masks[3], np.ones((3, 3), np.uint8), iterations=it)
            mask_2 = cv2.erode(masks[1], np.ones((3, 3), np.uint8), iterations=it)
        else:
            mask_3 = cv2.erode(masks[2], np.ones((3, 3), np.uint8), iterations=it)
            mask_1 = cv2.erode(masks[0], np.ones((3, 3), np.uint8), iterations=it)
            mask_4 = cv2.dilate(masks[3], np.ones((3, 3), np.uint8), iterations=it)
            mask_2 = cv2.dilate(masks[1], np.ones((3, 3), np.uint8), iterations=it)
    else:
        return -1, None, None, None, None, None, None

    diff_y_max = max_ys[1] - max_ys[0]

    if diff_y_max <= 0:
        M = np.float32([[1, 0, 0], [0, 1, diff_y_max]])
        mask_3 = cv2.warpAffine(mask_3, M, (mask_3.shape[1], mask_3.shape[0]))
        mask_1 = cv2.warpAffine(mask_1, M, (mask_1.shape[1], mask_1.shape[0]))
        transl[0][1] += int(diff_y_max)
        transl[2][1] += int(diff_y_max)
        y_0 = max_ys[1]
    else:
        M = np.float32([[1, 0, 0], [0, 1, diff_y_max]])
        mask_4 = cv2.warpAffine(mask_4, M, (mask_4.shape[1], mask_4.shape[0]))
        mask_2 = cv2.warpAffine(mask_2, M, (mask_2.shape[1], mask_2.shape[0]))
        transl[3][1] += int(diff_y_max)
        transl[1][1] += int(diff_y_max)
        y_0 = max_ys[0]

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

    return 1, mask_1, mask_2, mask_3, mask_4, transl, y_0


def translate_stack(stack, translation):
    dx, dy = translation
    rows, cols = stack.shape[1:3]

    M = np.float32([
        [1, 0, dx],
        [0, 1, dy]
    ])

    translated_frames = []
    for frame in stack:
        translated_frame = cv2.warpAffine(frame, M, (cols, rows))
        translated_frames.append(translated_frame)

    return np.array(translated_frames, dtype=np.float32)


def build_pattern_mask(frame, heart_mask, min_area, percentile=95):
    signal_pixels = frame[heart_mask]
    signal_pixels = signal_pixels[signal_pixels > 0]

    pattern_mask = np.zeros_like(frame, dtype=np.uint8)

    if len(signal_pixels) == 0:
        return pattern_mask

    signal_eq = exposure.equalize_hist(signal_pixels)
    thr = np.percentile(signal_eq, percentile)

    bright_mask = np.zeros_like(frame, dtype=np.uint8)
    bright_mask[heart_mask] = (signal_eq > thr).astype(np.uint8)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        bright_mask,
        connectivity=8
    )

    filtered_mask = np.zeros_like(bright_mask, dtype=bool)

    for lab in range(1, num_labels):
        area = stats[lab, cv2.CC_STAT_AREA]
        if area >= min_area:
            filtered_mask |= (labels == lab)

    pattern_mask[filtered_mask] = 255
    return pattern_mask


def build_contour_mask(aligned_mask, contour_value=100):
    contour_mask = np.zeros_like(aligned_mask, dtype=np.uint8)
    contours, _ = cv2.findContours(aligned_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(contour_mask, contours, -1, contour_value, 1)
    return contour_mask


def crop_before_scalebar(act, x_ratio=0.8, min_area=20):

    act_grey = cv2.cvtColor(act, cv2.COLOR_BGR2GRAY)
    act_grey = cv2.normalize(act_grey, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, binary = cv2.threshold(act_grey, 1, 255, cv2.THRESH_BINARY)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)

    h, w = binary.shape
    x_cut = w  # default: non tagliare

    #cerca componenti a destra (scalebar)
    for lab in range(1, num_labels):  # salta background
        x = stats[lab, cv2.CC_STAT_LEFT]
        area = stats[lab, cv2.CC_STAT_AREA]

        if x > int(x_ratio * w) and area >= min_area:
            x_cut = min(x_cut, x)

    cropped = act[:, :x_cut]

    return cropped, x_cut


def get_main_contour(binary_img):
    contours, _ = cv2.findContours(binary_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    return max(contours, key=cv2.contourArea)


def to_uint8_binary(img):
    """
    Porta una mask/grayscale a uint8 binaria 0/255
    """
    if img.dtype != np.uint8:
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    _, binary = cv2.threshold(img, 1, 255, cv2.THRESH_BINARY)
    return binary


def binarize_act(act):
    """
    Estrae una maschera binaria dell'oggetto presente in act
    """
    if len(act.shape) == 3:
        gray = cv2.cvtColor(act, cv2.COLOR_BGR2GRAY)
    else:
        gray = act.copy()

    gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, binary = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)
    return binary


def get_main_contour(binary_img):
    contours, _ = cv2.findContours(binary_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    return max(contours, key=cv2.contourArea)


def rescale_pattern_mask_to_act(pattern_mask, contour_mask, act):
    """
    pattern_mask: mask 0/255 nello spazio della contour_mask
    contour_mask: mask di riferimento con il contorno/oggetto
    act: immagine finale su cui vuoi sovrapporre il pattern

    ritorna:
    - pattern_on_act: pattern_mask trasformata nello spazio di act
    """
    # binarizzazioni
    pattern_bin = to_uint8_binary(pattern_mask)
    contour_bin = to_uint8_binary(contour_mask)
    act_bin = binarize_act(act)

    # contorni principali
    cnt_ref = get_main_contour(contour_bin)
    cnt_act = get_main_contour(act_bin)

    if cnt_ref is None:
        raise ValueError("Nessun contorno trovato in contour_mask")
    if cnt_act is None:
        raise ValueError("Nessun contorno trovato in act")

    # bounding box
    x_r, y_r, w_r, h_r = cv2.boundingRect(cnt_ref)
    x_a, y_a, w_a, h_a = cv2.boundingRect(cnt_act)

    # estraggo solo la regione utile della pattern mask nello spazio reference
    pattern_roi = pattern_bin[y_r:y_r + h_r, x_r:x_r + w_r]

    # riscalo la pattern mask alla dimensione dell'oggetto in act
    pattern_resized = cv2.resize(pattern_roi, (w_a, h_a), interpolation=cv2.INTER_NEAREST)

    # canvas finale con size di act
    pattern_on_act = np.zeros(act_bin.shape, dtype=np.uint8)

    # inserisco la mask nella posizione dell'oggetto in act
    pattern_on_act[y_a:y_a + h_a, x_a:x_a + w_a] = pattern_resized

    return pattern_on_act


def overlay_pattern_in_blue(act_aligned, pattern_mask, alpha=0.5):
    """
    act_aligned: immagine allineata, grayscale o BGR
    pattern_mask: maschera 0/255
    """
    # porto act in BGR se è grayscale
    if len(act_aligned.shape) == 2:
        act_rgb = cv2.cvtColor(act_aligned, cv2.COLOR_GRAY2BGR)
    else:
        act_rgb = act_aligned.copy()

    # se act è float, lo porto in uint8 per visualizzazione
    if act_rgb.dtype != np.uint8:
        act_rgb = cv2.normalize(act_rgb, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    mask_bool = pattern_mask > 0

    # OpenCV usa BGR: blu = (255, 0, 0)
    blue = np.array([255, 0, 0], dtype=np.float32)

    out = act_rgb.astype(np.float32)
    out[mask_bool] = (1 - alpha) * out[mask_bool] + alpha * blue
    out = np.clip(out, 0, 255).astype(np.uint8)

    return out

def read_logfile(info_path, frame_rate):

    logfile_infos = {}
    in_experiment_phases_section = False
    with open(info_path, 'r') as file:
        for line in file:
            new_line = line.strip()

            if new_line == "EXPERIMENT PHASES":
                in_experiment_phases_section = True

            if in_experiment_phases_section:
                if new_line.startswith("Pre-Illumination:"):
                    current_phase = "pre illumination frames (fake)"
                    logfile_infos[current_phase] = []
                if new_line.startswith("Pre-Stimulation:"):
                    current_phase = "pre stimulation frames"
                    logfile_infos[current_phase] = []
                elif new_line.startswith("Stimulation:"):
                    current_phase = "stimulation frames"
                    logfile_infos[current_phase] = []
                elif new_line.startswith("Post-Stimulation:"):
                    current_phase = "post stimulation frames"
                    logfile_infos[current_phase] = []
                elif new_line.startswith("- Actual duration of the phase:"):
                    phase_duration = float(new_line.split(":")[1].strip().split()[0])
                    logfile_infos[current_phase] = int(phase_duration * frame_rate)
                elif new_line.startswith("Stimulation and post stimulation repetitions:"):
                    repetitions = int(new_line.split(":")[1].strip())

                elif new_line.startswith("="):
                    break

    return logfile_infos

if __name__ == '__main__':
    frame_rate = 996.3

    parent_path = '/Volumes/vale1TB/good_data/2026-03-04'
    #file_paths = [os.path.join(parent_path, f'CAM{i}.tif') for i in range(1, 5)]
    #act_paths = [os.path.join(parent_path, f'activation{i}.png') for i in range(1, 5)]
    act_paths = [f'/Users/vale/Desktop/line_{i}.png' for i in range(1, 5)]

    masks_path = [os.path.join('/Volumes/vale1TB/good_data/2026-03-04/Experiment 8/85deg', f'mask{i}.tiff') for i in range(1, 5)]
    pattern_mask_path = [os.path.join(parent_path, f'new_mask_{i}.png') for i in range(1, 5)]

    """info_path = os.path.join(parent_path, 'Experiment info.txt')
    log_infos = read_logfile(info_path, frame_rate)
    opt_stim_frame = np.round(log_infos["pre stimulation frames"] / frame_rate)"""
    opt_stim_frame = 1001
    min_area = 100

    data = []
    activation = []
    pattern_mask = []
    masks = []
    """for i in range(4):
        act = cv2.imread(act_paths[i]).astype(np.float32)
        activation.append(act)
        pattern = cv2.imread(pattern_mask_path[i], cv2.IMREAD_GRAYSCALE)
        pattern_mask.append(pattern)
        stack = tif.imread(file_paths[i]).astype(np.float32)
        data.append(stack)
        mask = cv2.imread(masks_path[i], cv2.IMREAD_GRAYSCALE)
        masks.append(mask)
        
        stack_cor = remove_spikes(stack)
        data.append(stack_cor)

    s_bin_factor = 192 / data[0].shape[1]
    mask1, mask3, translation1 = create_masks(data[0][0], data[2][0])
    mask2, mask4, translation2 = create_masks(data[1][0], data[3][0])

    masks = [mask1, mask2, mask3, mask4]
    translations = [translation1, translation2, [0, 0], [0, 0]]

    _, mask_1_al, mask_2_al, mask_3_al, mask_4_al, translations, y_0 = align_masks_apex(masks, translations, s_bin_factor)

    masks_aligned = [mask_1_al, mask_2_al, mask_3_al, mask_4_al]
    
    masks_aligned = masks
    for idx, dat in enumerate(data):
        translated_stack = translate_stack(dat, translations[idx])
        stack = translated_stack * masks_aligned[idx][np.newaxis, :, :]
        
        mean_img = np.mean(stack, axis=0)
        mean_img[mean_img == 0] = 1
        var = stack / mean_img[np.newaxis, :, :]
        frame = var[opt_stim_frame]

        heart_mask = masks_aligned[idx].astype(bool)
        pattern_mask = build_pattern_mask(frame, heart_mask, min_area, 85)
        cv2.imwrite(os.path.join(parent_path, f'pattern_mask{idx+1}.png'), pattern_mask)
        #contour_mask = build_contour_mask(masks_aligned[idx], contour_value=100)
        #cv2.imwrite(os.path.join(parent_path, f"pattern_mask_{idx + 1}.png"), pattern_mask)

        act = activation[idx]
        act_cropped, _ = crop_before_scalebar(act)
        pattern_aligned = rescale_pattern_mask_to_act(pattern_mask[idx], contour_mask, act_cropped)

        length_act, width_act = act_cropped.shape[:2]
        length_pattern, width_pattern = act_cropped.shape[:2]

        if length_act != length_pattern or width_act != width_pattern:
            length = min(length_act, length_pattern)
            width = min(width_act, width_pattern)
            act_cropped = act_cropped[:length, :width]

            pattern_aligned = pattern_aligned[:length, :width]

        zero = act_cropped == 0
        pattern_aligned[zero[..., 2]] = 0
        overlay = overlay_pattern_in_blue(act_cropped, pattern_aligned, 0.7)

        cv2.imwrite(os.path.join(parent_path, f"overlay{idx+1}.png"), overlay)
        # print('ciao')"""
    for i in range(4):
        act = cv2.imread(act_paths[i]).astype(np.float32)
        pattern_mask = cv2.imread(pattern_mask_path[i], cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(masks_path[i], cv2.IMREAD_GRAYSCALE)
        contour_mask = build_contour_mask(mask, contour_value=100)
        heart_mask = mask.astype(bool)
        act_cropped, _ = crop_before_scalebar(act)
        pattern_aligned = rescale_pattern_mask_to_act(pattern_mask, contour_mask, act_cropped)

        length_act, width_act = act_cropped.shape[:2]
        length_pattern, width_pattern = act_cropped.shape[:2]

        if length_act != length_pattern or width_act != width_pattern:
            length = min(length_act, length_pattern)
            width = min(width_act, width_pattern)
            act_cropped = act_cropped[:length, :width]

            pattern_aligned = pattern_aligned[:length, :width]

        zero = act_cropped == 0
        pattern_aligned[zero[..., 2]] = 0
        overlay = overlay_pattern_in_blue(act_cropped, pattern_aligned, 0.7)
        cv2.imwrite(f"overlay{i + 1}.png", overlay)
        # cv2.imwrite(os.path.join(parent_path, f"overlay{i+ 1}.png"), overlay)





