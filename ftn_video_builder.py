import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal
from matplotlib.colors import LinearSegmentedColormap
import tifffile as tiff


class VideoBuilderThread(QThread):
    video_generated_signal = pyqtSignal(object)
    def __init__(self, parent=None):
        super().__init__(parent)
        self.parent = parent

    def run(self):
        processed_data = []
        for stack in self.parent.raw_data:
            stacks_norm = []

            stack_prestim = stack[self.parent.frame_phase == 0]
            if stack_prestim.size > 0:
                z_min_prestim = np.min(stack_prestim, axis=0)
                stack_bg_subtracted_prestim = stack_prestim - z_min_prestim
                z_mean_prestim = np.mean(stack_bg_subtracted_prestim, axis=0)
                stack_normalized_prestim = stack_bg_subtracted_prestim / z_mean_prestim
                stacks_norm.append(stack_normalized_prestim)

            stack_stim = stack[self.parent.frame_phase == 1]
            if stack_stim.size > 0:
                z_min_stim = np.min(stack_stim, axis=0)
                stack_bg_subtracted_stim = stack_stim - z_min_stim
                z_mean_stim = np.mean(stack_bg_subtracted_stim, axis=0)
                stack_normalized_stim = stack_bg_subtracted_stim / z_mean_stim
                stacks_norm.append(stack_normalized_stim)

            stack_poststim = stack[self.parent.frame_phase == 2]
            if stack_poststim.size > 0:
                z_min_poststim = np.min(stack_poststim, axis=0)
                stack_bg_subtracted_poststim = stack_poststim - z_min_poststim
                z_mean_poststim = np.mean(stack_bg_subtracted_poststim, axis=0)
                stack_normalized_poststim = stack_bg_subtracted_poststim / z_mean_poststim
                stacks_norm.append(stack_normalized_poststim)

            stack_normalized = np.concatenate(stacks_norm, axis=0)
            processed_data.append(stack_normalized)

        colored_data = []
        for stack in processed_data:
            colored_stack = apply_red_green_colormap(stack)
            colored_data.append(colored_stack)

        self.video_generated_signal.emit(colored_data)

        self.quit()
        self.wait()


def apply_red_green_colormap(stack):
    colors = [
        (1.0, 0.0, 0.0),  # rosso
        (0.0, 0.0, 0.0),  # nero se vuoi più rosso commenta questa
        (0.0, 1.0, 0.0),  # verde
    ]

    colormap = LinearSegmentedColormap.from_list("red_green", colors, N=256)

    colored_stack = []

    for img in stack:
        # Normalizza, applica la colormap e rimuove il canale alpha
        rgba = colormap(img)
        rgb = (rgba[:, :, :3] * 255).astype(np.uint8)

        # Maschera: metti nero dove il pixel originale era 0
        rgb[img == 0] = [0, 0, 0]

        colored_stack.append(rgb)

    return np.stack(colored_stack)
