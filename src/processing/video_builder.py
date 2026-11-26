import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal
from matplotlib.colors import LinearSegmentedColormap
import tifffile as tiff


class VideoRenderingWorker(QThread):
    video_generated_signal = pyqtSignal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.parent = parent

    @staticmethod
    def _safe_normalize(stack):
        """Identical original normalization wherever the denominator is valid.

        The first-frame baseline of a constant pixel makes the phase mean
        exactly zero. Do not create NaN/inf there: set only those pixels to 0.
        No thresholding, gain, or normalization change on valid pixels.
        """
        subtracted = stack - np.min(stack, axis=0)
        mean = np.mean(subtracted, axis=0)
        result = np.zeros(subtracted.shape, dtype=np.result_type(subtracted, mean, np.float32))
        np.divide(subtracted, mean, out=result,
                  where=np.isfinite(mean) & (mean != 0))
        return result

    def run(self):
        processed_data = []
        for stack in self.parent.raw_data:
            stacks_norm = []

            stack_prestim = stack[self.parent.frame_phase == 0]
            if stack_prestim.size > 0:
                stacks_norm.append(self._safe_normalize(stack_prestim))

            stack_stim = stack[self.parent.frame_phase == 1]
            if stack_stim.size > 0:
                stacks_norm.append(self._safe_normalize(stack_stim))

            stack_poststim = stack[self.parent.frame_phase == 2]
            if stack_poststim.size > 0:
                stacks_norm.append(self._safe_normalize(stack_poststim))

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
        rgba = colormap(img)
        rgb = (rgba[:, :, :3] * 255).astype(np.uint8)
        rgb[img == 0] = [0, 0, 0]
        colored_stack.append(rgb)

    return np.stack(colored_stack)

# Legacy class names retained for compatibility with existing callers.
VideoBuilderThread = VideoRenderingWorker
