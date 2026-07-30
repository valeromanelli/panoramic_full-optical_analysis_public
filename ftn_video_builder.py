"""Phase-wise normalization and colour rendering of optical-mapping image stacks."""

import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal
from matplotlib.colors import LinearSegmentedColormap


class VideoBuilderThread(QThread):
    """Worker that normalizes phase-specific camera stacks and creates RGB display frames."""
    video_generated_signal = pyqtSignal(object)
    def __init__(self, parent=None):
        """Initialize the video-building worker with the main application as parent."""
        super().__init__(parent)
        self.parent = parent

    def run(self):
        """Normalize each experimental phase independently and colour all four camera stacks.
        
        For every available phase, the per-pixel minimum is subtracted and the result
        is divided by the mean background-subtracted signal. The normalized phases
        are concatenated in acquisition order and converted to RGB.
        """
        processed_data = []
        for stack in self.parent.raw_data:
            stacks_norm = []

            stack_prestim = stack[self.parent.frame_phase == 0]
            if stack_prestim.size > 0:
                z_min_prestim = np.min(stack_prestim, axis=0)
                stack_bg_subtracted_prestim = stack_prestim - z_min_prestim
                z_mean_prestim = np.mean(stack_bg_subtracted_prestim, axis=0)
                stack_normalized_prestim = np.divide(
                    stack_bg_subtracted_prestim,
                    z_mean_prestim,
                    out=np.zeros_like(stack_bg_subtracted_prestim, dtype=np.float32),
                    where=z_mean_prestim != 0,
                )
                stacks_norm.append(stack_normalized_prestim)

            stack_stim = stack[self.parent.frame_phase == 1]
            if stack_stim.size > 0:
                z_min_stim = np.min(stack_stim, axis=0)
                stack_bg_subtracted_stim = stack_stim - z_min_stim
                z_mean_stim = np.mean(stack_bg_subtracted_stim, axis=0)
                stack_normalized_stim = np.divide(
                    stack_bg_subtracted_stim,
                    z_mean_stim,
                    out=np.zeros_like(stack_bg_subtracted_stim, dtype=np.float32),
                    where=z_mean_stim != 0,
                )
                stacks_norm.append(stack_normalized_stim)

            stack_poststim = stack[self.parent.frame_phase == 2]
            if stack_poststim.size > 0:
                z_min_poststim = np.min(stack_poststim, axis=0)
                stack_bg_subtracted_poststim = stack_poststim - z_min_poststim
                z_mean_poststim = np.mean(stack_bg_subtracted_poststim, axis=0)
                stack_normalized_poststim = np.divide(
                    stack_bg_subtracted_poststim,
                    z_mean_poststim,
                    out=np.zeros_like(stack_bg_subtracted_poststim, dtype=np.float32),
                    where=z_mean_poststim != 0,
                )
                stacks_norm.append(stack_normalized_poststim)

            stack_normalized = np.concatenate(stacks_norm, axis=0)
            processed_data.append(stack_normalized)

        colored_data = []
        for stack in processed_data:
            colored_stack = apply_red_green_colormap(stack)
            colored_data.append(colored_stack)

        self.video_generated_signal.emit(colored_data)

        self.quit()


def apply_red_green_colormap(stack):
    """Map a normalized grayscale stack to uint8 RGB using a red-black-green scale.
    
    Pixels equal to zero are explicitly rendered as black.
    """
    colors = [
        (1.0, 0.0, 0.0),  # rosso
        (0.0, 0.0, 0.0),  # Black midpoint separates negative and positive contrast.
        (0.0, 1.0, 0.0),  # verde
    ]

    colormap = LinearSegmentedColormap.from_list("red_green", colors, N=256)

    colored_stack = []

    for img in stack:
        # Apply the colormap and discard its alpha channel.
        rgba = colormap(img)
        rgb = (rgba[:, :, :3] * 255).astype(np.uint8)

        # Keep masked or background pixels black.
        rgb[img == 0] = [0, 0, 0]

        colored_stack.append(rgb)

    return np.stack(colored_stack)
