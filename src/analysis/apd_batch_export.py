"""Batch APD-only export, independent from the displayed APD and 3D mesh.

The numerical path deliberately calls the SAME masked Gaussian filter and
extract_apd_map_from_stack used by APDRecalculationWorker. It does not change
application state, the displayed APD percentage, or reconstructed 3D fields.
"""

import math
import re
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PyQt6.QtCore import QThread, pyqtSignal

from panoramic.analysis.map_parameters import (
    extract_apd_map_from_stack,
    is_list_like,
    masked_gaussian_filter,
)


def parse_apd_percentages(text):
    """Accept e.g. '30, 50, 80; 90' (decimal point: '33.5')."""
    tokens = re.split(r'[;,\s]+', text.strip())
    if not tokens or not any(tokens):
        raise ValueError('Enter at least one APD percentage, e.g. 30, 50, 90.')
    result = []
    for token in tokens:
        if not token:
            continue
        cleaned = token.rstrip('%')
        try:
            value = float(cleaned)
        except ValueError as exc:
            raise ValueError(f'Invalid APD percentage: {token!r}.') from exc
        if not math.isfinite(value) or not 0.01 <= value <= 100.0:
            raise ValueError(f'APD{token}: percentages must be between 0.01 and 100.')
        if all(abs(value - earlier) > 1e-9 for earlier in result):
            result.append(value)
    if len(result) > 30:
        raise ValueError('Select no more than 30 APD percentages per export.')
    return result


def apd_folder_name(percent):
    """Filesystem-safe label: 90 -> APD90; 33.5 -> APD33p5."""
    value = f'{float(percent):.10f}'.rstrip('0').rstrip('.')
    return 'APD' + value.replace('.', 'p')


def _selected_threshold(thresholds, phase):
    """Same selection as APDRecalculationWorker.run()."""
    threshold = thresholds
    if is_list_like(threshold):
        if phase == 'pre stim':
            threshold = threshold[0]
        elif phase == 'stim':
            threshold = threshold[1]
        else:
            threshold = threshold[2]
    return threshold


def compute_apd_batch(stacks, masks, bin_factor, threshold, phase,
                      frame_rate, percentages, on_progress=None):
    """Return {percentage: [CAM1..CAM4 maps]}, filtering each camera once.

    The APD computation and original outlier removal are exactly those used
    for interactive APD recalculation. The array of maps is only held locally.
    """
    if len(stacks) != 4 or len(masks) != 4:
        raise ValueError('Batch APD requires exactly four processed stacks and masks.')
    if not frame_rate or float(frame_rate) <= 0:
        raise ValueError('A valid positive frame rate is required.')
    distance = _selected_threshold(threshold, phase)
    filter_size_value = int(2 - 0.25 * int(bin_factor))
    results = {percent: [] for percent in percentages}
    done = 0
    total = 4 * len(percentages)
    for cam, (stack, mask) in enumerate(zip(stacks, masks), start=1):
        if stack is None or mask is None:
            raise ValueError(f'CAM{cam}: processed frames or mask are missing.')
        shape = np.asarray(stack).shape
        if len(shape) != 3 or tuple(shape[1:]) != tuple(np.asarray(mask).shape):
            raise ValueError(f'CAM{cam}: the processed stack and mask sizes disagree.')
        smoothed = masked_gaussian_filter(
            stack, mask, sigma_temporal=1, sigma_spatial=filter_size_value)
        for percent in percentages:
            results[percent].append(extract_apd_map_from_stack(
                smoothed, distance, float(frame_rate), float(percent) / 100.0))
            done += 1
            if on_progress:
                on_progress(done, total)
        del smoothed
    return results


def export_apd_png_csv(path, values, cmap, v_min, v_max):
    """Match ColorMapWidget's PNG/CSV appearance without touching its canvas."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    array = np.asarray(values, dtype=np.float32).copy()
    array[array == 0] = np.nan  # The widget's original CSV convention.

    fig = Figure(constrained_layout=True)
    FigureCanvasAgg(fig)
    fig.patch.set_facecolor('black')
    ax = fig.subplots(1, 1)
    ax.axis('off')
    image = ax.imshow(array, cmap=cmap, vmin=v_min, vmax=v_max)
    bar = fig.colorbar(image, ax=ax)
    bar.ax.yaxis.set_tick_params(color='white')
    bar.ax.yaxis.label.set_color('white')
    bar.outline.set_edgecolor('white')
    for label in bar.ax.get_yticklabels():
        label.set_color('white')
    try:
        fig.savefig(str(path), dpi=300, facecolor=fig.get_facecolor(),
                    bbox_inches='tight', pad_inches=0)
    finally:
        fig.clear()
    np.savetxt(str(path.with_suffix('.csv')), array,
               delimiter=',', fmt='%.6f')


class APDBatchExportWorker(QThread):
    """Export requested APDs without blocking Qt or mutating on-screen maps."""

    progress = pyqtSignal(int, int)

    def __init__(self, *, stacks, masks, bin_factor, threshold, phase,
                 frame_rate, percentages, directory, colormap, parent=None,
                 display_limits=None):
        super().__init__(parent)
        self.stacks = tuple(stacks)
        self.masks = tuple(masks)
        self.bin_factor = bin_factor
        self.threshold = threshold
        self.phase = phase
        self.frame_rate = frame_rate
        self.percentages = tuple(percentages)
        self.directory = Path(directory)
        self.colormap = colormap
        # The manual APD tab limits are snapshotted in the GUI thread.
        self.display_limits = display_limits
        self.error = None
        self.output_count = 0

    def run(self):
        try:
            total = 8 * len(self.percentages)
            numerical = compute_apd_batch(
                self.stacks, self.masks, self.bin_factor, self.threshold,
                self.phase, self.frame_rate, self.percentages,
                on_progress=lambda done, _total: self.progress.emit(done, total))
            done = 4 * len(self.percentages)
            for percent, maps in numerical.items():
                if len(maps) != 4:
                    raise ValueError(f'APD{percent:g}: fewer than four camera maps.')
                finite = np.concatenate([
                    array[np.isfinite(array) & (array != 0)].ravel()
                    for array in maps])
                lower, upper = ((float(finite.min()), float(finite.max()))
                                if finite.size else (0.0, 1.0))
                if getattr(self, 'display_limits', None) is not None:
                    lower, upper = self.display_limits
                for camera, array in enumerate(maps, start=1):
                    export_apd_png_csv(
                        self.directory / apd_folder_name(percent) /
                        f'CAM{camera}.png', array, self.colormap, lower, upper)
                    self.output_count += 1
                    done += 1
                    self.progress.emit(done, total)
        except Exception as exc:
            self.error = f'{type(exc).__name__}: {exc}'
