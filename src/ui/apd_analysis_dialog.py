"""Standalone, read-only, interactive ROI/APD inspection.

The 2D maps and the existing APD algorithms are not modified by this module.
Signals come from the four already processed stacks for the interval selected
in the main GUI.  The displayed trace is (1 - mean intensity) normalized to
[0, 1] over that entire interval; the original processed trace is retained
for reporting the numeric peak and threshold values.
"""

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QComboBox, QDialog, QDoubleSpinBox, QFormLayout, QGroupBox, QHBoxLayout,
    QLabel, QVBoxLayout,
)


def first_downward_crossing(values, peak_index, level):
    """First linearly interpolated downward crossing AFTER a manually chosen index.

    Returns a fractional sample coordinate, or None when no descending
    crossing exists; does not attempt to detect beats or filter the signal.
    """
    samples = np.asarray(values, dtype=float).ravel()
    if samples.size < 2 or not np.isfinite(level):
        return None
    start = max(0, int(peak_index))
    for i in range(start, samples.size - 1):
        left, right = samples[i], samples[i + 1]
        if not (np.isfinite(left) and np.isfinite(right)):
            continue
        if left >= level >= right and left > right:
            fraction = (left - level) / (left - right)
            return float(i) + float(fraction)
    return None


class APDSignalAnalysisDialog(QDialog):
    """Interactive manual measurement, never writes back into MainApp."""

    def __init__(self, *, stacks, previews, masks, initial_rois,
                 frame_rate, apd_percent=90.0, parent=None):
        super().__init__(parent)
        if len(stacks) != 4 or len(previews) != 4:
            raise ValueError('APD Analysis requires four processed camera stacks.')
        if frame_rate is None or not np.isfinite(frame_rate) or frame_rate <= 0:
            raise ValueError('A valid acquisition frame rate is required.')
        self._stacks = tuple(stacks)  # references only; do not copy videos
        self._previews = tuple(previews)
        self._masks = tuple(masks) if masks is not None else (None,) * 4
        self._fps = float(frame_rate)
        self._camera = None
        self._in_refresh = False
        self._trace = None
        self._trace_normalized = None
        self._signal_min = 0.0
        self._signal_span = 1.0
        self._rois = list(initial_rois or (None,) * 4)
        if len(self._rois) != 4:
            self._rois = [None] * 4

        self.setWindowTitle('APD Analysis — manual ROI and repolarization')
        self.resize(1230, 780)
        root = QVBoxLayout(self)

        controls = QHBoxLayout()
        controls.addWidget(QLabel('Camera:'))
        self.camera_combo = QComboBox()
        self.camera_combo.addItems(['CAM 1', 'CAM 2', 'CAM 3', 'CAM 4'])
        controls.addWidget(self.camera_combo)
        controls.addWidget(QLabel('Repolarization:'))
        self.percent_spin = QDoubleSpinBox()
        self.percent_spin.setDecimals(2)
        self.percent_spin.setRange(0.01, 100.0)
        self.percent_spin.setSingleStep(1.0)
        self.percent_spin.setSuffix(' %')
        self.percent_spin.setValue(float(apd_percent))
        controls.addWidget(self.percent_spin)
        controls.addStretch()
        root.addLayout(controls)

        help_label = QLabel(
            'Move/resize the yellow ROI. On the signal, click the desired '
            'peak or drag the vertical cursor to select its sample. '
            'Drag the green horizontal line or change the percentage to '
            'adjust the repolarization level. Zoom and pan normally.')
        help_label.setWordWrap(True)
        root.addWidget(help_label)

        displays = QHBoxLayout()
        image_group = QGroupBox('ROI on camera image')
        image_layout = QVBoxLayout(image_group)
        self.image_plot = pg.PlotWidget()
        self.image_plot.setBackground('k')
        self.image_plot.setAspectLocked(True)
        self.image_plot.getViewBox().invertY(True)
        self.image_plot.getPlotItem().hideAxis('bottom')
        self.image_plot.getPlotItem().hideAxis('left')
        self.image_item = pg.ImageItem()
        self.image_plot.addItem(self.image_item)
        self.roi_item = pg.RectROI(
            (0, 0), (12, 12), pen=pg.mkPen(255, 210, 30, width=2))
        self.roi_item.setZValue(20)
        self.image_plot.addItem(self.roi_item)
        image_layout.addWidget(self.image_plot)
        self.roi_info = QLabel('ROI: —')
        image_layout.addWidget(self.roi_info)
        displays.addWidget(image_group, 2)

        trace_group = QGroupBox('Normalized processed signal — selected interval')
        trace_layout = QVBoxLayout(trace_group)
        self.signal_plot = pg.PlotWidget()
        self.signal_plot.showGrid(x=True, y=True, alpha=0.25)
        self.signal_plot.setLabel('bottom', 'Frame in selected interval')
        self.signal_plot.setLabel('left', 'Normalized amplitude', units='a.u.')
        self.signal_plot.setBackground('w')
        self.signal_curve = self.signal_plot.plot(
            [], pen=pg.mkPen(25, 85, 190, width=1.5), autoDownsample=True)

        # Vertical sample selector: selecting an event is strictly manual.
        self.peak_cursor = pg.InfiniteLine(
            pos=0, angle=90, movable=True,
            pen=pg.mkPen(210, 90, 25, width=2))
        self.peak_level = pg.InfiniteLine(
            pos=1, angle=0, movable=False,
            pen=pg.mkPen(210, 90, 25, width=1.5,
                         style=Qt.PenStyle.DashLine))
        self.threshold_level = pg.InfiniteLine(
            pos=0.1, angle=0, movable=True,
            pen=pg.mkPen(20, 140, 85, width=2,
                         style=Qt.PenStyle.DashLine))
        self.peak_point = pg.ScatterPlotItem(
            size=10, pen=pg.mkPen(210, 90, 25),
            brush=pg.mkBrush(245, 130, 55))
        self.cross_point = pg.ScatterPlotItem(
            size=11, pen=pg.mkPen(10, 100, 60),
            brush=pg.mkBrush(35, 190, 110))
        for item in (self.peak_cursor, self.peak_level,
                     self.threshold_level, self.peak_point, self.cross_point):
            self.signal_plot.addItem(item, ignoreBounds=True)
        trace_layout.addWidget(self.signal_plot)
        displays.addWidget(trace_group, 3)
        root.addLayout(displays, 1)

        results = QGroupBox('Manual measurement')
        result_layout = QFormLayout(results)
        self.peak_value_label = QLabel('—')
        self.peak_index_label = QLabel('—')
        self.threshold_value_label = QLabel('—')
        self.crossing_value_label = QLabel('—')
        self.apd_time_label = QLabel('—')
        result_layout.addRow('Peak amplitude:', self.peak_value_label)
        result_layout.addRow('Selected peak position:', self.peak_index_label)
        result_layout.addRow('Repolarization threshold:', self.threshold_value_label)
        result_layout.addRow('Value at intersection:', self.crossing_value_label)
        result_layout.addRow('Peak → intersection:', self.apd_time_label)
        root.addWidget(results)

        note = QLabel(
            'Read-only inspection. Time is relative to the previously selected '
            'interval. Normalization is local to this ROI and interval; these '
            'manual measurements do not replace or recompute the APD maps.')
        note.setWordWrap(True)
        root.addWidget(note)

        self.roi_item.sigRegionChangeFinished.connect(self._update_roi_signal)
        self.camera_combo.currentIndexChanged.connect(self._change_camera)
        self.percent_spin.valueChanged.connect(self._refresh_measurement)
        self.peak_cursor.sigPositionChanged.connect(self._refresh_measurement)
        self.threshold_level.sigPositionChangeFinished.connect(
            self._threshold_dragged)
        self.signal_plot.scene().sigMouseClicked.connect(self._plot_clicked)
        self._change_camera(0)

    def _camera_shape(self, index):
        stack = np.asarray(self._stacks[index])
        if stack.ndim != 3 or stack.shape[0] < 2:
            raise ValueError(f'CAM{index + 1}: expected a temporal 3D stack.')
        return stack.shape[1], stack.shape[2]

    def _default_roi(self, index):
        height, width = self._camera_shape(index)
        stored = self._rois[index]
        if stored is not None:
            x, y, w, h = stored
        else:
            w, h = min(12, width), min(12, height)
            x, y = (width - w) // 2, (height - h) // 2
        x = max(0, min(width - 1, int(round(x))))
        y = max(0, min(height - 1, int(round(y))))
        w = max(1, min(width - x, int(round(w))))
        h = max(1, min(height - y, int(round(h))))
        return x, y, w, h

    def _current_roi(self):
        height, width = self._camera_shape(self._camera)
        pos, size = self.roi_item.pos(), self.roi_item.size()
        x = int(round(pos.x()))
        y = int(round(pos.y()))
        w = max(1, int(round(size.x())))
        h = max(1, int(round(size.y())))
        if x < 0 or y < 0 or x + w > width or y + h > height:
            return None
        return (x, y, w, h)

    def _change_camera(self, index):
        if self._camera is not None:
            previous = self._current_roi()
            if previous is not None:
                self._rois[self._camera] = previous
        self._camera = int(index)
        frame = np.asarray(self._previews[self._camera])
        height, width = self._camera_shape(self._camera)
        if frame.shape != (height, width):
            frame = np.asarray(self._stacks[self._camera][0])
        # The standard pyqtgraph ImageItem coordinate convention is column-major.
        # Transpose to map ROI x/y to the true [row, column] stack indices.
        self.image_item.setImage(np.asarray(frame).T, autoLevels=True)
        self.image_plot.setXRange(0, width, padding=0.02)
        self.image_plot.setYRange(0, height, padding=0.02)
        self.roi_item.blockSignals(True)
        try:
            x, y, w, h = self._default_roi(self._camera)
            self.roi_item.setPos((x, y))
            self.roi_item.setSize((w, h))
        finally:
            self.roi_item.blockSignals(False)
        self._update_roi_signal()

    def _update_roi_signal(self, *_):
        roi = self._current_roi()
        if roi is None:
            self.roi_info.setText('ROI must remain entirely within the image.')
            self._trace = None
            self._trace_normalized = None
            self.signal_curve.setData([], [])
            self._clear_measurement()
            return
        x, y, w, h = roi
        stack = np.asarray(self._stacks[self._camera])
        source = stack[:, y:y+h, x:x+w]
        if source.size == 0:
            self._clear_measurement()
            return
        # Discard pixels outside the original segmentation mask; this prevents
        # padded black backgrounds from creating artificial inverted peaks.
        mask = self._masks[self._camera]
        if mask is not None and np.asarray(mask).shape == stack.shape[1:]:
            inside = np.asarray(mask[y:y+h, x:x+w]) > 0
            if not np.any(inside):
                self.roi_info.setText('ROI contains no cardiac-mask pixels.')
                self._trace = None
                self._trace_normalized = None
                self.signal_curve.setData([], [])
                self._clear_measurement()
                return
            mean_intensity = np.mean(source[:, inside], axis=1, dtype=np.float64)
            count = int(np.count_nonzero(inside))
        else:
            mean_intensity = np.mean(source, axis=(1, 2), dtype=np.float64)
            count = w*h
        trace = 1.0 - np.asarray(mean_intensity, dtype=float)
        finite = np.isfinite(trace)
        if not np.any(finite):
            self._clear_measurement()
            self.roi_info.setText('No finite signal samples in ROI.')
            return
        lo, hi = float(np.min(trace[finite])), float(np.max(trace[finite]))
        span = hi-lo
        if span <= np.finfo(float).eps:
            self._trace = trace
            self._trace_normalized = None
            self.signal_curve.setData([], [])
            self._clear_measurement()
            self.roi_info.setText('The selected ROI has a constant signal.')
            return
        norm = (trace-lo)/span
        norm[~finite] = np.nan
        self._trace = trace
        self._trace_normalized = norm
        self._signal_min, self._signal_span = lo, span
        self.roi_info.setText(
            f'ROI (x={x}, y={y}, w={w}, h={h}) · {count} valid pixels')
        self.signal_curve.setData(np.arange(norm.size), norm)
        self._in_refresh = True
        try:
            initial_peak = int(np.nanargmax(norm))
            self.peak_cursor.setBounds((0, norm.size-1))
            self.peak_cursor.setValue(initial_peak)
            self.signal_plot.setXRange(0, max(norm.size-1, 1), padding=0.02)
            self.signal_plot.setYRange(-0.08, 1.12, padding=0.02)
        finally:
            self._in_refresh = False
        self._refresh_measurement()

    def _plot_clicked(self, event):
        if self._trace_normalized is None or event.button() != Qt.MouseButton.LeftButton:
            return
        # GraphicsScene may mark background clicks accepted even when no
        # annotation consumes them; do not silently discard valid sample clicks.
        viewbox = self.signal_plot.getPlotItem().getViewBox()
        if not viewbox.sceneBoundingRect().contains(event.scenePos()):
            return
        point = viewbox.mapSceneToView(event.scenePos())
        x = float(point.x())
        if not np.isfinite(x) or not -0.5 <= x < self._trace_normalized.size-0.5:
            return
        self.peak_cursor.setValue(int(np.clip(np.rint(x), 0, self._trace_normalized.size-1)))
        event.accept()

    def _threshold_dragged(self, *_):
        if self._trace_normalized is None or self._in_refresh:
            return
        idx = int(np.clip(round(self.peak_cursor.value()),
                          0, self._trace_normalized.size-1))
        peak = float(self._trace_normalized[idx])
        if not np.isfinite(peak) or peak <= 0:
            return
        y = float(np.clip(self.threshold_level.value(), 0, peak))
        percent = float(np.clip(100.0 * (1 - y/peak), 0.01, 100.0))
        self.percent_spin.setValue(percent)
        self._refresh_measurement()

    def _clear_measurement(self):
        for widget in (self.peak_value_label, self.peak_index_label,
                       self.threshold_value_label, self.crossing_value_label,
                       self.apd_time_label):
            widget.setText('—')
        self.peak_point.setData([], [])
        self.cross_point.setData([], [])
        self.peak_cursor.setVisible(False)
        self.peak_level.setVisible(False)
        self.threshold_level.setVisible(False)

    def _refresh_measurement(self, *_):
        if self._in_refresh or self._trace_normalized is None:
            return
        normalized = self._trace_normalized
        self._in_refresh = True
        try:
            idx = int(np.clip(round(self.peak_cursor.value()), 0,
                              normalized.size-1))
            peak = float(normalized[idx])
            if not np.isfinite(peak) or peak <= 0:
                self._clear_measurement()
                return
            peak_original = float(self._trace[idx])
            percent = float(self.percent_spin.value())
            threshold = float(peak*(1-percent/100.0))
            threshold_original = self._signal_min + threshold*self._signal_span
            self.peak_cursor.setVisible(True)
            self.peak_level.setVisible(True)
            self.threshold_level.setVisible(True)
            self.peak_level.setValue(peak)
            self.threshold_level.setBounds((0.0, peak))
            self.threshold_level.setValue(threshold)
            self.peak_point.setData([idx], [peak])
            self.peak_value_label.setText(
                f'{peak:.5f} normalized · {peak_original:.6g} processed (1 − intensity)')
            self.peak_index_label.setText(
                f'Frame {idx} · {idx/self._fps*1000.0:.3f} ms')
            self.threshold_value_label.setText(
                f'APD{percent:g} · {threshold:.5f} normalized · '
                f'{threshold_original:.6g} processed (1 − intensity)')
            crossing = first_downward_crossing(normalized, idx, threshold)
            if crossing is None:
                self.cross_point.setData([], [])
                self.crossing_value_label.setText('No descending intersection after selected peak')
                self.apd_time_label.setText('Not measurable')
            else:
                self.cross_point.setData([crossing], [threshold])
                self.crossing_value_label.setText(
                    f'{threshold:.5f} normalized · '
                    f'{threshold_original:.6g} processed · '
                    f'frame {crossing:.3f} · {crossing/self._fps*1000.0:.3f} ms')
                self.apd_time_label.setText(
                    f'{(crossing-idx)/self._fps*1000.0:.3f} ms '
                    f'({crossing-idx:.3f} frames)')
        finally:
            self._in_refresh = False

# Legacy class names retained for compatibility with existing callers.
APDAnalysisDialog = APDSignalAnalysisDialog
