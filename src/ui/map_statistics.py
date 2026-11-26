"""Compact per-camera statistics for the numeric maps currently displayed.

This module intentionally does not modify scientific maps or export data.
Colorbar clipping and colormap selection do not influence these statistics.
"""
from __future__ import annotations

import numpy as np

from panoramic.analysis.map_statistics_core import summarize_map
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QGridLayout, QLabel, QSizePolicy, QWidget


class MapStatisticsPanel(QWidget):
    """Four-camera compact Mean / Median / SD panel, refreshed on redraw."""

    def __init__(self, *, unit='', activation=False, parent=None):
        super().__init__(parent)
        self._widgets = ()
        self._get_masks = lambda: None
        self._get_frame_rate = lambda: None
        self._activation = activation
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self.setToolTip('Statistics of valid pixels in each numeric map. '
                        'Values are not clipped to the displayed colorbar.')
        layout = QGridLayout(self)
        layout.setContentsMargins(0, 8, 0, 8)
        layout.setHorizontalSpacing(9)
        layout.setVerticalSpacing(4)
        heading = QLabel(f'Statistics ({unit})' if unit else 'Statistics')
        heading.setStyleSheet('font-weight: 600;')
        layout.addWidget(heading, 0, 0, 1, 4)
        for column, text in enumerate(('CAM', 'Mean', 'Median', 'SD')):
            label = QLabel(text)
            label.setStyleSheet('font-weight: 600;')
            label.setAlignment(Qt.AlignmentFlag.AlignRight if column else
                               Qt.AlignmentFlag.AlignLeft)
            layout.addWidget(label, 1, column)
        self._cells = []
        for camera in range(4):
            name = QLabel(str(camera + 1))
            layout.addWidget(name, camera + 2, 0)
            row = []
            for column in range(1, 4):
                cell = QLabel('—')
                cell.setAlignment(Qt.AlignmentFlag.AlignRight |
                                  Qt.AlignmentFlag.AlignVCenter)
                cell.setMinimumWidth(48)
                layout.addWidget(cell, camera + 2, column)
                row.append(cell)
            self._cells.append(row)

    def bind_widgets(self, widgets, *, mask_provider=None, frame_rate_provider=None):
        self._widgets = tuple(widgets)
        if len(self._widgets) != 4:
            raise ValueError('Map statistics require four camera widgets.')
        self._get_masks = mask_provider or (lambda: None)
        self._get_frame_rate = frame_rate_provider or (lambda: None)
        # Drawing occurs on each update_colormap() path, including APD-only
        # recomputation, current beat selection, CV recomputation and scaling.
        for widget in self._widgets:
            widget.canvas.mpl_connect('draw_event', self._on_map_redrawn)
        self.refresh()

    def _on_map_redrawn(self, _event):
        self.refresh()

    def reset(self):
        for row in self._cells:
            for cell in row:
                cell.setText('—')

    def refresh(self):
        masks = self._get_masks()
        factor = 1.0
        if self._activation:
            rate = self._get_frame_rate()
            try:
                rate = float(rate)
            except (TypeError, ValueError):
                rate = 0.0
            factor = 1000.0 / rate if np.isfinite(rate) and rate > 0 else 0.0
        for index, widget in enumerate(self._widgets):
            # isHidden checks explicit canvas hiding (unlike isVisible, which
            # becomes false just because the Qt tab is not selected).
            values = (getattr(widget, 'value_map', None)
                      if not widget.canvas.isHidden() else None)
            mask = None
            if masks is not None and len(masks) > index:
                mask = masks[index]
            summary = summarize_map(values, mask=mask, multiplier=factor)
            for label, value in zip(self._cells[index], summary or (None,) * 3):
                label.setText(f'{value:.3f}' if value is not None else '—')
