"""Non-destructive four-camera reprojection and visibility QC viewer.

Uses TIFF image coordinates (row, column) and does not modify scientific data.
"""
import numpy as np
import cv2
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import (QDialog, QGridLayout, QVBoxLayout, QLabel,
                             QWidget, QTabWidget)


def _base_rgb(frame):
    arr = np.asarray(frame, dtype=np.float32)
    finite = arr[np.isfinite(arr)]
    if finite.size:
        lo, hi = np.percentile(finite, [2, 99.5])
        normalized = np.clip((arr - lo) / max(hi - lo, 1e-6) * 255,
                             0, 255)
        normalized = np.nan_to_num(normalized).astype(np.uint8)
    else:
        normalized = np.zeros(arr.shape, dtype=np.uint8)
    return cv2.cvtColor(normalized, cv2.COLOR_GRAY2RGB)


def make_reprojection_image(frame, mask, camera, mesh):
    """Cyan: original segmentation, yellow: projected mesh outline."""
    rgb = _base_rgb(frame)
    actual = np.asarray(mask) > 0
    if actual.shape != rgb.shape[:2]:
        raise ValueError('Mask and preview frame dimensions differ')
    contours, _ = cv2.findContours(actual.astype(np.uint8),
                                   cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(rgb, contours, -1, (0, 255, 255), 1)
    uv, depth = camera.project(mesh.points)
    pts = np.rint(uv[(depth > 0) & np.all(np.isfinite(uv), axis=1)]).astype(np.int32)
    if len(pts) >= 3:
        cv2.polylines(rgb, [cv2.convexHull(pts)], True, (255, 220, 0), 1)
    return rgb


def make_visibility_image(frame, mask, mapping):
    """Overlay camera-incidence weights at actually sampled pixels (no warp)."""
    rgb = _base_rgb(frame)
    mask = np.asarray(mask) > 0
    weights = np.zeros(mask.shape, dtype=np.float32)
    for entry in mapping.values():
        row, col = entry['pixel']
        if 0 <= row < weights.shape[0] and 0 <= col < weights.shape[1]:
            weights[row, col] = max(weights[row, col], float(entry['weight']))
    valid = (weights > 0) & mask
    if np.any(valid):
        heat = cv2.applyColorMap(np.rint(np.clip(weights, 0, 1) * 255).astype(
            np.uint8), cv2.COLORMAP_TURBO)
        heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
        rgb[valid] = np.rint(0.3 * rgb[valid] + 0.7 * heat[valid]).astype(np.uint8)
    contours, _ = cv2.findContours(mask.astype(np.uint8),
                                   cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(rgb, contours, -1, (0, 255, 255), 1)
    return rgb


def _image_label(rgb):
    image = np.ascontiguousarray(rgb)
    q = QImage(image.data, image.shape[1], image.shape[0],
               3 * image.shape[1], QImage.Format.Format_RGB888).copy()
    item = QLabel()
    item.setPixmap(QPixmap.fromImage(q).scaled(
        370, 280, Qt.AspectRatioMode.KeepAspectRatio,
        Qt.TransformationMode.SmoothTransformation))
    item.setAlignment(Qt.AlignmentFlag.AlignCenter)
    return item


class CalibrationReprojectionDialog(QDialog):
    def __init__(self, rig, mesh, stacks, masks, metrics, parent=None,
                 dictionaries=None, rotated_preview=None, rotated_metrics=None):
        super().__init__(parent)
        self.setWindowTitle('Calibrated 3D reconstruction — 4/8-view QC')
        self.resize(980, 790)
        root = QVBoxLayout(self)
        tabs = QTabWidget()
        root.addWidget(tabs)
        silhouette_panel = QWidget()
        silhouette_layout = QGridLayout(silhouette_panel)
        weight_panel = QWidget()
        weight_layout = QGridLayout(weight_panel)
        active_cameras = rig.at_shapes([stack.shape[1:] for stack in stacks])
        for i, (camera, stack, mask) in enumerate(zip(active_cameras,
                                                      stacks, masks)):
            image = make_reprojection_image(stack[0], mask, camera, mesh)
            panel = QVBoxLayout()
            panel.addWidget(_image_label(image))
            iou = float(metrics.get(camera.name, np.nan))
            panel.addWidget(QLabel(f'{camera.name} | silhouette IoU: {iou:.3f}'))
            silhouette_layout.addLayout(panel, i // 2, i % 2)
            if dictionaries is not None:
                mapping = dictionaries[i]
                rgb = make_visibility_image(stack[0], mask, mapping)
                panel_weights = QVBoxLayout()
                panel_weights.addWidget(_image_label(rgb))
                values = [entry['weight'] for entry in mapping.values()]
                mean = f'{np.mean(values):.3f}' if values else 'N/A'
                panel_weights.addWidget(QLabel(
                    f'{camera.name} | visible vertices: {len(mapping)}, '
                    f'mean incidence weight: {mean}'))
                weight_layout.addLayout(panel_weights, i // 2, i % 2)
        silhouette_note = QLabel('Cyan: original mask; yellow: convex outline of '
                                 'projected mesh. Inspect all four views.')
        silhouette_note.setWordWrap(True)
        silhouette_layout.addWidget(silhouette_note, 2, 0, 1, 2)
        if rotated_preview is not None:
            rotated_panel = QWidget()
            rotated_layout = QGridLayout(rotated_panel)
            for i, (frame, mask, cam) in enumerate(zip(
                    rotated_preview['rotated_frames'],
                    rotated_preview['rotated_masks'],
                    rotated_preview['rotated_virtual_cameras'])):
                img = make_reprojection_image(frame, mask, cam, mesh)
                panel = QVBoxLayout()
                panel.addWidget(_image_label(img))
                iou = float((rotated_metrics or {}).get(f'CAM{i+1}', np.nan))
                panel.addWidget(QLabel(f'Rotated CAM{i+1} | IoU: {iou:.3f}'))
                rotated_layout.addLayout(panel, i // 2, i % 2)
            hint = QLabel('Rotated acquisition: cyan = corrected rotated mask; '
                          'yellow = final mesh projected through effective rotated cameras.')
            hint.setWordWrap(True)
            rotated_layout.addWidget(hint, 2, 0, 1, 2)
            tabs.addTab(rotated_panel, 'Rotated 4 views (B)')
        tabs.addTab(silhouette_panel, 'Silhouettes / reprojection')
        if dictionaries is not None:
            note = QLabel('Cyan: mask boundary; color: actual projected vertex '
                          'samples, blue = low incidence weight, red = high. '
                          'Blank regions have no sampled vertex for this camera.')
            note.setWordWrap(True)
            weight_layout.addWidget(note, 2, 0, 1, 2)
            tabs.addTab(weight_panel, 'Camera visibility / weights')
        else:
            tabs.addTab(QLabel('Generate a calibrated 3D projection to inspect '
                               'per-camera vertex weights.'), 'Camera weights')

# Legacy class names retained for compatibility with existing callers.
ReprojectionDialog = CalibrationReprojectionDialog
