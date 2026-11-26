"""Integrated, mesh-agnostic rigid alignment and physical measurements.

Mesh 1 is fixed; Mesh 2 moves. Both can be independently loaded from
STL/VTK/VTP/PLY files or Mesh 1 can come from an in-memory reconstruction.
Internally all geometry and distances use millimetres; exported aligned Mesh 2
uses the native units of Mesh 1. Neither original is modified.

Use ONLY PyQt6: pin VTK's Qt bridge before importing its widget.
"""
from __future__ import annotations

import csv
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
# Pin the Qt binding before importing VTK's Qt integration.  Both must use PyQt6.
os.environ['QT_API'] = 'pyqt6'
import vtkmodules.qt
vtkmodules.qt.PyQtImpl = 'PyQt6'
import vtk
from PyQt6.QtCore import Qt, QThread, pyqtSignal, QTimer
from PyQt6.QtWidgets import (
    QDialog, QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QFileDialog, QMessageBox, QComboBox, QDoubleSpinBox, QCheckBox, QGroupBox,
    QGridLayout, QSplitter, QScrollArea, QTableWidget, QTableWidgetItem,
    QHeaderView, QSlider, QSizePolicy,
)

from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

from panoramic.validation.mesh_metrics import (
    MeshData, load_mesh, mesh_from_calibrated_polydata, automatic_candidates,
    area_sample, pca_frame, diagnostics, alignment_axis, shift_rotation,
    shift_translation, compare_meshes, transformed_polydata,
    infer_cad_cut_offset, detect_cut_plane_reference, registered_cut_plane,
    prepare_heart_only, heart_only_metrics, meshdata_from_mm_poly,
    anatomical_map_display_poly,
)


class _AutoAlignThread(QThread):
    result = pyqtSignal(object)
    error = pyqtSignal(str)

    def __init__(self, moving, fixed):
        super().__init__()
        self.moving = moving
        self.fixed = fixed

    def run(self):
        try:
            self.result.emit(automatic_candidates(self.moving, self.fixed, n_candidates=14))
        except Exception as exc:
            self.error.emit(str(exc))


class _MetricsThread(QThread):
    result = pyqtSignal(object)
    error = pyqtSignal(str)

    def __init__(self, moving, fixed, R, t, voxel_mm):
        super().__init__()
        self.moving, self.fixed = moving, fixed
        self.R, self.t = np.asarray(R).copy(), np.asarray(t).copy()
        self.voxel_mm = float(voxel_mm)

    def run(self):
        try:
            # Preserve all historical overlap / volume / directional metrics.
            result = compare_meshes(self.fixed, self.moving,
                                    self.R, self.t, self.voxel_mm)
            from panoramic.validation.mesh_surface_comparison import (
                full_mesh_surface_metrics)
            result.update(full_mesh_surface_metrics(
                self.fixed, self.moving, self.R, self.t, surface_samples=6000))
            self.result.emit(result)
        except Exception as exc:
            self.error.emit(str(exc))


class _HeartOnlyMetricsThread(QThread):
    result = pyqtSignal(object)
    error = pyqtSignal(str)

    def __init__(self, fixed, heart, offset, R, t, plane, voxel, trim, margin):
        super().__init__()
        self.fixed, self.heart = fixed, heart
        self.offset = np.asarray(offset, float).copy()
        self.R, self.t = np.asarray(R, float).copy(), np.asarray(t, float).copy()
        self.plane = {k: (v.copy() if isinstance(v, np.ndarray) else v)
                      for k, v in plane.items()}
        self.voxel, self.trim, self.margin = float(voxel), float(trim), float(margin)

    def run(self):
        try:
            self.result.emit(heart_only_metrics(self.fixed, self.heart, self.offset,
                                                self.R, self.t, self.plane,
                                                self.voxel, self.trim, self.margin))
        except Exception as exc:
            self.error.emit(str(exc))


class _ManagedQVTKWidget(QVTKRenderWindowInteractor):
    """Close the render window while its native Win32 handle is valid."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._vtk_finalized = False

    def closeEvent(self, event):
        if self._vtk_finalized:
            event.accept()
            return
        self._vtk_finalized = True
        self.setUpdatesEnabled(False)
        # Prevent the interactor's QTimer from attempting another render.
        timer = getattr(self, '_Timer', None)
        if timer is not None:
            timer.stop()
        super().closeEvent(event)
        event.accept()


class CalibratedMeshValidationDialog(QDialog):
    """General two-mesh viewer, rigid alignment, and physical measurements.

    `reconstructions` is optional: {4: pyvista.PolyData, 8: pyvista.PolyData}.
    Its selected mesh is *preloaded into Mesh 1*, while Mesh 2 can be browsed.
    Without reconstructions, the dialog starts empty and both are browsable.
    """

    COLORS = ((.27, .73, .97), (1., .61, .28))

    def __init__(self, reconstructions=None, selected_mode=None, initial_stl=None,
                 camset_path=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle('Alignment and measures')
        # Default dimensions for Restore.  The dialog opens maximised, and its
        # right panel remains scrollable on smaller/high-DPI displays.
        self.resize(1350, 840)
        self.setMinimumSize(760, 510)
        self._vtk_initialized = False
        self._first_show = True
        self._camera_fit_pending = True
        self._render_queued = False
        self._closing = False

        self.memory_meshes: dict[int, MeshData] = {
            int(mode): mesh_from_calibrated_polydata(poly, f'{mode}_views_in_memory.vtk')
            for mode, poly in (reconstructions or {}).items() if poly is not None
        }
        # MappePanoramic previously retained geometry-only previews in
        # _validation_meshes. When electrophysiological maps have since been
        # computed on the SAME geometry, borrow that annotated copy without
        # changing or recomputing camera projection.
        self._adopt_parent_projected_mesh(parent)
        self.selected_mode = selected_mode
        self.meshes: list[MeshData | None] = [None, None]
        self.mesh_paths: list[str | None] = [None, None]
        self.camset_path = camset_path
        self.R = np.eye(3, dtype=float)
        self.t = np.zeros(3, dtype=float)  # millimetres, Mesh 2 -> Mesh 1
        self.candidates = []
        self.metrics = None
        self.auto_thread = None
        self.metrics_thread = None
        self.actors = [None, None]
        self.samples = [None, None]
        self.mesh2_principal_axes = np.eye(3, dtype=float)
        self.browse_buttons = []
        self.unit_combos = []
        self.path_labels = []
        self.visibility_checks = []
        self.opacity_sliders = []
        self.opacity_labels = []
        self.manual_buttons = []
        # Opt-in heart-only analysis. These do not modify Mesh 1 or Mesh 2,
        # their rigid pose, or any of the legacy two-mesh comparison routines.
        self.heart_mesh: MeshData | None = None
        self.heart_path: str | None = None
        self.heart_offset = None   # Mesh 3 CAD file mm -> Mesh 2 file mm
        self.heart_match = None
        self.heart_plane = None    # origin and outward normal in Mesh 3 file mm
        self.heart_actor = None
        self.plane_actor = None
        self.preview_cut_actor = None
        self.preview_heart_actor = None
        self.preview_key = None
        self._preview_closed_poly = None
        self._preview_anatomical_poly = None
        self.metrics_mode = None
        self._map_lut = None
        self._map_range = None

        self._build_ui()
        self._preload_memory_mesh()
        # initial_stl is retained only for backward compatibility with callers.
        # Mesh 2 is deliberately not preloaded from an old STL selection.
        self._sync_scene(reset_view=True)

    def _build_ui(self):
        root = QVBoxLayout(self)

        # Always-visible controls: users need not reach the bottom of the side
        # panel to maximise or fit the currently loaded model(s).
        toolbar = QHBoxLayout()
        toolbar.addWidget(QLabel('3D comparison · Mesh 1 fixed, Mesh 2 mobile'), 1)
        fit_top = QPushButton('Fit meshes in view')
        fit_top.setToolTip('Reframe the 3D camera around the visible meshes')
        fit_top.clicked.connect(lambda: self._sync_scene(reset_view=True))
        toolbar.addWidget(fit_top)
        self.maximise_button = QPushButton('Maximize window')
        self.maximise_button.setToolTip('Maximise or restore this window; the control panel is scrollable')
        self.maximise_button.clicked.connect(self._toggle_maximised)
        toolbar.addWidget(self.maximise_button)
        root.addLayout(toolbar)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        root.addWidget(splitter, 1)

        viz = QWidget()
        viz.setMinimumWidth(350)
        lv = QVBoxLayout(viz)
        caption = QLabel('Mesh 1 (blue) is fixed · Mesh 2 (orange) is moved. '
                         'Both can be hidden or made transparent. '
                         'Measurements use millimetres, with no scale optimisation or mirroring.')
        caption.setWordWrap(True)
        lv.addWidget(caption)
        self.viewer_feedback = QLabel('Load Mesh 1 or Mesh 2 with Browse to display it here.')
        self.viewer_feedback.setWordWrap(True)
        lv.addWidget(self.viewer_feedback)
        self.vtk_widget = _ManagedQVTKWidget(viz)
        # Do not force a 610x480 Qt minimum: this made the splitter inflexible
        # on smaller screens and at Windows DPI scaling above 100%.
        self.vtk_widget.setMinimumSize(300, 260)
        self.vtk_widget.setSizePolicy(QSizePolicy.Policy.Expanding,
                                      QSizePolicy.Policy.Expanding)
        lv.addWidget(self.vtk_widget, 1)
        self.renderer = vtk.vtkRenderer()
        self.renderer.SetBackground(.08, .10, .13)
        self.renderer.SetBackground2(.15, .17, .20)
        self.renderer.GradientBackgroundOn()
        self.scalar_bar = vtk.vtkScalarBarActor()
        self.scalar_bar.SetVisibility(False)
        self.scalar_bar.SetNumberOfLabels(5)
        self.scalar_bar.SetWidth(.115)
        self.scalar_bar.SetHeight(.52)
        self.scalar_bar.SetPosition(.84, .18)
        self.scalar_bar.SetLabelFormat('%.3g')
        self.renderer.AddActor2D(self.scalar_bar)
        renwin = self.vtk_widget.GetRenderWindow()
        renwin.SetMultiSamples(0)  # robust display on lab PCs / Qt OpenGL drivers
        renwin.AddRenderer(self.renderer)
        renwin.GetInteractor().SetInteractorStyle(vtk.vtkInteractorStyleTrackballCamera())
        # This triad shows rotation and translation axes at the moving mesh
        # centroid. Unlike the corner marker, it follows the selected frame.
        self.rotation_axes_actor = vtk.vtkAxesActor()
        self.rotation_axes_actor.AxisLabelsOn()
        self.rotation_axes_actor.SetVisibility(False)
        self.renderer.AddActor(self.rotation_axes_actor)
        self.orientation_marker = vtk.vtkOrientationMarkerWidget()
        self.orientation_marker.SetOrientationMarker(vtk.vtkAxesActor())
        self.orientation_marker.SetInteractor(renwin.GetInteractor())
        self.orientation_marker.SetViewport(0., 0., .19, .19)
        # Enable only after VTK has a realised Qt render window.
        # Calling SetEnabled(1) during construction can prematurely initialise
        # a render context and leave the 3D pane black on some Windows setups.
        # VTK must be initialized AFTER Qt has created and shown the native
        # widget.  Initializing at QDialog construction often leaves a blank
        # render window on Windows even though the actors are loaded correctly.
        splitter.addWidget(viz)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(355)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        controls = QWidget()
        controls.setMinimumWidth(325)
        right = QVBoxLayout(controls)
        scroll.setWidget(controls)
        splitter.addWidget(scroll)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        splitter.setSizes([820, 520])
        self.main_splitter = splitter

        for index in (0, 1):
            group = QGroupBox('1 · Mesh 1 — FIXED' if index == 0 else
                              '2 · Mesh 2 — MOVING')
            g = QVBoxLayout(group)
            row = QHBoxLayout()
            path_label = QLabel('No mesh loaded')
            path_label.setWordWrap(True)
            row.addWidget(path_label, 1)
            self.path_labels.append(path_label)
            browse = QPushButton('Browse…')
            browse.clicked.connect(lambda _=False, idx=index: self._browse_mesh(idx))
            self.browse_buttons.append(browse)
            row.addWidget(browse)
            g.addLayout(row)

            units_row = QHBoxLayout()
            units_row.addWidget(QLabel('File units:'))
            units = QComboBox()
            units.addItem('Millimetres (mm)', 'mm')
            units.addItem('Metres (m)', 'm')
            units.setToolTip('Coordinates have no guaranteed units in STL/VTK. '
                             'Choose the units used when the file was saved.')
            units.currentIndexChanged.connect(lambda _=0, idx=index: self._units_changed(idx))
            self.unit_combos.append(units)
            units_row.addWidget(units, 1)
            g.addLayout(units_row)

            if index == 0:
                self.memory_combo = QComboBox()
                self.memory_combo.addItem('Select an available reconstructed mesh…', None)
                for mode in sorted(self.memory_meshes):
                    self.memory_combo.addItem(f'Use {mode}-view reconstruction (in memory)', mode)
                self.memory_combo.setEnabled(bool(self.memory_meshes))
                self.memory_combo.currentIndexChanged.connect(self._memory_selected)
                g.addWidget(self.memory_combo)

            appearance = QHBoxLayout()
            shown = QCheckBox('Visible')
            shown.setChecked(True)
            shown.toggled.connect(self._sync_scene)
            self.visibility_checks.append(shown)
            appearance.addWidget(shown)
            appearance.addWidget(QLabel('Opacity'))
            opacity = QSlider(Qt.Orientation.Horizontal)
            opacity.setRange(0, 100)
            opacity.setValue(65 if index == 0 else 70)
            label = QLabel(f'{opacity.value()}%')
            label.setMinimumWidth(40)
            opacity.valueChanged.connect(lambda value, idx=index: self._opacity_changed(idx, value))
            self.opacity_sliders.append(opacity)
            self.opacity_labels.append(label)
            appearance.addWidget(opacity, 1)
            appearance.addWidget(label)
            g.addLayout(appearance)
            right.addWidget(group)

        note = QLabel('STL is commonly stored in mm; MappePanoramic VTK is stored in m. '
                      'Always check the file-unit selectors before aligning.')
        note.setWordWrap(True)
        right.addWidget(note)

        self.comparison_mode = QComboBox()
        self.comparison_mode.addItem('Full meshes (original v5)', 'full')
        self.comparison_mode.addItem('Heart-only validation (Mesh 3 + cut plane)', 'heart')
        self.comparison_mode.currentIndexChanged.connect(self._heart_mode_changed)
        mode_row = QHBoxLayout()
        mode_row.addWidget(QLabel('Comparison mode'))
        mode_row.addWidget(self.comparison_mode, 1)
        right.addLayout(mode_row)

        map_group = QGroupBox('Physiological maps on reconstructed Mesh 1')
        map_layout = QVBoxLayout(map_group)
        self.map_selector = QComboBox()
        self.map_selector.addItem('Geometry only (no map)', None)
        self.map_selector.setToolTip(
            'Uses APA, APD, TTP and activation already projected by MappePanoramic '
            'onto this reconstruction. No camera mapping or 3D feature is recomputed.')
        self.map_selector.currentIndexChanged.connect(self._apply_map_display)
        map_layout.addWidget(self.map_selector)
        self.map_feedback = QLabel('Load a VTK reconstruction containing physiological vertex maps, '
                                   'or project the maps in the main application first.')
        self.map_feedback.setWordWrap(True)
        map_layout.addWidget(self.map_feedback)
        right.addWidget(map_group)

        # Additional controls live behind an explicit mode switch. No UI or
        # behaviour change to the original two-mesh workflow by default.
        self.heart_group = QGroupBox('Heart-only · Original CAD heart / MesoSPIM reference')
        hg = QVBoxLayout(self.heart_group)
        desc = QLabel('First align the reconstructed Mesh 1 with the FULL Fusion STL (Mesh 2). '
                      'Load the ORIGINAL heart STL as Mesh 3. The program verifies common vertices '
                      'between Mesh 3 and Mesh 2, then transfers the SAME rigid pose, '
                      'without scaling or independent ICP. Only the anatomical heart is measured.')
        desc.setWordWrap(True)
        hg.addWidget(desc)
        file_row = QHBoxLayout()
        self.heart_path_label = QLabel('Mesh 3 not loaded')
        self.heart_path_label.setWordWrap(True)
        file_row.addWidget(self.heart_path_label, 1)
        self.heart_browse = QPushButton('Browse Mesh 3…')
        self.heart_browse.clicked.connect(self._browse_heart)
        file_row.addWidget(self.heart_browse)
        hg.addLayout(file_row)
        unit_row = QHBoxLayout()
        unit_row.addWidget(QLabel('Mesh 3 units:'))
        self.heart_units = QComboBox()
        self.heart_units.addItem('Millimetres (mm)', 'mm')
        self.heart_units.addItem('Metres (m)', 'm')
        self.heart_units.currentIndexChanged.connect(self._heart_units_changed)
        unit_row.addWidget(self.heart_units, 1)
        hg.addLayout(unit_row)
        self.heart_match_label = QLabel('Load Mesh 2 and Mesh 3 to verify CAD correspondence.')
        self.heart_match_label.setWordWrap(True)
        hg.addWidget(self.heart_match_label)
        self.heart_detect = QPushButton('Detect cutting plane and verify CAD vertices')
        self.heart_detect.clicked.connect(self._detect_heart_plane)
        hg.addWidget(self.heart_detect)
        self.heart_plane_label = QLabel('No cutting plane detected.')
        self.heart_plane_label.setWordWrap(True)
        hg.addWidget(self.heart_plane_label)
        plane_opts = QHBoxLayout()
        plane_opts.addWidget(QLabel('Extra inward cut:'))
        self.heart_trim = QDoubleSpinBox()
        self.heart_trim.setDecimals(2)
        self.heart_trim.setRange(0, 2)
        self.heart_trim.setSingleStep(.05)
        self.heart_trim.setValue(0)
        self.heart_trim.setSuffix(' mm')
        self.heart_trim.setToolTip('0 = exact original Fusion cap. A positive value cuts BOTH meshes '
                                   'further toward the apex. Never moves the plane toward the cannula.')
        self.heart_trim.valueChanged.connect(self._heart_trim_changed)
        plane_opts.addWidget(self.heart_trim, 1)
        hg.addLayout(plane_opts)
        self.heart_visibility = QCheckBox('Show Mesh 3 (green)')
        self.heart_visibility.setChecked(True)
        self.heart_visibility.toggled.connect(self._sync_scene)
        hg.addWidget(self.heart_visibility)
        self.heart_show_plane = QCheckBox('Show detected plane (magenta)')
        self.heart_show_plane.setChecked(True)
        self.heart_show_plane.toggled.connect(self._sync_scene)
        hg.addWidget(self.heart_show_plane)
        self.heart_preview = QCheckBox('Preview reconstruction cut (non-destructive)')
        self.heart_preview.toggled.connect(self._heart_preview_changed)
        hg.addWidget(self.heart_preview)
        self.heart_approve = QCheckBox('I checked the cutting plane and the retained heart region.')
        self.heart_approve.setStyleSheet('QCheckBox { font-weight: bold; }')
        self.heart_approve.toggled.connect(self._update_actions)
        hg.addWidget(self.heart_approve)
        warning = QLabel('Measurements below use closed, identically cut volumes for Dice/IoU. '
                         'Anatomical surface distances exclude the cut cap and an edge margin. '
                         'Manual alignment and Mesh 1 remain unchanged.')
        warning.setWordWrap(True)
        hg.addWidget(warning)
        self.heart_group.setVisible(False)
        right.addWidget(self.heart_group)

        automatic = QGroupBox('3 · Automatic rigid alignment (Mesh 2 → Mesh 1)')
        a = QVBoxLayout(automatic)
        self.auto_button = QPushButton('Find PCA + ICP orientation candidates')
        self.auto_button.clicked.connect(self._start_auto)
        a.addWidget(self.auto_button)
        self.candidates_combo = QComboBox()
        self.candidates_combo.currentIndexChanged.connect(self._select_candidate)
        a.addWidget(self.candidates_combo)
        pose_warning = QLabel('Inspect the correspondence before confirming. '
                              'Automatic registration may reverse similar-looking ends.')
        pose_warning.setWordWrap(True)
        a.addWidget(pose_warning)
        right.addWidget(automatic)

        manual = QGroupBox('4 · Manual correction — move Mesh 2 only')
        m = QGridLayout(manual)
        self.rotation_frame = QComboBox()
        self.rotation_frame.addItem('World XYZ (Mesh 1)', 'world')
        self.rotation_frame.addItem('Local XYZ (Mesh 2 file)', 'local')
        self.rotation_frame.addItem('Principal axes (Mesh 2 PCA)', 'pca')
        self.rotation_frame.setToolTip(
            'Applies to BOTH rotations and translations. World: fixed Mesh 1 coordinates. '
            'Local: XYZ axes in the Mesh 2 file, which rotate with Mesh 2. '
            'PCA: shape principal axes estimated from Mesh 2; they also rotate with it.')
        self.rotation_frame.currentIndexChanged.connect(self._rotation_frame_changed)
        m.addWidget(QLabel('Axes for Rotate / Move'), 0, 0)
        m.addWidget(self.rotation_frame, 0, 1, 1, 2)
        axis_note = QLabel('The chosen axes apply to both Rotate and Move. '
                           'Local and PCA axes follow the orientation of Mesh 2. '
                           'Rotation uses its current centroid; translation moves the mesh along the selected axis.')
        axis_note.setWordWrap(True)
        m.addWidget(axis_note, 1, 0, 1, 3)
        self.axes_checkbox = QCheckBox('Show transformation axes at Mesh 2 centre')
        self.axes_checkbox.setChecked(True)
        self.axes_checkbox.toggled.connect(self._sync_scene)
        m.addWidget(self.axes_checkbox, 2, 0, 1, 3)
        self.rotation_step = QDoubleSpinBox()
        self.rotation_step.setRange(.1, 180)
        self.rotation_step.setValue(5)
        self.rotation_step.setSuffix('°')
        m.addWidget(QLabel('Rotation step'), 3, 0)
        m.addWidget(self.rotation_step, 3, 1, 1, 2)
        for i, ax in enumerate('XYZ', start=1):
            m.addWidget(QLabel('Rotate ' + ax), i+3, 0)
            minus, plus = QPushButton('−'), QPushButton('+')
            minus.clicked.connect(lambda _=False, axis=i-1: self._rotate(axis, -self.rotation_step.value()))
            plus.clicked.connect(lambda _=False, axis=i-1: self._rotate(axis, self.rotation_step.value()))
            m.addWidget(minus, i+3, 1)
            m.addWidget(plus, i+3, 2)
            self.manual_buttons.extend([minus, plus])
        self.translation_step = QDoubleSpinBox()
        self.translation_step.setDecimals(2)
        self.translation_step.setRange(.01, 10)
        self.translation_step.setValue(.20)
        self.translation_step.setSuffix(' mm')
        m.addWidget(QLabel('Translation step'), 7, 0)
        m.addWidget(self.translation_step, 7, 1, 1, 2)
        for i, ax in enumerate('XYZ', start=5):
            m.addWidget(QLabel('Move ' + ax), i+3, 0)
            minus, plus = QPushButton('−'), QPushButton('+')
            minus.clicked.connect(lambda _=False, axis=i-5: self._translate(axis, -self.translation_step.value()))
            plus.clicked.connect(lambda _=False, axis=i-5: self._translate(axis, self.translation_step.value()))
            m.addWidget(minus, i+3, 1)
            m.addWidget(plus, i+3, 2)
            self.manual_buttons.extend([minus, plus])
        reset = QPushButton('Reset Mesh 2 to centroid alignment')
        reset.clicked.connect(self._reset_pose)
        m.addWidget(reset, 11, 0, 1, 3)
        self.manual_buttons.append(reset)
        fit = QPushButton('Fit 3D view')
        fit.clicked.connect(lambda: self._sync_scene(reset_view=True))
        m.addWidget(fit, 12, 0, 1, 3)
        right.addWidget(manual)

        qc = QGroupBox('5 · Quantitative comparison')
        q = QVBoxLayout(qc)
        self.quick_stats = QLabel('Load both meshes to preview the alignment.')
        self.quick_stats.setWordWrap(True)
        q.addWidget(self.quick_stats)
        self.confirm = QCheckBox('I visually checked Mesh 1 and Mesh 2 orientation and correspondence.')
        self.confirm.setStyleSheet('QCheckBox { font-weight: bold; }')
        self.confirm.toggled.connect(self._update_actions)
        q.addWidget(self.confirm)
        row = QHBoxLayout()
        row.addWidget(QLabel('Voxel spacing:'))
        self.voxel_combo = QComboBox()
        for name, spacing in [('0.20 mm (fast)', .20), ('0.15 mm (recommended)', .15),
                              ('0.10 mm (fine)', .10)]:
            self.voxel_combo.addItem(name, spacing)
        self.voxel_combo.setCurrentIndex(1)
        self.voxel_combo.currentIndexChanged.connect(self._invalidate)
        row.addWidget(self.voxel_combo, 1)
        q.addLayout(row)
        self.measure_button = QPushButton('Calculate measures')
        self.measure_button.clicked.connect(self._start_metrics)
        q.addWidget(self.measure_button)
        self.metric_table = QTableWidget(0, 2)
        self.metric_table.setHorizontalHeaderLabels(['Metric', 'Value'])
        self.metric_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.metric_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.metric_table.setMinimumHeight(320)
        q.addWidget(self.metric_table)
        self.save_button = QPushButton('Save aligned Mesh 2, transform, CSV and JSON…')
        self.save_button.clicked.connect(self._save_results)
        q.addWidget(self.save_button)
        self.status = QLabel('Mesh 1 stays fixed; Mesh 2 alone receives the registration transform.')
        self.status.setWordWrap(True)
        q.addWidget(self.status)
        right.addWidget(qc)
        right.addStretch(1)

        footer = QHBoxLayout()
        footer.addStretch(1)
        exit_button = QPushButton('Close')
        exit_button.clicked.connect(self.close)
        footer.addWidget(exit_button)
        root.addLayout(footer)
        self._update_actions()

    def _is_heart_mode(self):
        return self.comparison_mode.currentData() == 'heart'

    def _heart_mode_changed(self, *args):
        self.heart_group.setVisible(self._is_heart_mode())
        self.measure_button.setText('Calculate heart-only measures' if self._is_heart_mode()
                                    else 'Calculate measures')
        self.save_button.setText('Save heart-only meshes, plane, CSV and JSON…'
                                 if self._is_heart_mode() else
                                 'Save aligned Mesh 2, transform, CSV and JSON…')
        self._invalidate()
        self._sync_scene(reset_view=True)

    def _browse_heart(self):
        start = str(Path(self.heart_path).parent) if self.heart_path else str(Path.home())
        path, _ = QFileDialog.getOpenFileName(
            self, 'Load Mesh 3 · original anatomical heart', start,
            '3D meshes (*.stl *.vtk *.vtp *.ply);;All files (*)')
        if not path:
            return
        units = 'mm' if Path(path).suffix.lower() in ('.stl', '.ply') else 'm'
        try:
            newmesh = load_mesh(path, units)
            self.heart_units.blockSignals(True)
            self.heart_units.setCurrentIndex(self.heart_units.findData(units))
            self.heart_units.blockSignals(False)
            self._set_heart_mesh(newmesh, path)
        except Exception as exc:
            QMessageBox.critical(self, 'Mesh 3 error', str(exc))

    def _heart_units_changed(self, *args):
        if not self.heart_path or self._busy():
            return
        try:
            self._set_heart_mesh(load_mesh(self.heart_path, self.heart_units.currentData()),
                                 self.heart_path)
        except Exception as exc:
            QMessageBox.critical(self, 'Mesh 3 unit conversion error', str(exc))

    def _set_heart_mesh(self, mesh, path):
        self.heart_mesh = mesh
        self.heart_path = str(Path(path).resolve())
        self.heart_path_label.setText(f'{Path(path).name} [{mesh.original_units}]')
        if self.heart_actor is not None:
            self.renderer.RemoveActor(self.heart_actor)
        self.heart_actor = self._create_actor(mesh.polydata_mm, (.28, .91, .53), .72)
        self.renderer.AddActor(self.heart_actor)
        self._prepare_heart_geometry(show_error=True)
        self._invalidate()
        self._sync_scene(reset_view=True)

    def _prepare_heart_geometry(self, show_error=False):
        self.heart_offset = self.heart_match = self.heart_plane = None
        self.heart_approve.blockSignals(True)
        self.heart_approve.setChecked(False)
        self.heart_approve.blockSignals(False)
        self.preview_key = None
        if not self.meshes[1] or not self.heart_mesh:
            self.heart_match_label.setText('Load Mesh 2 and Mesh 3 to verify CAD correspondence.')
            self.heart_plane_label.setText('No cutting plane detected.')
            return
        try:
            match = infer_cad_cut_offset(self.meshes[1], self.heart_mesh)
            plane = detect_cut_plane_reference(self.heart_mesh)
            self.heart_match, self.heart_offset, self.heart_plane = match, match['offset_mm'], plane
            self.heart_match_label.setText(
                f'CAD match: {match["matches"]}/{match["n_vertices"]} common vertices '
                f'({100*match["matched_fraction"]:.2f}%); '
                f'cut axis {match.get("shortened_axis", "-")} · '
                f'matched-vertex max {match["max_mm"]:.7f} mm · offset '
                f'[{self.heart_offset[0]:+.5f}, {self.heart_offset[1]:+.5f}, '
                f'{self.heart_offset[2]:+.5f}] mm (no rotation/scale).')
            self.heart_plane_label.setText(
                f'Plane detected: {plane["n_planar_faces"]} planar triangles · '
                f'area {plane["planar_area_mm2"]:.3f} mm² · '
                f'RMS {plane["planar_rms_mm"]:.8f} mm. '
                'Normal points toward discarded cannula; preview and approve.')
        except Exception as exc:
            self.heart_match_label.setText('CAD validation failed: ' + str(exc))
            self.heart_plane_label.setText('No reliable plane. Heart-only measures disabled.')
            if show_error:
                QMessageBox.warning(self, 'Heart-only input validation', str(exc))
        self._update_actions()

    def _detect_heart_plane(self):
        self._prepare_heart_geometry(show_error=True)
        self._invalidate()
        self._sync_scene(reset_view=True)

    def _heart_trim_changed(self, *args):
        self.heart_approve.setChecked(False)
        self.preview_key = None
        self._invalidate()
        self._sync_scene()

    def _heart_preview_changed(self, *args):
        self.preview_key = None
        self._sync_scene(reset_view=True)

    def _heart_world_plane(self):
        if self.heart_plane is None or self.heart_offset is None:
            return None
        return registered_cut_plane(self.heart_plane, self.heart_offset, self.R,
                                    self.t, self.heart_trim.value())

    def _sync_heart_view(self):
        active = self._is_heart_mode()
        if self.heart_actor is not None:
            self.heart_actor.SetVisibility(bool(active and self.heart_offset is not None
                                                and self.heart_visibility.isChecked()))
            if self.heart_offset is not None:
                self.heart_actor.SetUserMatrix(self._vtk_transform_matrix(
                    self.R, self.R @ self.heart_offset + self.t))
        wp = self._heart_world_plane() if active else None
        if wp is not None and self.heart_show_plane.isChecked():
            origin, normal = wp
            dim = np.linalg.norm(np.ptp(self.heart_mesh.points_mm, axis=0))
            e = np.array([1., 0., 0.]) if abs(normal[0]) < .8 else np.array([0., 1., 0.])
            u = np.cross(normal, e)
            u /= np.linalg.norm(u)
            v = np.cross(normal, u)
            size = .8*dim
            plane = vtk.vtkPlaneSource()
            plane.SetOrigin(*(origin-size*u-size*v))
            plane.SetPoint1(*(origin+size*u-size*v))
            plane.SetPoint2(*(origin-size*u+size*v))
            plane.Update()
            if self.plane_actor is None:
                self.plane_actor = self._create_actor(plane.GetOutput(), (1., .25, .80), .45)
                self.plane_actor.GetProperty().SetRepresentationToWireframe()
                self.plane_actor.GetProperty().SetLineWidth(2)
                self.renderer.AddActor(self.plane_actor)
            else:
                self.plane_actor.GetMapper().SetInputData(plane.GetOutput())
            self.plane_actor.SetVisibility(True)
        elif self.plane_actor is not None:
            self.plane_actor.SetVisibility(False)

        preview = bool(active and wp is not None and self.heart_preview.isChecked()
                       and self.meshes[0] is not None)
        if preview:
            key = (tuple(self.R.ravel()), tuple(self.t),
                   tuple(self.heart_offset), float(self.heart_trim.value()),
                   id(self.meshes[0]), id(self.heart_mesh))
            if key != self.preview_key:
                try:
                    rec, heart, cut_origin, cut_normal = prepare_heart_only(
                        self.meshes[0], self.heart_mesh, self.heart_offset,
                        self.R, self.t, self.heart_plane, self.heart_trim.value())
                    for actor in (self.preview_cut_actor, self.preview_heart_actor):
                        if actor is not None:
                            self.renderer.RemoveActor(actor)
                    self._preview_closed_poly = rec.polydata_mm
                    self._preview_anatomical_poly = anatomical_map_display_poly(
                        rec, cut_origin, cut_normal)
                    self.preview_cut_actor = self._create_actor(rec.polydata_mm, self.COLORS[0], .80)
                    self.preview_heart_actor = self._create_actor(heart.polydata_mm, (.28,.91,.53), .70)
                    self.renderer.AddActor(self.preview_cut_actor)
                    self.renderer.AddActor(self.preview_heart_actor)
                    self.preview_key = key
                    self._apply_map_display()
                    self.viewer_feedback.setText('Preview: CLOSED cut of Mesh 1 (blue) '
                                                 'and aligned anatomical Mesh 3 (green). '
                                                 'Original meshes remain untouched.')
                except Exception as exc:
                    self.preview_key = None
                    self.heart_preview.blockSignals(True)
                    self.heart_preview.setChecked(False)
                    self.heart_preview.blockSignals(False)
                    self.status.setText('Heart cut preview error: ' + str(exc))
                    preview = False
        for actor in (self.preview_cut_actor, self.preview_heart_actor):
            if actor is not None:
                actor.SetVisibility(preview)
        if preview:
            # Do not show the full cannula/support while inspecting the anatomical cut.
            for actor in self.actors:
                if actor is not None:
                    actor.SetVisibility(False)
            if self.heart_actor is not None:
                self.heart_actor.SetVisibility(False)

    @staticmethod
    def _vtk_transform_matrix(R, t):
        result = vtk.vtkMatrix4x4()
        for i in range(3):
            for j in range(3):
                result.SetElement(i,j,float(R[i,j]))
            result.SetElement(i,3,float(t[i]))
        return result

    def _preload_memory_mesh(self):
        if not self.memory_meshes:
            return
        mode = self.selected_mode if self.selected_mode in self.memory_meshes else next(reversed(self.memory_meshes))
        index = self.memory_combo.findData(mode)
        self.memory_combo.setCurrentIndex(index)

    def _memory_selected(self, *args):
        mode = self.memory_combo.currentData()
        if mode is None or mode not in self.memory_meshes:
            return
        self._set_mesh(0, self.memory_meshes[mode], f'Current {mode}-view reconstruction',
                       file_path=None)
        self.unit_combos[0].blockSignals(True)
        self.unit_combos[0].setCurrentIndex(self.unit_combos[0].findData('m'))
        self.unit_combos[0].blockSignals(False)
        self.unit_combos[0].setEnabled(False)
        self._sync_scene(reset_view=True)

    def _browse_mesh(self, slot):
        start = str(Path(self.mesh_paths[slot]).parent) if self.mesh_paths[slot] else str(Path.home())
        path, _ = QFileDialog.getOpenFileName(
            self, f'Load Mesh {slot+1}', start,
            '3D meshes (*.stl *.vtk *.vtp *.ply);;All files (*)')
        if not path:
            return
        default_units = 'mm' if Path(path).suffix.lower() in ('.stl', '.ply') else 'm'
        try:
            mesh = load_mesh(path, default_units)
            self.unit_combos[slot].blockSignals(True)
            self.unit_combos[slot].setCurrentIndex(self.unit_combos[slot].findData(default_units))
            self.unit_combos[slot].blockSignals(False)
            self.unit_combos[slot].setEnabled(True)
            if slot == 0 and self.memory_combo.count():
                self.memory_combo.blockSignals(True)
                self.memory_combo.setCurrentIndex(0)
                self.memory_combo.blockSignals(False)
            self._set_mesh(slot, mesh, Path(path).name, file_path=path)
            self._sync_scene(reset_view=True)
            # Windows may expose the native OpenGL child slightly later than
            # the Browse dialog closes; repeat one fit after that exposure.
            QTimer.singleShot(120, lambda: self._sync_scene(reset_view=True))
        except Exception as exc:
            QMessageBox.critical(self, 'Mesh loading error', str(exc))

    def _units_changed(self, slot):
        path = self.mesh_paths[slot]
        if not path:
            return
        previous_units = self.meshes[slot].original_units if self.meshes[slot] else None
        try:
            units = self.unit_combos[slot].currentData()
            self._set_mesh(slot, load_mesh(path, units), Path(path).name, file_path=path)
            self._sync_scene(reset_view=True)
        except Exception as exc:
            if previous_units is not None:
                self.unit_combos[slot].blockSignals(True)
                self.unit_combos[slot].setCurrentIndex(self.unit_combos[slot].findData(previous_units))
                self.unit_combos[slot].blockSignals(False)
            QMessageBox.critical(self, 'Units error', str(exc))

    def _set_mesh(self, slot, mesh: MeshData, label: str, file_path=None):
        if self._busy():
            QMessageBox.warning(self, 'Operation running', 'Finish the current operation first.')
            return
        self.meshes[slot] = mesh
        self.mesh_paths[slot] = str(Path(file_path).resolve()) if file_path else None
        self.path_labels[slot].setText(f'{label}   [{mesh.original_units}]')
        if self.actors[slot] is not None:
            self.renderer.RemoveActor(self.actors[slot])
        self.actors[slot] = self._create_actor(mesh.polydata_mm, self.COLORS[slot],
                                                self.opacity_sliders[slot].value() / 100.0)
        # A newly browsed mesh should be shown even if the old one was hidden.
        self.visibility_checks[slot].blockSignals(True)
        self.visibility_checks[slot].setChecked(True)
        self.visibility_checks[slot].blockSignals(False)
        self.actors[slot].SetVisibility(True)
        self.renderer.AddActor(self.actors[slot])
        self.renderer.Modified()
        if slot == 0:
            self._refresh_map_selector()
        self.viewer_feedback.setText(
            f'Mesh {slot + 1} loaded: {mesh.polydata_mm.GetNumberOfPoints():,} vertices, '
            f'{mesh.polydata_mm.GetNumberOfPolys():,} triangles · {label}. '
            'Use Fit meshes in view if needed.')
        self.samples[slot] = area_sample(mesh, 2200, 24 + slot)
        if slot == 1 and self.heart_mesh is not None:
            self._prepare_heart_geometry(show_error=False)
        if slot == 1:
            # Sample uniformly over triangle AREA (STL contains repeated vertices).
            # The frame is fixed in Mesh 2 source coordinates; when Mesh 2 moves,
            # the three axis directions are transformed by its current R.
            _, self.mesh2_principal_axes = pca_frame(self.samples[1])
        self.R = np.eye(3)
        self.t = (self.meshes[0].centroid_mm - self.meshes[1].centroid_mm
                  if all(self.meshes) else np.zeros(3))
        self.candidates = []
        self._show_candidates()
        self._invalidate()
        self._sync_scene()
        self._update_actions()

    def _adopt_parent_projected_mesh(self, parent):
        """Use a finished physiological projection if it matches stored geometry.

        Never mix an older 4-view map with a freshly built 8-view geometry.
        The check compares the vertices in the original calibration frame.
        """
        if parent is None:
            return
        try:
            from panoramic.validation.mesh_metrics import available_physiological_maps
            projected = getattr(parent, 'mesh', None)
            current_mode = getattr(parent, '_built_reconstruction_mode', None)
            if projected is None or current_mode not in self.memory_meshes:
                return
            # The project stores the calibrated geometry in metres.
            from vtk.util.numpy_support import vtk_to_numpy as _to_numpy
            pd = projected.GetPointData() if hasattr(projected, 'GetPointData') else None
            if pd is None or not available_physiological_maps(projected):
                return
            ref = self.memory_meshes[current_mode]
            rawpts = _to_numpy(projected.GetPoints().GetData())
            if (len(rawpts) != len(ref.points_mm)
                    or not np.allclose(rawpts * 1000., ref.points_mm, atol=1e-5, rtol=0.)):
                return
            self.memory_meshes[current_mode] = mesh_from_calibrated_polydata(
                projected, f'{current_mode}_views_projected_in_memory.vtk')
        except Exception:
            # Optional convenience; failures must never prevent alignment.
            return

    def _refresh_map_selector(self):
        from panoramic.validation.mesh_metrics import available_physiological_maps
        previous = self.map_selector.currentData()
        names = (available_physiological_maps(self.meshes[0].polydata_mm)
                 if self.meshes[0] is not None else [])
        self.map_selector.blockSignals(True)
        self.map_selector.clear()
        self.map_selector.addItem('Geometry only (no map)', None)
        for name in names:
            self.map_selector.addItem(name.upper(), name)
        index = self.map_selector.findData(previous)
        self.map_selector.setCurrentIndex(max(0, index))
        self.map_selector.blockSignals(False)
        if names:
            self.map_feedback.setText(
                'Available vertex maps: ' + ', '.join(x.upper() for x in names) + '. '
                'When you preview the anatomical cut, exactly the same values '
                'are carried to its surface. The artificial cut cap has no measured values.')
        else:
            self.map_feedback.setText(
                'This mesh has no finite APA/APD/TTP/activation vertex maps. '
                'Use the main 3D projection first, or load its saved map-enriched VTK as Mesh 1.')
        self._apply_map_display()

    def _apply_map_display(self, *args):
        """Render already calculated maps, preserving identical colour limits."""
        name = self.map_selector.currentData()
        mesh1 = self.meshes[0] if self.meshes else None
        selected = None
        if name is not None and mesh1 is not None:
            arr = mesh1.polydata_mm.GetPointData().GetArray(name)
            if arr is not None and arr.GetNumberOfComponents() == 1:
                values = np.asarray(vtk_to_numpy(arr), float)
                good = values[np.isfinite(values)]
                if len(good):
                    lo, hi = float(good.min()), float(good.max())
                    if hi <= lo:
                        hi = lo + max(1e-6, abs(lo)*1e-6)
                    lut = vtk.vtkLookupTable()
                    lut.SetNumberOfTableValues(256)
                    lut.SetRange(lo, hi)
                    lut.SetHueRange(0.667, 0.)
                    lut.SetNanColor(.45, .45, .45, 1.)
                    lut.Build()
                    selected = (name, lut, lo, hi)
        if self.preview_cut_actor is not None and self._preview_closed_poly is not None:
            display_poly = (self._preview_anatomical_poly if selected is not None
                            and self._preview_anatomical_poly is not None
                            else self._preview_closed_poly)
            self.preview_cut_actor.GetMapper().SetInputData(display_poly)
        for actor in (self.actors[0] if self.actors else None, self.preview_cut_actor):
            if actor is None:
                continue
            mapper = actor.GetMapper()
            if selected is None or actor.GetMapper().GetInput().GetPointData().GetArray(name) is None:
                mapper.ScalarVisibilityOff()
            else:
                mapper.SetScalarModeToUsePointFieldData()
                mapper.SelectColorArray(name)
                mapper.SetColorModeToMapScalars()
                mapper.SetLookupTable(selected[1])
                mapper.SetScalarRange(selected[2], selected[3])
                mapper.UseLookupTableScalarRangeOn()
                mapper.ScalarVisibilityOn()
        if selected is None:
            self.scalar_bar.SetVisibility(False)
        else:
            self.scalar_bar.SetTitle(selected[0].upper())
            self.scalar_bar.SetLookupTable(selected[1])
            self.scalar_bar.SetVisibility(True)
        self._request_render()

    @staticmethod
    def _create_actor(poly, color, alpha):
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputData(poly)
        mapper.ScalarVisibilityOff()
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        mapper.Update()
        actor.GetProperty().SetColor(*color)
        actor.GetProperty().BackfaceCullingOff()
        actor.GetProperty().SetOpacity(alpha)
        actor.GetProperty().SetInterpolationToPhong()
        return actor

    def _opacity_changed(self, idx, value):
        self.opacity_labels[idx].setText(f'{value}%')
        if self.actors[idx] is not None:
            self.actors[idx].GetProperty().SetOpacity(value / 100.0)
        # Opacity does not change geometry: avoid redundant distance calculations.
        self._request_render()

    def _sync_scene(self, *args, reset_view=False):
        """Update actors without depending on Qt's native window being ready."""
        if self._closing:
            return
        for i, actor in enumerate(self.actors):
            if actor is None:
                continue
            actor.SetVisibility(bool(self.visibility_checks[i].isChecked()))
            if i == 1:
                mat = vtk.vtkMatrix4x4()
                for a in range(3):
                    for b in range(3):
                        mat.SetElement(a, b, float(self.R[a, b]))
                    mat.SetElement(a, 3, float(self.t[a]))
                actor.SetUserMatrix(mat)
        # Keep the rotation/translation axes triad anchored to the moving centroid.
        # Its axes are distinct from the bottom-left world-orientation marker.
        if self.meshes[1] is not None:
            frame = self.rotation_frame.currentData()
            rotation_axes = np.column_stack([
                alignment_axis(self.R, axis, frame=frame,
                               pca_axes=self.mesh2_principal_axes)
                for axis in range(3)
            ])
            centroid = self.R @ self.meshes[1].centroid_mm + self.t
            bounds = np.ptp(self.meshes[1].points_mm, axis=0)
            length = max(0.1, 0.20 * float(np.linalg.norm(bounds)))
            self.rotation_axes_actor.SetTotalLength(length, length, length)
            matrix = vtk.vtkMatrix4x4()
            for i in range(3):
                for j in range(3):
                    matrix.SetElement(i, j, float(rotation_axes[i, j]))
                matrix.SetElement(i, 3, float(centroid[i]))
            self.rotation_axes_actor.SetUserMatrix(matrix)
            self.rotation_axes_actor.SetVisibility(bool(self.axes_checkbox.isChecked()))
        else:
            self.rotation_axes_actor.SetVisibility(False)
        self._sync_heart_view()
        if all(self.meshes):
            info = diagnostics(self.samples[1], self.samples[0], self.R, self.t)
            self.quick_stats.setText(
                f'Mesh 2 → Mesh 1 (preview): median {info["source_to_reference_median_mm"]:.3f} mm, '
                f'P95 {info["source_to_reference_p95_mm"]:.3f} mm. '
                'Validate orientation before calculating the final measures.')
        else:
            self.quick_stats.setText('Load Mesh 1 and Mesh 2 to start aligning and measuring.')
        if reset_view:
            self._camera_fit_pending = True
        self._request_render()

    def _toggle_maximised(self):
        if self.isMaximized():
            self.showNormal()
        else:
            self.showMaximized()
        self._update_maximise_button()
        self._sync_scene(reset_view=True)

    def _update_maximise_button(self):
        self.maximise_button.setText('Restore window' if self.isMaximized()
                                     else 'Maximize window')

    def showEvent(self, event):
        super().showEvent(event)
        if self._closing:
            return
        if self._first_show:
            self._first_show = False
            # Maximize at launch; can be restored with the title-bar control
            # or the dedicated button.  Defer until Qt's showEvent has ended.
            QTimer.singleShot(0, self._initialise_visible_window)
        else:
            self._request_render()

    def _initialise_visible_window(self):
        if self._closing or not self.isVisible():
            return
        self.showMaximized()
        self._update_maximise_button()
        self._ensure_vtk_ready()
        self._request_render(reset_view=True)

    def _ensure_vtk_ready(self):
        if self._closing or self._vtk_initialized or not self.vtk_widget.isVisible():
            return
        self.vtk_widget.Initialize()
        self.orientation_marker.SetEnabled(1)
        self.orientation_marker.InteractiveOff()
        self._vtk_initialized = True

    def _request_render(self, reset_view=False):
        if reset_view:
            self._camera_fit_pending = True
        if self._closing or self._render_queued or not self.isVisible():
            return
        self._render_queued = True
        QTimer.singleShot(0, self._render_ready_scene)

    def _render_ready_scene(self):
        """Frame mesh bounds AFTER widget exposure, then render in the Qt loop.

        Never silently infer geometry from mesh units: actors always contain
        coordinates in mm, and SetUserMatrix moves Mesh 2 into Mesh 1 space.
        """
        self._render_queued = False
        if self._closing or not self.isVisible() or not self.vtk_widget.isVisible():
            return
        self._ensure_vtk_ready()
        if self._camera_fit_pending:
            self._camera_fit_pending = False
            # Only visible actors participate.  An invisible old actor must not
            # prevent the newly browsed mesh from filling the viewport.
            self.renderer.ResetCamera()
            self.renderer.ResetCameraClippingRange()
            camera = self.renderer.GetActiveCamera()
            camera.ParallelProjectionOn()
            camera.Zoom(0.90)
        self.vtk_widget.GetRenderWindow().Render()
        self.vtk_widget.update()

    def _busy(self):
        return ((self.auto_thread is not None and self.auto_thread.isRunning()) or
                (self.metrics_thread is not None and self.metrics_thread.isRunning()))

    def _invalidate(self, *args):
        if self._busy():
            return
        self.metrics = None
        self.metrics_mode = None
        self.confirm.setChecked(False)
        self.metric_table.setRowCount(0)
        self._update_actions()

    def _reset_pose(self):
        if not all(self.meshes):
            return
        self.R = np.eye(3)
        self.t = self.meshes[0].centroid_mm - self.meshes[1].centroid_mm
        self.candidates = []
        self._show_candidates()
        self._invalidate()
        self._sync_scene()

    def _rotation_frame_changed(self, *args):
        # Changing coordinate frames changes rotation AND translation directions,
        # but not the current pose. Previously calculated metrics remain valid.
        self._sync_scene()

    def _rotate(self, axis, angle):
        if not all(self.meshes) or self._busy():
            return
        frame = self.rotation_frame.currentData()
        self.R, self.t = shift_rotation(
            self.R, self.t, self.meshes[1].centroid_mm, axis, angle,
            frame=frame, pca_axes=self.mesh2_principal_axes)
        self._invalidate()
        self._sync_scene()

    def _translate(self, axis, offset):
        if not all(self.meshes) or self._busy():
            return
        self.t = shift_translation(
            self.R, self.t, axis, offset,
            frame=self.rotation_frame.currentData(),
            pca_axes=self.mesh2_principal_axes)
        self._invalidate()
        self._sync_scene()

    def _start_auto(self):
        if not all(self.meshes) or self._busy():
            return
        self.status.setText('Finding rigid PCA + ICP candidates…')
        self.auto_thread = _AutoAlignThread(self.meshes[1], self.meshes[0])
        self.auto_thread.result.connect(self._auto_ready)
        self.auto_thread.error.connect(self._thread_error)
        self.auto_thread.finished.connect(self._update_actions)
        self.auto_thread.start()
        self._update_actions()

    def _auto_ready(self, candidates):
        self.candidates = candidates
        self._show_candidates()
        self.status.setText('Select a pose, inspect it, and confirm the correspondence.')

    def _show_candidates(self):
        self.candidates_combo.blockSignals(True)
        self.candidates_combo.clear()
        for i, candidate in enumerate(self.candidates):
            self.candidates_combo.addItem(
                f'Pose {i+1}: alignment score {candidate["score"]:.3f} mm', i)
        self.candidates_combo.blockSignals(False)
        if self.candidates:
            self._select_candidate()

    def _select_candidate(self, *args):
        idx = self.candidates_combo.currentData()
        if idx is None or idx < 0 or idx >= len(self.candidates):
            return
        self.R = self.candidates[idx]['R'].copy()
        self.t = self.candidates[idx]['t'].copy()
        self._invalidate()
        self._sync_scene()

    def _start_metrics(self):
        if not all(self.meshes) or not self.confirm.isChecked() or self._busy():
            return
        if self._is_heart_mode():
            if (self.heart_mesh is None or self.heart_plane is None
                    or self.heart_offset is None or not self.heart_approve.isChecked()):
                return
            self.status.setText('Calculating heart-only: closed volumes and cap-excluded epicardial errors…')
            self.metrics_mode = 'heart'
            self.metrics_thread = _HeartOnlyMetricsThread(
                self.meshes[0], self.heart_mesh, self.heart_offset,
                self.R, self.t, self.heart_plane, self.voxel_combo.currentData(),
                self.heart_trim.value(), .12)
        else:
            self.status.setText('Measuring Dice, IoU, volumes and triangle-surface distances…')
            self.metrics_mode = 'full'
            self.metrics_thread = _MetricsThread(self.meshes[1], self.meshes[0], self.R,
                                                 self.t, self.voxel_combo.currentData())
        self.metrics_thread.result.connect(self._metrics_ready)
        self.metrics_thread.error.connect(self._thread_error)
        self.metrics_thread.finished.connect(self._update_actions)
        self.metrics_thread.start()
        self._update_actions()

    def _metrics_ready(self, result):
        self.metrics = result
        fields = [
            ('dice', 'Dice', 3), ('iou', 'IoU', 3),
            ('mesh1_volume_mm3', 'Mesh 1 volume [mm³]', 2),
            ('mesh2_volume_mm3', 'Mesh 2 volume [mm³]', 2),
            ('mesh2_minus_mesh1_volume_mm3', 'Mesh 2 − Mesh 1 [mm³]', 2),
            ('mesh2_minus_mesh1_pct_of_mesh1', 'Mesh 2 − Mesh 1 [% of Mesh 1]', 2),
            ('intersection_volume_mm3', 'Overlap volume [mm³]', 2),
            ('mesh1_only_volume_mm3', 'Only Mesh 1 [mm³]', 2),
            ('mesh2_only_volume_mm3', 'Only Mesh 2 [mm³]', 2),
            ('mesh1_coverage_pct', 'Mesh 1 volume recovered [%]', 2),
            ('mesh2_coverage_pct', 'Mesh 2 volume recovered [%]', 2),
            ('mesh1_to_mesh2_median_mm', 'Mesh 1 → Mesh 2 median [mm]', 3),
            ('mesh1_to_mesh2_mean_mm', 'Mesh 1 → Mesh 2 mean [mm]', 3),
            ('mesh1_to_mesh2_p95_mm', 'Mesh 1 → Mesh 2 P95 [mm]', 3),
            ('mesh2_to_mesh1_median_mm', 'Mesh 2 → Mesh 1 median [mm]', 3),
            ('mesh2_to_mesh1_mean_mm', 'Mesh 2 → Mesh 1 mean [mm]', 3),
            ('mesh2_to_mesh1_p95_mm', 'Mesh 2 → Mesh 1 P95 [mm]', 3),
        ]
        if self.metrics_mode == 'full':
            # Mirrors the heart-only surface family. Both *uncut* meshes are
            # sampled including all faces; no artificial cut cap is removed.
            fields.extend([
                ('surface_assd_mm', 'Surface ASSD [mm]', 4),
                ('surface_symmetric_rms_mm', 'Surface symmetric RMS [mm]', 4),
                ('surface_hd95_mm', 'Surface HD95 [mm]', 4),
                ('surface_mesh1_to_mesh2_mean_mm', 'Surface Mesh 1 → Mesh 2 mean [mm]', 4),
                ('surface_mesh1_to_mesh2_p95_mm', 'Surface Mesh 1 → Mesh 2 P95 [mm]', 4),
                ('surface_mesh2_to_mesh1_mean_mm', 'Surface Mesh 2 → Mesh 1 mean [mm]', 4),
                ('surface_mesh2_to_mesh1_p95_mm', 'Surface Mesh 2 → Mesh 1 P95 [mm]', 4),
                ('surface_mesh1_minus_mesh2_signed_bias_mm', 'Signed bias (Mesh 1 outside) [mm]', 4),
                ('surface_dice_0.10mm', 'Surface Dice ≤0.10 mm', 4),
                ('surface_dice_0.25mm', 'Surface Dice ≤0.25 mm', 4),
                ('surface_dice_0.50mm', 'Surface Dice ≤0.50 mm', 4),
            ])
        if self.metrics_mode == 'heart':
            fields = [(k, label.replace('Mesh 2', 'Mesh 3 (heart)').replace(
                'Mesh 1', 'Mesh 1 (cut)'), decimals) for k,label,decimals in fields
                if not k.startswith(('mesh1_to_mesh2_', 'mesh2_to_mesh1_'))]
            fields.extend([
                ('epicardial_assd_mm', 'Epicardium ASSD [mm]', 4),
                ('epicardial_symmetric_rms_mm', 'Epicardium symmetric RMS [mm]', 4),
                ('epicardial_hd95_mm', 'Epicardium HD95 [mm]', 4),
                ('epicardial_mesh1_to_mesh3_mean_mm', 'Cut reconstruction → heart mean [mm]', 4),
                ('epicardial_mesh1_to_mesh3_p95_mm', 'Cut reconstruction → heart P95 [mm]', 4),
                ('epicardial_mesh3_to_mesh1_mean_mm', 'Heart → cut reconstruction mean [mm]', 4),
                ('epicardial_mesh3_to_mesh1_p95_mm', 'Heart → cut reconstruction P95 [mm]', 4),
                ('epicardial_mesh1_minus_mesh3_signed_bias_mm', 'Signed bias (reconstruction outside) [mm]', 4),
                ('epicardial_surface_dice_0.10mm', 'Surface Dice ≤0.10 mm', 4),
                ('epicardial_surface_dice_0.25mm', 'Surface Dice ≤0.25 mm', 4),
                ('epicardial_surface_dice_0.50mm', 'Surface Dice ≤0.50 mm', 4),
                ('heart_cut_additional_depth_mm', 'Extra inward cut [mm]', 2),
                ('epicardial_margin_mm', 'Excluded edge margin [mm]', 2),
            ])
        self.metric_table.setRowCount(len(fields))
        for row, (key, label, dp) in enumerate(fields):
            self.metric_table.setItem(row, 0, QTableWidgetItem(label))
            value = result.get(key)
            self.metric_table.setItem(row, 1, QTableWidgetItem(
                f'{value:.{dp}f}' if value is not None else '—'))
        self.status.setText(('Heart-only measures completed; reference = Mesh 3 anatomical heart. '
                             if self.metrics_mode == 'heart' else 'Measures completed; ')
                            + 'Mesh 1 was not moved or modified.')
        self._update_actions()

    def _thread_error(self, message):
        self.status.setText('Alignment / measurement error: ' + message)
        QMessageBox.critical(self, 'Alignment and measures', message)
        self._update_actions()

    def _update_actions(self, *args):
        busy = self._busy()
        both = all(self.meshes)
        for button in self.browse_buttons:
            button.setEnabled(not busy)
        for index, combo in enumerate(self.unit_combos):
            combo.setEnabled(self.mesh_paths[index] is not None and not busy)
        self.memory_combo.setEnabled(bool(self.memory_meshes) and not busy)
        self.candidates_combo.setEnabled(bool(self.candidates) and not busy)
        for button in self.manual_buttons:
            button.setEnabled(both and not busy)
        self.rotation_frame.setEnabled(both and not busy)
        self.axes_checkbox.setEnabled(self.meshes[1] is not None and not busy)
        self.rotation_step.setEnabled(both and not busy)
        self.translation_step.setEnabled(both and not busy)
        self.auto_button.setEnabled(both and not busy)
        self.confirm.setEnabled(both and not busy)
        self.voxel_combo.setEnabled(not busy)
        self.comparison_mode.setEnabled(not busy)
        self.heart_browse.setEnabled(not busy)
        self.heart_units.setEnabled(bool(self.heart_path) and not busy)
        self.heart_detect.setEnabled(self.meshes[1] is not None and self.heart_mesh is not None and not busy)
        self.heart_trim.setEnabled(self.heart_plane is not None and not busy)
        self.heart_preview.setEnabled(self.heart_plane is not None and not busy)
        self.heart_show_plane.setEnabled(self.heart_plane is not None and not busy)
        self.heart_visibility.setEnabled(not busy)
        self.heart_approve.setEnabled(self.heart_plane is not None and not busy)
        heart_ready = (not self._is_heart_mode() or
                       (self.heart_plane is not None and self.heart_offset is not None
                        and self.heart_approve.isChecked()))
        self.measure_button.setEnabled(both and self.confirm.isChecked() and heart_ready and not busy)
        self.save_button.setEnabled(self.metrics is not None and self.confirm.isChecked()
                                    and heart_ready and not busy)

    def _save_results(self):
        if (self.metrics is None or not self.confirm.isChecked() or not all(self.meshes)
                or (self.metrics_mode == 'heart' and not self.heart_approve.isChecked())):
            return
        folder = QFileDialog.getExistingDirectory(
            self, 'Choose output folder for metrics and aligned mesh', str(Path.home()))
        if not folder:
            return
        out = Path(folder)
        stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        base = f'mesh_alignment_{stamp}'
        vtk_path = out / f'{base}_mesh2_aligned.vtk'
        json_path = out / f'{base}_metrics.json'
        csv_path = out / f'{base}_metrics.csv'
        cutvtk_path = out / f'{base}_mesh1_heart_cut.vtk'
        uncutvtk_path = out / f'{base}_mesh1_full.vtk'
        heartvtk_path = out / f'{base}_mesh3_heart_aligned.vtk'
        planejson_path = out / f'{base}_cut_plane.json'
        extra_paths = (cutvtk_path, uncutvtk_path, heartvtk_path, planejson_path) if self.metrics_mode == 'heart' else ()
        if any(p.exists() for p in (vtk_path, json_path, csv_path, *extra_paths)):
            QMessageBox.warning(self, 'Existing files', 'Output files already exist.')
            return
        mesh1, mesh2 = self.meshes
        try:
            aligned = transformed_polydata(mesh2, self.R, self.t)
            # `transformed_polydata` returns mm. Write using *Mesh 1 native units*.
            factor1 = 1000.0 if mesh1.original_units == 'm' else 1.0
            pts = (mesh2.points_mm @ self.R.T + self.t) / factor1
            aligned.GetPoints().SetData(numpy_to_vtk(pts.astype(np.float64), deep=True))
            aligned.Modified()
            writer = vtk.vtkPolyDataWriter()
            writer.SetInputData(aligned)
            writer.SetFileTypeToBinary()
            writer.SetFileName(str(vtk_path))
            if writer.Write() != 1:
                raise OSError('Could not save the aligned VTK mesh')

            m2_to_m1_mm = np.eye(4)
            m2_to_m1_mm[:3, :3] = self.R
            m2_to_m1_mm[:3, 3] = self.t
            factor2 = 1000.0 if mesh2.original_units == 'm' else 1.0
            raw_to_raw = np.eye(4)
            raw_to_raw[:3, :3] = self.R * (factor2 / factor1)
            raw_to_raw[:3, 3] = self.t / factor1
            record = {
                'generated_utc': datetime.now(timezone.utc).isoformat(),
                'mesh_1_fixed': str(mesh1.path), 'mesh_1_units': mesh1.original_units,
                'mesh_2_moving': str(mesh2.path), 'mesh_2_units': mesh2.original_units,
                'mesh_2_aligned_output_units': mesh1.original_units,
                'registration': 'rigid, proper rotation and translation; no scale optimisation',
                'user_confirmed_correspondence': True,
                'matrix_mesh2_mm_to_mesh1_mm': m2_to_m1_mm.tolist(),
                'matrix_mesh2_native_to_mesh1_native': raw_to_raw.tolist(),
                'rotation_determinant': float(np.linalg.det(self.R)),
                'last_selected_rotation_frame': str(self.rotation_frame.currentData()),
                'last_selected_translation_frame': str(self.rotation_frame.currentData()),
                'voxel_step_mm': float(self.voxel_combo.currentData()),
                'metrics': self.metrics,
            }
            if self.metrics_mode == 'full':
                record['surface_metrics_method'] = (
                    'Deterministic area-weighted triangle sampling, 6000 samples '
                    'per direction; nearest triangle-surface signed distances; '
                    'full uncut surfaces including all supplied faces; '
                    'symmetric HD95 = max(direction-specific P95); '
                    'no cut-cap exclusion.')
            if self.metrics_mode == 'heart':
                rec, heart, plane_o, plane_n = prepare_heart_only(
                    mesh1, self.heart_mesh, self.heart_offset,
                    self.R, self.t, self.heart_plane, self.heart_trim.value())
                # All exported VTK meshes share Mesh 1 native units. The
                # UNCLIPPED and CLIPPED reconstructions contain exactly the
                # same precomputed physiological point-data fields, when present.
                self._write_mm_poly_as_native(mesh1.polydata_mm, uncutvtk_path, mesh1.original_units)
                self._write_mm_poly_as_native(rec.polydata_mm, cutvtk_path, mesh1.original_units)
                self._write_mm_poly_as_native(heart.polydata_mm, heartvtk_path, mesh1.original_units)
                heart_record = {
                    'mode': 'heart_only', 'mesh_3_original_heart': str(self.heart_mesh.path),
                    'mesh_3_units': self.heart_mesh.original_units,
                    'mesh_3_to_mesh_2_cad_translation_mm': self.heart_offset.tolist(),
                    'mesh_3_cad_match': {key: (value.tolist() if isinstance(value,np.ndarray) else value)
                                         for key,value in self.heart_match.items()},
                    'cut_plane_mesh3_origin_mm': self.heart_plane['origin_mm'].tolist(),
                    'cut_plane_mesh3_outward_normal': self.heart_plane['normal'].tolist(),
                    'cut_plane_mesh1_origin_mm': plane_o.tolist(),
                    'cut_plane_mesh1_outward_normal': plane_n.tolist(),
                    'additional_inward_cut_mm': float(self.heart_trim.value()),
                    'cut_plane_planarity_rms_mm': float(self.heart_plane['planar_rms_mm']),
                    'cut_plane_planar_area_mm2': float(self.heart_plane['planar_area_mm2']),
                    'cut_plane_verified_by_user': bool(self.heart_approve.isChecked()),
                    'volumetric_metrics': 'closed caps included for Dice/IoU and volume',
                    'epicardial_metrics': 'both samples and nearest-triangle surfaces exclude artificial cap; sampling excludes the 0.12 mm edge margin',
                    'mesh_1_full_output': str(uncutvtk_path),
                    'mesh_1_cut_output': str(cutvtk_path),
                    'mesh_1_physio_map_fields': [self.map_selector.itemData(i)
                        for i in range(1, self.map_selector.count())],
                    'heart_cut_map_projection': 'interpolated from already projected Mesh 1 vertex arrays; no new camera processing',
                    'heart_cut_cap_display': 'flat artificial cut cap is hidden when physiological map is selected',
                    'mesh_3_aligned_output': str(heartvtk_path),
                }
                record['heart_only'] = heart_record
                planejson_path.write_text(json.dumps(heart_record, indent=2, ensure_ascii=False),
                                          encoding='utf-8')
            json_path.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding='utf-8')
            with csv_path.open('w', newline='', encoding='utf-8-sig') as f:
                writer_csv = csv.writer(f)
                writer_csv.writerow(['metric', 'value'])
                for key, value in self.metrics.items():
                    writer_csv.writerow([key, value])
            self.status.setText(('Saved heart-only report, cut Mesh 1, aligned heart and full Mesh 2 to: '
                                 if self.metrics_mode == 'heart' else 'Saved measures and aligned Mesh 2 to: ')
                                + str(out))
            QMessageBox.information(self, 'Files saved',
                'Saved aligned Mesh 2, transform, and quantitative reports.\n'
                f'All aligned VTK coordinates use Mesh 1 units ({mesh1.original_units}).')
        except Exception as exc:
            QMessageBox.critical(self, 'Save error', str(exc))

    @staticmethod
    def _write_mm_poly_as_native(poly, path, units):
        converted = vtk.vtkPolyData()
        converted.DeepCopy(poly)
        factor = 1000.0 if units == 'm' else 1.0
        points = np.asarray(vtk_to_numpy(
            converted.GetPoints().GetData()), dtype=np.float64) / factor
        converted.GetPoints().SetData(numpy_to_vtk(points.copy(), deep=True))
        converted.Modified()
        writer = vtk.vtkPolyDataWriter()
        writer.SetInputData(converted)
        writer.SetFileTypeToBinary()
        writer.SetFileName(str(path))
        if writer.Write() != 1:
            raise OSError(f'Cannot write {path}')

    def closeEvent(self, event):
        if self._busy():
            QMessageBox.information(self, 'Operation running',
                'The current alignment or measurement must finish before closing this window.')
            event.ignore()
            return
        if not self._closing:
            self._closing = True
            self._render_queued = False
            if self._vtk_initialized:
                self.orientation_marker.SetEnabled(0)
            self.vtk_widget.close()
        super().closeEvent(event)
