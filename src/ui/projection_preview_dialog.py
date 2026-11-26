"""Live 3D map projection preview for legacy or calibrated four-camera geometry."""
from __future__ import annotations
import numpy as np
import vtk
from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor
from vtkmodules.util.numpy_support import numpy_to_vtk
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QFormLayout,
                             QComboBox, QLabel, QSlider, QPushButton, QWidget,
                             QMessageBox, QCheckBox)
from matplotlib import colormaps
from panoramic.reconstruction.projection_fusion import (
    PreparedProjector, DEFAULTS, normalized_camera_offsets,
)


class ProjectionSettingsDialog(QDialog):
    def __init__(self, mesh, base_mapping, map_sources, mode, starting, parent=None,
                 initial_map=None, map_styles=None, camera_offsets=None):
        super().__init__(parent)
        if mode not in DEFAULTS:
            raise ValueError('Unknown reconstruction mode')
        if not map_sources:
            raise ValueError('No four-camera 2D map available for projection')
        self.mesh=mesh
        self.base_mapping=base_mapping
        self.projector=PreparedProjector(
            mesh,base_mapping,mode,
            metadata=getattr(parent,'calibrated_mesh_metadata',None))
        # All four edits are independent and are committed ONLY on Accept.
        self.camera_offsets=[list(x) for x in normalized_camera_offsets(camera_offsets)]
        self.result_offsets=None
        self.sources=map_sources
        self.map_styles=map_styles or {}
        self.mode=mode
        self.result_params=None
        self.setWindowTitle('3D Projection Preview — '+('Calibrated' if mode=='calibrated' else 'Uncalibrated'))
        self.resize(1050,850)
        root=QVBoxLayout(self)
        intro=QLabel('Choose which map to inspect. Incidence and fade apply globally; '
                     'camera position corrections apply independently to CAM1–CAM4 '
                     'for every map type. The underlying mesh and 2D maps do not move.')
        intro.setWordWrap(True)
        root.addWidget(intro)
        layout=QHBoxLayout()
        layout.addWidget(QLabel('Preview map:'))
        self.map_combo=QComboBox()
        for key,(title,images,invalid_zero) in self.sources.items():
            self.map_combo.addItem(title,key)
        layout.addWidget(self.map_combo,1)
        if initial_map is not None:
            idx=self.map_combo.findData(initial_map)
            if idx>=0:self.map_combo.setCurrentIndex(idx)
        root.addLayout(layout)
        self.vtk=QVTKRenderWindowInteractor(self)
        self.vtk.setMinimumHeight(285)
        root.addWidget(self.vtk,1)
        nav_hint = QLabel('Mouse: left-drag = rotate | middle-drag = pan | wheel/right-drag = zoom')
        nav_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        root.addWidget(nav_hint)
        rw=self.vtk.GetRenderWindow()
        rw.SetMultiSamples(0)
        self.renderer=vtk.vtkRenderer()
        self.renderer.SetBackground(0.975,0.975,0.985)
        rw.AddRenderer(self.renderer)
        # Geometry only: do not copy any giant Nvertex x Nframe time-series array.
        self.display=vtk.vtkPolyData()
        self.display.SetPoints(mesh.GetPoints())
        self.display.SetPolys(mesh.GetPolys())
        self.mapper=vtk.vtkPolyDataMapper()
        self.mapper.SetInputData(self.display)
        self.mapper.SetScalarModeToUsePointFieldData()
        self.mapper.SelectColorArray('preview_value')
        self.mapper.ScalarVisibilityOn()
        self.actor=vtk.vtkActor()
        self.actor.SetMapper(self.mapper)
        self.renderer.AddActor(self.actor)
        self.lookup=vtk.vtkLookupTable()
        self.lookup.SetNumberOfTableValues(256)
        cm=colormaps['jet']
        for i in range(256):
            r,g,b,_=cm(i/255.0)
            self.lookup.SetTableValue(i,float(r),float(g),float(b),1.)
        self.lookup.SetNanColor(.68,.68,.68,1.)
        self.lookup.Build()
        self.mapper.SetLookupTable(self.lookup)
        self.bar=vtk.vtkScalarBarActor()
        self.bar.SetLookupTable(self.lookup)
        self.bar.SetTitle('2D map value')
        self.bar.SetNumberOfLabels(5)
        self.bar.SetWidth(0.12)
        self.bar.SetHeight(0.68)
        self.bar.SetPosition(0.86,0.18)
        self.renderer.AddActor2D(self.bar)
        self.renderer.ResetCamera()
        self.vtk.Initialize()
        # Incremental click-and-drag rotation, not continuous joystick spin.
        # Keep a Python reference to the interaction style.
        self._trackball_style = vtk.vtkInteractorStyleTrackballCamera()
        self.vtk.GetRenderWindow().GetInteractor().SetInteractorStyle(
            self._trackball_style)
        controls=QFormLayout()
        self.angle_label=QLabel()
        self.angle_slider=QSlider(Qt.Orientation.Horizontal)
        self.angle_slider.setRange(1,90)
        self.fade_label=QLabel()
        self.fade_slider=QSlider(Qt.Orientation.Horizontal)
        self.fade_slider.setRange(0,90)
        angle_row=QHBoxLayout();angle_row.addWidget(self.angle_slider,1);angle_row.addWidget(self.angle_label)
        fade_row=QHBoxLayout();fade_row.addWidget(self.fade_slider,1);fade_row.addWidget(self.fade_label)
        controls.addRow('Maximum incidence angle:',angle_row)
        controls.addRow('Lateral fade width:',fade_row)
        root.addLayout(controls)

        # Adjust a SINGLE camera's mapped contribution, not the 3D geometry.
        # Degrees are signed: left/down are negative, right/up positive.
        position_controls=QFormLayout()
        self.camera_combo=QComboBox()
        for camera_index in range(4):
            self.camera_combo.addItem(f'CAM{camera_index+1}',camera_index)
        position_controls.addRow('Adjust camera:',self.camera_combo)
        self.horizontal_shift=QSlider(Qt.Orientation.Horizontal)
        self.horizontal_shift.setRange(-360,360)
        self.horizontal_shift.setSingleStep(1)
        self.horizontal_shift.setPageStep(5)
        self.vertical_shift=QSlider(Qt.Orientation.Horizontal)
        self.vertical_shift.setRange(-360,360)
        self.vertical_shift.setSingleStep(1)
        self.vertical_shift.setPageStep(5)
        self.horizontal_shift_label=QLabel('0°')
        self.vertical_shift_label=QLabel('0°')
        self.horizontal_shift_label.setMinimumWidth(46)
        self.vertical_shift_label.setMinimumWidth(46)
        horizontal_row=QHBoxLayout()
        horizontal_row.addWidget(self.horizontal_shift,1)
        horizontal_row.addWidget(self.horizontal_shift_label)
        vertical_row=QHBoxLayout()
        vertical_row.addWidget(self.vertical_shift,1)
        vertical_row.addWidget(self.vertical_shift_label)
        position_controls.addRow('Horizontal (around heart):',horizontal_row)
        position_controls.addRow('Vertical (along heart):',vertical_row)
        self.camera_only_checkbox=QCheckBox('Show selected camera only')
        self.camera_only_checkbox.setToolTip(
            'Inspect the selected camera on its own; uncheck to see fused maps.')
        self.reset_camera_btn=QPushButton('Reset selected camera')
        position_buttons=QHBoxLayout()
        position_buttons.addWidget(self.camera_only_checkbox)
        position_buttons.addStretch(1)
        position_buttons.addWidget(self.reset_camera_btn)
        root.addLayout(position_controls)
        root.addLayout(position_buttons)
        self.feedback=QLabel('')
        self.feedback.setWordWrap(True)
        root.addWidget(self.feedback)
        note=('Manual offsets resample original 2D maps through visible 3D '
              'surface triangles (without moving the mesh or recalibrating '
              'cameras). Pixel sampling is continuous. This is exploratory '
              'surface registration, not a physical camera translation: '
              'check anatomical landmarks and coverage.')
        if mode == 'legacy':
            note += (' In legacy 3D-signal mode, derived *_signal3d arrays retain '
                     'their historical alignment; use the adjusted projected 2D '
                     'arrays for manual-offset comparisons.')
        msg=QLabel(note);msg.setWordWrap(True)
        root.addWidget(msg)
        buttons=QHBoxLayout()
        buttons.addStretch(1)
        reset=QPushButton('Reset')
        cancel=QPushButton('Cancel')
        accept=QPushButton('Accept')
        buttons.addWidget(reset);buttons.addWidget(cancel);buttons.addWidget(accept)
        root.addLayout(buttons)
        self.refresh_timer=QTimer(self)
        self.refresh_timer.setSingleShot(True)
        self.refresh_timer.setInterval(75)
        self.refresh_timer.timeout.connect(self.render_current)
        self.map_combo.currentIndexChanged.connect(self.schedule_refresh)
        self.angle_slider.valueChanged.connect(self._angle_changed)
        self.fade_slider.valueChanged.connect(self._fade_changed)
        self.camera_combo.currentIndexChanged.connect(self._camera_changed)
        self.horizontal_shift.valueChanged.connect(self._camera_shift_changed)
        self.vertical_shift.valueChanged.connect(self._camera_shift_changed)
        self.camera_only_checkbox.toggled.connect(self.schedule_refresh)
        self.reset_camera_btn.clicked.connect(self._reset_camera)
        reset.clicked.connect(self._reset)
        cancel.clicked.connect(self.reject)
        accept.clicked.connect(self._accept)
        self.angle_slider.setValue(int(round(starting[0])))
        self.fade_slider.setValue(int(round(starting[1])))
        self._angle_changed()
        self._camera_changed()
        self.finished.connect(lambda _result: self.refresh_timer.stop())
        self.refresh_timer.start()

    def _angle_changed(self,*unused):
        self.fade_slider.setMaximum(self.angle_slider.value())
        self.angle_label.setText(f'{self.angle_slider.value()}°')
        self.fade_label.setText(f'{self.fade_slider.value()}°')
        self.schedule_refresh()

    def _fade_changed(self,*unused):
        self.fade_label.setText(f'{self.fade_slider.value()}°')
        self.schedule_refresh()

    def _camera_changed(self,*unused):
        camera=self.camera_combo.currentData()
        if camera is None:
            return
        horizontal,vertical=self.camera_offsets[camera]
        for slider,value in ((self.horizontal_shift,horizontal),
                             (self.vertical_shift,vertical)):
            slider.blockSignals(True)
            slider.setValue(int(round(value)))
            slider.blockSignals(False)
        self._camera_shift_labels()
        self.schedule_refresh()

    def _camera_shift_labels(self):
        self.horizontal_shift_label.setText(f'{self.horizontal_shift.value():+d}°')
        self.vertical_shift_label.setText(f'{self.vertical_shift.value():+d}°')

    def _camera_shift_changed(self,*unused):
        camera=self.camera_combo.currentData()
        if camera is not None:
            self.camera_offsets[camera]=[
                float(self.horizontal_shift.value()),
                float(self.vertical_shift.value())]
        self._camera_shift_labels()
        self.schedule_refresh()

    def _reset_camera(self):
        camera=self.camera_combo.currentData()
        if camera is None:
            return
        self.camera_offsets[camera]=[0.,0.]
        self._camera_changed()

    def schedule_refresh(self,*unused):
        self.refresh_timer.start()

    def _reset(self):
        default=DEFAULTS[self.mode]
        self.angle_slider.setValue(int(round(default[0])))
        self.fade_slider.setValue(int(round(default[1])))
        self.camera_offsets=[[0.,0.] for _ in range(4)]
        self._camera_changed()
        self.schedule_refresh()

    def _accept(self):
        self.refresh_timer.stop()
        try:
            self.render_current()
            # Validate the fused four-camera result even if "selected only" is on.
            key=self.map_combo.currentData()
            _,images,invalid_zero=self.sources[key]
            fused=self.projector.project(
                images,self.angle_slider.value(),self.fade_slider.value(),
                zero_is_invalid=invalid_zero,camera_offsets=self.camera_offsets)
            if not np.isfinite(fused).any():
                QMessageBox.warning(self,'Empty projection',
                                    'No valid vertices in the fused four-camera map.')
                return
        except Exception as exc:
            QMessageBox.critical(self,'Projection preview',str(exc));return
        # No parent mutation: Cancel, failure or window close never commits edits.
        self.result_params=(float(self.angle_slider.value()),float(self.fade_slider.value()))
        self.result_offsets=normalized_camera_offsets(self.camera_offsets)
        self.accept()

    def render_current(self):
        key=self.map_combo.currentData()
        _,images,zero_invalid=self.sources[key]
        values=self.projector.project(
            images,self.angle_slider.value(),self.fade_slider.value(),
            zero_is_invalid=zero_invalid,
            camera_offsets=self.camera_offsets,
            camera_only=(self.camera_combo.currentData()
                         if self.camera_only_checkbox.isChecked() else None))
        valid=np.isfinite(values)
        self._last_any_valid=bool(np.any(valid))
        style = self.map_styles.get(key)
        if style is not None:
            # Match the 2D tab's CURRENT rendered clim and actual Matplotlib LUT.
            # Activation scalars are in frames but displayed in milliseconds.
            low, high = style['display_range']
            for i, rgb in enumerate(style['color_table_rgb']):
                self.lookup.SetTableValue(i, *(channel / 255.0 for channel in rgb), 1.0)
            nan = style['invalid_color_rgb']
            self.lookup.SetNanColor(*(channel / 255.0 for channel in nan), 1.0)
            self.bar.SetTitle(style['display_units'])
            display_values = values * style['value_multiplier']
        else:
            # Fallback for an uninitialized widget; never change source values.
            used = values[valid]
            source_chunks = [np.asarray(a)[np.isfinite(a) &
                ((np.asarray(a) != 0) | (not zero_invalid))] for a in images]
            source = np.concatenate(source_chunks) if source_chunks else np.array([])
            low = float(np.nanmin(source)) if source.size else (
                float(np.nanmin(used)) if used.size else 0.0)
            high = float(np.nanmax(source)) if source.size else (
                float(np.nanmax(used)) if used.size else 1.0)
            if high <= low:
                high = low + 1.0
            from matplotlib import colormaps
            cmap = colormaps['jet']
            for i in range(256):
                self.lookup.SetTableValue(i, *[float(c) for c in cmap(i / 255)[:3]], 1.)
            self.bar.SetTitle('2D map value')
            display_values = values
        self.lookup.SetTableRange(low, high)
        self.lookup.Build()
        self.mapper.SetScalarRange(low, high)
        if valid.any():
            shown=(f'CAM{self.camera_combo.currentData()+1} only' if
                   self.camera_only_checkbox.isChecked() else 'all four cameras')
            self.feedback.setText(f'Covered vertices: {valid.sum():,} / {len(valid):,} '
                                  f'({valid.mean():.1%}); {shown}; '
                                  f'display scale {low:g}–{high:g}.')
        else:
            self.feedback.setText('No vertices observed for this map and incidence setting.')
        vtk_values=numpy_to_vtk(display_values,deep=True)
        vtk_values.SetName('preview_value')
        self.display.GetPointData().RemoveArray('preview_value')
        self.display.GetPointData().AddArray(vtk_values)
        self.display.GetPointData().SetActiveScalars('preview_value')
        self.display.Modified()
        self.vtk.GetRenderWindow().Render()

    def closeEvent(self,event):
        self.refresh_timer.stop()
        super().closeEvent(event)

# Legacy class names retained for compatibility with existing callers.
ProjectionPreviewDialog = ProjectionSettingsDialog
