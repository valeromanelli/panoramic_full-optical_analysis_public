"""Calibration loading, mode selection, validation and diagnostics.

Methods retain their original bodies for regression-equivalent behavior.
"""
from panoramic.gui_dependencies import (
    CalibratedRig,
    Path,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    ReprojectionDialog,
)

class CalibrationController:
    """Calibration loading, mode selection, validation and diagnostics."""

    def disable_calibration(self):
        """Explicitly revert to stand-alone four-view nominal-camera geometry."""
        if (self.create_mesh_thread.isRunning() or
            self.calibrated_projection_thread.isRunning() or
            self.trid_3d_maps_thread.isRunning()):
            QMessageBox.warning(self,'Reconstruction busy',
                                'Finish reconstruction before switching geometry mode.')
            return
        if self.cam_rig is None:
            self.calibration_status.setText('Legacy mode (no calibration loaded)')
            return
        self.cam_rig=None
        self._projection_cache=None
        self._projection_user_accepted=False
        self.geometry_mesh=None
        self.mesh=None
        self.el_param=None
        self._built_legacy_mesh_mode=None
        self._built_reconstruction_mode=None
        self._clear_validation_geometry()
        self._rotated_reconstruction=None
        self._eight_view_extras=None
        self.reconstruction_masks=None
        self.calibrated_mesh_metadata=None
        self.calibrated_visibility_report=None
        self.dicts=None
        self.already_generated=False
        self._calibration_data_valid=False
        self.calibration_status.setText('Legacy mode (no calibration loaded)')
        if self.cam1 is not None:
            self.start_processing()  # recompute masks without .camset corrections

    def load_calibration_camset(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, 'Load calibrated camera set', '', 'Camera sets (*.camset);;JSON files (*.json)')
        if not file_path:
            return
        try:
            # rig_config.json in the same folder is checked automatically if present.
            nearby = Path(file_path).with_name('rig_config.json')
            rig_file = str(nearby) if nearby.is_file() else None
            new_rig = CalibratedRig.load(file_path, rig_file)
            self.cam_rig = new_rig
            self._projection_cache = None
            self._projection_user_accepted = False
            self.geometry_mesh = None
            self.legacy_reconstruction_masks = None
            self.legacy_reconstruction_y0 = None
            self._legacy_projection_translations = None
            self._legacy_resized_data_source_id = None
            self._pending_projection_after_2d = False
            self._built_reconstruction_mode = None
            self._clear_validation_geometry()
            self._eight_view_extras = None
            self._rotated_reconstruction = None
            self.calibrated_visibility_report = None
            self.dicts = None
            self.already_generated = False
            self._calibration_data_valid = False
            self.calibration_status.setText(
                f'Calibrated: {Path(file_path).name} '
                f'({"rig verified" if rig_file else "rig JSON optional"})')
            if self.raw_data is not None:
                QMessageBox.information(self, 'Calibration loaded',
                    'Reload the 4 TIFF files to reprocess them with the original '
                    'paired-mask and spike-removal algorithms.')
        except Exception as exc:
            QMessageBox.critical(self, 'Invalid calibration', str(exc))

    def load_optional_rig_json(self):
        if self.cam_rig is None:
            QMessageBox.warning(self, 'No calibration', 'Load a .camset first.')
            return
        file_path, _ = QFileDialog.getOpenFileName(
            self, 'Verify relative camera poses', '', 'JSON files (*.json)')
        if not file_path:
            return
        try:
            self.cam_rig.validate_relative_poses(file_path)
            self.calibration_status.setText('Calibrated rig verified: '
                                            + Path(file_path).name)
        except Exception as exc:
            QMessageBox.critical(self, 'Rig mismatch', str(exc))

    def _clear_validation_geometry(self):
        """Forget stale in-memory reconstructions without closing manual comparisons.

        The alignment window is deliberately independent from TIFF acquisition:
        a user who opened two files manually can continue working on them.
        """
        self._validation_meshes.clear()

    def _offer_mesh_validation(self):
        """Offer direct comparison after calibrated 3D reconstruction."""
        if not self._validation_meshes:
            return
        choice = QMessageBox.question(
            self, 'Mesh reconstruction completed',
            'The calibrated 3D geometry is ready.\n\n'
            'Open Alignment and measures to compare it with another mesh?\n\n'
            'You can also open that window at any time using the button below '
            '3D Reconstruction, even without loading an acquisition.',
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes)
        if choice == QMessageBox.StandardButton.Yes:
            self.open_mesh_validation()

    def open_mesh_validation(self):
        """Open an independent two-mesh viewer, preloading available geometry."""
        try:
            from panoramic.ui.mesh_validation_dialog import CalibratedMeshValidationDialog
            if self._validation_dialog is not None:
                previous = self._validation_dialog
                previous.close()
                if previous.isVisible():
                    previous.raise_()
                    previous.activateWindow()
                    return  # A worker still runs; do not replace that dialog.
                previous.deleteLater()
            self._validation_dialog = CalibratedMeshValidationDialog(
                reconstructions=dict(self._validation_meshes),
                selected_mode=self._built_reconstruction_mode if self._validation_meshes else None,
                camset_path=(self.cam_rig.camset_path if self.cam_rig is not None else None),
                parent=self)
            self._validation_dialog.show()
        except Exception as exc:
            QMessageBox.critical(self, 'Alignment and measures',
                                 f'Cannot open the viewer:\n{exc}')

    def view_calibrated_reprojection(self):
        if self.cam_rig is None or self.geometry_mesh is None:
            QMessageBox.warning(self, '3D rig not ready',
                'Load calibration and generate a calibrated reconstruction first.')
            return
        try:
            self.calibrated_review_dialog = ReprojectionDialog(
                self.cam_rig, self.geometry_mesh, self.resized_data,
                self.reconstruction_masks,
                self.calibrated_mesh_metadata.get('silhouette_iou',{}), self,
                dictionaries=getattr(self, 'dicts', None),
                rotated_preview=self._eight_view_extras,
                rotated_metrics=(self.calibrated_mesh_metadata or {}).get(
                    'rotated_silhouette_iou', {}))
            self.calibrated_review_dialog.show()
        except Exception as exc:
            QMessageBox.critical(self, 'Reprojection viewer error', str(exc))

    def _reconstruction_mode_changed(self, index):
        """All five reconstruction tabs share the same geometry choice."""
        self._requested_reconstruction_mode = 8 if index == 1 else 4
        for combo in self.reconstruction_mode_combos:
            if combo.currentIndex() != index:
                combo.blockSignals(True)
                combo.setCurrentIndex(index)
                combo.blockSignals(False)

    def select_rotated_acquisition(self):
        """Ask for CAM1..CAM4 TIFF folder and the viewed-from-above direction.

        This dialog is NOT used by the 4-view pipeline.
        """
        dlg = QDialog(self)
        dlg.setWindowTitle('8-view reconstruction — rotated acquisition')
        dlg.setMinimumWidth(570)
        root = QVBoxLayout(dlg)
        explanation = QLabel(
            'Select the folder containing CAM1–CAM4 TIFF stacks recorded '
            'after rotating the heart. Only their first frames are used. '
            'The rotation is around the cannula, viewed from above.')
        explanation.setWordWrap(True)
        root.addWidget(explanation)
        row = QHBoxLayout()
        folder_edit = QLineEdit()
        folder_edit.setPlaceholderText('Folder containing four rotated TIFF stacks')
        if self._rotated_reconstruction is not None:
            folder_edit.setText(self._rotated_reconstruction['folder'])
        browse = QPushButton('Browse…')
        def browse_folder():
            start = folder_edit.text().strip() or str(Path(self.cam1).parent if self.cam1 else Path.home())
            chosen = QFileDialog.getExistingDirectory(dlg, 'Rotated acquisition', start)
            if chosen:
                folder_edit.setText(chosen)
        browse.clicked.connect(browse_folder)
        row.addWidget(folder_edit, 1)
        row.addWidget(browse)
        root.addLayout(row)
        choice = QComboBox()
        choice.addItems(['Clockwise (viewed from above)',
                         'Counterclockwise (viewed from above)'])
        if (self._rotated_reconstruction is not None and
                self._rotated_reconstruction['direction'] == 'counterclockwise'):
            choice.setCurrentIndex(1)
        root.addWidget(QLabel('Heart rotation around cannula:'))
        root.addWidget(choice)
        note = QLabel('Nominal angle: 45°. Physical camera positions do not change. '
                      'No rotated TIFF will contribute temporal electrophysiology.')
        note.setWordWrap(True)
        root.addWidget(note)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok |
                                   QDialogButtonBox.StandardButton.Cancel)
        def confirm():
            try:
                from panoramic.reconstruction.eight_view import locate_rotated_tiffs
                locate_rotated_tiffs(folder_edit.text().strip())
                if self.cam1 and (Path(folder_edit.text().strip()).resolve() ==
                                  Path(self.cam1).parent.resolve()):
                    raise ValueError('The rotated acquisition cannot be the original folder')
            except Exception as exc:
                QMessageBox.warning(dlg, 'Rotated TIFF input error', str(exc))
                return
            dlg.accept()
        buttons.accepted.connect(confirm)
        buttons.rejected.connect(dlg.reject)
        root.addWidget(buttons)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return None
        return {'folder': folder_edit.text().strip(),
                'direction': 'clockwise' if choice.currentIndex() == 0
                else 'counterclockwise'}
