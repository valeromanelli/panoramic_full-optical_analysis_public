"""UI actions for saving/loading the four aligned processing masks."""
from pathlib import Path

from PyQt6.QtWidgets import QFileDialog, QMessageBox

from panoramic.processing.mask_io import (
    MASK_NAMES, METADATA_NAME, load_mask_bundle, save_mask_bundle,
    validate_compatibility,
)


class MaskManagementController:
    """Acquisition-scoped mask I/O; never touches numerical map algorithms."""

    def _mask_operation_running(self):
        # Guard against changing a live worker's inputs or a 3D projection.
        names = (
            'stack_process_thread', 'video_builder_thread',
            'process_im1_thread', 'process_im2_thread', 'process_im3_thread',
            'process_im4_thread', 'extract_image_parameters_thread',
            'apd_recompute_thread', 'create_mesh_thread',
            'trid_3d_maps_thread', 'calibrated_projection_thread',
            'blender_thread',
        )
        return any(getattr(getattr(self, name, None), 'isRunning', lambda: False)()
                   for name in names)

    def save_masks(self):
        if self._mask_operation_running():
            QMessageBox.warning(self, 'Processing in progress',
                                'Complete the ongoing operation before saving masks.')
            return
        if (not getattr(self, 'data', None) or
                getattr(self, 'masks', None) is None or
                getattr(self, 'translations', None) is None or
                getattr(self, 's_bin_factor', None) is None):
            QMessageBox.warning(self, 'No masks',
                                'Load an experiment and finish mask processing first.')
            return
        try:
            from panoramic.processing.mask_io import validated_bundle
            bundle = validated_bundle(self.masks, self.translations,
                                      self.y0, self.s_bin_factor,
                                      self.cam_rig is not None)
            validate_compatibility(bundle, self.data, self.s_bin_factor,
                                   self.cam_rig is not None)
        except (ValueError, TypeError, AttributeError) as exc:
            QMessageBox.warning(self, 'Invalid masks', str(exc))
            return
        folder = QFileDialog.getExistingDirectory(self, 'Choose folder for Save Masks')
        if not folder:
            return
        existing = [name for name in (*MASK_NAMES, METADATA_NAME)
                    if (Path(folder) / name).exists()]
        overwrite = False
        if existing:
            choice = QMessageBox.question(
                self, 'Overwrite saved masks?',
                'These masks already exist in the selected folder:\n'
                + ', '.join(existing) + '\nReplace them?',
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No)
            if choice != QMessageBox.StandardButton.Yes:
                return
            overwrite = True
        try:
            save_mask_bundle(folder, bundle.masks, bundle.translations,
                             bundle.y0, bundle.binning, bundle.calibrated,
                             overwrite=overwrite)
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, 'Save Masks failed', str(exc))
            return
        QMessageBox.information(self, 'Masks saved',
                                f'Saved CAM1–CAM4 masks and {METADATA_NAME} in:\n{folder}')

    def upload_masks(self):
        if self._mask_operation_running():
            QMessageBox.warning(self, 'Processing in progress',
                                'Complete the ongoing operation before uploading masks.')
            return
        if (not getattr(self, 'data', None) or len(self.data) != 4 or
                any(getattr(self, f'cam{i}', None) is None for i in range(1, 5))):
            QMessageBox.warning(self, 'No experiment loaded',
                                'Load CAM1–CAM4 before uploading masks.')
            return
        folder = QFileDialog.getExistingDirectory(
            self, 'Select the folder with CAM1–CAM4 mask TIFFs and metadata')
        if not folder:
            return
        try:
            bundle = load_mask_bundle(folder)
            validate_compatibility(bundle, self.data, self.s_bin_factor,
                                   self.cam_rig is not None)
        except (OSError, ValueError, TypeError) as exc:
            QMessageBox.warning(self, 'Incompatible masks', str(exc))
            return
        choice = QMessageBox.question(
            self, 'Apply saved masks?',
            'Apply the four saved masks and translations to the currently '
            'loaded experiment?\n\n'
            'Existing 2D maps, processed signals and 3D reconstruction '
            'will be invalidated and must be recalculated.',
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No)
        if choice != QMessageBox.StandardButton.Yes:
            return
        self.stop_videoviewer()
        # Invalidate previously derived signals, not the selected original TIFFs.
        for i in range(1, 5):
            setattr(self, f'processed_data_im{i}', None)
            setattr(self, f'selected_frames_im{i}', None)
            setattr(self, f'proc_signal_im{i}', None)
            setattr(self, f'interest_signal_im{i}', None)
            setattr(self, f'right{i}', False)
        self._mask_import_override = bundle
        try:
            # Re-load original stacks, recalculate signal preprocessing using
            # the saved aligned masks, and refresh all four image viewers.
            self.start_processing()
        except Exception as exc:
            self._mask_import_override = None
            QMessageBox.critical(self, 'Upload Masks failed', str(exc))
            return
        print('[Masks] Uploaded aligned masks from:', folder,
              '| translations:', bundle.translations, '| y_0:', bundle.y0,
              flush=True)
