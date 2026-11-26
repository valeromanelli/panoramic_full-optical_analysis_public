"""Explicit exports: one map tab, the 3D mesh, or all generated results.

Exports never trigger reconstruction or recompute scientific values. 2D map
files are read from the currently visible map widgets; 3D files are read from
the completed in-memory mesh. No export occurs during map/mesh generation.
"""

import json
import pickle
import shutil
from pathlib import Path

import numpy as np
import tifffile as tiff
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QFileDialog, QMessageBox, QInputDialog, QProgressDialog
from panoramic.analysis.apd_batch_export import (
    APDBatchExportWorker, apd_folder_name, parse_apd_percentages,
)


# Separate folders are essential: every map tab uses CAM1.png/CSV ... CAM4.png/CSV.
MAP_TABS = (
    ('apa', 'APA_Maps', 'apa_images', 'apa_cam'),
    ('apd', 'APD_Maps', 'apd_images', 'apd_cam'),
    ('ttp', 'TTP_Maps', 'ttp_images', 'ttp_cam'),
    ('pixelwise', 'Pixel_Activation_Maps', 'activation_images', 'activation_pixelwise_cam'),
    ('mean_activation', 'Mean_Activation_Maps', 'mean_activation_stack', 'activation_mean_cam'),
    ('cv', 'Conduction_Velocity_Maps', 'cv_maps', 'conduction_vel_mean_cam'),
)


class ExportController:
    """Export exactly the content requested by the corresponding GUI button."""

    def _map_widgets_available(self, map_type):
        """Return computed maps, including maps in non-selected Qt tabs."""
        key, _, source_name, prefix = next(spec for spec in MAP_TABS if spec[0] == map_type)
        if getattr(self, source_name, None) is None:
            return []
        if key == 'pixelwise' and not self.beat_to_show_combobox.currentText():
            return []
        result = []
        for camera_index in range(1, 5):
            widget = getattr(self, f'{prefix}{camera_index}', None)
            if (widget is not None and hasattr(widget, 'value_map')
                    and not widget.canvas.isHidden()):
                result.append((camera_index, widget))
        return result

    def _has_mesh_for_export(self):
        return (getattr(self, 'geometry_mesh', None) is not None or
                (bool(getattr(self, '_projection_ready_for_export', False)) and
                 getattr(self, 'mesh', None) is not None))

    def _projected_mesh_ready(self):
        """A geometry-only reconstruction must not export stale projected values."""
        return (bool(getattr(self, '_projection_ready_for_export', False)) and
                getattr(self, 'mesh', None) is not None)

    def _exports_busy(self):
        for thread_name in ('stack_process_thread', 'video_builder_thread',
                            'process_im1_thread', 'process_im2_thread',
                            'process_im3_thread', 'process_im4_thread',
                            'create_mesh_thread', 'calibrated_projection_thread',
                            'trid_3d_maps_thread', 'extract_image_parameters_thread',
                            'apd_recompute_thread', '_apd_batch_export_worker'):
            thread = getattr(self, thread_name, None)
            if thread is not None and thread.isRunning():
                QMessageBox.warning(self, 'Processing in progress',
                                    'Complete the active computation before exporting.')
                return True
        return False

    def _confirm_overwrite(self, candidates):
        existing = [path for path in candidates if path.exists()]
        if not existing:
            return True
        reply = QMessageBox.question(
            self, 'Overwrite existing files?',
            f'{len(existing)} existing output file(s) would be overwritten. Continue?',
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No)
        return reply == QMessageBox.StandardButton.Yes

    @staticmethod
    def _map_output_paths(folder, available):
        return [folder / f'CAM{camera}.{extension}'
                for camera, _ in available for extension in ('png', 'csv')]

    @staticmethod
    def _export_map_widgets(folder, available):
        """Use the widget's original PNG/CSV implementation; no recalculation."""
        folder.mkdir(parents=True, exist_ok=True)
        failures = []
        count = 0
        for camera, widget in available:
            try:
                widget.export_png_csv(str(folder / f'CAM{camera}.png'))
                count += 1
            except Exception as exc:
                failures.append(f'CAM{camera}: {exc}')
        return count, failures

    def save_map(self, map_type):
        """Save maps in ONE selected tab (only PNG + CSV, never any 3D file)."""
        if self._exports_busy():
            return
        available = self._map_widgets_available(map_type)
        if not available:
            QMessageBox.warning(self, 'Maps unavailable',
                                'Compute the maps in this tab before saving.')
            return
        folder = QFileDialog.getExistingDirectory(
            self, 'Save Map — select destination folder',
            str(Path(self.cam1).parent) if self.cam1 else '')
        if not folder:
            return
        folder = Path(folder)
        if not self._confirm_overwrite(self._map_output_paths(folder, available)):
            return
        count, failures = self._export_map_widgets(folder, available)
        if failures:
            QMessageBox.critical(self, 'Save Map incomplete', '\n'.join(failures))
        else:
            QMessageBox.information(self, 'Save Map complete',
                                    f'Saved {count} map(s), PNG and CSV, in:\n{folder}')

    def save_mesh(self):
        """Save only 3D reconstruction data, with the original mesh metadata."""
        if self._exports_busy():
            return
        if not self._has_mesh_for_export():
            QMessageBox.warning(self, 'Mesh unavailable',
                                'Complete 3D Reconstruction before saving the mesh.')
            return
        file_path, _ = QFileDialog.getSaveFileName(
            self, 'Save Mesh', '', 'VTK Files (*.vtk)')
        if not file_path:
            return
        target = Path(file_path).with_suffix('.vtk')
        candidates = self._mesh_output_paths(target)
        if not self._confirm_overwrite(candidates):
            return
        try:
            self._export_mesh(target)
        except Exception as exc:
            QMessageBox.critical(self, 'Save Mesh error', str(exc))
        else:
            QMessageBox.information(self, 'Save Mesh complete',
                                    f'3D reconstruction saved in:\n{target.parent}')

    def _mesh_output_paths(self, target):
        """Preflight both export layouts, including folders from previous saves."""
        if self._projected_mesh_ready():
            folder = target.parent / target.stem
            return list(folder.rglob('*')) if folder.exists() else []
        # Geometry-only output has same location as the selected .vtk path.
        return list(target.parent.glob(f'{target.stem}*'))

    def _export_mesh(self, target):
        if self._projected_mesh_ready():
            return self._export_projected_mesh(target)
        if self.cam_rig is not None:
            return self._export_calibrated_geometry(target)
        return self._export_uncalibrated_geometry(target)

    def _export_projected_mesh(self, target):
        """Preserve historical projected mesh bundle (VTK, dicts, TIFFs, metadata)."""
        mesh = getattr(self, 'mesh', None)
        dictionaries = getattr(self, 'dicts', None)
        stacks = getattr(self, 'resized_data', None)
        if (mesh is None or dictionaries is None or len(dictionaries) != 4
                or stacks is None or len(stacks) != 4):
            raise ValueError('The 3D projected mesh or its acquisition data are incomplete.')
        if self.cam_rig is not None:
            masks = self.reconstruction_masks
        elif self.projection_method_combo.currentIndex() == 1:
            masks = self.masks
        else:
            masks = self.legacy_reconstruction_masks
        if masks is None or len(masks) != 4:
            raise ValueError('Four reconstruction masks are required for this mesh export.')

        folder = target.parent / target.stem
        folder.mkdir(parents=True, exist_ok=True)
        # Preserve the tab's colorbar/palette in the exported VTK as RGB arrays.
        # Never clip/recolor the underlying scientific scalar arrays.
        from panoramic.ui.map_display_style import add_rgb_arrays
        styles = self._projection_map_styles() if hasattr(self, '_projection_map_styles') else {}
        colored = mesh.copy(deep=True)
        from panoramic.ui.map_display_style import PROJECTED_STYLE_ARRAYS
        array_mapping = dict(PROJECTED_STYLE_ARRAYS)
        array_mapping['activation'] = (
            'pixelwise' if getattr(self, 'map_value', None) == 4 else 'mean_activation')
        rgb_arrays = add_rgb_arrays(colored, styles, array_mapping=array_mapping)
        colored.save(str(folder / target.name))
        (folder / 'map_display_settings.json').write_text(
            json.dumps({'map_styles': styles, 'rgb_arrays': rgb_arrays,
                        'note': ('Original scalar values are unchanged. '
                                 'Choose an *_rgb array in a VTK viewer for the '
                                 'fixed colors; display ranges are in this JSON.')},
                       indent=2), encoding='utf-8')
        if self.cam_rig is None:
            physical = mesh.copy(deep=True)
            scale = float(self.legacy_mm_per_pixel_spin.value())
            physical.points = np.asarray(physical.points, dtype=float) * scale
            physical.save(str(folder / f'{target.stem}_mm.vtk'))
            (folder / 'legacy_geometry.json').write_text(
                json.dumps({
                    'geometry_mode': 'uncalibrated', 'native_units': 'pixel',
                    'mm_per_pixel': scale,
                    'mesher': self.legacy_mesh_method_combo.currentData(),
                    'projection_max_angle_deg': self._projection_settings['legacy'][0],
                    'projection_fade_deg': self._projection_settings['legacy'][1],
                }, indent=2), encoding='utf-8')

        for i, data in enumerate(dictionaries, start=1):
            with (folder / f'dict_{i}.pkl').open('wb') as stream:
                pickle.dump(data, stream)
        for i in range(4):
            tiff.imwrite(str(folder / f'processed_cam{i + 1}.tiff'), stacks[i])
            tiff.imwrite(str(folder / f'mask{i + 1}.tiff'), masks[i])

        if self.cam_rig is not None:
            record = self.cam_rig.to_metadata()
            record['physical_translation_unit'] = 'metre (confirmed by user)'
            record['projection_method'] = self._calibrated_projection_mode
            record['projection_max_angle_deg'] = self._projection_settings['calibrated'][0]
            record['projection_fade_deg'] = self._projection_settings['calibrated'][1]
            record['activation_source'] = (
                'selected_2D_beat' if self._calibrated_projection_mode == 'maps2d'
                and self.map_value == 4 else
                'mean_2D_activation' if self._calibrated_projection_mode == 'maps2d'
                else 'computed_on_3D_signals')
            if self._calibrated_projection_mode == 'maps2d' and self.map_value == 4:
                record['selected_activation_frame'] = self.beat_to_show_combobox.currentText()
            record['reconstruction'] = self.calibrated_mesh_metadata
            record['visibility'] = self.calibrated_visibility_report
            (folder / 'calibrated_geometry.json').write_text(
                json.dumps(record, indent=2), encoding='utf-8')
            for source in (self.cam_rig.camset_path, self.cam_rig.rig_config_path):
                if source and Path(source).is_file():
                    shutil.copy2(source, folder / ('source_' + Path(source).name))
            if self._built_reconstruction_mode == 8 and self._eight_view_extras:
                extra = self._eight_view_extras
                np.savez_compressed(str(folder / 'eight_view_point_clouds_metres.npz'),
                                    cloud_A=extra['cloud_A'],
                                    cloud_B_registered=extra['cloud_B_registered'],
                                    merged_cloud=extra['merged_cloud'])
                for i, mask in enumerate(extra['rotated_masks'], start=1):
                    tiff.imwrite(str(folder / f'rotated_mask_cam{i}.tiff'), mask)

        # The previous Save All also supplied a separate 2D->3D projection VTK.
        # This is 3D content, so export it here rather than from Save Map.
        sources = self._projection_sources()
        if {'apa', 'apd', 'ttp', 'mean_activation'}.issubset(sources):
            self._save_all_maps_3d_mesh(folder, sources)
        return folder / target.name

    def _export_uncalibrated_geometry(self, target):
        mesh = self.geometry_mesh
        if mesh is None:
            raise ValueError('No uncalibrated geometry has been reconstructed.')
        target.parent.mkdir(parents=True, exist_ok=True)
        native = target.with_name(target.stem + '_native_pixels.vtk')
        mesh.save(str(native))
        scale = float(self.legacy_mm_per_pixel_spin.value())
        physical = mesh.copy(deep=True)
        physical.points = np.asarray(physical.points, dtype=float) * scale
        physical.save(str(target))
        metadata = {
            'geometry_mode': 'uncalibrated',
            'mesher': self.legacy_mesh_method_combo.currentData(),
            'native_file': native.name, 'physical_file': target.name,
            'physical_units': 'mm', 'mm_per_image_pixel': scale,
            'scale_note': 'User supplied, never fit to CAD',
        }
        target.with_suffix('.geometry.json').write_text(
            json.dumps(metadata, indent=2), encoding='utf-8')
        return target

    def _export_calibrated_geometry(self, target):
        mesh = self.geometry_mesh
        if mesh is None or self.cam_rig is None:
            raise ValueError('No calibrated geometry has been reconstructed.')
        target.parent.mkdir(parents=True, exist_ok=True)
        mesh.save(str(target))

        def serializable(value):
            if isinstance(value, np.ndarray):
                return value.tolist()
            if isinstance(value, np.generic):
                return value.item()
            if isinstance(value, Path):
                return str(value)
            raise TypeError(f'Not JSON serializable: {type(value).__name__}')

        record = self.cam_rig.to_metadata()
        record['projection_method'] = 'geometry_only'
        record['reconstruction'] = self.calibrated_mesh_metadata
        record['view_count'] = self._built_reconstruction_mode
        record['original_tiffs'] = [self.cam1, self.cam2, self.cam3, self.cam4]
        record['rotated_acquisition'] = self._rotated_reconstruction
        with target.with_suffix('.geometry.json').open('w', encoding='utf-8') as stream:
            json.dump(record, stream, indent=2, default=serializable)
        for i, mask in enumerate(self.reconstruction_masks or [], start=1):
            tiff.imwrite(str(target.with_name(f'{target.stem}_mask_CAM{i}.tiff')),
                         np.asarray(mask, dtype=np.uint8))
        if self._built_reconstruction_mode == 8 and self._eight_view_extras:
            extra = self._eight_view_extras
            if all(k in extra for k in ('cloud_A', 'cloud_B_registered', 'merged_cloud')):
                np.savez_compressed(str(target.with_suffix('.eight_views.npz')),
                                    cloud_A=extra['cloud_A'],
                                    cloud_B_registered=extra['cloud_B_registered'],
                                    merged_cloud=extra['merged_cloud'])
            for i, mask in enumerate(extra.get('rotated_masks', []), start=1):
                tiff.imwrite(str(target.with_name(
                    f'{target.stem}_rotated_mask_CAM{i}.tiff')),
                    np.asarray(mask, dtype=np.uint8))
        return target

    def save_all_results(self):
        """One folder, each available tab separately, plus 3D if reconstructed."""
        if self._exports_busy():
            return
        selections = [(key, subfolder, self._map_widgets_available(key))
                      for key, subfolder, _, _ in MAP_TABS]
        selections = [(key, name, values) for key, name, values in selections if values]
        mesh_available = self._has_mesh_for_export()
        if not selections and not mesh_available:
            QMessageBox.warning(self, 'Nothing to save',
                                'Compute at least one map or a 3D reconstruction first.')
            return
        directory = QFileDialog.getExistingDirectory(
            self, 'Save All — select root folder',
            str(Path(self.cam1).parent) if self.cam1 else '')
        if not directory:
            return
        directory = Path(directory)
        candidates = [path for _, name, values in selections
                      for path in self._map_output_paths(directory / name, values)]
        mesh_dir = directory / '3D_Reconstruction'
        if mesh_available:
            candidates.extend(self._mesh_output_paths(mesh_dir / 'Heart_Mesh.vtk'))
        if not self._confirm_overwrite(candidates):
            return

        summaries = []
        problems = []
        for key, name, values in selections:
            number, failures = self._export_map_widgets(directory / name, values)
            if number:
                summaries.append(f'{name}: {number} camera map(s)')
            problems.extend(f'{name}: {failure}' for failure in failures)
        if mesh_available:
            try:
                self._export_mesh(mesh_dir / 'Heart_Mesh.vtk')
                summaries.append('3D_Reconstruction: mesh and associated data')
            except Exception as exc:
                problems.append(f'3D_Reconstruction: {exc}')

        if problems:
            QMessageBox.critical(self, 'Save All incomplete',
                                 'Saved:\n' + '\n'.join(summaries) +
                                 '\n\nErrors:\n' + '\n'.join(problems))
        else:
            QMessageBox.information(self, 'Save All complete',
                                    'Saved:\n' + '\n'.join(summaries) +
                                    f'\n\nDestination:\n{directory}')

    def _batch_apd_inputs(self):
        """Snapshot the same four preprocessed signals used by the APD tab."""
        stacks = getattr(self, 'processed_data', None)
        if stacks is None:
            stacks = [getattr(self, f'processed_data_im{i}', None)
                      for i in range(1, 5)]
        masks = getattr(self, 'masks', None)
        if (stacks is None or len(stacks) != 4 or
                any(array is None for array in stacks) or
                masks is None or len(masks) != 4 or
                getattr(self, 'h_threshold_value', None) is None or
                getattr(self, 's_bin_factor', None) is None):
            raise ValueError('Processed signals, four masks and a selected '
                             'analysis interval are required. First load the '
                             'acquisition and select an interval in the raw signal.')
        for i, (stack, mask) in enumerate(zip(stacks, masks), start=1):
            shape = np.shape(stack)
            if len(shape) != 3 or shape[1:] != np.shape(mask):
                raise ValueError(f'CAM{i}: processed signal and mask sizes differ.')
        return tuple(stacks), tuple(masks)

    def save_all_maps_batch(self):
        """Export 2D maps only, computing requested APD% offscreen if necessary.

        Does not invoke Recompute APD Maps: the displayed APD, its percentage
        and an already accepted 3D projection must remain unchanged.
        """
        if self._exports_busy():
            return
        try:
            stacks, masks = self._batch_apd_inputs()
        except (ValueError, TypeError) as exc:
            QMessageBox.warning(self, 'APD export unavailable', str(exc))
            return

        current_percent = float(getattr(self, 'apd_percentage', 0.9)) * 100
        text, accepted = QInputDialog.getText(
            self, 'Save All Maps — APD percentages',
            'APD percentages to calculate and save (comma / semicolon separated):\n'
            'Example: 30, 50, 80, 90  — use a dot for decimals',
            text=f'{current_percent:g}')
        if not accepted:
            return
        try:
            percentages = parse_apd_percentages(text)
        except ValueError as exc:
            QMessageBox.warning(self, 'Invalid APD percentages', str(exc))
            return

        directory = QFileDialog.getExistingDirectory(
            self, 'Save All Maps — select destination folder',
            str(Path(self.cam1).parent) if self.cam1 else '')
        if not directory:
            return
        directory = Path(directory)
        other_maps = [(key, name, self._map_widgets_available(key))
                      for key, name, _, _ in MAP_TABS if key != 'apd']
        other_maps = [(key, name, cams) for key, name, cams in other_maps if cams]
        candidates = [path for _, name, cams in other_maps
                      for path in self._map_output_paths(directory / name, cams)]
        candidates += [directory / 'APD_Maps' / apd_folder_name(percent) /
                       f'CAM{cam}.{extension}'
                       for percent in percentages for cam in range(1, 5)
                       for extension in ('png', 'csv')]
        if not self._confirm_overwrite(candidates):
            return

        # If APD was never displayed, retain the historical automatic scaling.
        # Otherwise snapshot the *rendered* APD scale before starting the worker.
        rendered_apd = getattr(self.apd_cam1, 'imm', None)
        worker = APDBatchExportWorker(
            stacks=stacks, masks=masks,
            bin_factor=self.s_bin_factor,
            threshold=self.h_threshold_value,
            phase=self.phase,
            frame_rate=self.frame_rate,
            percentages=percentages,
            directory=directory / 'APD_Maps',
            colormap=(rendered_apd.get_cmap() if rendered_apd is not None
                      else self.colormap_maps),
            display_limits=(tuple(float(x) for x in rendered_apd.get_clim())
                            if rendered_apd is not None else None),
            parent=self)
        self._apd_batch_export_worker = worker
        self._apd_batch_export_other_maps = other_maps
        self._apd_batch_export_directory = directory
        self._apd_export_progress = QProgressDialog(
            'Calculating and saving APD maps…', '',
            0, 8 * len(percentages), self)
        progress = self._apd_export_progress
        progress.setCancelButton(None)
        progress.setWindowModality(Qt.WindowModality.ApplicationModal)
        progress.setMinimumDuration(0)
        progress.setAutoClose(False)
        progress.setAutoReset(False)
        progress.setValue(0)
        self.save_all_maps_global_btn.setEnabled(False)
        worker.progress.connect(self._update_batch_apd_export_progress)
        worker.finished.connect(self._finish_batch_apd_export)
        worker.start()
        progress.show()

    def _update_batch_apd_export_progress(self, done, total):
        progress = getattr(self, '_apd_export_progress', None)
        if progress is not None:
            progress.setMaximum(total)
            progress.setValue(done)
            progress.setLabelText(f'Calculating/saving APD maps: {done}/{total}')

    def _finish_batch_apd_export(self):
        """After all APD files are complete, save the other tab PNG/CSV files."""
        worker = self._apd_batch_export_worker
        directory = self._apd_batch_export_directory
        summaries = []
        problems = []
        if worker.error:
            problems.append('APD_Maps: ' + worker.error)
        else:
            summaries.append(f'APD_Maps: {worker.output_count} camera maps '
                             f'for {len(worker.percentages)} percentages')
            for _, folder_name, cams in self._apd_batch_export_other_maps:
                number, failures = self._export_map_widgets(directory / folder_name,
                                                              cams)
                if number:
                    summaries.append(f'{folder_name}: {number} camera map(s)')
                problems.extend(f'{folder_name}: {error}' for error in failures)
        progress = getattr(self, '_apd_export_progress', None)
        if progress is not None:
            progress.close()
            progress.deleteLater()
        self._apd_export_progress = None
        self.save_all_maps_global_btn.setEnabled(True)
        worker.deleteLater()
        self._apd_batch_export_worker = None
        self._apd_batch_export_other_maps = None
        self._apd_batch_export_directory = None
        if problems:
            QMessageBox.critical(self, 'Save All Maps incomplete',
                                 '\n'.join(summaries + ['Errors:'] + problems))
        else:
            QMessageBox.information(self, 'Save All Maps complete',
                                    'Saved:\n' + '\n'.join(summaries) +
                                    f'\n\nDestination:\n{directory}\n'
                                    'The displayed APD and 3D mesh were not changed.')
