"""2D APD/APA/TTP/activation/CV analysis, colormaps and map export.

Methods retain their original bodies for regression-equivalent behavior.
"""
from panoramic.gui_dependencies import (
    Path,
    QFileDialog,
    QMessageBox,
    extimpar,
    np,
    resolve_activation_maps,
    stackp,
)

class MappingController:
    """2D APD/APA/TTP/activation/CV analysis, colormaps and map export."""

    def check_cv_tridimensional_reconstruction(self):
        """Protect against running the existing five-map backend for CV."""
        if self.cv_maps is None:
            QMessageBox.warning(self, 'CV unavailable',
                                'Compute the conduction velocity maps first.')
            return
        QMessageBox.information(
            self, '3D CV reconstruction',
            'The CV 3D selector and button are ready in the interface. '
            'The current 3D backend supports APA, APD, TTP and activation maps, '
            'but requires a CV projection path. Please provide '
            'ftn_tridimensional_reconstruction.py and the related 3D mapping modules '
            'to enable a scientifically correct CV reconstruction.'
        )

    def _clear_all_map_results(self):
        """Remove stale maps and numeric arrays before a new analysis/acquisition.

        Do not modify wt_gui_function.py or the existing calculation methods.
        In particular, hiding the canvas alone is insufficient: the previous
        value_map must also disappear to prevent accidental CSV export.
        """
        self._projection_ready_for_export = False
        map_groups = (
            ('apa_cam1', 'apa_cam2', 'apa_cam3', 'apa_cam4'),
            ('apd_cam1', 'apd_cam2', 'apd_cam3', 'apd_cam4'),
            ('ttp_cam1', 'ttp_cam2', 'ttp_cam3', 'ttp_cam4'),
            ('activation_pixelwise_cam1', 'activation_pixelwise_cam2',
             'activation_pixelwise_cam3', 'activation_pixelwise_cam4'),
            ('activation_mean_cam1', 'activation_mean_cam2',
             'activation_mean_cam3', 'activation_mean_cam4'),
            ('conduction_vel_mean_cam1', 'conduction_vel_mean_cam2',
             'conduction_vel_mean_cam3', 'conduction_vel_mean_cam4'),
        )
        for names in map_groups:
            for name in names:
                widget = getattr(self, name, None)
                if widget is None:
                    continue
                widget.fig.clear()
                widget.canvas.setVisible(False)
                if hasattr(widget, 'value_map'):
                    del widget.value_map

        for attr in ('ttp_images', 'apa_images', 'apd_images',
                     'activation_images', 'mean_activation_stack'):
            setattr(self, attr, None)
        for key in ('apa', 'apd', 'ttp', 'pixelwise', 'mean_activation'):
            panel = getattr(self, f'{key}_stats', None)
            if panel is not None:
                panel.reset()
        self._clear_conduction_velocity_maps()

        if hasattr(self, 'beat_to_show_combobox'):
            previous = self.beat_to_show_combobox.blockSignals(True)
            try:
                self.beat_to_show_combobox.clear()
            finally:
                self.beat_to_show_combobox.blockSignals(previous)
        if hasattr(self, 'beat_detected_label'):
            self.beat_detected_label.setText('No')
        if hasattr(self, 'apd_status_label'):
            self.apd_status_label.setText('No APD maps computed')
        for input_name in (
            'select_apa_cm_min_le', 'select_apa_cm_max_le',
            'select_apd_cm_min_le', 'select_apd_cm_max_le',
            'select_ttp_cm_min_le', 'select_ttp_cm_max_le',
            'select_act_cm_min_le', 'select_act_cm_max_le',
            'select_mean_act_cm_min_le', 'select_mean_act_cm_max_le',
        ):
            field = getattr(self, input_name, None)
            if field is not None:
                field.clear()

    def save_all_maps(self, map_type):
        """Backward-compatible map-only export entry point."""
        return self.save_map(map_type)


    def open_apd_analysis(self, *_):
        """Inspect a camera ROI in the ALREADY selected processing interval.

        A separate viewer cannot change the APD maps or 3D state.
        """
        if (not all((self.right1, self.right2, self.right3, self.right4))
                or not all(getattr(self, f'processed_data_im{i}', None) is not None
                           for i in range(1, 5))):
            QMessageBox.warning(
                self, 'APD Analysis unavailable',
                'Select an interval from CAM1 Raw Zoom Plot, complete the '
                'four-camera baseline processing, and try again.')
            return
        try:
            from panoramic.ui.apd_analysis_dialog import APDAnalysisDialog
            # Close any existing window so simultaneous dialogs cannot show
            # snapshots for different intervals/acquisitions.
            self._close_apd_analysis()
            stacks = [getattr(self, f'processed_data_im{i}')
                      for i in range(1, 5)]
            previews = []
            default_rois = []
            for i in range(4):
                selected = getattr(self, f'selected_frames_im{i+1}', None)
                frame = (selected[0] if selected is not None and len(selected)
                         else np.asarray(stacks[i])[0])
                previews.append(frame)
                chosen = getattr(self, f'roi_used_x_im{i+1}', None)
                if chosen is not None:
                    default_rois.append(stackp.compute_roi_coords(
                        chosen.pos(), chosen.size()))
                else:
                    default_rois.append(None)
            dlg = APDAnalysisDialog(
                stacks=stacks, previews=previews, masks=self.masks,
                initial_rois=default_rois, frame_rate=self.frame_rate,
                apd_percent=self.apd_percent_spinbox.value(), parent=self)
            self._apd_analysis_dialog = dlg
            dlg.show()
        except Exception as exc:
            QMessageBox.critical(self, 'APD Analysis error', str(exc))

    def _close_apd_analysis(self):
        """Avoid retaining obsolete ROI/temporal data across new selections."""
        dlg = getattr(self, '_apd_analysis_dialog', None)
        if dlg is not None:
            try:
                dlg.close()
            except RuntimeError:
                pass  # Qt already destroyed the dialog.
            self._apd_analysis_dialog = None

    def update_ttp_apa_apd_plots(self, ttp_images, apa_images, apd_images, activation_images):
        self.activation_images = activation_images

        self.ttp_images = np.array(ttp_images)
        ttp_nonzero = self.ttp_images[self.ttp_images != 0]
        self.min_ttp = ttp_nonzero.min()
        self.max_ttp = ttp_nonzero.max()
        self.ttp_cam1.update_colormap(self.ttp_images[0], v_min=self.min_ttp, v_max=self.max_ttp)
        self.ttp_cam2.update_colormap(self.ttp_images[1], v_min=self.min_ttp, v_max=self.max_ttp)
        self.ttp_cam3.update_colormap(self.ttp_images[2], v_min=self.min_ttp, v_max=self.max_ttp)
        self.ttp_cam4.update_colormap(self.ttp_images[3], v_min=self.min_ttp, v_max=self.max_ttp)
        self.select_ttp_cm_min_le.setText(f"{self.min_ttp:.2f}")
        self.select_ttp_cm_max_le.setText(f"{self.max_ttp:.2f}")

        self.apa_images = np.array(apa_images)
        apa_nonzero = self.apa_images[self.apa_images != 0]
        self.min_apa = apa_nonzero.min()
        self.max_apa = apa_nonzero.max()
        self.apa_cam1.update_colormap(self.apa_images[0], v_min=self.min_apa, v_max=self.max_apa)
        self.apa_cam2.update_colormap(self.apa_images[1], v_min=self.min_apa, v_max=self.max_apa)
        self.apa_cam3.update_colormap(self.apa_images[2], v_min=self.min_apa, v_max=self.max_apa)
        self.apa_cam4.update_colormap(self.apa_images[3], v_min=self.min_apa, v_max=self.max_apa)
        self.select_apa_cm_min_le.setText(f"{self.min_apa:.2f}")
        self.select_apa_cm_max_le.setText(f"{self.max_apa:.2f}")

        self.apd_images = np.array(apd_images)
        apd_nonzero = self.apd_images[self.apd_images != 0]
        self.min_apd = apd_nonzero.min()
        self.max_apd = apd_nonzero.max()
        self.apd_cam1.update_colormap(self.apd_images[0], v_min=self.min_apd, v_max=self.max_apd)
        self.apd_cam2.update_colormap(self.apd_images[1], v_min=self.min_apd, v_max=self.max_apd)
        self.apd_cam3.update_colormap(self.apd_images[2], v_min=self.min_apd, v_max=self.max_apd)
        self.apd_cam4.update_colormap(self.apd_images[3], v_min=self.min_apd, v_max=self.max_apd)
        self.select_apd_cm_min_le.setText(f"{self.min_apd:.2f}")
        self.select_apd_cm_max_le.setText(f"{self.max_apd:.2f}")
        self.apd_status_label.setText(f'Displayed: APD{self.apd_percentage * 100:g}')

        mean_activation_im1 = extimpar.compute_mean_activation(self.activation_images[0])
        mean_activation_im2 = extimpar.compute_mean_activation(self.activation_images[1])
        mean_activation_im3 = extimpar.compute_mean_activation(self.activation_images[2])
        mean_activation_im4 = extimpar.compute_mean_activation(self.activation_images[3])

        self.mean_activation_stack = np.stack([mean_activation_im1, mean_activation_im2, mean_activation_im3, mean_activation_im4])
        #self.min_mean_activation = np.nanmin(self.mean_activation_stack)
        self.min_mean_activation = 0
        self.max_mean_activation = np.nanmax(self.mean_activation_stack)
        self.activation_mean_cam1.update_colormap(mean_activation_im1, self.frame_rate, v_min=self.min_mean_activation, v_max=self.max_mean_activation, show_contours=True)
        self.activation_mean_cam2.update_colormap(mean_activation_im2, self.frame_rate, v_min=self.min_mean_activation, v_max=self.max_mean_activation, show_contours=True)
        self.activation_mean_cam3.update_colormap(mean_activation_im3, self.frame_rate, v_min=self.min_mean_activation, v_max=self.max_mean_activation, show_contours=True)
        self.activation_mean_cam4.update_colormap(mean_activation_im4, self.frame_rate, v_min=self.min_mean_activation, v_max=self.max_mean_activation, show_contours=True)
        self.select_mean_act_cm_min_le.setText(f"{self.min_mean_activation:.2f}")
        self.select_mean_act_cm_max_le.setText(f"{self.max_mean_activation:.2f}")

        # The CV maps are derived from the spatial gradient of each MEAN
        # activation map, not from the mean of per-beat CV maps.
        self.compute_conduction_velocity_maps()

        values = [self.start + int(x) for x in self.activation_images[0].keys()]
        text = ", ".join(str(x) for x in values)
        self.beat_detected_label.setText(text)
        self.beat_to_show_combobox.clear()
        for val in values:
            self.beat_to_show_combobox.addItem(str(val))

    def _cv_widgets(self):
        return (self.conduction_vel_mean_cam1, self.conduction_vel_mean_cam2,
                self.conduction_vel_mean_cam3, self.conduction_vel_mean_cam4)

    def _clear_conduction_velocity_maps(self):
        self.cv_maps = None
        self.cv_camera_means = None
        self.cv_global_mean = None
        if hasattr(self, 'cv_stats'):
            self.cv_stats.reset()
        if hasattr(self, 'cv_summary_label'):
            self.cv_summary_label.setText('Compute mean activation maps first (Shift + Enter).')
        if hasattr(self, 'conduction_vel_mean_cam1'):
            for i, widget in enumerate(self._cv_widgets(), start=1):
                widget.setTitle(f'CAM {i}')
                widget.clear_widget()

    def compute_conduction_velocity_maps(self):
        """Compute 2D conduction speed from the four MEAN activation maps.

        Activations are stored in *frames*; Sobel requires times in ms.
        dx, dy are *object-space* mm/pixel, not physical camera sensor pitch.
        1 mm/ms is numerically equal to 1 m/s.
        """
        if getattr(self, 'mean_activation_stack', None) is None:
            QMessageBox.warning(self, 'CV unavailable',
                                'First compute activation maps with Shift + Enter.')
            return
        try:
            native_mm = float(self.cv_native_pixel_mm_le.text().replace(',', '.'))
            sigma = float(self.cv_sigma_le.text().replace(',', '.'))
            step = int(self.cv_step_le.text())
            speed_limit = float(self.cv_valid_max_le.text().replace(',', '.'))
            if not (np.isfinite(native_mm) and native_mm > 0 and
                    np.isfinite(sigma) and sigma >= 0 and step >= 1 and
                    np.isfinite(speed_limit) and speed_limit > 0):
                raise ValueError('Pixel scale and CV limit must be positive; '
                                 'sigma non-negative and downsampling >= 1.')
            if self.s_bin_factor is None or int(self.s_bin_factor) < 1:
                raise ValueError('Invalid acquisition binning.')
            activation_maps = np.asarray(self.mean_activation_stack, dtype=np.float64)
            if activation_maps.ndim != 3 or activation_maps.shape[0] != 4:
                raise ValueError('Expected four 2D mean activation maps.')
            if self.masks is None or len(self.masks) != 4:
                raise ValueError('Heart masks are not available.')
            if not np.isfinite(self.frame_rate) or self.frame_rate <= 0:
                raise ValueError('Invalid acquisition frame rate.')

            mm_per_processed_pixel = native_mm * int(self.s_bin_factor)
            maps = []
            for cam_idx, activation_frames in enumerate(activation_maps):
                mask = np.asarray(self.masks[cam_idx]) > 0
                if mask.shape != activation_frames.shape:
                    raise ValueError(f'CAM{cam_idx + 1}: mask/activation dimensions differ.')
                # A zero activation is VALID; only NaNs and pixels outside
                # the segmented heart are excluded.
                activation_ms = np.where(mask, activation_frames, np.nan) * (1000.0 / self.frame_rate)
                speed, *_ = extimpar.compute_conduction_velocity_sobel(
                    activation=activation_ms,
                    dx_pixel=mm_per_processed_pixel,
                    dy_pixel=mm_per_processed_pixel,
                    sigma_smooth=sigma if sigma > 0 else None,
                    step_reduced=step,
                    min_valid_neighbors=6,
                    min_grad_norm=1e-8,
                )
                # The original standalone code rejected speeds above 2 m/s.
                speed = np.asarray(speed, dtype=np.float64)
                output_mask = mask[::step, ::step]
                speed[~output_mask | ~np.isfinite(speed) |
                      (speed <= 0) | (speed > speed_limit)] = np.nan
                maps.append(speed.astype(np.float32))

            self.cv_maps = maps
            self.cv_camera_means = [float(np.mean(cv[np.isfinite(cv)]))
                                    if np.any(np.isfinite(cv)) else np.nan for cv in maps]
            valid_values = [cv[np.isfinite(cv)] for cv in maps]
            concatenated = np.concatenate(valid_values)
            self.cv_global_mean = (float(np.mean(concatenated)) if concatenated.size
                                   else np.nan)
            self.cv_summary_label.setText(
                'Mean CV (m/s) — ' + ' | '.join(
                    f'CAM{i+1}: {v:.3f}' if np.isfinite(v) else f'CAM{i+1}: N/A'
                    for i, v in enumerate(self.cv_camera_means))
                + ('\nAll valid pixels: ' + f'{self.cv_global_mean:.3f} m/s'
                   if np.isfinite(self.cv_global_mean) else '\nNo valid velocities')
                + f'\nScale: {mm_per_processed_pixel:.4f} mm/pixel '
                  f'(native {native_mm:.4f} × binning {int(self.s_bin_factor)})')
            self.refresh_cv_colormaps()
        except Exception as exc:
            self._clear_conduction_velocity_maps()
            QMessageBox.warning(self, 'CV calculation error', str(exc))

    def refresh_cv_colormaps(self):
        """Change display limits without recomputing or modifying CV values."""
        if self.cv_maps is None:
            return
        try:
            v_min = float(self.select_cv_cm_min_le.text().replace(',', '.'))
            v_max = float(self.select_cv_cm_max_le.text().replace(',', '.'))
            if not np.isfinite(v_min) or not np.isfinite(v_max) or v_max <= v_min:
                raise ValueError('The colorbar maximum must exceed the minimum.')
            for idx, (widget, cv_map) in enumerate(zip(self._cv_widgets(), self.cv_maps)):
                widget.setTitle(f'CAM {idx + 1} — CV (m/s)')
                # ColorMapWidget.update_colormap() mutates its input. Keep the
                # scientific map and its NaNs unchanged for export/analysis.
                widget.update_colormap(cv_map.copy(), v_min=v_min, v_max=v_max)
        except Exception as exc:
            QMessageBox.warning(self, 'CV colormap error', str(exc))

    def extract_parameters(self):
        if self.h_threshold_value is None:
            QMessageBox.warning(self, 'No temporal signal',
                'Electrophysiological analysis is unavailable for these images. '
                'Calibrated 3D geometry reconstruction remains available.')
            return
        if self.right1 and self.right2 and self.right3 and self.right4:
            if self.apd_recompute_thread.isRunning():
                QMessageBox.warning(self, 'APD busy',
                                    'Wait until the APD-only calculation has finished.')
                return
            if self.extract_image_parameters_thread.isRunning():
                QMessageBox.warning(self, 'Maps busy',
                                    'The four-camera map calculation is already running.')
                return
            # Clear ALL old canvases/data before the worker begins.  Save All
            # cannot export a mixture of old and new camera maps during this run.
            self._clear_all_map_results()
            # Snapshot the selected percentage for the existing full extraction.
            self.apd_percentage = self.apd_percent_spinbox.value() / 100.0
            self.apd_status_label.setText(
                f'Computing APD{self.apd_percentage * 100:g} with all maps…')
            self.processed_data = [self.processed_data_im1, self.processed_data_im2,
                                   self.processed_data_im3, self.processed_data_im4]
            # Source 2D masks must always match the 2D signals, irrespective
            # of the resolution selected for legacy 3D reconstruction.
            for i, (stack, mask) in enumerate(zip(self.processed_data,
                                                  self.masks), start=1):
                if (stack is None or mask is None or
                        np.asarray(stack).shape[1:] != np.asarray(mask).shape):
                    QMessageBox.critical(self, '2D mask mismatch',
                        f'CAM{i}: processed signal and mask have different sizes. '
                        'Reload the four TIFF files before retrying Shift+Enter.')
                    self.processed_data = None
                    return
            #da togliere
            """for idx, dati in enumerate(self.processed_data):
                tiff.imwrite(f"cam_{idx+1}.tif", dati)
            np.save("ref_sognal.npy", self.proc_signal_im1)"""

            self.extract_image_parameters_thread.start()
        else:
            QMessageBox.critical(self, "Error", "Not all processed signals available!")

    def recompute_apd_maps(self):
        """Re-extract ONLY APD for the selected percentage on the current data."""
        if (self.extract_image_parameters_thread.isRunning() or
                self.apd_recompute_thread.isRunning()):
            QMessageBox.warning(self, 'APD busy',
                                'A map extraction is already running.')
            return
        if (getattr(self, 'apd_images', None) is None or
                self.processed_data is None or self.masks is None or
                self.h_threshold_value is None):
            QMessageBox.warning(self, 'APD unavailable',
                                'First compute the maps with Shift + Enter.')
            return

        requested_fraction = self.apd_percent_spinbox.value() / 100.0
        # Do not spend time reprocessing an already displayed percentage.
        if abs(requested_fraction - self.apd_percentage) < 1e-10:
            self.apd_status_label.setText(
                f'Displayed: APD{self.apd_percentage * 100:g}')
            return
        try:
            self.apd_recompute_thread.configure(
                processed_data=self.processed_data,
                masks=self.masks,
                bin_factor=self.s_bin_factor,
                h_threshold_value=self.h_threshold_value,
                phase=self.phase,
                frame_rate=self.frame_rate,
                apd_percentage=requested_fraction)
            self.recompute_apd_btn.setEnabled(False)
            self.apd_status_label.setText(
                f'Computing APD{requested_fraction * 100:g} for CAM1–CAM4…')
            self.apd_recompute_thread.start()
        except Exception as exc:
            self.recompute_apd_btn.setEnabled(True)
            QMessageBox.warning(self, 'APD calculation error', str(exc))

    def _release_apd_recompute_snapshot(self):
        """Release the 4 large source stacks held by the APD worker after use."""
        self.apd_recompute_thread.source_processed_data = None
        self.apd_recompute_thread._stacks = ()
        self.apd_recompute_thread._masks = ()

    def update_apd_only_plots(self, apd_images, calculated_fraction):
        """Update APD map arrays/colorbars only; leave all other maps intact."""
        # If the acquisition or analysis interval changed while the worker ran,
        # its previous inputs must not be published into the new experiment.
        if (self.processed_data is not self.apd_recompute_thread.source_processed_data
                or getattr(self, 'apd_images', None) is None):
            self._release_apd_recompute_snapshot()
            return
        try:
            maps = np.asarray(apd_images, dtype=np.float32)
            if maps.ndim != 3 or maps.shape[0] != 4:
                raise ValueError('Expected four 2D APD maps.')
            valid = maps[np.isfinite(maps) & (maps != 0)]
            if valid.size:
                min_apd, max_apd = float(valid.min()), float(valid.max())
            else:
                # 0 denotes an invalid/unmeasurable APD in the original code.
                min_apd, max_apd = 0.0, 1.0

            for widget, apd_map in zip((self.apd_cam1, self.apd_cam2,
                                        self.apd_cam3, self.apd_cam4), maps):
                widget.update_colormap(apd_map.copy(), v_min=min_apd, v_max=max_apd)

            # A changed APD percentage needs a new 3D projection and acceptance.
            self._projection_ready_for_export = False
            self.apd_images = maps
            self.apd_percentage = float(calculated_fraction)
            self.min_apd, self.max_apd = min_apd, max_apd
            self.select_apd_cm_min_le.setText(f'{self.min_apd:.2f}')
            self.select_apd_cm_max_le.setText(f'{self.max_apd:.2f}')
            label = f'Displayed: APD{self.apd_percentage * 100:g}'
            if valid.size == 0:
                label += ' (no valid APD pixels)'
            self.apd_status_label.setText(label)
        except Exception as exc:
            self.apd_recompute_failed(str(exc))
        finally:
            self._release_apd_recompute_snapshot()

    def apd_recompute_failed(self, message):
        is_current = self.processed_data is self.apd_recompute_thread.source_processed_data
        self._release_apd_recompute_snapshot()
        if not is_current:
            return
        self.apd_status_label.setText(
            f'Displayed: APD{self.apd_percentage * 100:g} (recompute failed)')
        QMessageBox.critical(self, 'APD calculation error', message)

    def compute_activation_maps(self, new_min=None, new_max=None):
        # Includes beat changes: the 3D pixelwise activation may be stale.
        self._projection_ready_for_export = False
        # The four cameras share the same acquisition clock. Never select
        # "the nth key" independently from each camera.
        beat_text = self.beat_to_show_combobox.currentText()
        if not beat_text or getattr(self, 'activation_images', None) is None:
            return
        try:
            (activation_values_imm1, activation_values_imm2,
             activation_values_imm3, activation_values_imm4) = resolve_activation_maps(
                self.activation_images, int(beat_text), self.start)
        except (KeyError, ValueError) as exc:
            QMessageBox.warning(self, 'Activation event mismatch', str(exc))
            return

        activation_values_stack = np.stack([activation_values_imm1, activation_values_imm2, activation_values_imm3, activation_values_imm4])
        if new_min is None:
            self.min_activation = np.nanmin(activation_values_stack)
        else:
            self.min_activation = new_min
        if new_max is None:
            self.max_activation = np.nanmax(activation_values_stack)
        else:
            self.max_activation = new_max

        self.activation_pixelwise_cam1.update_colormap(activation_values_imm1, self.frame_rate, v_min=self.min_activation, v_max=self.max_activation, show_contours=True)
        self.activation_pixelwise_cam2.update_colormap(activation_values_imm2, self.frame_rate, v_min=self.min_activation, v_max=self.max_activation, show_contours=True)
        self.activation_pixelwise_cam3.update_colormap(activation_values_imm3, self.frame_rate, v_min=self.min_activation, v_max=self.max_activation, show_contours=True)
        self.activation_pixelwise_cam4.update_colormap(activation_values_imm4, self.frame_rate, v_min=self.min_activation, v_max=self.max_activation, show_contours=True)
        self.select_act_cm_min_le.setText(f"{self.min_activation:.2f}")
        self.select_act_cm_max_le.setText(f"{self.max_activation:.2f}")

    def change_max_apa_colormap(self):
        self.max_apa = float(self.select_apa_cm_max_le.text())

        self.apa_cam1.update_colormap(self.apa_images[0], v_min=self.min_apa, v_max=self.max_apa)
        self.apa_cam2.update_colormap(self.apa_images[1], v_min=self.min_apa, v_max=self.max_apa)
        self.apa_cam3.update_colormap(self.apa_images[2], v_min=self.min_apa, v_max=self.max_apa)
        self.apa_cam4.update_colormap(self.apa_images[3], v_min=self.min_apa, v_max=self.max_apa)

    def change_min_apa_colormap(self):
        self.min_apa = float(self.select_apa_cm_min_le.text())

        self.apa_cam1.update_colormap(self.apa_images[0], v_min=self.min_apa, v_max=self.max_apa)
        self.apa_cam2.update_colormap(self.apa_images[1], v_min=self.min_apa, v_max=self.max_apa)
        self.apa_cam3.update_colormap(self.apa_images[2], v_min=self.min_apa, v_max=self.max_apa)
        self.apa_cam4.update_colormap(self.apa_images[3], v_min=self.min_apa, v_max=self.max_apa)

    def change_max_apd_colormap(self):
        self.max_apd = float(self.select_apd_cm_max_le.text())

        self.apd_cam1.update_colormap(self.apd_images[0], v_min=self.min_apd, v_max=self.max_apd)
        self.apd_cam2.update_colormap(self.apd_images[1], v_min=self.min_apd, v_max=self.max_apd)
        self.apd_cam3.update_colormap(self.apd_images[2], v_min=self.min_apd, v_max=self.max_apd)
        self.apd_cam4.update_colormap(self.apd_images[3], v_min=self.min_apd, v_max=self.max_apd)

    def change_min_apd_colormap(self):
        self.min_apd = float(self.select_apd_cm_min_le.text())

        self.apd_cam1.update_colormap(self.apd_images[0], v_min=self.min_apd, v_max=self.max_apd)
        self.apd_cam2.update_colormap(self.apd_images[1], v_min=self.min_apd, v_max=self.max_apd)
        self.apd_cam3.update_colormap(self.apd_images[2], v_min=self.min_apd, v_max=self.max_apd)
        self.apd_cam4.update_colormap(self.apd_images[3], v_min=self.min_apd, v_max=self.max_apd)

    def change_max_ttp_colormap(self):
        self.max_ttp = float(self.select_ttp_cm_max_le.text())

        self.ttp_cam1.update_colormap(self.ttp_images[0], v_min=self.min_ttp, v_max=self.max_ttp)
        self.ttp_cam2.update_colormap(self.ttp_images[1], v_min=self.min_ttp, v_max=self.max_ttp)
        self.ttp_cam3.update_colormap(self.ttp_images[2], v_min=self.min_ttp, v_max=self.max_ttp)
        self.ttp_cam4.update_colormap(self.ttp_images[3], v_min=self.min_ttp, v_max=self.max_ttp)

    def change_min_ttp_colormap(self):
        self.min_ttp = float(self.select_ttp_cm_min_le.text())

        self.ttp_cam1.update_colormap(self.ttp_images[0], v_min=self.min_ttp, v_max=self.max_ttp)
        self.ttp_cam2.update_colormap(self.ttp_images[1], v_min=self.min_ttp, v_max=self.max_ttp)
        self.ttp_cam3.update_colormap(self.ttp_images[2], v_min=self.min_ttp, v_max=self.max_ttp)
        self.ttp_cam4.update_colormap(self.ttp_images[3], v_min=self.min_ttp, v_max=self.max_ttp)

    def change_max_mean_act_colormap(self):
        self.max_mean_activation = float(self.select_mean_act_cm_max_le.text())

        self.activation_mean_cam1.update_colormap(self.mean_activation_stack[0], self.frame_rate, v_min=self.min_mean_activation, v_max=self.max_mean_activation, show_contours=True, step=self.step)
        self.activation_mean_cam2.update_colormap(self.mean_activation_stack[1], self.frame_rate, v_min=self.min_mean_activation, v_max=self.max_mean_activation, show_contours=True, step=self.step)
        self.activation_mean_cam3.update_colormap(self.mean_activation_stack[2], self.frame_rate, v_min=self.min_mean_activation, v_max=self.max_mean_activation, show_contours=True, step=self.step)
        self.activation_mean_cam4.update_colormap(self.mean_activation_stack[3], self.frame_rate, v_min=self.min_mean_activation, v_max=self.max_mean_activation, show_contours=True, step=self.step)

    def change_min_mean_act_colormap(self):
        self.min_mean_activation = float(self.select_mean_act_cm_min_le.text())

        self.activation_mean_cam1.update_colormap(self.mean_activation_stack[0], self.frame_rate, v_min=self.min_mean_activation, v_max=self.max_mean_activation, show_contours=True, step=self.step)
        self.activation_mean_cam2.update_colormap(self.mean_activation_stack[1], self.frame_rate, v_min=self.min_mean_activation, v_max=self.max_mean_activation, show_contours=True, step=self.step)
        self.activation_mean_cam3.update_colormap(self.mean_activation_stack[2], self.frame_rate, v_min=self.min_mean_activation, v_max=self.max_mean_activation, show_contours=True, step=self.step)
        self.activation_mean_cam4.update_colormap(self.mean_activation_stack[3], self.frame_rate, v_min=self.min_mean_activation, v_max=self.max_mean_activation, show_contours=True, step=self.step)

    def change_step_mean_act_colormap(self):
        self.step = float(self.select_mean_act_cm_step_le.text())

        self.activation_mean_cam1.update_colormap(self.mean_activation_stack[0], self.frame_rate, v_min=self.min_mean_activation, v_max=self.max_mean_activation, show_contours=True, step=self.step)
        self.activation_mean_cam2.update_colormap(self.mean_activation_stack[1], self.frame_rate, v_min=self.min_mean_activation, v_max=self.max_mean_activation, show_contours=True, step=self.step)
        self.activation_mean_cam3.update_colormap(self.mean_activation_stack[2], self.frame_rate, v_min=self.min_mean_activation, v_max=self.max_mean_activation, show_contours=True, step=self.step)
        self.activation_mean_cam4.update_colormap(self.mean_activation_stack[3], self.frame_rate, v_min=self.min_mean_activation, v_max=self.max_mean_activation, show_contours=True, step=self.step)
