"""Mesh building and mapping (legacy and calibrated backends).

Methods retain their original bodies for regression-equivalent behavior.
"""
from panoramic.gui_dependencies import (
    QMessageBox,
    QTimer,
    align_masks_apex,
    create_masks,
    defaultdict,
    np,
    prepare_legacy_mapping,
    scalar_map,
    to_historical_legacy_keys,
    tridftn,
    tridrec,
    tune_mapping,
)

class ReconstructionController:
    """Mesh building and mapping (legacy and calibrated backends)."""

    def _project_calibrated_mesh(self):
        if (self.calibrated_projection_thread.isRunning() or
                self.trid_3d_maps_thread.isRunning()):
            QMessageBox.warning(self, 'Busy', 'A 3D projection is already running.')
            return
        if self.geometry_mesh is None:
            QMessageBox.warning(self, 'Mesh unavailable', 'Generate the calibrated mesh first.')
            return
        mode_idx = self.projection_method_combo.currentIndex()
        has_processed_signals = (
            self.processed_data is not None and self.h_threshold_value is not None
        )
        has_maps = all(getattr(self, field, None) is not None for field in (
            'ttp_images', 'apa_images', 'apd_images', 'mean_activation_stack'
        ))
        if mode_idx == 1:
            has_maps = has_maps and self.processed_data is not None
            if getattr(self, 'map_value', None) == 4:
                has_maps = has_maps and bool(self.beat_to_show_combobox.currentText())

        # No physiological analysis is required for geometry generation.
        if ((mode_idx == 0 and not has_processed_signals) or
                (mode_idx == 1 and not has_maps)):
            self._calibrated_projection_mode = 'geometry_only'
            self._pending_projection_after_2d = True
            self.statusBar().showMessage(
                'Calibrated geometry kept in memory. Compute 2D maps with '
                'Shift+Enter to resume Projection Preview.', 12000)
            return
        # The geometry may be reused for another temporal interval, but the
        # recorded signals must ALWAYS be read from the latest processed data.
        self.resized_data = self.processed_data
        mode_idx = self.projection_method_combo.currentIndex()
        self._calibrated_projection_mode = 'signals' if mode_idx == 0 else 'maps2d'
        if self._calibrated_projection_mode == 'maps2d':
            if not all(getattr(self, field, None) is not None for field in (
                    'ttp_images', 'apa_images', 'apd_images', 'mean_activation_stack')):
                QMessageBox.warning(self, 'Missing 2D maps',
                    'Compute APA, APD, TTP and activation maps for all cameras first.')
                return
            if self.map_value == 4:
                beat_text = self.beat_to_show_combobox.currentText()
                if not beat_text:
                    QMessageBox.warning(self, 'Missing activation event',
                        'Select a 2D activation beat before projecting.')
                    return
                self._selected_beat_frame = int(beat_text)
            else:
                self._selected_beat_frame = None
        self.calibrated_projection_thread.start()

    def complete_calibrated_projection(self, mode, mesh, dictionaries, frames_count):
        self.mesh = mesh
        self.dicts = dictionaries
        if self.cam_rig is not None:
            self.calibrated_visibility_report = (
                tridrec.calrec.visibility_diagnostics(mesh, dictionaries, attach=False))
            report = self.calibrated_visibility_report
            print('[Camera coverage] observed vertices: '
                  f"{report['fraction_observed']:.1%}; "
                  f"seen by >=2 cameras: {report['multi_camera_vertices']}/"
                  f"{report['vertex_count']}")
        self.already_generated = True
        if mode == 'signals':
            self.frames_number = frames_count
            # Preserve the original signal-processing algorithms on the 3D vertices.
            self.mesh = tridftn.median_filter_3d(self.mesh, ignore_nan=True)
            self.trid_3d_maps_thread.start()
        else:
            # Pixelwise/mean 2D maps were already extracted; do not recompute
            # nonlinear features after weighted averaging of camera signals.
            try:
                self._attach_all_2d_projected_maps()
                self._projection_ready_for_export = True
            except Exception as exc:
                self._projection_ready_for_export = False
                QMessageBox.critical(self, '3D maps projection', str(exc))
                return
            self.statusBar().showMessage(
                "3D maps ready. Use Save Mesh or global Save All to export.", 8000)

    def _start_global_3d_reconstruction(self, *_):
        """Route the shared button to the unchanged original reconstruction."""
        self.check_tridimensional_reconstruction(
            int(self.trid_rec_target_combo.currentData()))

    def check_tridimensional_reconstruction(self, value):
        if (self.create_mesh_thread.isRunning() or
                self.calibrated_projection_thread.isRunning() or
                self.trid_3d_maps_thread.isRunning()):
            QMessageBox.warning(self, 'Reconstruction busy',
                                'A reconstruction or 3D map computation is already running.')
            return
        self.map_value = value
        self._projection_ready_for_export = False
        requested = self._requested_reconstruction_mode
        if requested == 8:
            if self.cam_rig is None:
                QMessageBox.warning(self, '8-view calibration required',
                    'Load the calibrated .camset before selecting eight views.')
                return
            if (self.geometry_mesh is not None and
                    self._built_reconstruction_mode == 8):
                if self._preview_before_3d_mapping():
                    self._project_calibrated_mesh()
                return
            config = self.select_rotated_acquisition()
            if config is None:
                return  # Cancel must not destroy the previously generated mesh.
            self._rotated_reconstruction = config
            self.tridimensional_reconstruction()
            return
        # Unchanged four-view geometry; never re-use an eight-view mesh here.
        if (self.cam_rig is not None and self.geometry_mesh is not None and
                self._built_reconstruction_mode == 4):
            if self._preview_before_3d_mapping():
                self._project_calibrated_mesh()
        elif self.cam_rig is None and self.already_generated:
            if (self.geometry_mesh is not None and self.el_param is not None and
                    self.legacy_mesh_method_combo.currentData() == getattr(self,'_built_legacy_mesh_mode',None)):
                self.proceed_with_reconstruction(self.geometry_mesh.copy(deep=True),self.el_param)
            else:
                self.already_generated=False
                self.tridimensional_reconstruction()
        else:
            self.tridimensional_reconstruction()

    def tridimensional_reconstruction(self):
        if self.cam_rig is not None:
            if not self._calibration_data_valid:
                QMessageBox.warning(self, 'Reload required',
                    'Reload TIFF files after selecting the calibration.')
                return
            if self.raw_data is None or self.masks is None:
                QMessageBox.warning(self, 'No geometry input',
                    'Load the original TIFF images and finish mask processing.')
                return
            # The unprocessed, registered frames suffice for geometry and
            # for the existing calibrated review (even without signal maps).
            self.resized_data = (
                self.processed_data if self.processed_data is not None
                else self.raw_data
            )
            self.reconstruction_masks = [
                (np.asarray(mask)>0).astype(np.uint8) * 255 for mask in self.masks
            ]
            # Snapshot mode/input before worker start: UI changes cannot switch
            # reconstruction mode halfway through the calculation.
            self.create_mesh_thread.reconstruction_mode = self._requested_reconstruction_mode
            self.create_mesh_thread.rotated_config = (
                dict(self._rotated_reconstruction) if self._rotated_reconstruction else None)
            self.create_mesh_thread.start()
            return
        # Snapshot the legacy meshing method in the GUI thread.
        self.create_mesh_thread.legacy_mesh_mode = self.legacy_mesh_method_combo.currentData()
        if self.masks is None or self.raw_data is None:
            QMessageBox.warning(self,'No geometry input',
                                'Load the four TIFF images and process their masks first.')
            return
        # IMPORTANT: self.masks remains at the original 2D analysis resolution.
        # Only the 3D mesher uses these separate, unbinned/native-size masks.
        if self.s_bin_factor != 1:
            mask1, mask3, translation1 = create_masks(self.data[0][0], self.data[2][0])
            mask2, mask4, translation2 = create_masks(self.data[1][0], self.data[3][0])
            masks = [mask1, mask2, mask3, mask4]
            translations = [translation1, translation2, [0, 0], [0, 0]]
            ret, m1, m2, m3, m4, translations, y0 = align_masks_apex(
                masks, translations, 1)
            if ret < 0:
                QMessageBox.warning(self, 'Mask alignment',
                    'The CAM3/CAM4 silhouettes differ in height by more than 10%.')
                return
            self.legacy_reconstruction_masks = [m1, m2, m3, m4]
            self.legacy_reconstruction_y0 = y0
            self._legacy_projection_translations = (
                np.asarray(translations, dtype=float)
                - np.asarray(self.translations, dtype=float)*self.s_bin_factor)
        else:
            self.legacy_reconstruction_masks = [
                (np.asarray(m)>0).astype(np.uint8)*255 for m in self.masks]
            self.legacy_reconstruction_y0 = self.y0
            self._legacy_projection_translations = np.zeros((4,2), dtype=float)
        self._legacy_resized_data_source_id = None
        self.resized_data = None
        print('Creo la mesh')
        self.create_mesh_thread.start()

        """# ===================== PROVA ===================== #TODO: rimuovere questa parte e usare quella sopra una volta sistemata
             resized_data = []
             for stack in self.processed_data:
                 resized_stack = []
                 for index, frame in enumerate(stack):
                     resized_frame = cv2.resize(frame, (192, 192), interpolation=cv2.INTER_NEAREST)
                     resized_stack.append(resized_frame)

                 resized_stack = np.array(resized_stack)
                 resized_data.append(resized_stack)

             mask1, mask3, translation1 = create_masks(self.data[0][0], self.data[2][0], self.oversampling_factor)
             mask2, mask4, translation2 = create_masks(self.data[1][0], self.data[3][0], self.oversampling_factor)
             masks = [mask1, mask2, mask3, mask4]
             translations = [translation1, translation2, [0, 0], [0, 0]]

             ret, mask1_aligned, mask2_aligned, mask3_aligned, mask4_aligned, translations, y0 = align_masks_apex(masks,
                                                                                                                  translations,
                                                                                                                  1)

             self.masks_oversampled = [mask1_aligned, mask2_aligned, mask3_aligned, mask4_aligned]
             self.masks = [cv2.resize(mask_oversampled, (192, 192), interpolation=cv2.INTER_NEAREST) for mask_oversampled in
                       self.masks_oversampled]
             self.y0 = y0

             transl = np.array(translations) - np.array(self.translations) * self.s_bin_factor // self.oversampling_factor
             self.resized_data = []
             for idx, stack in enumerate(resized_data):
                 stack_transl = stackp.translate_stack(stack, transl[idx])
                 self.resized_data.append(stack_transl)

         else: #qui c'è un problema evidente perche se metto bin factor 1 non ho oversampling della mesh
             self.resized_data = self.processed_data
             self.masks_oversampled = [self.masks[0] * 255, self.masks[1] * 255, self.masks[2] * 255, self.masks[3] * 255]
             self.masks = [cv2.resize(mask_oversampled, (192, 192), interpolation=cv2.INTER_NEAREST) for mask_oversampled in self.masks_oversampled]"""

    def proceed_with_reconstruction(self, mesh, el_param):
        if mesh is None:
            QMessageBox.critical(self, 'Calibrated reconstruction error',
                (el_param or {}).get('error', 'Unknown reconstruction error'))
            return
        if self.cam_rig is not None:
            self.geometry_mesh = mesh.copy(deep=True)
            self._projection_cache = None
            self.calibrated_mesh_metadata = el_param
            # Hold both four/eight-view results with their original calibration
            # frame. Do not register either reconstruction or alter signals.
            self._built_reconstruction_mode = int(el_param.get('silhouette_count', 4))
            self._eight_view_extras = (self.create_mesh_thread.rotated_preview
                                       if self._built_reconstruction_mode == 8 else None)
            self.dicts = None
            self.calibrated_visibility_report = None
            self._validation_meshes[self._built_reconstruction_mode] = (
                self.geometry_mesh.copy(deep=True))
            if self._preview_before_3d_mapping():
                self._project_calibrated_mesh()
            # Let the existing Save Mesh dialog finish before offering QC.
            QTimer.singleShot(0, self._offer_mesh_validation)
            return
        self.mesh = mesh
        self.geometry_mesh = mesh.copy(deep=True)
        self._built_reconstruction_mode = 4
        self._built_legacy_mesh_mode = getattr(self.create_mesh_thread, 'legacy_mesh_mode','loft_very_strong')
        self.el_param = el_param
        self._projection_cache = None
        # The validation viewer expects metre-valued in-memory geometry.
        # Keep the native image-pixel geometry for all nominal-camera mapping.
        scaled_for_validation=mesh.copy(deep=True)
        scaled_for_validation.points=np.asarray(mesh.points,dtype=float)*(
            self.legacy_mm_per_pixel_spin.value()/1000.0)
        self._validation_meshes[4]=scaled_for_validation
        self.already_generated=True
        if self.processed_data is None or self.h_threshold_value is None:
            self._pending_projection_after_2d = True
            self.statusBar().showMessage(
                'Legacy LOFT geometry kept in memory. Run Shift+Enter; '
                'Projection Preview will open when the 2D maps are ready.', 12000)
            return
        # Already-accepted manual preview reuses this geometry, without a second dialog.
        if not self._skip_next_projection_preview:
            if not self._preview_before_3d_mapping():
                return
        if self.projection_method_combo.currentIndex()==1:
            sources=self._projection_sources()
            if all(k in sources for k in ('apa','apd','ttp','mean_activation')):
                # Scalar 2D maps have already been projected to the 3D pixel
                # grid; there is no reason to upscale the full time-series.
                # Save Mesh may still export the original 2D processed stacks.
                self.resized_data = self.processed_data
                base=prepare_legacy_mapping(
                    self.geometry_mesh,self.el_param,self.legacy_reconstruction_masks)
                angle,fade=self._projection_settings['legacy']
                tuned=tune_mapping(base,max_angle_deg=angle,fade_deg=fade,mode='legacy')
                for key in ('apa','apd','ttp','mean_activation'):
                    _,images,invalid_zero=sources[key]
                    name='activation' if key=='mean_activation' else key
                    self.mesh.point_data[name]=scalar_map(
                        self.geometry_mesh,images,tuned,zero_is_invalid=invalid_zero)
                if 'pixelwise' in sources:
                    _,images,_=sources['pixelwise']
                    self.mesh.point_data['activation']=scalar_map(
                        self.geometry_mesh,images,tuned,zero_is_invalid=False)
                self.dicts=to_historical_legacy_keys(self.geometry_mesh,tuned)
                try:
                    self._attach_all_2d_projected_maps()
                    self._projection_ready_for_export = True
                except Exception as exc:
                    self._projection_ready_for_export = False
                    QMessageBox.critical(self, '3D maps projection', str(exc))
                    return
                self.statusBar().showMessage(
                    "3D maps ready. Use Save Mesh or global Save All to export.", 8000)
                return
            QMessageBox.warning(self,'2D maps unavailable',
                 'Compute all four camera APA/APD/TTP/mean activation maps first.')
            return

        self._ensure_legacy_projection_stacks()
        vert_3d = list(self.mesh.points)
        self.rounded_vertices = [(x, y, round(z)) for x, y, z in vert_3d]  # arrotonda all'intero più vicino la terza coordinata di vertices e sostituiscila

        z_groups = defaultdict(list)  # Creiamo un dizionario per raggruppare i punti per valore di z
        for x, y, z in self.rounded_vertices:  # Raggruppiamo i punti
            z_groups[z].append((x, y, z))
        sorted_z_values = sorted(z_groups.keys())  # Convertiamo il dizionario in una lista ordinata per z crescente e Ordiniamo i valori unici di z
        sorted_groups = [z_groups[z] for z in sorted_z_values]

        self.pixel_intensities_tot = []
        for idx, data in enumerate(self.resized_data):
            masked_data = tridrec.processing_4plane(
                data, self.legacy_reconstruction_masks[idx], self.s_bin_factor)
            pixel_intensities, self.frames_number = tridrec.create_pixel_value_dict(masked_data)
            self.pixel_intensities_tot.append(pixel_intensities)

        # In uncalibrated 3D SIGNAL processing, accepting the preview at
        # 85 deg / fade 0 MUST NOT change the historical vertex->pixel mapping.
        # This intentionally applies to both original and LOFT geometries.
        # Explicit non-default angle/fade selects the adjustable mapping.
        angle, fade = self._projection_settings['legacy']
        use_historical_weights = (float(angle) == 85.0 and float(fade) == 0.0)
        if use_historical_weights:
            dict_cam_1, dict_cam_2, dict_cam_3, dict_cam_4 = tridrec.points_to_pixels(
                sorted_z_values, sorted_groups, self.el_param, 192)
            self.dicts = [dict_cam_1, dict_cam_2, dict_cam_3, dict_cam_4]
        else:
            base = prepare_legacy_mapping(
                self.geometry_mesh, self.el_param, self.legacy_reconstruction_masks)
            tuned = tune_mapping(base, max_angle_deg=angle,
                                 fade_deg=fade, mode='legacy')
            self.dicts = to_historical_legacy_keys(self.geometry_mesh, tuned)

        # ===================== filtri 3d ===================== #
        fluorescence_values, _ = tridftn.mesh_with_values(self.mesh, self.dicts, self.pixel_intensities_tot, self.frames_number)

        self.mesh.point_data['values'] = fluorescence_values
        self.mesh = tridftn.median_filter_3d(self.mesh)

        # ======================= VIDEO ======================= #
        """video_path = os.path.join('/Users/vale/Desktop/video_frames')
        os.makedirs(video_path, exist_ok=True)
        fluorescence_values_rounded = [[round(v, 2) for v in sublist] for sublist in self.mesh.point_data['values']]
        mesh_video = mesh.copy()
        del mesh_video.point_data['values']
        tridftn.ap_video(fluorescence_values_rounded, mesh_video, self.frames_number, video_path)"""

        # ======================= mappe ======================= #
        self.trid_3d_maps_thread.start()



