"""2D-to-3D map source mapping, projection preview, and export.

Methods retain their original bodies for regression-equivalent behavior.
"""
from panoramic.gui_dependencies import (
    PreparedProjector,
    QDialog,
    QMessageBox,
    QTimer,
    cv2,
    json,
    np,
    prepare_legacy_mapping,
    resolve_activation_maps,
    stackp,
    tridrec,
)

class ProjectionController:
    """2D-to-3D map source mapping, projection preview, and export."""

    def _projection_mode(self):
        return 'calibrated' if self.cam_rig is not None else 'legacy'

    def _projection_sources(self):
        """Return copies of finished 2D maps in the projection pixel grid.

        Legacy LOFT is built from a 192-pixel silhouette even when the 2D
        physiological stacks were binned to 96 pixels. Only these temporary
        COPIES are resized (nearest-neighbour); source maps remain untouched.
        The calibrated path keeps its calibrated image coordinates.
        """
        sources = {}
        target_hw = None
        if self.cam_rig is None and self.legacy_reconstruction_masks is not None:
            target_hw = tuple(np.asarray(self.legacy_reconstruction_masks[0]).shape)

        def projection_copies(images):
            result = []
            for index, image in enumerate(images):
                arr = np.asarray(image).copy()
                if target_hw is not None:
                    was_resized = arr.shape != target_hw
                    if was_resized:
                        arr = cv2.resize(arr.astype(np.float32, copy=False),
                                         (target_hw[1], target_hw[0]),
                                         interpolation=cv2.INTER_NEAREST)
                    # The native 192px silhouette receives an additional
                    # registration relative to the original binned 2D stack.
                    # Apply it ONLY to an ephemeral copy of the projected map.
                    # Unobserved border pixels must remain NaN, especially
                    # because zero is valid for activation time.
                    if (self.s_bin_factor != 1 and
                            self._legacy_projection_translations is not None):
                        dx, dy = self._legacy_projection_translations[index]
                        transform = np.float32([[1, 0, dx], [0, 1, dy]])
                        arr = cv2.warpAffine(
                            arr.astype(np.float32, copy=False), transform,
                            (target_hw[1], target_hw[0]),
                            flags=cv2.INTER_NEAREST,
                            borderMode=cv2.BORDER_CONSTANT,
                            borderValue=float('nan'))
                result.append(arr)
            return result
        for key, attr, title, invalid_zero in (
                ('apa','apa_images','APA',True),
                ('apd','apd_images',f'APD{self.apd_percentage*100:g}',True),
                ('ttp','ttp_images','TTP',True),
                ('mean_activation','mean_activation_stack','Mean activation',False)):
            images = getattr(self, attr, None)
            if images is None or len(images)!=4:
                continue
            if all(np.asarray(m).ndim==2 for m in images):
                sources[key] = (title, projection_copies(images), invalid_zero)
        beat = self.beat_to_show_combobox.currentText()
        if beat and getattr(self, 'activation_images', None) is not None:
            try:
                images = resolve_activation_maps(self.activation_images, int(beat), self.start)
                if len(images)==4:
                    sources['pixelwise'] = (f'Pixel activation · frame {beat}',
                                            projection_copies(images),False)
            except (KeyError,ValueError,IndexError,TypeError):
                pass
        # CV is deliberately not included: it has a reduced image sampling grid,
        # and its independently validated projection path is still future work.
        return sources

    def _projection_map_styles(self):
        """Current *rendered* per-tab limits and color palettes for 3D and export.

        The source map arrays are never modified. Activation values are stored
        as frames, but displayed in milliseconds in the 2D widgets.
        """
        from panoramic.ui.map_display_style import style_from_widget
        factor = 1000.0 / float(self.frame_rate) if self.frame_rate else 1.0
        specs = {
            'apa': ('apa_cam1', 1.0, 'APA'),
            'apd': ('apd_cam1', 1.0, 'APD'),
            'ttp': ('ttp_cam1', 1.0, 'TTP'),
            'pixelwise': ('activation_pixelwise_cam1', factor, 'ms'),
            'mean_activation': ('activation_mean_cam1', factor, 'ms'),
        }
        styles = {}
        for key, (widget_name, multiplier, units) in specs.items():
            widget = getattr(self, widget_name, None)
            if widget is not None:
                style = style_from_widget(widget, multiplier=multiplier,
                                          units=units)
                if style is not None:
                    styles[key] = style
        return styles

    def _projection_base_mapping(self):
        mode=self._projection_mode()
        mesh=getattr(self, 'geometry_mesh', None)
        if mesh is None:
            raise ValueError('Generate a 3D reconstruction before opening Projection Preview.')
        masks=(self.reconstruction_masks if mode=='calibrated'
               else self.legacy_reconstruction_masks)
        if masks is None or len(masks)!=4:
            raise ValueError('Four camera masks are not available.')
        signature=(id(mesh),mode,tuple(id(x) for x in masks),
                   id(getattr(self,'el_param',None)))
        cached=self._projection_cache
        if cached is not None and cached[0]==signature:
            return mesh,cached[1]
        if mode=='calibrated':
            active=self.cam_rig.at_shapes([np.asarray(m).shape for m in masks])
            base=tridrec.calrec.vertex_camera_mapping(mesh,active,masks,
                                                        min_incidence_cos=0.0)
        else:
            ellipses=getattr(self,'el_param',None)
            if ellipses is None:
                raise ValueError('The legacy ellipse parameters are unavailable.')
            base=prepare_legacy_mapping(mesh,ellipses,masks)
        self._projection_cache=(signature,base)
        return mesh,base

    def open_projection_preview(self, automatic=False):
        """Preview a SINGLE example map; Accept commits ONE parameter pair for ALL maps.

        automatic=True is invoked from the ready_mesh_signal, which can arrive
        before CreateMeshThread.run() has returned. The mesh and parameters have
        already been received on the GUI thread at that point.
        """
        if (self.calibrated_projection_thread.isRunning() or
                self.trid_3d_maps_thread.isRunning() or
                (not automatic and self.create_mesh_thread.isRunning())):
            QMessageBox.warning(self, 'Projection busy',
                                'Wait until 3D reconstruction/mapping finishes.')
            return False
        sources = self._projection_sources()
        if not sources:
            QMessageBox.warning(self, 'Maps unavailable',
                                'Compute the four 2D camera maps before opening Projection Preview.')
            return False
        try:
            mesh, base = self._projection_base_mapping()
            from panoramic.ui.projection_preview_dialog import ProjectionPreviewDialog
            mode = self._projection_mode()
            selection = {1: 'apa', 2: 'apd', 3: 'ttp', 4: 'pixelwise',
                         5: 'mean_activation'}.get(self.map_value, 'apa')
            dlg = ProjectionPreviewDialog(
                mesh, base, sources, mode, self._projection_settings[mode],
                parent=self, initial_map=selection,
                map_styles=self._projection_map_styles(),
                camera_offsets=getattr(self, '_projection_camera_offsets', None))
            self._projection_dialog = dlg
            accepted = (dlg.exec() == QDialog.DialogCode.Accepted and
                        dlg.result_params is not None)
            if accepted:
                was_ready = bool(self._projection_ready_for_export)
                from panoramic.reconstruction.projection_fusion import normalized_camera_offsets
                previous = self._projection_settings[mode]
                previous_offsets = normalized_camera_offsets(
                    getattr(self, '_projection_camera_offsets', None))
                current = dlg.result_params
                current_offsets = normalized_camera_offsets(dlg.result_offsets)
                offsets_changed = current_offsets != previous_offsets
                changed = current != previous or offsets_changed
                self._projection_settings[mode] = current
                self._projection_camera_offsets = current_offsets
                self._projection_user_accepted = True
                # A manual adjustment made after a run must not silently leave
                # old signal-derived APA/APD/TTP/activation values attached.
                if changed:
                    self._projection_ready_for_export = False
                active_offsets = [f'CAM{i+1}: {a:+.0f}°/{b:+.0f}°'
                                  for i, (a, b) in enumerate(current_offsets)
                                  if a or b]
                offset_summary = ', '.join(active_offsets) or 'no camera corrections'
                self.projection_preview_btn.setToolTip(
                    f'{mode}: angle={current[0]:.0f}°, fade={current[1]:.0f}°; '
                    f'{offset_summary}')
                self.statusBar().showMessage(
                    f'3D projection angle={current[0]:.0f}°, fade={current[1]:.0f}°; '
                    f'{offset_summary}', 8000)
                # Update previously completed 3D maps after manual edits.
                if not automatic and was_ready and changed:
                    QTimer.singleShot(0, self._reproject_with_confirmed_parameters)
            return bool(accepted)
        except Exception as exc:
            QMessageBox.critical(self, '3D Projection Preview', str(exc))
            return False
        finally:
            self._projection_dialog = None

    def _reproject_with_confirmed_parameters(self):
        """Refresh completed 3D maps when manual preview weights change."""
        if not self._projection_user_accepted or self.geometry_mesh is None:
            return
        if self.cam_rig is not None:
            self._project_calibrated_mesh()
            return
        if getattr(self, 'el_param', None) is None:
            return
        self._skip_next_projection_preview = True
        try:
            self.proceed_with_reconstruction(
                self.geometry_mesh.copy(deep=True), self.el_param)
        finally:
            self._skip_next_projection_preview = False

    def _preview_before_3d_mapping(self):
        """Blocking accept gate between geometry and any 3D mapping operation.

        Cancel or window-close leaves the mesh available but does NOT start the
        map calculation and does not overwrite an earlier accepted setting.
        """
        sources = self._projection_sources()
        required = {'apa', 'apd', 'ttp', 'mean_activation'}
        missing = sorted(required - set(sources))
        if self.map_value == 4 and 'pixelwise' not in sources:
            missing.append('pixelwise (selected beat)')
        if missing:
            self._pending_projection_after_2d = True
            self.statusBar().showMessage(
                '3D geometry ready. Complete 2D maps with Shift+Enter; '
                'Projection Preview will then open automatically.', 12000)
            return False
        self._pending_projection_after_2d = False
        self._projection_ready_for_export = False
        if not self.open_projection_preview(automatic=True):
            self.statusBar().showMessage(
                '3D mapping cancelled. Geometry retained; no maps were recalculated.',
                8000)
            return False
        return True

    def _attach_all_2d_projected_maps(self):
        """Attach every available scalar 2D map with identical accepted weights.

        Existing signal-derived arrays are not modified. The '_2d' suffix makes
        the scientific origin explicit, regardless of projection method selected.
        """
        if self.mesh is None or self.geometry_mesh is None:
            raise ValueError('No completed 3D mesh')
        mesh, base = self._projection_base_mapping()
        if (self.mesh.n_points != mesh.n_points or
                not np.allclose(self.mesh.points, mesh.points, rtol=0, atol=1e-10)):
            raise ValueError('The latest projected mesh no longer matches the geometry')
        sources = self._projection_sources()
        mode = self._projection_mode()
        angle, fade = self._projection_settings[mode]
        projector = PreparedProjector(
            mesh, base, mode, metadata=getattr(self, 'calibrated_mesh_metadata', None))
        offsets = getattr(self, '_projection_camera_offsets', None)
        names = {'apa':'apa_2d', 'apd':'apd_2d', 'ttp':'ttp_2d',
                 'mean_activation':'activation_mean_2d',
                 'pixelwise':'activation_pixelwise_2d'}
        for key, (_, images, invalid_zero) in sources.items():
            if key not in names:
                continue
            self.mesh.point_data[names[key]] = projector.project(
                images, angle, fade, zero_is_invalid=invalid_zero,
                camera_offsets=offsets)

    def _finish_3d_maps(self):
        """On the GUI thread, after 3D signal-derived map calculation finishes."""
        try:
            self._attach_all_2d_projected_maps()
            self._projection_ready_for_export = True
        except Exception as exc:
            self._projection_ready_for_export = False
            QMessageBox.critical(self, '3D map projection',
                                 f'Cannot attach the global 2D maps: {exc}')
            return
        self.statusBar().showMessage(
            "3D maps ready. Use Save Mesh or global Save All to export.", 8000)

    def _save_all_maps_3d_mesh(self, folder, sources):
        """Export ONE VTK containing every available projected physiological map.

        Values are recomputed from unchanged 2D maps with the SAME accepted
        angle/fade used by the 3D process. Optional 3D-signal-derived values are
        retained in separately named arrays to avoid mixing data provenance.
        """
        if not self._projection_user_accepted or not self._projection_ready_for_export:
            return None
        required = {'apa', 'apd', 'ttp', 'mean_activation'}
        missing = required - set(sources)
        if missing:
            raise ValueError('Missing 2D map sources: '+', '.join(sorted(missing)))
        mesh, base = self._projection_base_mapping()
        mode = self._projection_mode()
        angle, fade = self._projection_settings[mode]
        projector = PreparedProjector(
            mesh, base, mode, metadata=getattr(self, 'calibrated_mesh_metadata', None))
        from panoramic.reconstruction.projection_fusion import normalized_camera_offsets
        offsets = normalized_camera_offsets(
            getattr(self, '_projection_camera_offsets', None))
        out = mesh.copy(deep=True)
        out.clear_data()
        field_names = {'apa':'apa', 'apd':'apd', 'ttp':'ttp',
                       'mean_activation':'activation_mean',
                       'pixelwise':'activation_pixelwise'}
        coverage = {}
        for key, name in field_names.items():
            if key not in sources:
                continue
            _, images, zero_invalid = sources[key]
            values = projector.project(images, angle, fade,
                                       zero_is_invalid=zero_invalid,
                                       camera_offsets=offsets)
            out.point_data[name] = values
            coverage[name] = int(np.count_nonzero(np.isfinite(values)))
        # Keep the traditional 'activation' name as a compatibility alias.
        activation_key = ('activation_pixelwise' if self.map_value == 4
                          and 'activation_pixelwise' in out.point_data
                          else 'activation_mean')
        out.point_data['activation'] = np.asarray(
            out.point_data[activation_key]).copy()
        # Signal-processing projection computes features ON the blended 3D
        # signals: these are not the same method as projecting precomputed 2D maps.
        if (self._calibrated_projection_mode == 'signals' if mode == 'calibrated'
                else self.projection_method_combo.currentIndex() == 0):
            current = getattr(self, 'mesh', None)
            if (current is not None and current.n_points == mesh.n_points and
                    np.allclose(current.points, mesh.points, rtol=0, atol=1e-10)):
                for name in ('apa', 'apd', 'ttp', 'activation'):
                    if name in current.point_data:
                        arr = np.asarray(current.point_data[name])
                        if arr.ndim == 1 and len(arr) == mesh.n_points:
                            out.point_data[f'{name}_signal3d'] = arr.copy()
        # VTK is exported in mm in both geometric modes; do not alter original.
        scale = (1000.0 if mode == 'calibrated'
                 else float(self.legacy_mm_per_pixel_spin.value()))
        out.points = np.asarray(out.points, dtype=float)*scale
        destination = folder/'3D_all_maps_projected_mm.vtk'
        # Save display colors separately from the unmodified numeric scalars.
        # VTK does not automatically preserve a Matplotlib colorbar range.
        from panoramic.ui.map_display_style import add_rgb_arrays
        styles = self._projection_map_styles() if hasattr(self, '_projection_map_styles') else {}
        from panoramic.ui.map_display_style import PROJECTED_STYLE_ARRAYS
        array_mapping = dict(PROJECTED_STYLE_ARRAYS)
        array_mapping['activation'] = (
            'pixelwise' if activation_key == 'activation_pixelwise'
            else 'mean_activation')
        colored_arrays = add_rgb_arrays(out, styles, array_mapping=array_mapping)
        out.save(str(destination))
        metadata = {
            'geometry_mode': mode, 'projection_mode': (
                self._calibrated_projection_mode if mode == 'calibrated'
                else ('maps2d' if self.projection_method_combo.currentIndex() == 1
                      else 'signals')),
            'geometry_coordinate_units': 'm' if mode == 'calibrated' else 'image pixels',
            'mesh_export_units': 'mm', 'coordinate_multiplier_to_mm': scale,
            'max_incidence_angle_deg': angle, 'lateral_fade_width_deg': fade,
            'camera_surface_offsets_deg': {
                f'CAM{i+1}': {'horizontal': float(pair[0]),
                             'vertical': float(pair[1])}
                for i, pair in enumerate(offsets)},
            'camera_offset_method': ('inverse mesh-surface resampling on visible triangles; '
                                     'barycentric source pixel coordinates and '
                                     'validity-aware bilinear 2D map sampling; '
                                     'no geometry or camera-calibration changes'),
            'camera_offset_validation': ('Exploratory approximate surface registration, '
                                         'not physical camera translation or visibility '
                                         'recalibration; verify anatomical landmarks, '
                                         'coverage and map continuity.'),
            'signal3d_manual_offsets_applied': (mode == 'calibrated' or
                                               not any(a or b for a,b in offsets)),
            'signal3d_offset_note': ('For legacy 3D signal processing, optional '
                                     '*_signal3d arrays keep the historical '
                                     'camera mapping. Projected 2D main arrays '
                                     'and *_2d arrays use these manual offsets.'),
            'angle_weighting': 'smoothstep taper; normalized four-camera weighted mean',
            'same_parameters_applied_to_all_maps': True,
            'arrays': coverage,
            'display_styles': styles,
            'display_rgb_arrays': colored_arrays,
            'display_note': ('Select a *_rgb array for fixed on-screen RGB colors. '
                             'Scalar arrays are unchanged; JSON stores colorbar ranges.'),
            'activation_alias': activation_key,
            'activation_pixelwise_frame': (
                self.beat_to_show_combobox.currentText()
                if 'pixelwise' in sources else None),
            'apd_percent': float(self.apd_percentage)*100.0,
            'CV_3D_included': False,
            'notes': ('Main arrays are 2D maps projected onto the mesh using '
                      'the accepted manual camera-surface adjustments. '
                      'Optional *_signal3d arrays are derived from signals '
                      'averaged on the mesh before feature extraction. '
                      'Unobserved vertices are NaN. Source 2D maps are unchanged.')}
        with (folder/'3D_all_maps_projection_settings.json').open(
                'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
        return destination

    def _resume_pending_3d_projection(self):
        """Continue the user's prior 3D request after 2D extraction finishes.

        Never run this when acquisition changed, 2D arrays are missing or a
        second geometry/3D mapping worker is still busy. A rejected preview
        leaves the geometry intact, for a later manual projection.
        """
        if not self._pending_projection_after_2d:
            return
        if self.geometry_mesh is None or self._projection_mode() not in ('legacy', 'calibrated'):
            self._pending_projection_after_2d = False
            return
        if (self.create_mesh_thread.isRunning() or
                self.calibrated_projection_thread.isRunning() or
                self.trid_3d_maps_thread.isRunning()):
            return
        required = {'apa', 'apd', 'ttp', 'mean_activation'}
        sources = self._projection_sources()
        if not required.issubset(sources):
            return  # Extraction failed/incomplete; leave the pending request.
        self._pending_projection_after_2d = False
        self.statusBar().showMessage(
            '2D maps ready: opening preview for the existing 3D geometry.', 6000)
        QTimer.singleShot(0, lambda: self.check_tridimensional_reconstruction(
            self.map_value or 1))

    def _ensure_legacy_projection_stacks(self):
        """Lazy construction of 192px legacy mapping signals from 2D data.

        This is intentionally NOT done during geometry-only reconstruction.
        The original 2D processed stacks and masks are never replaced.
        """
        if self.processed_data is None:
            raise ValueError('Process the four camera signals before 3D mapping.')
        if self.legacy_reconstruction_masks is None:
            raise ValueError('Legacy geometry masks have not been generated.')
        signature = id(self.processed_data)
        if (self._legacy_resized_data_source_id == signature and
                self.resized_data is not None):
            return
        if self.s_bin_factor != 1:
            if self._legacy_projection_translations is None:
                raise ValueError('Missing the 192-pixel alignment translations.')
            h, w = np.asarray(self.legacy_reconstruction_masks[0]).shape
            result = []
            for stack, trans in zip(self.processed_data,
                                    self._legacy_projection_translations):
                frames = np.asarray([cv2.resize(frame, (w,h),
                                           interpolation=cv2.INTER_NEAREST)
                                     for frame in stack], dtype=np.float32)
                result.append(stackp.translate_stack(frames, trans))
            self.resized_data = result
        else:
            self.resized_data = self.processed_data
        for i, (stack, mask) in enumerate(zip(self.resized_data,
                                               self.legacy_reconstruction_masks), start=1):
            if np.asarray(stack).shape[1:] != np.asarray(mask).shape:
                self.resized_data = None
                raise ValueError(f'CAM{i}: 3D stack/mask pixel dimensions disagree.')
        self._legacy_resized_data_source_id = signature
