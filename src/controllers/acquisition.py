"""Acquisition loading, ROI interaction, preprocessing and video control.

Methods retain their original bodies for regression-equivalent behavior.
"""
from panoramic.gui_dependencies import (
    Path,
    QFileDialog,
    QInputDialog,
    QMessageBox,
    QPointF,
    QRectF,
    choncator,
    delb,
    expdataman,
    guiftn,
    np,
    pg,
    re,
    stackp,
    tiff,
)

class AcquisitionController:
    """Acquisition loading, ROI interaction, preprocessing and video control."""

    def toggle_drawing(self, enabled):
        self.drawing_enabled = enabled
        self.view_cam1.set_mouse_enabled(enabled)
        self.view_cam2.set_mouse_enabled(enabled)
        self.view_cam3.set_mouse_enabled(enabled)
        self.view_cam4.set_mouse_enabled(enabled)

        if not enabled:
            self.start_pos_im1 = self.start_pos_im2 = self.start_pos_im3 = self.start_pos_im4 = None

    def generate_auto_roi(self):
        if self.raw_data is None or len(self.raw_data) != 4:
            QMessageBox.warning(self, 'Images not ready',
                'Load CAM1–CAM4 and wait for mask/signal preprocessing '
                'to finish before selecting an ROI.')
            return
        try:
            size = int(self.auto_roi_size_input.text())
            if size <= 0:
                raise ValueError
        except ValueError:
            QMessageBox.warning(self, "Invalid Input", "Please enter a valid positive integer for ROI size.")
            return

        roi_size = (size, size)

        # Posizioni iniziali del RectSelector
        positions = [(30, 30), (30, 30), (30, 30), (30, 30)]

        if self.current_roi_im1:
            self.view_cam1.remove_item(self.current_roi_im1)
        if self.current_roi_im2:
            self.view_cam2.remove_item(self.current_roi_im2)
        if self.current_roi_im3:
            self.view_cam3.remove_item(self.current_roi_im3)
        if self.current_roi_im4:
            self.view_cam4.remove_item(self.current_roi_im4)

        self.current_roi_im1 = guiftn.RectSelector(pos=positions[0], size=roi_size)
        self.current_roi_im2 = guiftn.RectSelector(pos=positions[1], size=roi_size)
        self.current_roi_im3 = guiftn.RectSelector(pos=positions[2], size=roi_size)
        self.current_roi_im4 = guiftn.RectSelector(pos=positions[3], size=roi_size)

        self.current_roi_im1.sigRegionChanged.connect(self.define_roi_im1)
        self.current_roi_im2.sigRegionChanged.connect(self.define_roi_im2)
        self.current_roi_im3.sigRegionChanged.connect(self.define_roi_im3)
        self.current_roi_im4.sigRegionChanged.connect(self.define_roi_im4)

        for roi in [self.current_roi_im1, self.current_roi_im2, self.current_roi_im3, self.current_roi_im4]:
            roi.setAcceptedMouseButtons(pg.QtCore.Qt.MouseButton.LeftButton)

        self.view_cam1.add_item(self.current_roi_im1)
        self.view_cam2.add_item(self.current_roi_im2)
        self.view_cam3.add_item(self.current_roi_im3)
        self.view_cam4.add_item(self.current_roi_im4)

        self.define_roi_im1()
        self.define_roi_im2()
        self.define_roi_im3()
        self.define_roi_im4()

    def apply_roi_cam1_to_all(self):
        if not self.current_roi_im1:
            QMessageBox.warning(self, "No ROI", "Please select a ROI in CAM 1 before applying to others.")
            return

        # Ottieni posizione e dimensione dalla ROI di CAM1
        pos = self.current_roi_im1.pos()
        size = self.current_roi_im1.size()

        if self.current_roi_im2:
            self.view_cam2.remove_item(self.current_roi_im2)
        if self.current_roi_im3:
            self.view_cam3.remove_item(self.current_roi_im3)
        if self.current_roi_im4:
            self.view_cam4.remove_item(self.current_roi_im4)

        self.current_roi_im2 = guiftn.RectSelector(pos=pos, size=size)
        self.current_roi_im3 = guiftn.RectSelector(pos=pos, size=size)
        self.current_roi_im4 = guiftn.RectSelector(pos=pos, size=size)
        for roi in [self.current_roi_im2, self.current_roi_im3, self.current_roi_im4]:
            roi.setAcceptedMouseButtons(pg.QtCore.Qt.MouseButton.LeftButton)
        self.current_roi_im2.sigRegionChanged.connect(self.define_roi_im2)
        self.current_roi_im3.sigRegionChanged.connect(self.define_roi_im3)
        self.current_roi_im4.sigRegionChanged.connect(self.define_roi_im4)

        self.view_cam2.add_item(self.current_roi_im2)
        self.view_cam3.add_item(self.current_roi_im3)
        self.view_cam4.add_item(self.current_roi_im4)

        self.define_roi_im2()
        self.define_roi_im3()
        self.define_roi_im4()

    def mouse_clicked_im1(self, event):
        if not self.drawing_enabled:
            return

        mouse_point = self.view_cam1.map_scene_to_view(event.scenePos())

        if self.start_pos_im1 is None:
            self.start_pos_im1 = mouse_point
        else:
            end_pos = mouse_point
            x0, y0 = self.start_pos_im1.x(), self.start_pos_im1.y()
            x1, y1 = end_pos.x(), end_pos.y()

            # Se c'è una ROI precedente, rimuovila ora
            if self.current_roi_im1:
                self.view_cam1.remove_item(self.current_roi_im1)

            # Crea e mostra la nuova ROI
            rect = QRectF(QPointF(min(x0, x1), min(y0, y1)),
                          QPointF(max(x0, x1), max(y0, y1)))
            self.current_roi_im1 = guiftn.RectSelector(pos=(rect.x(), rect.y()), size=(rect.width(), rect.height()))
            self.view_cam1.add_item(self.current_roi_im1)

            self.start_pos_im1 = None
            #self.select_area_btn.setChecked(False)
            self.define_roi_im1()

    def mouse_moved_im1(self, pos):
        if not self.drawing_enabled or self.start_pos_im1 is None:
            return

        mouse_point = self.view_cam1.map_scene_to_view(pos)
        x0, y0 = self.start_pos_im1.x(), self.start_pos_im1.y()
        x1, y1 = mouse_point.x(), mouse_point.y()
        rect = QRectF(QPointF(min(x0, x1), min(y0, y1)), QPointF(max(x0, x1), max(y0, y1)))

        if self.current_roi_im1:
            self.view_cam1.remove_item(self.current_roi_im1)
        self.current_roi_im1 = guiftn.RectSelector(pos=(rect.x(), rect.y()), size=(rect.width(), rect.height()))
        self.view_cam1.add_item(self.current_roi_im1)

    def mouse_clicked_im2(self, event):
        if not self.drawing_enabled:
            return

        mouse_point = self.view_cam2.map_scene_to_view(event.scenePos())

        if self.start_pos_im2 is None:
            self.start_pos_im2 = mouse_point
        else:
            end_pos = mouse_point
            x0, y0 = self.start_pos_im2.x(), self.start_pos_im2.y()
            x1, y1 = end_pos.x(), end_pos.y()

            # Se c'è una ROI precedente, rimuovila ora
            if self.current_roi_im2:
                self.view_cam2.remove_item(self.current_roi_im2)

            # Crea e mostra la nuova ROI
            rect = QRectF(QPointF(min(x0, x1), min(y0, y1)),
                          QPointF(max(x0, x1), max(y0, y1)))
            self.current_roi_im2 = guiftn.RectSelector(pos=(rect.x(), rect.y()), size=(rect.width(), rect.height()))
            self.view_cam2.add_item(self.current_roi_im2)

            self.start_pos_im2 = None
            #self.select_area_btn.setChecked(False)
            self.define_roi_im2()

    def mouse_moved_im2(self, pos):
        if not self.drawing_enabled or self.start_pos_im2 is None:
            return

        mouse_point = self.view_cam2.map_scene_to_view(pos)
        x0, y0 = self.start_pos_im2.x(), self.start_pos_im2.y()
        x1, y1 = mouse_point.x(), mouse_point.y()
        rect = QRectF(QPointF(min(x0, x1), min(y0, y1)), QPointF(max(x0, x1), max(y0, y1)))

        if self.current_roi_im2:
            self.view_cam2.remove_item(self.current_roi_im2)
        self.current_roi_im2 = guiftn.RectSelector(pos=(rect.x(), rect.y()), size=(rect.width(), rect.height()))
        self.view_cam2.add_item(self.current_roi_im2)

    def mouse_clicked_im3(self, event):
        if not self.drawing_enabled:
            return

        mouse_point = self.view_cam3.map_scene_to_view(event.scenePos())

        if self.start_pos_im3 is None:
            self.start_pos_im3 = mouse_point
        else:
            end_pos = mouse_point
            x0, y0 = self.start_pos_im3.x(), self.start_pos_im3.y()
            x1, y1 = end_pos.x(), end_pos.y()

            # Se c'è una ROI precedente, rimuovila ora
            if self.current_roi_im3:
                self.view_cam3.remove_item(self.current_roi_im3)

            # Crea e mostra la nuova ROI
            rect = QRectF(QPointF(min(x0, x1), min(y0, y1)),
                          QPointF(max(x0, x1), max(y0, y1)))
            self.current_roi_im3 = guiftn.RectSelector(pos=(rect.x(), rect.y()), size=(rect.width(), rect.height()))
            self.view_cam3.add_item(self.current_roi_im3)

            self.start_pos_im3 = None
            #self.select_area_btn.setChecked(False)
            self.define_roi_im3()

    def mouse_moved_im3(self, pos):
        if not self.drawing_enabled or self.start_pos_im3 is None:
            return

        mouse_point = self.view_cam3.map_scene_to_view(pos)
        x0, y0 = self.start_pos_im3.x(), self.start_pos_im3.y()
        x1, y1 = mouse_point.x(), mouse_point.y()
        rect = QRectF(QPointF(min(x0, x1), min(y0, y1)), QPointF(max(x0, x1), max(y0, y1)))

        if self.current_roi_im3:
            self.view_cam3.remove_item(self.current_roi_im3)
        self.current_roi_im3 = guiftn.RectSelector(pos=(rect.x(), rect.y()), size=(rect.width(), rect.height()))
        self.view_cam3.add_item(self.current_roi_im3)

    def mouse_clicked_im4(self, event):
        if not self.drawing_enabled:
            return

        mouse_point = self.view_cam4.map_scene_to_view(event.scenePos())

        if self.start_pos_im4 is None:
            self.start_pos_im4 = mouse_point
        else:
            end_pos = mouse_point
            x0, y0 = self.start_pos_im4.x(), self.start_pos_im4.y()
            x1, y1 = end_pos.x(), end_pos.y()

            # Se c'è una ROI precedente, rimuovila ora
            if self.current_roi_im4:
                self.view_cam4.remove_item(self.current_roi_im4)

            # Crea e mostra la nuova ROI
            rect = QRectF(QPointF(min(x0, x1), min(y0, y1)),
                          QPointF(max(x0, x1), max(y0, y1)))
            self.current_roi_im4 = guiftn.RectSelector(pos=(rect.x(), rect.y()), size=(rect.width(), rect.height()))
            self.view_cam4.add_item(self.current_roi_im4)

            self.start_pos_im4 = None
            #self.select_area_btn.setChecked(False)
            self.define_roi_im4()

    def mouse_moved_im4(self, pos):
        if not self.drawing_enabled or self.start_pos_im4 is None:
            return

        mouse_point = self.view_cam4.map_scene_to_view(pos)
        x0, y0 = self.start_pos_im4.x(), self.start_pos_im4.y()
        x1, y1 = mouse_point.x(), mouse_point.y()
        rect = QRectF(QPointF(min(x0, x1), min(y0, y1)), QPointF(max(x0, x1), max(y0, y1)))

        if self.current_roi_im4:
            self.view_cam4.remove_item(self.current_roi_im4)
        self.current_roi_im4 = guiftn.RectSelector(pos=(rect.x(), rect.y()), size=(rect.width(), rect.height()))
        self.view_cam4.add_item(self.current_roi_im4)

    def define_roi_im1(self):
        if self.raw_data is None or len(self.raw_data) != 4:
            return  # Ignore pending Qt ROI signals before preprocessing finishes.
        self.roi_used_x_im1 = self.current_roi_im1
        self.plot_rawsignal_im1.clear()
        self.plot_proc_signals_im1.clear()
        self.right1 = False
        x_roi, y_roi, w_roi, h_roi = stackp.compute_roi_coords(self.current_roi_im1.pos(), self.current_roi_im1.size())

        self.rawsignal_im1 = stackp.roi_intensities(self.raw_data[0], center=False, roi_coords=(x_roi, y_roi), roi_size=(w_roi, h_roi))
        self.rawsignal_im1 = 1 - np.array(self.rawsignal_im1)
        self.plot_rawsignal_im1.plot_signal(signal=self.rawsignal_im1, width=self.plot_width)

    def define_roi_im2(self):
        if self.raw_data is None or len(self.raw_data) != 4:
            return  # Ignore pending Qt ROI signals before preprocessing finishes.
        self.roi_used_x_im2 = self.current_roi_im2
        self.plot_rawsignal_im2.clear()
        self.plot_proc_signals_im2.clear()
        self.right2 = False
        x_roi, y_roi, w_roi, h_roi = stackp.compute_roi_coords(self.current_roi_im2.pos(), self.current_roi_im2.size())

        self.rawsignal_im2 = stackp.roi_intensities(self.raw_data[1], center=False, roi_coords=(x_roi, y_roi), roi_size=(w_roi, h_roi))
        self.rawsignal_im2 = 1 - np.array(self.rawsignal_im2)
        self.plot_rawsignal_im2.plot_signal(signal=self.rawsignal_im2, width=self.plot_width)

    def define_roi_im3(self):
        if self.raw_data is None or len(self.raw_data) != 4:
            return  # Ignore pending Qt ROI signals before preprocessing finishes.
        self.roi_used_x_im3 = self.current_roi_im3
        self.plot_rawsignal_im3.clear()
        self.plot_proc_signals_im3.clear()
        self.right3 = False
        x_roi, y_roi, w_roi, h_roi = stackp.compute_roi_coords(self.current_roi_im3.pos(), self.current_roi_im3.size())

        self.rawsignal_im3 = stackp.roi_intensities(self.raw_data[2], center=False, roi_coords=(x_roi, y_roi), roi_size=(w_roi, h_roi))
        self.rawsignal_im3 = 1 - np.array(self.rawsignal_im3)
        self.plot_rawsignal_im3.plot_signal(signal=self.rawsignal_im3, width=self.plot_width)

    def define_roi_im4(self):
        if self.raw_data is None or len(self.raw_data) != 4:
            return  # Ignore pending Qt ROI signals before preprocessing finishes.
        self.roi_used_x_im4 = self.current_roi_im4
        self.plot_rawsignal_im4.clear()
        self.plot_proc_signals_im4.clear()
        self.right4 = False
        x_roi, y_roi, w_roi, h_roi = stackp.compute_roi_coords(self.current_roi_im4.pos(), self.current_roi_im4.size())

        self.rawsignal_im4 = stackp.roi_intensities(self.raw_data[3], center=False, roi_coords=(x_roi, y_roi), roi_size=(w_roi, h_roi))
        self.rawsignal_im4 = 1 - np.array(self.rawsignal_im4)
        self.plot_rawsignal_im4.plot_signal(signal=self.rawsignal_im4, width=self.plot_width)

    def extract_signal_region_im1(self, stack):
        self.processed_data_im1 = stack
        self.plot_proc_signals_im1.clear()
        x_roi, y_roi, w_roi, h_roi = stackp.compute_roi_coords(self.roi_used_x_im1.pos(), self.roi_used_x_im1.size())

        self.proc_signal_im1 = stackp.roi_intensities(self.processed_data_im1, center=False, roi_coords=(x_roi, y_roi),
                                                      roi_size=(w_roi, h_roi))
        self.proc_signal_im1 = 1 - np.array(self.proc_signal_im1)
        self.plot_proc_signals_im1.plot_signal(signal=self.proc_signal_im1, width=self.plot_width)
        self.activation_ref_signal = stackp.roi_intensities(self.processed_data_im1, center=False, roi_coords=(x_roi, y_roi), roi_size=(1, 1))
        self.activation_ref_signal = 1 - np.array(self.activation_ref_signal)
        self.right1 = True

    def extract_signal_region_im2(self, stack):
        self.processed_data_im2 = stack
        self.plot_proc_signals_im2.clear()
        x_roi, y_roi, w_roi, h_roi = stackp.compute_roi_coords(self.roi_used_x_im2.pos(), self.roi_used_x_im2.size())

        self.proc_signal_im2 = stackp.roi_intensities(self.processed_data_im2, center=False, roi_coords=(x_roi, y_roi),
                                                      roi_size=(w_roi, h_roi))
        self.proc_signal_im2 = 1 - np.array(self.proc_signal_im2)
        self.plot_proc_signals_im2.plot_signal(signal=self.proc_signal_im2, width=self.plot_width)
        self.right2 = True

    def extract_signal_region_im3(self, stack):
        self.processed_data_im3 = stack
        self.plot_proc_signals_im3.clear()
        x_roi, y_roi, w_roi, h_roi = stackp.compute_roi_coords(self.roi_used_x_im3.pos(), self.roi_used_x_im3.size())

        self.proc_signal_im3 = stackp.roi_intensities(self.processed_data_im3, center=False, roi_coords=(x_roi, y_roi),
                                                      roi_size=(w_roi, h_roi))
        self.proc_signal_im3 = 1 - np.array(self.proc_signal_im3)
        self.plot_proc_signals_im3.plot_signal(signal=self.proc_signal_im3, width=self.plot_width)
        self.right3 = True

    def extract_signal_region_im4(self, stack):
        self.processed_data_im4 = stack
        self.plot_proc_signals_im4.clear()
        x_roi, y_roi, w_roi, h_roi = stackp.compute_roi_coords(self.roi_used_x_im4.pos(), self.roi_used_x_im4.size())

        self.proc_signal_im4 = stackp.roi_intensities(self.processed_data_im4, center=False, roi_coords=(x_roi, y_roi),
                                                      roi_size=(w_roi, h_roi))
        self.proc_signal_im4 = 1 - np.array(self.proc_signal_im4)
        self.plot_proc_signals_im4.plot_signal(signal=self.proc_signal_im4, width=self.plot_width)
        self.right4 = True

    def update_label_imm1(self):
        current_frame = int(self.video_view_imm1.currentIndex)
        self.frame_idx_imm1.setText(str(current_frame))

    def update_label_imm2(self):
        current_frame = int(self.video_view_imm2.currentIndex)
        self.frame_idx_imm2.setText(str(current_frame))

    def update_label_imm3(self):
        current_frame = int(self.video_view_imm3.currentIndex)
        self.frame_idx_imm3.setText(str(current_frame))

    def update_label_imm4(self):
        current_frame = int(self.video_view_imm4.currentIndex)
        self.frame_idx_imm4.setText(str(current_frame))

    def browse_file(self):
        if (self.extract_image_parameters_thread.isRunning() or
                self.apd_recompute_thread.isRunning()):
            QMessageBox.warning(self, 'Maps busy',
                                'A map calculation is in progress. Try again after it finishes.')
            return
        folder = QFileDialog.getExistingDirectory(
            self, 'Select a folder',
            'C:/Users/Panoramic/Desktop/Camera Repository')
        if not folder:
            return
        path = Path(folder)
        files = sorted(f for f in path.iterdir()
                       if f.is_file() and f.suffix.lower() in ('.tif', '.tiff')
                       and not f.name.startswith('._'))
        if len(files) != 4:
            QMessageBox.warning(
                self, 'TIFF input',
                f'Expected exactly four CAM1-CAM4 TIFF files; found {len(files)}.')
            return
        cameras = {}
        for file_path in files:
            match = re.search(r'CAM([1-4])(?=\D|$)', file_path.stem, re.IGNORECASE)
            if not match or int(match.group(1)) in cameras:
                QMessageBox.warning(
                    self, 'TIFF filenames',
                    'Each TIFF must identify a different camera: CAM1 to CAM4.')
                return
            cameras[int(match.group(1))] = str(file_path)
        if set(cameras) != {1, 2, 3, 4}:
            QMessageBox.warning(self, 'TIFF filenames', 'CAM1 to CAM4 are required.')
            return

        value, ok = QInputDialog.getInt(self, 'Input required',
                                        'Insert a value:', min=1, max=20000)
        if not ok:
            return
        if self.cam1 is not None or self.raw_data is not None:
            self.reset_gui_state()
        self.file_line_edit.setText(str(path))
        for i in range(1, 5):
            setattr(self, f'cam{i}', cameras[i])
        self.data_infos = None
        # Do not take the first alphabetically sorted TXT: the folder can
        # contain notes/calibration logs preceding Experiment Info.txt.
        try:
            experiment_txt = expdataman.find_experiment_info_file(path)
        except ValueError as exc:
            experiment_txt = None
            print('[Input] Experiment metadata selection is ambiguous:', exc,
                  flush=True)
            QMessageBox.warning(
                self, 'Experiment metadata ambiguous',
                f'{exc}\n\nStimulation frames will NOT be excluded '
                'from the analysis until valid metadata are selected.')
        if experiment_txt is not None:
            try:
                self.data_infos = expdataman.extract_infos_from_txt(
                    str(experiment_txt))
                phase_names = ('pre stimulation frames', 'stimulation frames',
                               'post stimulation frames')
                if not any(name in self.data_infos for name in phase_names):
                    raise ValueError('No recognizable Pre-Stimulation, '
                                     'Stimulation or Post-Stimulation phases')
                print(
                    '[Input] Temporal metadata: '
                    f'{experiment_txt.name} | '
                    f'pre={self.data_infos.get("pre stimulation frames", "-")} | '
                    f'stim={self.data_infos.get("stimulation frames", "-")} | '
                    f'post={self.data_infos.get("post stimulation frames", "-")} '
                    'frames', flush=True)
            except (OSError, UnicodeError, ValueError, TypeError, KeyError) as exc:
                self.data_infos = None
                print(f'[Input] Cannot use {experiment_txt.name}: {exc}',
                      flush=True)
                QMessageBox.warning(
                    self, 'Experiment metadata unreadable',
                    f'Cannot interpret {experiment_txt.name}: {exc}\n\n'
                    'Stimulation frames will NOT be excluded from the '
                    'analysis. Check the experiment log.')
        elif not any(p.suffix.casefold() == '.txt' for p in path.iterdir()
                     if p.is_file()):
            print('[Input] No TXT metadata; geometry remains available.',
                  flush=True)
        else:
            print('[Input] No usable Experiment Info TXT in selected folder; '
                  'stimulation frames cannot be excluded.', flush=True)
        self.s_bin_factor = value
        self.binning_value_label.setText(f'Binning: {value}')
        self.start_processing()

    def update_video_views(self, colored_data):
        for label in [self.frame_idx_imm1, self.frame_idx_imm2, self.frame_idx_imm3, self.frame_idx_imm4]:
            label.setText("0")

        self.video_view_imm1.update_self_stack(colored_data[0])
        self.video_view_imm2.update_self_stack(colored_data[1])
        self.video_view_imm3.update_self_stack(colored_data[2])
        self.video_view_imm4.update_self_stack(colored_data[3])

        for i, video_view in enumerate([self.video_view_imm1, self.video_view_imm2, self.video_view_imm3, self.video_view_imm4]):
            frames_to_show = []
            for stack in colored_data:
                stack_to_show = np.swapaxes(stack, 1, 2)
                frames_to_show.append(stack_to_show)
            video_view.set_image(frames_to_show[i])

    def play_videoviewer(self):
        self.timer_to_update_videoview.start(33)

    def stop_videoviewer(self):
        if not self.timer_to_update_videoview.isActive():
            return

        self.timer_to_update_videoview.stop()
        self.current_frame = 0
        for video_viewer in [self.video_view_imm1, self.video_view_imm2, self.video_view_imm3, self.video_view_imm4]:
            video_viewer.set_current_index(self.current_frame)

    def next_frame(self):
        for video_viewer in [self.video_view_imm1, self.video_view_imm2, self.video_view_imm3, self.video_view_imm4]:
            video_viewer.set_current_index(self.current_frame)
        self.current_frame += 1
        if self.current_frame >= self.total_frames:
            self.current_frame = 0

    def start_processing(self):
        self._close_apd_analysis()
        # Loading new images invalidates cached masks/geometry/temporal analysis.
        self._projection_cache = None
        self._projection_user_accepted = False
        self._projection_ready_for_export = False
        self.mesh = None
        self.el_param = None
        self._built_legacy_mesh_mode = None
        self.legacy_reconstruction_masks = None
        self.legacy_reconstruction_y0 = None
        self._legacy_projection_translations = None
        self._legacy_resized_data_source_id = None
        self._pending_projection_after_2d = False
        self.geometry_mesh = None
        self._built_reconstruction_mode = None
        self._clear_validation_geometry()
        self._eight_view_extras = None
        self._rotated_reconstruction = None
        self.reconstruction_masks = None
        self.calibrated_mesh_metadata = None
        self.calibrated_visibility_report = None
        self.dicts = None
        self.already_generated = False
        self.processed_data = None
        self.h_threshold_value = None
        self._calibration_data_valid = False
        self._clear_all_map_results()
        if self.cam_rig is not None:
            self.cam_rig.clear_processing_translations()
        self.activation_ref_signal = None
        self.data = []
        try:
            for path in (self.cam1, self.cam2, self.cam3, self.cam4):
                frame_stack = np.asarray(tiff.imread(path))
                if frame_stack.ndim == 2:
                    frame_stack = frame_stack[np.newaxis, :, :]
                if frame_stack.ndim != 3 or frame_stack.shape[0] == 0:
                    raise ValueError(f'{path}: expected a grayscale TIFF stack')
                # Legacy Otsu masks expect 16-bit intensities.
                if frame_stack.dtype == np.uint8:
                    frame_stack = frame_stack.astype(np.uint16) * 257
                self.data.append(frame_stack)
            if self.cam_rig is not None:
                self.cam_rig.validate_acquisition(self.data)
        except Exception as exc:
            QMessageBox.critical(self, 'TIFF / calibration error', str(exc))
            self.data = []
            self._mask_import_override = None
            return

        n_frames = len(self.data[0])
        self.frame_phase = np.zeros(n_frames, dtype=np.int8)
        self.is_opt_stim = False
        if self.data_infos is not None and n_frames >= 5:
            try:
                (self.data_infos, self.frame_phase, is_pre_stim,
                 self.is_opt_stim) = expdataman.characterize_data(
                    self.data[0], self.data_infos)
                if not is_pre_stim:
                    print('[Input] No pre-stimulation frames.', flush=True)
            except (ValueError, TypeError, KeyError, IndexError) as exc:
                print('[Input] No usable temporal metadata:', exc, flush=True)
                self.data_infos = None
                self.frame_phase = np.zeros(n_frames, dtype=np.int8)
                self.is_opt_stim = False

        self.stack_process_thread.start()

    def start_video_builder_thread(self):
        self.video_builder_thread.start()

    def update_imageview(self, ret, mask_data, raw_data, h_threshold_value, masks, y0, translations):
        if ret < 0:
            if ret == -2:
                QMessageBox.critical(self, 'Mask segmentation error', str(h_threshold_value))
            else:
                QMessageBox.warning(self, 'Check Masks',
                    str(h_threshold_value or 'Apex alignment failed.'))
            return

        self.masks = masks
        self.y0 = y0
        self.translations = translations
        if self.cam_rig is not None:
            # The original code translates each camera stack. Compensate these
            # image-plane translations in the active camera intrinsics before
            # any 3D reconstruction or map projection; never modify extrinsics.
            try:
                self.cam_rig.set_processing_translations(
                    translations, [stack.shape[1:] for stack in raw_data])
            except Exception as exc:
                QMessageBox.critical(self, 'Calibration / registration error', str(exc))
                return

        self.masks = mask_data
        self.raw_data = raw_data
        self._calibration_data_valid = self.cam_rig is not None
        if self.cam_rig is not None:
            refinement = getattr(self.cam_rig, 'mask_refinement_report', None)
            if isinstance(refinement, dict):
                warning = refinement.get('legacy_apex_alignment_warning')
                if warning:
                    self.calibration_status.setText(
                        'Calibrated masks ready; check reprojection. ' + warning)
        self.h_threshold_value = h_threshold_value
        self.total_frames = self.raw_data[0].shape[0]

        # Lo stack ha shape (frames, height, width) ma per plottarlo correttamente va convertito in shape (frames, width, height)
        frames_masked = []
        for stack in self.raw_data:
            stack_masked = np.swapaxes(stack, 1, 2)
            frames_masked.append(stack_masked)

        self.view_cam1.setImage(frames_masked[0])
        self.view_cam2.setImage(frames_masked[1])
        self.view_cam3.setImage(frames_masked[2])
        self.view_cam4.setImage(frames_masked[3])

        # A single TIFF image supports geometry, but not timeline playback.
        if self.total_frames > 1:
            self.start_video_builder_thread()

    def update_video_view_imm1(self):
        current_frame = int(self.frame_idx_imm1.text())
        self.video_view_imm1.set_current_index(current_frame)

    def update_video_view_imm2(self):
        current_frame = int(self.frame_idx_imm2.text())
        self.video_view_imm2.set_current_index(current_frame)

    def update_video_view_imm3(self):
        current_frame = int(self.frame_idx_imm3.text())
        self.video_view_imm3.set_current_index(current_frame)

    def update_video_view_imm4(self):
        current_frame = int(self.frame_idx_imm4.text())
        self.video_view_imm4.set_current_index(current_frame)

    def define_range(self, start, end):
        if (self.extract_image_parameters_thread.isRunning() or
                self.apd_recompute_thread.isRunning()):
            QMessageBox.warning(self, 'Maps busy',
                                'A map calculation is in progress. Try again after it finishes.')
            return
        # Never index an empty (or not-yet-ready) timeline.  Do this before
        # clearing existing analysis results; valid selections are unchanged.
        if (self.frame_phase is None or
                not (0 <= start < len(self.frame_phase))):
            QMessageBox.warning(
                self, 'Frame range unavailable',
                'The acquisition timeline is not ready, or the selected start '
                'frame is outside the acquired range. Reload the acquisition '
                'and select an existing frame.'
            )
            return
        self._close_apd_analysis()
        # Re-selecting the analysis interval invalidates all displayed results.
        self._clear_all_map_results()
        self.processed_data = None
        self.processed_counter = 0
        # Geometry/masks remain valid within the same experiment; however,
        # the previously projected signals/maps must not be reused.
        self.already_generated = False
        self.dicts = None
        self.calibrated_visibility_report = None
        self.start = start
        if self.frame_phase[self.start] == 0:
            self.phase = "pre stim"
        elif self.frame_phase[self.start] == 1:
            self.phase = "stim"
        else:
            self.phase = "post stim"

        self.selected_frames_im1 = self.raw_data[0][self.start:end, :, :]
        self.selected_frames_im2 = self.raw_data[1][self.start:end, :, :]
        self.selected_frames_im3 = self.raw_data[2][self.start:end, :, :]
        self.selected_frames_im4 = self.raw_data[3][self.start:end, :, :]

        if self.is_opt_stim:
            if self.data_infos["stimulation frames"] < 20:
                self.selected_frames_im1 = choncator(self.selected_frames_im1, self.frame_phase, self.start, end)
                self.selected_frames_im2 = choncator(self.selected_frames_im2, self.frame_phase, self.start, end)
                self.selected_frames_im3 = choncator(self.selected_frames_im3, self.frame_phase, self.start, end)
                self.selected_frames_im4 = choncator(self.selected_frames_im4, self.frame_phase, self.start, end)

        x_roi, y_roi, w_roi, h_roi = stackp.compute_roi_coords(self.roi_used_x_im1.pos(), self.roi_used_x_im1.size())
        signal_im1 = stackp.roi_intensities(self.selected_frames_im1, center=False, roi_coords=(x_roi, y_roi), roi_size=(w_roi, h_roi))
        signal_im1 = 1 - np.array(signal_im1)

        x_roi, y_roi, w_roi, h_roi = stackp.compute_roi_coords(self.roi_used_x_im2.pos(), self.roi_used_x_im2.size())
        signal_im2 = stackp.roi_intensities(self.selected_frames_im2, center=False, roi_coords=(x_roi, y_roi),
                                            roi_size=(w_roi, h_roi))
        signal_im2 = 1 - np.array(signal_im2)
        x_roi, y_roi, w_roi, h_roi = stackp.compute_roi_coords(self.roi_used_x_im3.pos(), self.roi_used_x_im3.size())
        signal_im3 = stackp.roi_intensities(self.selected_frames_im3, center=False, roi_coords=(x_roi, y_roi),
                                            roi_size=(w_roi, h_roi))
        signal_im3 = 1 - np.array(signal_im3)
        x_roi, y_roi, w_roi, h_roi = stackp.compute_roi_coords(self.roi_used_x_im4.pos(), self.roi_used_x_im4.size())
        signal_im4 = stackp.roi_intensities(self.selected_frames_im4, center=False, roi_coords=(x_roi, y_roi),
                                            roi_size=(w_roi, h_roi))
        signal_im4 = 1 - np.array(signal_im4)

        self.select_baseline_point_window_im1 = delb.SelectBaselinePointWindow(signal_im1, self.start, self.plot_width, 1)
        self.select_baseline_point_window_im2 = delb.SelectBaselinePointWindow(signal_im2, self.start, self.plot_width, 2)
        self.select_baseline_point_window_im3 = delb.SelectBaselinePointWindow(signal_im3, self.start, self.plot_width, 3)
        self.select_baseline_point_window_im4 = delb.SelectBaselinePointWindow(signal_im4, self.start, self.plot_width, 4)
        self.select_baseline_point_window_im1.points_selected_signal.connect(self.evaluate_to_continue)
        self.select_baseline_point_window_im2.points_selected_signal.connect(self.evaluate_to_continue)
        self.select_baseline_point_window_im3.points_selected_signal.connect(self.evaluate_to_continue)
        self.select_baseline_point_window_im4.points_selected_signal.connect(self.evaluate_to_continue)

        self.select_baseline_point_window_im1.show()

    def evaluate_to_continue(self, selected_points):
        self.processed_counter += 1
        self.selected_points[self.processed_counter] = selected_points

        if self.processed_counter == 1:
            self.select_baseline_point_window_im2.show()
        elif self.processed_counter == 2:
            self.select_baseline_point_window_im3.show()
        elif self.processed_counter == 3:
            self.select_baseline_point_window_im4.show()
        else:
            self.processed_counter = 0

            self.plot_rawsignal_im1.zoom_window.close()
            self.process_im1_thread.start()
            self.process_im2_thread.start()
            self.process_im3_thread.start()
            self.process_im4_thread.start()
