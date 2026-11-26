"""Main application window and GUI lifecycle.

Functional responsibilities are composed from controller mixins; signals,
slots and scientific method bodies are unchanged from the pre-refactor application.
"""
from panoramic.gui_dependencies import (
    DEFAULTS,
    LinearSegmentedColormap,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QKeyEvent,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QTabWidget,
    QTimer,
    QVBoxLayout,
    QWidget,
    Qt,
    delb,
    extimpar,
    guiftn,
    plt,
    stackp,
    tridrec,
    vidb,
)
from panoramic.ui.apd_percentage_input import APDPercentageSpinBox
from panoramic.ui.map_statistics import MapStatisticsPanel
from PyQt6.QtWidgets import QScrollArea
from panoramic.controllers.acquisition import AcquisitionController
from panoramic.controllers.mask_management import MaskManagementController
from panoramic.controllers.mapping import MappingController
from panoramic.controllers.calibration import CalibrationController
from panoramic.controllers.reconstruction import ReconstructionController
from panoramic.controllers.projection import ProjectionController
from panoramic.controllers.export import ExportController


class PanoramicMappingWindow(
    MaskManagementController, AcquisitionController, MappingController, CalibrationController,
    ReconstructionController, ProjectionController, ExportController, QMainWindow
):
    """Application state, interface layout, Qt signal wiring and reset."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("MappePanoramic")
        self.resize(1200, 800)

        self.cam1 = None
        self.cam2 = None
        self.cam3 = None
        self.cam4 = None
        self.data_infos = None
        self.frame_phase = None
        self.drawing_enabled = False
        self.start_pos_im1 = self.start_pos_im2 = self.start_pos_im3 = self.start_pos_im4 = None
        self.current_roi_im1 = self.current_roi_im2 = self.current_roi_im3 = self.current_roi_im4 = None
        self.roi_used_x_im1 = self.roi_used_x_im2 = self.roi_used_x_im3 = self.roi_used_x_im4 = None
        self.masks = None
        self._mask_import_override = None
        self.masks_oversampled = None
        self.raw_data = None
        self.processed_data = None
        self.selected_frame_phase = None
        self.h_threshold_value = None
        self.is_opt_stim = False
        self.s_bin_factor = None
        self.folder_path = None
        self.phase = None
        self.frame_rate = 996.3
        self.current_frame = 0
        self.apd_percentage = 0.9
        self.total_frames = 0
        self.fps = 70
        self.timer_to_update_videoview = QTimer()
        self.plot_width = 1.8
        self.rawsignal_im1 = self.rawsignal_im2 = self.rawsignal_im3 = self.rawsignal_im4 = None
        self.selected_frames_im1 = self.selected_frames_im2 = self.selected_frames_im3 = self.selected_frames_im4 = None
        self.proc_signal_im1 = self.proc_signal_im2 = self.proc_signal_im3 = self.proc_signal_im4 = None
        self.activation_ref_signal = None
        self.interest_signal_im1 = self.interest_signal_im2 = self.interest_signal_im3 = self.interest_signal_im4 = None
        self.optical_signal_infos_window = None
        self.threshold_values = None
        self.oversampling_factor = None
        self.right1 = False
        self.right2 = False
        self.right3 = False
        self.right4 = False
        self.already_generated = False
        self.processed_counter = 0
        self.selected_points = {}
        self.step = 1
        # Optional calibrated pipeline; None preserves the historical workflow.
        self.cam_rig = None
        self.geometry_mesh = None
        self._built_reconstruction_mode = None
        self._eight_view_extras = None
        self._rotated_reconstruction = None
        self.reconstruction_masks = None
        self.calibrated_mesh_metadata = None
        self._calibrated_projection_mode = 'signals'
        self._selected_beat_index = 0
        self._selected_beat_frame = None
        self.map_value = None
        self.calibrated_visibility_report = None
        self._calibration_data_valid = False
        self._requested_reconstruction_mode = 4
        # Validation UI is integrated, but imported lazily (VTK Qt bridge).
        # Keep both calibrated geometries in memory during this acquisition.
        self._validation_meshes = {}
        self.align_measure_buttons = []
        self._validation_dialog = None
        self.reconstruction_mode_combos = []
        self.cv_maps = None
        self.cv_camera_means = None
        self.cv_global_mean = None
        # Angles are stored separately for the calibrated and nominal geometry.
        self._projection_settings = dict(DEFAULTS)
        self._projection_camera_offsets = ((0., 0.),) * 4
        self._projection_user_accepted = False
        self._projection_cache = None
        self._projection_dialog = None
        # True only after the accepted parameters have actually been used by a 3D run.
        self._projection_ready_for_export = False
        self._skip_next_projection_preview = False
        # Geometry-only reconstructions are retained until Shift+Enter completes.
        self._pending_projection_after_2d = False
        # The legacy 3D projection uses 192x192 geometry masks, whereas the
        # 2D physiological analysis keeps its original (often 96x96) masks.
        self.legacy_reconstruction_masks = None
        self.legacy_reconstruction_y0 = None
        self._legacy_projection_translations = None
        self._legacy_resized_data_source_id = None

        colors = [
            (1.0, 0.0, 0.0),  # rosso
            (0.0, 1.0, 0.0),  # verde per intensità alta (255)
        ]

        self.colors_maps = [
            (0.78, 0.0, 0.0),
            (1.0, 1.0, 1.0) #mappa attivazione rosso bianco
        ]
        self.colormap = LinearSegmentedColormap.from_list("red_green", colors, N=256)
        #self.colormap_maps_act = plt.get_cmap("jet")
        self.colormap_maps = plt.get_cmap("jet")

        self.init_ui()

        self.define_threads()

        self.frame_idx_imm1.returnPressed.connect(self.update_video_view_imm1)
        self.frame_idx_imm2.returnPressed.connect(self.update_video_view_imm2)
        self.frame_idx_imm3.returnPressed.connect(self.update_video_view_imm3)
        self.frame_idx_imm4.returnPressed.connect(self.update_video_view_imm4)
        self.browse_btn.clicked.connect(self.browse_file)
        self.save_masks_btn.clicked.connect(self.save_masks)
        self.upload_masks_btn.clicked.connect(self.upload_masks)
        self.select_area_btn.toggled.connect(self.toggle_drawing)
        self.generate_auto_roi_btn.clicked.connect(self.generate_auto_roi)
        self.auto_roi_size_input.returnPressed.connect(self.generate_auto_roi)
        self.apply_same_roi_to_all_btn.clicked.connect(self.apply_roi_cam1_to_all)
        self.view_cam1.mouse_clicked_signal.connect(self.mouse_clicked_im1)
        self.view_cam1.mouse_moved_signal.connect(self.mouse_moved_im1)
        self.view_cam2.mouse_clicked_signal.connect(self.mouse_clicked_im2)
        self.view_cam2.mouse_moved_signal.connect(self.mouse_moved_im2)
        self.view_cam3.mouse_clicked_signal.connect(self.mouse_clicked_im3)
        self.view_cam3.mouse_moved_signal.connect(self.mouse_moved_im3)
        self.view_cam4.mouse_clicked_signal.connect(self.mouse_clicked_im4)
        self.view_cam4.mouse_moved_signal.connect(self.mouse_moved_im4)
        self.video_view_imm1.timeLine.sigPositionChanged.connect(self.update_label_imm1)
        self.video_view_imm2.timeLine.sigPositionChanged.connect(self.update_label_imm2)
        self.video_view_imm3.timeLine.sigPositionChanged.connect(self.update_label_imm3)
        self.video_view_imm4.timeLine.sigPositionChanged.connect(self.update_label_imm4)
        self.timer_to_update_videoview.timeout.connect(self.next_frame)
        self.play_videoviewer_btn.clicked.connect(self.play_videoviewer)
        self.stop_videoviewer_btn.clicked.connect(self.stop_videoviewer)
        self.plot_rawsignal_im1.range_selected_signal.connect(self.define_range)
        self.beat_to_show_combobox.currentIndexChanged.connect(lambda: self.compute_activation_maps(new_min=None, new_max=None))
        self.select_apa_cm_max_le.returnPressed.connect(self.change_max_apa_colormap)
        self.select_apd_cm_max_le.returnPressed.connect(self.change_max_apd_colormap)
        self.recompute_apd_btn.clicked.connect(self.recompute_apd_maps)
        self.select_ttp_cm_max_le.returnPressed.connect(self.change_max_ttp_colormap)
        self.select_act_cm_max_le.returnPressed.connect(lambda: self.compute_activation_maps(new_max=float(self.select_act_cm_max_le.text())))
        self.select_mean_act_cm_max_le.returnPressed.connect(self.change_max_mean_act_colormap)
        self.select_apa_cm_min_le.returnPressed.connect(self.change_min_apa_colormap)
        self.select_apd_cm_min_le.returnPressed.connect(self.change_min_apd_colormap)
        self.select_ttp_cm_min_le.returnPressed.connect(self.change_min_ttp_colormap)
        self.select_act_cm_min_le.returnPressed.connect(lambda: self.compute_activation_maps(new_min=float(self.select_act_cm_min_le.text())))
        self.select_mean_act_cm_min_le.returnPressed.connect(self.change_min_mean_act_colormap)
        self.select_mean_act_cm_step_le.returnPressed.connect(self.change_step_mean_act_colormap)
        # One front-end for the unchanged 3D backend.  The chosen primary map
        # retains the old map_value semantics (notably pixelwise activation).
        self.trid_rec_global_btn.clicked.connect(self._start_global_3d_reconstruction)
        self.apd_analysis_btn.clicked.connect(self.open_apd_analysis)
        for map_type, button in (
            ('apa', self.save_map_apa_btn),
            ('apd', self.save_map_apd_btn),
            ('ttp', self.save_map_ttp_btn),
            ('pixelwise', self.save_map_pixelwise_btn),
            ('mean_activation', self.save_map_mean_activation_btn),
            ('cv', self.save_map_cv_btn),
        ):
            button.clicked.connect(lambda checked=False, name=map_type: self.save_map(name))
        self.save_mesh_btn.clicked.connect(self.save_mesh)
        self.save_all_global_btn.clicked.connect(self.save_all_results)
        self.save_all_maps_global_btn.clicked.connect(self.save_all_maps_batch)
        self.projection_preview_btn.clicked.connect(self.open_projection_preview)
        # A changed 3D method invalidates the previously generated mesh maps.
        self.projection_method_combo.currentIndexChanged.connect(
            lambda: setattr(self, '_projection_ready_for_export', False))
        for mode_combo in self.reconstruction_mode_combos:
            mode_combo.currentIndexChanged.connect(self._reconstruction_mode_changed)
        self.load_camset_btn.clicked.connect(self.load_calibration_camset)
        self.load_rig_btn.clicked.connect(self.load_optional_rig_json)
        self.review_reprojection_btn.clicked.connect(self.view_calibrated_reprojection)
        for align_button in self.align_measure_buttons:
            align_button.clicked.connect(self.open_mesh_validation)
        # These controls do not overwrite the APD reconstruction button.
        self.recompute_cv_btn.clicked.connect(self.compute_conduction_velocity_maps)
        for field in (self.cv_native_pixel_mm_le, self.cv_sigma_le,
                      self.cv_step_le, self.cv_valid_max_le):
            field.returnPressed.connect(self.compute_conduction_velocity_maps)
        for field in (self.select_cv_cm_min_le, self.select_cv_cm_max_le):
            field.returnPressed.connect(self.refresh_cv_colormaps)

    def init_ui(self):
        # Scroll rather than clipping the 4-camera panels on smaller screens.
        # The complete layout stays accessible at any Windows display scale.
        self.central_widget = QWidget()
        self.central_layout = QHBoxLayout(self.central_widget)
        self.main_scroll_area = QScrollArea()
        self.main_scroll_area.setWidgetResizable(True)
        self.main_scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.main_scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setCentralWidget(self.main_scroll_area)

        left_side_layout = QVBoxLayout()
        # File Selector
        fs_layout = QHBoxLayout()

        le_layout = QFormLayout()
        self.file_line_edit = QLineEdit()
        le_layout.addRow("Select a file:", self.file_line_edit)

        self.browse_btn = QPushButton("Browse")

        self.binning_value_label = QLabel("Binning: NA")

        fs_layout.addLayout(le_layout)
        fs_layout.addWidget(self.browse_btn)
        fs_layout.addWidget(self.binning_value_label)

        calibration_gb = QGroupBox('Calibrated geometry (optional)')
        calibration_row = QHBoxLayout(calibration_gb)
        self.load_camset_btn = QPushButton('Load .camset')
        self.load_rig_btn = QPushButton('Check rig JSON')
        self.review_reprojection_btn = QPushButton('Review 4/8 views')
        self.calibration_status = QLabel('Legacy mode (no calibration loaded)')
        self.calibration_status.setWordWrap(True)
        calibration_row.addWidget(self.load_camset_btn)
        calibration_row.addWidget(self.load_rig_btn)
        calibration_row.addWidget(self.review_reprojection_btn)
        calibration_row.addWidget(self.calibration_status, stretch=1)

        projection_gb = QGroupBox('3D projection method')
        projection_column = QVBoxLayout(projection_gb)
        projection_row = QHBoxLayout()
        self.projection_method_combo = QComboBox()
        self.projection_method_combo.addItems([
            '3D signal processing (time series on mesh)',
            '2D map projection (previously computed maps)'
        ])
        projection_row.addWidget(self.projection_method_combo)
        self.projection_preview_btn = QPushButton('Projection Preview')
        self.projection_preview_btn.setToolTip('Angle / lateral fade on the latest 3D geometry using computed 2D maps.')
        projection_row.addWidget(self.projection_preview_btn)
        legacy_row = QHBoxLayout()
        legacy_row.addWidget(QLabel('Without calibration:'))
        self.legacy_mesh_method_combo = QComboBox()
        self.legacy_mesh_method_combo.addItem('No calibration: LOFT + Very-Strong smoothing', 'loft_very_strong')
        self.legacy_mesh_method_combo.addItem('No calibration: LOFT (unsmoothed)', 'loft_none')
        self.legacy_mesh_method_combo.addItem('No calibration: historical mesher', 'historical')
        legacy_row.addWidget(self.legacy_mesh_method_combo)
        self.legacy_mm_per_pixel_spin = QDoubleSpinBox()
        self.legacy_mm_per_pixel_spin.setDecimals(5)
        self.legacy_mm_per_pixel_spin.setRange(0.00001,10.0)
        self.legacy_mm_per_pixel_spin.setSingleStep(0.0005)
        self.legacy_mm_per_pixel_spin.setValue(0.0725)
        self.legacy_mm_per_pixel_spin.setToolTip('Nominal object-space mm/pixel for uncalibrated VTK exports and alignment. Not optimized to CAD.')
        self.legacy_mm_per_pixel_spin.setPrefix('mm/px: ')
        legacy_row.addWidget(self.legacy_mm_per_pixel_spin)
        projection_column.addLayout(projection_row)
        projection_column.addLayout(legacy_row)

        # ImageView Group
        image_view_layout = QHBoxLayout()

        image_view_size = (200, 200)
        self.view_cam1 = guiftn.CustomImageWidget(image_view_size)
        self.view_cam2 = guiftn.CustomImageWidget(image_view_size)
        self.view_cam3 = guiftn.CustomImageWidget(image_view_size)
        self.view_cam4 = guiftn.CustomImageWidget(image_view_size)

        for i, image_view in enumerate([self.view_cam1, self.view_cam2, self.view_cam3, self.view_cam4]):
            h_layout = QHBoxLayout()
            gb = QGroupBox(f"CAM {i + 1}")
            h_layout.setContentsMargins(10, 10, 10, 10)
            gb.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
            h_layout.addWidget(image_view, alignment=Qt.AlignmentFlag.AlignCenter)
            gb.setLayout(h_layout)
            image_view_layout.addWidget(gb)

        image_view_layout.addStretch(1)

        tab = QTabWidget()
        # Raw Signals
        tab_raw_signals = QWidget()
        tab_raw_signals_layout = QVBoxLayout(tab_raw_signals)
        self.plot_rawsignal_im1 = guiftn.CustomPlotWidget(height=150, cam_idx=1, processed=False)
        self.plot_rawsignal_im2 = guiftn.CustomPlotWidget(height=150, cam_idx=2, processed=False)
        self.plot_rawsignal_im3 = guiftn.CustomPlotWidget(height=150, cam_idx=3, processed=False)
        self.plot_rawsignal_im4 = guiftn.CustomPlotWidget(height=150, cam_idx=4, processed=False)

        for plot_widget in [self.plot_rawsignal_im1, self.plot_rawsignal_im2, self.plot_rawsignal_im3, self.plot_rawsignal_im4]:
            tab_raw_signals_layout.addWidget(plot_widget)

        # Processed Signals
        tab_proc_signals = QWidget()
        tab_proc_signals_layout = QVBoxLayout(tab_proc_signals)
        self.plot_proc_signals_im1 = guiftn.CustomPlotWidget(height=150, cam_idx=1, processed=True)
        self.plot_proc_signals_im2 = guiftn.CustomPlotWidget(height=150, cam_idx=2, processed=True)
        self.plot_proc_signals_im3 = guiftn.CustomPlotWidget(height=150, cam_idx=3, processed=True)
        self.plot_proc_signals_im4 = guiftn.CustomPlotWidget(height=150, cam_idx=4, processed=True)

        for plot_widget in [self.plot_proc_signals_im1, self.plot_proc_signals_im2, self.plot_proc_signals_im3, self.plot_proc_signals_im4]:
            tab_proc_signals_layout.addWidget(plot_widget)

        tab.addTab(tab_raw_signals, "Raw Signals")
        tab.addTab(tab_proc_signals, "Processed Signals")

        right_side_layout = QVBoxLayout()

        # Select ROI
        select_roi_gb = QGroupBox("Select ROI")
        # Never force a height smaller than the ROI label and its two button rows.
        select_roi_gb.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        select_roi_layout = QVBoxLayout(select_roi_gb)

        self.select_area_btn = QPushButton("Manual ROI")
        self.select_area_btn.setToolTip("Draw a rectangular ROI manually on the camera images.")
        self.select_area_btn.setCheckable(True)

        h_layout = QHBoxLayout()
        self.auto_roi_size_input = QLineEdit()
        self.auto_roi_size_input.setPlaceholderText("ROI size")
        self.generate_auto_roi_btn = QPushButton("Auto ROI")
        self.generate_auto_roi_btn.setToolTip("Generate camera ROIs of the entered size.")
        self.apply_same_roi_to_all_btn = QPushButton("Apply to All")
        h_layout.addWidget(self.auto_roi_size_input)
        h_layout.addWidget(self.generate_auto_roi_btn)
        h_layout.addWidget(self.apply_same_roi_to_all_btn)

        select_roi_layout.addWidget(self.select_area_btn)
        select_roi_layout.addLayout(h_layout)

        # Mask exchange operates on the current acquisition, independently
        # of map/mesh exports. Keep this row outside the map tabs.
        mask_controls_layout = QHBoxLayout()
        self.save_masks_btn = QPushButton('Save Masks')
        self.upload_masks_btn = QPushButton('Upload Masks')
        self.save_masks_btn.setToolTip('Export four aligned TIFF masks, translations and y_0.')
        self.upload_masks_btn.setToolTip(
            'Reapply saved TIFF masks to this experiment; derived maps/mesh are reset.')
        # Allow text-sized buttons; no fixed widths which could truncate labels.
        self.save_masks_btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.upload_masks_btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        mask_controls_layout.addWidget(self.save_masks_btn)
        mask_controls_layout.addWidget(self.upload_masks_btn)

        select_roi_layout.addStretch()

        # Video Viewer
        image_view_size = [200, 200]
        video_view_layout = QHBoxLayout()
        self.video_view_imm1 = guiftn.CustomVideoWidget(image_view_size, self.fps, 1)
        self.video_view_imm2 = guiftn.CustomVideoWidget(image_view_size, self.fps, 2)
        self.video_view_imm3 = guiftn.CustomVideoWidget(image_view_size, self.fps, 3)
        self.video_view_imm4 = guiftn.CustomVideoWidget(image_view_size, self.fps, 4)

        self.frame_idx_imm1 = QLineEdit()
        self.frame_idx_imm2 = QLineEdit()
        self.frame_idx_imm3 = QLineEdit()
        self.frame_idx_imm4 = QLineEdit()
        frame_idx_list = [self.frame_idx_imm1, self.frame_idx_imm2, self.frame_idx_imm3, self.frame_idx_imm4]

        for i, image_view in enumerate([self.video_view_imm1, self.video_view_imm2, self.video_view_imm3, self.video_view_imm4]):
            v_layout = QVBoxLayout()
            gb = QGroupBox(f"CAM {i + 1}")
            gb.setMinimumSize(image_view_size[0] + 35, image_view_size[1] + 65)
            gb.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
            v_layout.addWidget(image_view)
            frame_idx_list[i].setMinimumWidth(65)
            form_layout = QFormLayout()
            form_layout.addRow("Frame:", frame_idx_list[i])
            v_layout.addLayout(form_layout)
            gb.setLayout(v_layout)
            video_view_layout.addWidget(gb)

        buttons_layout = QHBoxLayout()
        self.play_videoviewer_btn = QPushButton("Play Sequence")
        self.stop_videoviewer_btn = QPushButton("Stop Sequence")
        buttons_layout.addWidget(self.play_videoviewer_btn)
        buttons_layout.addWidget(self.stop_videoviewer_btn)

        tab_colormaps = QTabWidget()
        # APA
        tab_apa_colormap = QWidget()
        tab_apa_layout = QHBoxLayout(tab_apa_colormap)
        grid_layout = QGridLayout()
        self.apa_cam1 = guiftn.ColorMapWidget(self.colormap_maps, "CAM 1")
        self.apa_cam2 = guiftn.ColorMapWidget(self.colormap_maps, "CAM 2")
        self.apa_cam3 = guiftn.ColorMapWidget(self.colormap_maps, "CAM 3")
        self.apa_cam4 = guiftn.ColorMapWidget(self.colormap_maps, "CAM 4")
        grid_layout.addWidget(self.apa_cam1, 0, 0)
        grid_layout.addWidget(self.apa_cam2, 0, 1)
        grid_layout.addWidget(self.apa_cam3, 1, 0)
        grid_layout.addWidget(self.apa_cam4, 1, 1)

        other_settings_layout = QVBoxLayout()
        form1_layout = QFormLayout()
        self.select_apa_cm_max_le = QLineEdit()
        self.select_apa_cm_max_le.setMinimumWidth(75)
        form1_layout.addRow("Select CM Max:", self.select_apa_cm_max_le)
        form2_layout = QFormLayout()
        self.select_apa_cm_min_le = QLineEdit()
        self.select_apa_cm_min_le.setMinimumWidth(75)
        form2_layout.addRow("Select CM Min:", self.select_apa_cm_min_le)
        other_settings_layout.addLayout(form1_layout)
        other_settings_layout.addLayout(form2_layout)
        self.apa_stats = MapStatisticsPanel(unit='', activation=False)
        self.apa_stats.bind_widgets(
            tuple(getattr(self, f'apa_cam{i}') for i in range(1, 5)),
            mask_provider=lambda: self.masks,
            frame_rate_provider=lambda: self.frame_rate)
        other_settings_layout.addWidget(self.apa_stats)
        self.save_map_apa_btn = QPushButton('Save Maps in This Tab')
        self.save_map_apa_btn.setToolTip(
            'Export only the maps currently displayed in this tab, as PNG + CSV. '
            'Does not save other tabs or the 3D mesh.')
        other_settings_layout.addWidget(self.save_map_apa_btn)
        other_settings_layout.addStretch()

        tab_apa_layout.addLayout(other_settings_layout)
        tab_apa_layout.addLayout(grid_layout)

        # APD
        tab_apd_colormap = QWidget()
        tab_apd_layout = QHBoxLayout(tab_apd_colormap)
        grid_layout = QGridLayout()
        self.apd_cam1 = guiftn.ColorMapWidget(self.colormap_maps, "CAM 1")
        self.apd_cam2 = guiftn.ColorMapWidget(self.colormap_maps, "CAM 2")
        self.apd_cam3 = guiftn.ColorMapWidget(self.colormap_maps, "CAM 3")
        self.apd_cam4 = guiftn.ColorMapWidget(self.colormap_maps, "CAM 4")
        grid_layout.addWidget(self.apd_cam1, 0, 0)
        grid_layout.addWidget(self.apd_cam2, 0, 1)
        grid_layout.addWidget(self.apd_cam3, 1, 0)
        grid_layout.addWidget(self.apd_cam4, 1, 1)

        other_settings_layout = QVBoxLayout()
        form1_layout = QFormLayout()
        self.select_apd_cm_max_le = QLineEdit()
        self.select_apd_cm_max_le.setMinimumWidth(75)
        form1_layout.addRow("Select CM Max:", self.select_apd_cm_max_le)
        form2_layout = QFormLayout()
        self.select_apd_cm_min_le = QLineEdit()
        self.select_apd_cm_min_le.setMinimumWidth(75)
        form2_layout.addRow("Select CM Min:", self.select_apd_cm_min_le)
        # APD-only controls: set before Shift+Enter or recompute without touching
        # APA, TTP, activation maps and conduction velocity.
        apd_percent_layout = QFormLayout()
        self.apd_percent_spinbox = APDPercentageSpinBox()
        self.apd_percent_spinbox.setDecimals(2)
        self.apd_percent_spinbox.setRange(0.01, 100.0)
        self.apd_percent_spinbox.setSingleStep(1.0)
        self.apd_percent_spinbox.setSuffix(' %')
        self.apd_percent_spinbox.setFixedWidth(105)
        self.apd_percent_spinbox.setValue(self.apd_percentage * 100.0)
        apd_percent_layout.addRow('APD repolarization:', self.apd_percent_spinbox)
        self.recompute_apd_btn = QPushButton('Recompute APD Maps')
        self.apd_status_label = QLabel('No APD maps computed')
        self.apd_status_label.setWordWrap(True)
        other_settings_layout.addLayout(apd_percent_layout)
        other_settings_layout.addWidget(self.recompute_apd_btn)
        self.apd_analysis_btn = QPushButton('Analysis')
        self.apd_analysis_btn.setToolTip(
            'Inspect the previously selected interval, draw a camera ROI, '
            'and measure manual peak and repolarization threshold crossings.')
        other_settings_layout.addWidget(self.apd_analysis_btn)
        other_settings_layout.addWidget(self.apd_status_label)
        other_settings_layout.addLayout(form1_layout)
        other_settings_layout.addLayout(form2_layout)
        self.apd_stats = MapStatisticsPanel(unit='ms', activation=False)
        self.apd_stats.bind_widgets(
            tuple(getattr(self, f'apd_cam{i}') for i in range(1, 5)),
            mask_provider=lambda: self.masks,
            frame_rate_provider=lambda: self.frame_rate)
        other_settings_layout.addWidget(self.apd_stats)
        self.save_map_apd_btn = QPushButton('Save Maps in This Tab')
        self.save_map_apd_btn.setToolTip(
            'Export only the maps currently displayed in this tab, as PNG + CSV. '
            'Does not save other tabs or the 3D mesh.')
        other_settings_layout.addWidget(self.save_map_apd_btn)
        other_settings_layout.addStretch()

        tab_apd_layout.addLayout(other_settings_layout)
        tab_apd_layout.addLayout(grid_layout)

        # TTP
        tab_ttp_colormap = QWidget()
        tab_ttp_layout = QHBoxLayout(tab_ttp_colormap)
        grid_layout = QGridLayout()
        self.ttp_cam1 = guiftn.ColorMapWidget(self.colormap_maps, "CAM 1")
        self.ttp_cam2 = guiftn.ColorMapWidget(self.colormap_maps, "CAM 2")
        self.ttp_cam3 = guiftn.ColorMapWidget(self.colormap_maps, "CAM 3")
        self.ttp_cam4 = guiftn.ColorMapWidget(self.colormap_maps, "CAM 4")
        grid_layout.addWidget(self.ttp_cam1, 0, 0)
        grid_layout.addWidget(self.ttp_cam2, 0, 1)
        grid_layout.addWidget(self.ttp_cam3, 1, 0)
        grid_layout.addWidget(self.ttp_cam4, 1, 1)
        other_settings_layout = QVBoxLayout()
        form1_layout = QFormLayout()
        self.select_ttp_cm_max_le = QLineEdit()
        self.select_ttp_cm_max_le.setMinimumWidth(75)
        form1_layout.addRow("Select CM Max:", self.select_ttp_cm_max_le)
        form2_layout = QFormLayout()
        self.select_ttp_cm_min_le = QLineEdit()
        self.select_ttp_cm_min_le.setMinimumWidth(75)
        form2_layout.addRow("Select CM Min:", self.select_ttp_cm_min_le)
        other_settings_layout.addLayout(form1_layout)
        other_settings_layout.addLayout(form2_layout)
        self.ttp_stats = MapStatisticsPanel(unit='ms', activation=False)
        self.ttp_stats.bind_widgets(
            tuple(getattr(self, f'ttp_cam{i}') for i in range(1, 5)),
            mask_provider=lambda: self.masks,
            frame_rate_provider=lambda: self.frame_rate)
        other_settings_layout.addWidget(self.ttp_stats)
        self.save_map_ttp_btn = QPushButton('Save Maps in This Tab')
        self.save_map_ttp_btn.setToolTip(
            'Export only the maps currently displayed in this tab, as PNG + CSV. '
            'Does not save other tabs or the 3D mesh.')
        other_settings_layout.addWidget(self.save_map_ttp_btn)
        other_settings_layout.addStretch()

        tab_ttp_layout.addLayout(other_settings_layout)
        tab_ttp_layout.addLayout(grid_layout)

        # Activation Maps PIXELWISE
        tab_activationmap = QWidget()
        tab_activationmap_layout = QHBoxLayout(tab_activationmap)

        pixelwise_layout = QHBoxLayout()
        settings_layout = QVBoxLayout()
        form1_layout = QFormLayout()
        self.beat_detected_label = QLabel("No")
        form1_layout.addRow("Beat Detected at Frames", self.beat_detected_label)
        form2_layout = QFormLayout()
        self.beat_to_show_combobox = QComboBox()
        self.beat_to_show_combobox.setMinimumWidth(75)
        form2_layout.addRow("Beat To Show:", self.beat_to_show_combobox)
        form3_layout = QFormLayout()
        self.select_act_cm_max_le = QLineEdit()
        self.select_act_cm_max_le.setMinimumWidth(75)
        form3_layout.addRow("Select CM Max:", self.select_act_cm_max_le)
        form4_layout = QFormLayout()
        self.select_act_cm_min_le = QLineEdit()
        self.select_act_cm_min_le.setMinimumWidth(75)
        form4_layout.addRow("Select CM Min:", self.select_act_cm_min_le)
        settings_layout.addLayout(form1_layout)
        settings_layout.addLayout(form2_layout)
        settings_layout.addLayout(form3_layout)
        settings_layout.addLayout(form4_layout)
        self.pixelwise_stats = MapStatisticsPanel(unit='ms', activation=True)
        settings_layout.addWidget(self.pixelwise_stats)
        self.save_map_pixelwise_btn = QPushButton('Save Maps in This Tab')
        self.save_map_pixelwise_btn.setToolTip(
            'Export only the maps currently displayed in this tab, as PNG + CSV. '
            'Does not save other tabs or the 3D mesh.')
        settings_layout.addWidget(self.save_map_pixelwise_btn)
        settings_layout.addStretch()

        activation_pixelwise_layout = QGridLayout()
        self.activation_pixelwise_cam1 = guiftn.ActivationMapWidget(self.colors_maps, 280, "CAM 1")
        self.activation_pixelwise_cam2 = guiftn.ActivationMapWidget(self.colors_maps, 280, "CAM 2")
        self.activation_pixelwise_cam3 = guiftn.ActivationMapWidget(self.colors_maps, 280, "CAM 3")
        self.activation_pixelwise_cam4 = guiftn.ActivationMapWidget(self.colors_maps, 280, "CAM 4")
        activation_pixelwise_layout.addWidget(self.activation_pixelwise_cam1, 0, 0)
        activation_pixelwise_layout.addWidget(self.activation_pixelwise_cam2, 0, 1)
        activation_pixelwise_layout.addWidget(self.activation_pixelwise_cam3, 1, 0)
        activation_pixelwise_layout.addWidget(self.activation_pixelwise_cam4, 1, 1)
        # Bind after CAM1-CAM4 are created: otherwise startup raises AttributeError.
        self.pixelwise_stats.bind_widgets(
            tuple(getattr(self, f'activation_pixelwise_cam{i}') for i in range(1, 5)),
            mask_provider=lambda: self.masks,
            frame_rate_provider=lambda: self.frame_rate)

        pixelwise_layout.addLayout(settings_layout)
        pixelwise_layout.addLayout(activation_pixelwise_layout)

        tab_activationmap_layout.addLayout(pixelwise_layout)

        # Activation Maps MEAN
        tab_activationmap_mean = QWidget()
        tab_activationmap_mean_layout = QHBoxLayout(tab_activationmap_mean)

        activation_mean_layout = QGridLayout()
        self.activation_mean_cam1 = guiftn.ActivationMapWidget(self.colors_maps, 280, "CAM 1")
        self.activation_mean_cam2 = guiftn.ActivationMapWidget(self.colors_maps, 280, "CAM 2")
        self.activation_mean_cam3 = guiftn.ActivationMapWidget(self.colors_maps, 280, "CAM 3")
        self.activation_mean_cam4 = guiftn.ActivationMapWidget(self.colors_maps, 280, "CAM 4")
        activation_mean_layout.addWidget(self.activation_mean_cam1, 0, 0)
        activation_mean_layout.addWidget(self.activation_mean_cam2, 0, 1)
        activation_mean_layout.addWidget(self.activation_mean_cam3, 1, 0)
        activation_mean_layout.addWidget(self.activation_mean_cam4, 1, 1)
        other_settings_layout = QVBoxLayout()
        form1_layout = QFormLayout()
        self.select_mean_act_cm_max_le = QLineEdit()
        self.select_mean_act_cm_max_le.setMinimumWidth(75)
        form1_layout.addRow("Select CM Max:", self.select_mean_act_cm_max_le)
        form2_layout = QFormLayout()
        self.select_mean_act_cm_min_le = QLineEdit()
        self.select_mean_act_cm_min_le.setMinimumWidth(75)
        form2_layout.addRow("Select CM Min:", self.select_mean_act_cm_min_le)
        form3_layout = QFormLayout()
        self.select_mean_act_cm_step_le = QLineEdit()
        self.select_mean_act_cm_step_le.setText("1")
        self.select_mean_act_cm_step_le.setMinimumWidth(75)
        form3_layout.addRow("Select Isochrone Step:", self.select_mean_act_cm_step_le)
        other_settings_layout.addLayout(form1_layout)
        other_settings_layout.addLayout(form2_layout)
        other_settings_layout.addLayout(form3_layout)
        self.mean_activation_stats = MapStatisticsPanel(unit='ms', activation=True)
        self.mean_activation_stats.bind_widgets(
            tuple(getattr(self, f'activation_mean_cam{i}') for i in range(1, 5)),
            mask_provider=lambda: self.masks,
            frame_rate_provider=lambda: self.frame_rate)
        other_settings_layout.addWidget(self.mean_activation_stats)
        self.save_map_mean_activation_btn = QPushButton('Save Maps in This Tab')
        self.save_map_mean_activation_btn.setToolTip(
            'Export only the maps currently displayed in this tab, as PNG + CSV. '
            'Does not save other tabs or the 3D mesh.')
        other_settings_layout.addWidget(self.save_map_mean_activation_btn)
        other_settings_layout.addStretch()

        tab_activationmap_mean_layout.addLayout(other_settings_layout)
        tab_activationmap_mean_layout.addLayout(activation_mean_layout)

        # Conduction velocity (CV) computed on the MEAN activation maps.
        # This is a 2D analysis; the 3D reconstruction options above are unchanged.
        tab_conduction_velocity_mean = QWidget()
        tab_conduction_velocity_mean_layout = QHBoxLayout(tab_conduction_velocity_mean)
        cv_map_grid = QGridLayout()
        self.conduction_vel_mean_cam1 = guiftn.ColorMapWidget(self.colormap_maps, "CAM 1")
        self.conduction_vel_mean_cam2 = guiftn.ColorMapWidget(self.colormap_maps, "CAM 2")
        self.conduction_vel_mean_cam3 = guiftn.ColorMapWidget(self.colormap_maps, "CAM 3")
        self.conduction_vel_mean_cam4 = guiftn.ColorMapWidget(self.colormap_maps, "CAM 4")
        for i, widget in enumerate((self.conduction_vel_mean_cam1,
                                   self.conduction_vel_mean_cam2,
                                   self.conduction_vel_mean_cam3,
                                   self.conduction_vel_mean_cam4)):
            cv_map_grid.addWidget(widget, i // 2, i % 2)

        cv_controls = QVBoxLayout()
        cv_controls.setSpacing(7)
        cv_form = QFormLayout()
        # The source script used 0.072 mm at native 192x192, multiplied by binning.
        # Do not confuse this object-space scale with the camera sensor pixel pitch.
        self.cv_native_pixel_mm_le = QLineEdit('0.072')
        self.cv_sigma_le = QLineEdit('1')
        self.cv_step_le = QLineEdit('2')
        self.cv_valid_max_le = QLineEdit('2.0')
        self.select_cv_cm_min_le = QLineEdit('0')
        self.select_cv_cm_max_le = QLineEdit('2.0')
        for entry in (self.cv_native_pixel_mm_le, self.cv_sigma_le,
                      self.cv_step_le, self.cv_valid_max_le,
                      self.select_cv_cm_min_le, self.select_cv_cm_max_le):
            entry.setMinimumWidth(85)
        self.cv_native_pixel_mm_le.setToolTip('Object-space millimeters per original pixel, before binning.')
        self.cv_sigma_le.setToolTip('Sobel smoothing sigma; 0 disables smoothing.')
        self.cv_step_le.setToolTip('Spatial downsampling factor, integer ≥ 1.')
        self.cv_valid_max_le.setToolTip('Reject conduction velocities above this limit.')
        self.select_cv_cm_min_le.setToolTip('Lower limit for CV colors only.')
        self.select_cv_cm_max_le.setToolTip('Upper limit for CV colors only.')
        cv_form.addRow('Pixel size (mm):', self.cv_native_pixel_mm_le)
        cv_form.addRow('Smoothing σ:', self.cv_sigma_le)
        cv_form.addRow('Sampling step:', self.cv_step_le)
        cv_form.addRow('Max CV (m/s):', self.cv_valid_max_le)
        cv_form.addRow('Scale min (m/s):', self.select_cv_cm_min_le)
        cv_form.addRow('Scale max (m/s):', self.select_cv_cm_max_le)
        cv_controls.addLayout(cv_form)
        self.recompute_cv_btn = QPushButton('Recompute CV')
        self.recompute_cv_btn.setToolTip('Compute conduction velocity from mean activation (Sobel, m/s).')
        cv_controls.addWidget(self.recompute_cv_btn)
        self.cv_summary_label = QLabel()
        # Summary is now the compact four-camera statistics table below.
        self.cv_stats = MapStatisticsPanel(unit='m/s', activation=False)
        self.cv_stats.bind_widgets(
            tuple(getattr(self, f'conduction_vel_mean_cam{i}') for i in range(1, 5)),
            mask_provider=lambda: self.masks,
            frame_rate_provider=lambda: self.frame_rate)
        cv_controls.addWidget(self.cv_stats)
        self.save_map_cv_btn = QPushButton('Save Maps in This Tab')
        self.save_map_cv_btn.setToolTip(
            'Export only the maps currently displayed in this tab, as PNG + CSV. '
            'Does not save other tabs or the 3D mesh.')
        cv_controls.addWidget(self.save_map_cv_btn)
        cv_controls.addStretch()
        tab_conduction_velocity_mean_layout.addLayout(cv_controls)
        tab_conduction_velocity_mean_layout.addLayout(cv_map_grid)

        tab_colormaps.addTab(tab_apa_colormap, "APA Maps")
        tab_colormaps.addTab(tab_apd_colormap, "APD Maps")
        tab_colormaps.addTab(tab_ttp_colormap, "TTP Maps")
        tab_colormaps.addTab(tab_activationmap, "Pixel Activation Maps")
        tab_colormaps.addTab(tab_activationmap_mean, "Mean Activation Maps")
        tab_colormaps.addTab(tab_conduction_velocity_mean, "Mean Conduction Velocity Maps")

        # Consolidate the ORIGINAL 3D controls in a single tab; only their
        # placement changes.  The reconstruction algorithms are untouched.
        tab_3d_reconstruction = QWidget()
        reconstruction_layout = QVBoxLayout(tab_3d_reconstruction)
        reconstruction_layout.addWidget(calibration_gb)
        reconstruction_layout.addWidget(projection_gb)
        reconstruction_gb = QGroupBox('3D Reconstruction')
        reconstruction_form = QFormLayout(reconstruction_gb)
        self.trid_rec_global_mode = QComboBox()
        self.trid_rec_global_mode.addItems([
            '4 views — Standard', '8 views — Rotated heart (45°)'])
        self.reconstruction_mode_combos.append(self.trid_rec_global_mode)
        reconstruction_form.addRow('Geometry:', self.trid_rec_global_mode)
        self.trid_rec_target_combo = QComboBox()
        for label, value in (
                ('APA', 1), ('APD', 2), ('TTP', 3),
                ('Pixel activation (selected beat)', 4),
                ('Mean activation', 5)):
            self.trid_rec_target_combo.addItem(label, value)
        self.trid_rec_target_combo.setToolTip(
            'Preserves the original mapping/preview selection, including the '
            'special handling of the selected pixelwise activation beat. '
            'Existing 3D processing and saving are unchanged.')
        reconstruction_form.addRow('Primary map:', self.trid_rec_target_combo)
        self.trid_rec_global_btn = QPushButton('3D Reconstruction')
        reconstruction_form.addRow(self.trid_rec_global_btn)
        self.align_measure_global_btn = QPushButton('Alignment and measures')
        self.align_measure_global_btn.setToolTip(
            'Open the existing two-mesh alignment and quantitative viewer.')
        self.align_measure_buttons.append(self.align_measure_global_btn)
        reconstruction_form.addRow(self.align_measure_global_btn)
        reconstruction_layout.addWidget(reconstruction_gb)
        self.trid_rec_global_btn.setToolTip(
            'Reconstructs geometry and projects available APA/APD/TTP/activation maps. '
            'CV projection is not enabled.')
        self.save_mesh_btn = QPushButton('Save Mesh')
        reconstruction_layout.addWidget(self.save_mesh_btn)
        reconstruction_layout.addStretch()
        tab_colormaps.addTab(tab_3d_reconstruction, '3D Reconstruction')

        left_side_layout.addLayout(fs_layout)
        left_side_layout.addLayout(mask_controls_layout)
        left_side_layout.addLayout(image_view_layout)
        left_side_layout.addWidget(tab)

        right_side_layout.addWidget(select_roi_gb)
        right_side_layout.addLayout(video_view_layout)
        right_side_layout.addLayout(buttons_layout)
        right_side_layout.addWidget(tab_colormaps)
        self.save_all_global_btn = QPushButton('Save All Results (Maps + Mesh)')
        self.save_all_global_btn.setToolTip(
            'Save all available map PNG/CSV files and the reconstructed 3D mesh, '
            'each in its own subfolder.')
        # Independent exports: all 2D maps, or all results including 3D.
        global_export_layout = QHBoxLayout()
        self.save_all_maps_global_btn = QPushButton('Save All 2D Maps')
        self.save_all_maps_global_btn.setToolTip(
            'Save all available 2D maps as PNG and CSV, including freshly '
            'computed APD percentages. Never saves or changes the 3D mesh.')
        global_export_layout.addWidget(self.save_all_maps_global_btn)
        global_export_layout.addWidget(self.save_all_global_btn)
        right_side_layout.addLayout(global_export_layout)
        right_side_layout.addStretch()

        self.central_layout.addLayout(left_side_layout)
        self.central_layout.addLayout(right_side_layout)
        self.main_scroll_area.setWidget(self.central_widget)

    def define_threads(self):
        self.stack_process_thread = stackp.StackProcessThread(parent=self)
        self.stack_process_thread.processing_finished_signal.connect(self.update_imageview)

        self.video_builder_thread = vidb.VideoBuilderThread(parent=self)
        self.video_builder_thread.video_generated_signal.connect(self.update_video_views)

        self.process_im1_thread = delb.ProcessImage1Thread(parent=self)
        self.process_im1_thread.processing_finished_signal.connect(self.extract_signal_region_im1)

        self.process_im2_thread = delb.ProcessImage2Thread(parent=self)
        self.process_im2_thread.processing_finished_signal.connect(self.extract_signal_region_im2)

        self.process_im3_thread = delb.ProcessImage3Thread(parent=self)
        self.process_im3_thread.processing_finished_signal.connect(self.extract_signal_region_im3)

        self.process_im4_thread = delb.ProcessImage4Thread(parent=self)
        self.process_im4_thread.processing_finished_signal.connect(self.extract_signal_region_im4)

        self.extract_image_parameters_thread = extimpar.ExtractApaApdThread(parent=self)
        self.extract_image_parameters_thread.extracting_finished_signal.connect(self.update_ttp_apa_apd_plots)
        # The reconstruction button may have been pressed before the 2D maps.
        # Resume only AFTER the extraction thread has actually finished.
        self.extract_image_parameters_thread.finished.connect(self._resume_pending_3d_projection)
        self.apd_recompute_thread = extimpar.ExtractApdOnlyThread(parent=self)
        self.apd_recompute_thread.apd_ready_signal.connect(self.update_apd_only_plots)
        self.apd_recompute_thread.apd_error_signal.connect(self.apd_recompute_failed)
        self.apd_recompute_thread.finished.connect(
            lambda: self.recompute_apd_btn.setEnabled(True))

        self.create_mesh_thread = tridrec.CreateMeshThread(parent=self)
        self.create_mesh_thread.ready_mesh_signal.connect(self.proceed_with_reconstruction)

        self.trid_3d_maps_thread = tridrec.TridMapsThread(parent=self)
        self.trid_3d_maps_thread.maps_3d_generated_signal.connect(
            self._finish_3d_maps)
        self.trid_3d_maps_thread.maps_3d_error_signal.connect(
            lambda message: QMessageBox.critical(self, '3D signal processing error', message))
        self.calibrated_projection_thread = tridrec.CalibratedProjectionThread(parent=self)
        self.calibrated_projection_thread.projection_finished_signal.connect(
            self.complete_calibrated_projection)
        self.calibrated_projection_thread.projection_error_signal.connect(
            lambda message: QMessageBox.critical(self, 'Projection error', message))

    def keyPressEvent(self, event: QKeyEvent):
        if (
                event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter)
                and event.modifiers() & Qt.KeyboardModifier.ShiftModifier
        ):
            self.extract_parameters()
            event.accept()
        else:
            super().keyPressEvent(event)

    def reset_gui_state(self) -> None:
        self._close_apd_analysis()

        def _safe(callable_, *args, **kwargs):
            try:
                return callable_(*args, **kwargs)
            except Exception:
                return None

        # ---- Stop playback/timer e reset indici ----
        _safe(self.timer_to_update_videoview.stop)
        self.current_frame = 0
        self.total_frames = 0

        # ---- Reset variabili di stato principali ----
        self.cam1 = self.cam2 = self.cam3 = self.cam4 = None
        self._mask_import_override = None
        self.data_infos = None
        self.frame_phase = None
        self.phase = None
        self.h_threshold_value = None
        self.is_opt_stim = False
        self.s_bin_factor = None
        self.processed_counter = 0
        self.selected_points = {}
        self.already_generated = False
        self._clear_all_map_results()
        self._projection_cache = None
        self._projection_camera_offsets = ((0., 0.),) * 4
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
        self._calibration_data_valid = False
        if self.cam_rig is not None:
            self.cam_rig.clear_processing_translations()
        for attr in ('ttp_images', 'apa_images', 'apd_images',
                     'activation_images', 'mean_activation_stack'):
            setattr(self, attr, None)
        self.right1 = self.right2 = self.right3 = self.right4 = False

        self.masks = None
        self.raw_data = None
        self.processed_data = None
        self.selected_frames_im1 = self.selected_frames_im2 = self.selected_frames_im3 = self.selected_frames_im4 = None
        self.rawsignal_im1 = self.rawsignal_im2 = self.rawsignal_im3 = self.rawsignal_im4 = None
        self.proc_signal_im1 = self.proc_signal_im2 = self.proc_signal_im3 = self.proc_signal_im4 = None
        self.interest_signal_im1 = self.interest_signal_im2 = self.interest_signal_im3 = self.interest_signal_im4 = None

        # ---- Reset ROI / drawing ----
        self.drawing_enabled = False
        self.start_pos_im1 = self.start_pos_im2 = self.start_pos_im3 = self.start_pos_im4 = None
        self.roi_used_x_im1 = self.roi_used_x_im2 = self.roi_used_x_im3 = self.roi_used_x_im4 = None

        # disabilita input mouse su image view
        for v in (getattr(self, "view_cam1", None),
                  getattr(self, "view_cam2", None),
                  getattr(self, "view_cam3", None),
                  getattr(self, "view_cam4", None)):
            if v is not None:
                _safe(v.set_mouse_enabled, False)

        # pulsante toggle ROI manuale
        if getattr(self, "select_area_btn", None) is not None:
            _safe(self.select_area_btn.setChecked, False)

        # rimuovi ROI esistenti (se presenti)
        for view_attr, roi_attr in (
                ("view_cam1", "current_roi_im1"),
                ("view_cam2", "current_roi_im2"),
                ("view_cam3", "current_roi_im3"),
                ("view_cam4", "current_roi_im4"),
        ):
            view = getattr(self, view_attr, None)
            roi = getattr(self, roi_attr, None)
            if view is not None and roi is not None:
                _safe(view.remove_item, roi)
            setattr(self, roi_attr, None)

        # ---- Clear ImageViews (cam preview) ----
        for v in (getattr(self, "view_cam1", None),
                  getattr(self, "view_cam2", None),
                  getattr(self, "view_cam3", None),
                  getattr(self, "view_cam4", None)):
            if v is not None:
                # nel tuo codice usi clear_widget(roi) in browse_file
                if hasattr(v, "clear_widget"):
                    _safe(v.clear_widget, None)
                elif hasattr(v, "clear"):
                    _safe(v.clear)

        # ---- Clear plot widgets ----
        plot_widgets = [
            getattr(self, "plot_rawsignal_im1", None),
            getattr(self, "plot_rawsignal_im2", None),
            getattr(self, "plot_rawsignal_im3", None),
            getattr(self, "plot_rawsignal_im4", None),
            getattr(self, "plot_proc_signals_im1", None),
            getattr(self, "plot_proc_signals_im2", None),
            getattr(self, "plot_proc_signals_im3", None),
            getattr(self, "plot_proc_signals_im4", None),
        ]
        for pw in plot_widgets:
            if pw is None:
                continue
            if hasattr(pw, "clear_all"):
                _safe(pw.clear_all)
            else:
                _safe(pw.clear)

        # ---- Clear video widgets ----
        video_widgets = [
            getattr(self, "video_view_imm1", None),
            getattr(self, "video_view_imm2", None),
            getattr(self, "video_view_imm3", None),
            getattr(self, "video_view_imm4", None),
        ]
        for vw in video_widgets:
            if vw is None:
                continue
            if hasattr(vw, "clear_widget"):
                _safe(vw.clear_widget)
            if hasattr(vw, "set_current_index"):
                _safe(vw.set_current_index, 0)

        # reset frame idx line edits
        for le in (getattr(self, "frame_idx_imm1", None),
                   getattr(self, "frame_idx_imm2", None),
                   getattr(self, "frame_idx_imm3", None),
                   getattr(self, "frame_idx_imm4", None)):
            if le is not None:
                _safe(le.setText, "0")

        # ---- Reset colormap widgets / inputs ----
        # (qui non assumo metodi specifici oltre a setText/clear e update_colormap se esiste)
        for le in (
                getattr(self, "select_apa_cm_max_le", None),
                getattr(self, "select_apd_cm_max_le", None),
                getattr(self, "select_ttp_cm_max_le", None),
                getattr(self, "select_act_cm_max_le", None),
                getattr(self, "select_mean_act_cm_max_le", None),
        ):
            if le is not None:
                _safe(le.clear)

        # label e combobox beat
        if getattr(self, "beat_detected_label", None) is not None:
            _safe(self.beat_detected_label.setText, "No")
        if getattr(self, "beat_to_show_combobox", None) is not None:
            _safe(self.beat_to_show_combobox.clear)

        # opzionale: azzera le mappe se i widget lo supportano
        for cmw in (
                getattr(self, "apa_cam1", None), getattr(self, "apa_cam2", None),
                getattr(self, "apa_cam3", None), getattr(self, "apa_cam4", None),
                getattr(self, "apd_cam1", None), getattr(self, "apd_cam2", None),
                getattr(self, "apd_cam3", None), getattr(self, "apd_cam4", None),
                getattr(self, "ttp_cam1", None), getattr(self, "ttp_cam2", None),
                getattr(self, "ttp_cam3", None), getattr(self, "ttp_cam4", None),
                getattr(self, "activation_pixelwise_cam1", None), getattr(self, "activation_pixelwise_cam2", None),
                getattr(self, "activation_pixelwise_cam3", None), getattr(self, "activation_pixelwise_cam4", None),
                getattr(self, "activation_mean_cam1", None), getattr(self, "activation_mean_cam2", None),
                getattr(self, "activation_mean_cam3", None), getattr(self, "activation_mean_cam4", None),
        ):
            if cmw is None:
                continue
            # Se esiste un metodo "clear" o simile usalo; altrimenti non fare nulla.
            if hasattr(cmw, "clear"):
                _safe(cmw.clear)

        # ---- Chiudi eventuali finestre modali/secondarie se ancora aperte ----
        for wname in ("select_baseline_point_window_im2",
                      "select_baseline_point_window_im3",
                      "select_baseline_point_window_im4",
                      "optical_signal_infos_window"):
            w = getattr(self, wname, None)
            if w is not None:
                if hasattr(w, "close"):
                    _safe(w.close)
            setattr(self, wname, None)

        # ---- Reset label binning (opzionale) ----
        if getattr(self, "binning_value_label", None) is not None:
            _safe(self.binning_value_label.setText, "Binning: NA")
