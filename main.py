"""PyQt6 desktop application for four-camera panoramic optical-mapping analysis.

The module defines the main graphical interface and coordinates experiment
loading, stack preprocessing, ROI-based signal extraction, baseline
correction, electrophysiological map visualization, and optional
three-dimensional reconstruction.
"""

import os
import re
import sys
from collections import defaultdict
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
LOGO_PATH = BASE_DIR / "assets" / "logo_optimap.png"
import cv2
import tifffile as tiff
import numpy as np
from PyQt6.QtCore import QPointF, QRectF, QStandardPaths, QTimer, Qt
from PyQt6.QtGui import QIcon, QKeyEvent
from PyQt6.QtWidgets import QApplication, QMainWindow, QWidget, QVBoxLayout, QGroupBox, QHBoxLayout, QFormLayout, \
    QLineEdit, QPushButton, QFileDialog, QMessageBox, QTabWidget, QGridLayout, QLabel, QComboBox, QInputDialog, QSizePolicy
import pyqtgraph as pg
import ftn_stack_processing as stackp
import ftn_video_builder as vidb
import ftn_delete_baseline as delb
import wt_gui_function as guiftn
import ftn_extract_image_parameters as extimpar
import ftn_experiment_data_manager as expdataman
from matplotlib.colors import LinearSegmentedColormap
from ftn_experiment_data_manager import choncator
import matplotlib.pyplot as plt
from ftn_stack_processing import align_masks_apex, create_masks
import ftn_tridimensional_reconstruction as tridrec
import trid_functions as tridftn
import pickle as pkl


class MainApp(QMainWindow):
    """Main window for four-view cardiac optical-mapping analysis.
    
    The window coordinates the complete analysis workflow across four synchronized
    camera recordings. It manages data import, mask generation, ROI selection,
    signal preprocessing, parameter-map display, video playback, and the creation
    and export of a fused three-dimensional surface representation. Computationally
    expensive operations are delegated to Qt worker threads.
    """
    def __init__(self):
        """Initialize application state and connect the analysis workflow.
        
        The constructor defines the persistent state used by the four camera views,
        creates the user interface and worker threads, and connects widget signals to
        the callbacks that implement loading, ROI selection, playback, map display,
        and three-dimensional reconstruction.
        """
        super().__init__()
        self.setWindowTitle("Panoramic Optical Mapping Analyzer")
        self.resize(1600, 900)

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

        colors = [
            (1.0, 0.0, 0.0),  # rosso
            (0.0, 1.0, 0.0),  # verde per intensità alta (255)
        ]

        self.colors_maps = [
            (0.78, 0.0, 0.0),
            (1.0, 1.0, 1.0),  # Red-to-white activation-map endpoint.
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
        self.select_ttp_cm_max_le.returnPressed.connect(self.change_max_ttp_colormap)
        self.select_act_cm_max_le.returnPressed.connect(lambda: self.compute_activation_maps(new_max=float(self.select_act_cm_max_le.text())))
        self.select_mean_act_cm_max_le.returnPressed.connect(self.change_max_mean_act_colormap)
        self.select_apa_cm_min_le.returnPressed.connect(self.change_min_apa_colormap)
        self.select_apd_cm_min_le.returnPressed.connect(self.change_min_apd_colormap)
        self.select_ttp_cm_min_le.returnPressed.connect(self.change_min_ttp_colormap)
        self.select_act_cm_min_le.returnPressed.connect(lambda: self.compute_activation_maps(new_min=float(self.select_act_cm_min_le.text())))
        self.select_mean_act_cm_min_le.returnPressed.connect(self.change_min_mean_act_colormap)
        self.select_mean_act_cm_step_le.returnPressed.connect(self.change_step_mean_act_colormap)
        self.trid_rec_apa_btn.clicked.connect(lambda: self.check_tridimensional_reconstruction(1))
        self.trid_rec_apd_btn.clicked.connect(lambda: self.check_tridimensional_reconstruction(2))
        self.trid_rec_ttp_btn.clicked.connect(lambda: self.check_tridimensional_reconstruction(3))
        self.trid_rec_pixelwise_btn.clicked.connect(lambda: self.check_tridimensional_reconstruction(4))
        self.trid_rec_act_btn.clicked.connect(lambda: self.check_tridimensional_reconstruction(5))

    def init_ui(self):
        """Build the complete graphical user interface.
        
        The layout contains four masked-stack viewers, raw and processed signal plots,
        manual and automatic ROI controls, synchronized video viewers, TTP, APA, APD,
        and activation-map tabs, and controls for exporting three-dimensional
        reconstructions.
        """
        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        self.central_layout = QHBoxLayout(self.central_widget)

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
            gb.setMinimumSize(200, 200)
            gb.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
            h_layout.addWidget(image_view)
            gb.setLayout(h_layout)
            image_view_layout.addWidget(gb)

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
        select_roi_gb.setFixedHeight(80)
        select_roi_layout = QVBoxLayout(select_roi_gb)

        self.select_area_btn = QPushButton("Select Area Manually")
        self.select_area_btn.setCheckable(True)

        h_layout = QHBoxLayout()
        self.auto_roi_size_input = QLineEdit()
        self.auto_roi_size_input.setPlaceholderText("ROI size")
        self.generate_auto_roi_btn = QPushButton("Generate Auto ROI")
        self.apply_same_roi_to_all_btn = QPushButton("Apply to All")
        h_layout.addWidget(self.auto_roi_size_input)
        h_layout.addWidget(self.generate_auto_roi_btn)
        h_layout.addWidget(self.apply_same_roi_to_all_btn)

        select_roi_layout.addWidget(self.select_area_btn)
        select_roi_layout.addLayout(h_layout)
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
            gb.setFixedSize(image_view_size[0] + 25, image_view_size[1] + 60)
            v_layout.addWidget(image_view)
            frame_idx_list[i].setFixedWidth(40)
            form_layout = QFormLayout()
            form_layout.addRow("Frame IDX:", frame_idx_list[i])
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
        self.select_apa_cm_max_le.setFixedWidth(50)
        form1_layout.addRow("Select CM Max:", self.select_apa_cm_max_le)
        form2_layout = QFormLayout()
        self.select_apa_cm_min_le = QLineEdit()
        self.select_apa_cm_min_le.setFixedWidth(50)
        form2_layout.addRow("Select CM Min:", self.select_apa_cm_min_le)
        self.trid_rec_apa_btn = QPushButton("3D Reconstruction")
        other_settings_layout.addLayout(form1_layout)
        other_settings_layout.addLayout(form2_layout)
        other_settings_layout.addWidget(self.trid_rec_apa_btn)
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
        self.select_apd_cm_max_le.setFixedWidth(50)
        form1_layout.addRow("Select CM Max:", self.select_apd_cm_max_le)
        form2_layout = QFormLayout()
        self.select_apd_cm_min_le = QLineEdit()
        self.select_apd_cm_min_le.setFixedWidth(50)
        form2_layout.addRow("Select CM Min:", self.select_apd_cm_min_le)
        self.trid_rec_apd_btn = QPushButton("3D Reconstruction")
        other_settings_layout.addLayout(form1_layout)
        other_settings_layout.addLayout(form2_layout)
        other_settings_layout.addWidget(self.trid_rec_apd_btn)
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
        self.select_ttp_cm_max_le.setFixedWidth(50)
        form1_layout.addRow("Select CM Max:", self.select_ttp_cm_max_le)
        form2_layout = QFormLayout()
        self.select_ttp_cm_min_le = QLineEdit()
        self.select_ttp_cm_min_le.setFixedWidth(50)
        form2_layout.addRow("Select CM Min:", self.select_ttp_cm_min_le)
        self.trid_rec_ttp_btn = QPushButton("3D Reconstruction")
        other_settings_layout.addLayout(form1_layout)
        other_settings_layout.addLayout(form2_layout)
        other_settings_layout.addWidget(self.trid_rec_ttp_btn)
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
        self.beat_to_show_combobox.setFixedWidth(50)
        form2_layout.addRow("Beat To Show:", self.beat_to_show_combobox)
        form3_layout = QFormLayout()
        self.select_act_cm_max_le = QLineEdit()
        self.select_act_cm_max_le.setFixedWidth(50)
        form3_layout.addRow("Select CM Max:", self.select_act_cm_max_le)
        form4_layout = QFormLayout()
        self.select_act_cm_min_le = QLineEdit()
        self.select_act_cm_min_le.setFixedWidth(50)
        form4_layout.addRow("Select CM Min:", self.select_act_cm_min_le)
        self.trid_rec_pixelwise_btn = QPushButton("3D Reconstruction")
        settings_layout.addLayout(form1_layout)
        settings_layout.addLayout(form2_layout)
        settings_layout.addLayout(form3_layout)
        settings_layout.addLayout(form4_layout)
        settings_layout.addWidget(self.trid_rec_pixelwise_btn)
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
        self.select_mean_act_cm_max_le.setFixedWidth(50)
        form1_layout.addRow("Select CM Max:", self.select_mean_act_cm_max_le)
        form2_layout = QFormLayout()
        self.select_mean_act_cm_min_le = QLineEdit()
        self.select_mean_act_cm_min_le.setFixedWidth(50)
        form2_layout.addRow("Select CM Min:", self.select_mean_act_cm_min_le)
        form3_layout = QFormLayout()
        self.select_mean_act_cm_step_le = QLineEdit()
        self.select_mean_act_cm_step_le.setText("1")
        self.select_mean_act_cm_step_le.setFixedWidth(50)
        form3_layout.addRow("Select Isochrone Step:", self.select_mean_act_cm_step_le)
        self.trid_rec_act_btn = QPushButton("3D Reconstruction")
        other_settings_layout.addLayout(form1_layout)
        other_settings_layout.addLayout(form2_layout)
        other_settings_layout.addLayout(form3_layout)
        other_settings_layout.addWidget(self.trid_rec_act_btn)
        other_settings_layout.addStretch()

        tab_activationmap_mean_layout.addLayout(other_settings_layout)
        tab_activationmap_mean_layout.addLayout(activation_mean_layout)

        tab_colormaps.addTab(tab_apa_colormap, "APA Maps")
        tab_colormaps.addTab(tab_apd_colormap, "APD Maps")
        tab_colormaps.addTab(tab_ttp_colormap, "TTP Maps")
        tab_colormaps.addTab(tab_activationmap, "Pixel Activation Maps")
        tab_colormaps.addTab(tab_activationmap_mean, "Mean Activation Maps")

        left_side_layout.addLayout(fs_layout)
        left_side_layout.addLayout(image_view_layout)
        left_side_layout.addWidget(tab)

        right_side_layout.addWidget(select_roi_gb)
        right_side_layout.addLayout(video_view_layout)
        right_side_layout.addLayout(buttons_layout)
        right_side_layout.addWidget(tab_colormaps)
        right_side_layout.addStretch()

        self.central_layout.addLayout(left_side_layout)
        self.central_layout.addLayout(right_side_layout)

    def define_threads(self):
        """Create worker threads and connect their completion signals.
        
        The configured workers perform stack preprocessing, video generation,
        baseline correction for each camera, electrophysiological parameter
        extraction, mesh construction, and three-dimensional map generation. Each
        completion signal is connected to the callback that advances the workflow or
        updates the interface.
        """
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

        self.create_mesh_thread = tridrec.CreateMeshThread(parent=self)
        self.create_mesh_thread.ready_mesh_signal.connect(self.proceed_with_reconstruction)

        self.trid_3d_maps_thread = tridrec.TridMapsThread(parent=self)
        self.trid_3d_maps_thread.maps_3d_generated_signal.connect(self.save_mesh_and_dicts)

    def check_tridimensional_reconstruction(self, value):
        """Start three-dimensional reconstruction for the selected map type.
        
        Parameters
        ----------
        value : int
            Identifier of the requested output map: 1 for APA, 2 for APD, 3 for TTP,
            4 for pixelwise activation, and 5 for mean activation.
        
        Notes
        -----
        The selected identifier is stored in ``self.map_value`` for downstream use.
        If a reconstruction has already been generated, the method reports the
        existing state instead of starting a second reconstruction.
        """
        self.map_value = value
        if not self.already_generated:
            self.tridimensional_reconstruction()
        else:
            QMessageBox.information(
                self,
                "Reconstruction already available",
                "The three-dimensional reconstruction has already been generated.",
            )


    def tridimensional_reconstruction(self):
        #self.oversampling_factor = 3
        """Prepare the four processed stacks and start surface-mesh construction.
        
        For spatially binned data, the method resizes each processed stack to
        192 x 192 pixels, regenerates and aligns the four cardiac masks, and applies
        the translations required to register the camera views. For unbinned data, it
        reuses the processed stacks and converts the stored masks back to 8-bit form.
        The prepared data are then passed asynchronously to ``CreateMeshThread``.
        """
        if self.s_bin_factor != 1:
            # self.resized_data = []
            resized_data = []
            for stack in self.processed_data:
                resized_stack = []
                for frame in stack:
                    resized_frame = cv2.resize(frame, (192, 192), interpolation=cv2.INTER_NEAREST)
                    resized_stack.append(resized_frame)
                resized_stack = np.array(resized_stack)
                resized_data.append(resized_stack)

            mask1, mask3, translation1 = create_masks(self.data[0][0], self.data[2][0])
            mask2, mask4, translation2 = create_masks(self.data[1][0], self.data[3][0])
            masks = [mask1, mask2, mask3, mask4]
            translations = [translation1, translation2, [0, 0], [0, 0]]

            ret, mask1_aligned, mask2_aligned, mask3_aligned, mask4_aligned, translations, y0 = align_masks_apex(masks, translations, 1)
            self.masks = [mask1_aligned, mask2_aligned, mask3_aligned, mask4_aligned]
            self.y0 = y0

            transl = np.array(translations) - np.array(self.translations) * self.s_bin_factor
            self.resized_data = []
            for idx, stack in enumerate(resized_data):
                stack_transl = stackp.translate_stack(stack, transl[idx])
                self.resized_data.append(stack_transl)

        else:
            self.resized_data = self.processed_data
            self.masks = [self.masks[0]*255, self.masks[1]*255, self.masks[2]*255, self.masks[3]*255]
        self.create_mesh_thread.start()

    def proceed_with_reconstruction(self, mesh, el_param):
        """Project four-camera fluorescence data onto the reconstructed surface.
        
        The method groups mesh vertices by their rounded axial coordinate, creates the
        mapping between mesh vertices and camera pixels, extracts the temporal signal
        associated with every mapped pixel, fuses the four camera contributions, and
        applies a spatial median filter. It then starts extraction of the
        three-dimensional electrophysiological maps.
        
        Parameters
        ----------
        mesh : pyvista.PolyData
            Reconstructed cardiac surface mesh.
        el_param : sequence
            Ellipse parameters describing the cross-section associated with each
            axial level of the reconstructed surface.
        """
        self.mesh = mesh
        self.el_param = el_param

        vert_3d = list(self.mesh.points)
        self.rounded_vertices = [(x, y, round(z)) for x, y, z in vert_3d]  # arrotonda all'intero più vicino la terza coordinata di vertices e sostituiscila

        z_groups = defaultdict(list)
        for x, y, z in self.rounded_vertices:  # Raggruppiamo i punti
            z_groups[z].append((x, y, z))
        sorted_z_values = sorted(z_groups)
        sorted_groups = [z_groups[z] for z in sorted_z_values]

        self.pixel_intensities_tot = []
        for idx, data in enumerate(self.resized_data):
            masked_data = tridrec.processing_4plane(data, self.masks[idx], self.s_bin_factor)
            pixel_intensities, self.frames_number = tridrec.create_pixel_value_dict(masked_data)
            self.pixel_intensities_tot.append(pixel_intensities)

        dict_cam_1, dict_cam_2, dict_cam_3, dict_cam_4 = tridrec.points_to_pixels(sorted_z_values, sorted_groups, self.el_param, 192)
        self.dicts = [dict_cam_1, dict_cam_2, dict_cam_3, dict_cam_4]

        # ===================== filtri 3d ===================== #
        fluorescence_values, _ = tridftn.mesh_with_values(self.mesh, self.dicts, self.pixel_intensities_tot, self.frames_number)

        self.mesh.point_data['values'] = fluorescence_values
        self.mesh = tridftn.median_filter_3d(self.mesh)

        # ======================= mappe ======================= #
        self.trid_3d_maps_thread.start()


    def save_mesh_and_dicts(self):
        """Export the current three-dimensional reconstruction and supporting data.
        
        A save dialog is used to choose a VTK filename. The method creates a directory
        with the selected base name and stores the mesh, the four vertex-to-camera
        mapping dictionaries, the four processed image stacks, and the four aligned
        masks. Mapping dictionaries are serialized with pickle and image data are
        written as TIFF files.
        """
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Mesh",
            "",
            "VTK Files (*.vtk)"
        )

        if file_path:
            try:
                # estrai cartella e nome file
                base_folder = os.path.dirname(file_path)
                file_name = os.path.splitext(os.path.basename(file_path))[0]

                # Store all reconstruction outputs in a dedicated subdirectory.
                save_folder = os.path.join(base_folder, file_name)
                os.makedirs(save_folder, exist_ok=True)

                # Save the mesh and its associated camera mappings.
                mesh_path = os.path.join(save_folder, file_name + ".vtk")
                self.mesh.save(mesh_path)


                for i, d in enumerate(self.dicts):
                    dict_path = os.path.join(save_folder, f"dict_{i + 1}.pkl")
                    with open(dict_path, "wb") as f:
                        pkl.dump(d, f)

                for i in range(4):
                    tiff.imwrite(os.path.join(save_folder,f"processed_cam{i+1}.tiff"), self.resized_data[i])
                    tiff.imwrite(os.path.join(save_folder,f"mask{i+1}.tiff"), self.masks[i])

                QMessageBox.information(self, "Success", "Mesh and Dictionaries Saved!")

            except Exception as e:
                QMessageBox.critical(self, "Error", f"Error in Saving Mesh and Dictionaries:\n{e}")


    def toggle_drawing(self, enabled):
        """Enable or disable manual ROI drawing in all four camera views.
        
        Parameters
        ----------
        enabled : bool
            ``True`` enables click-and-drag ROI definition and disables normal image
            panning. ``False`` restores normal interaction and clears any unfinished
            first-corner selections.
        """
        self.drawing_enabled = enabled
        self.view_cam1.set_mouse_enabled(enabled)
        self.view_cam2.set_mouse_enabled(enabled)
        self.view_cam3.set_mouse_enabled(enabled)
        self.view_cam4.set_mouse_enabled(enabled)

        if not enabled:
            self.start_pos_im1 = self.start_pos_im2 = self.start_pos_im3 = self.start_pos_im4 = None

    def generate_auto_roi(self):
        """Create equal square ROIs for all four camera views.
        
        The ROI side length is read from the corresponding input field and must be a
        positive integer. Existing ROIs are removed, four new selectors are placed at
        the default position ``(30, 30)``, and the raw fluorescence trace is updated
        for every camera.
        """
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
        """Copy the CAM 1 ROI geometry to CAM 2, CAM 3, and CAM 4.
        
        The method requires an existing CAM 1 ROI. It replaces the other three ROIs
        with selectors having the same position and dimensions, reconnects their
        change callbacks, and recomputes the corresponding raw fluorescence traces.
        """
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
        """Handle a manual ROI click in the CAM 1 image view.
        
        The first click stores one corner of the rectangle. The second click defines
        the opposite corner, replaces any previous CAM 1 ROI, displays the completed
        selector, and recomputes the CAM 1 raw fluorescence trace.
        
        Parameters
        ----------
        event
            PyQtGraph mouse event containing the click position in scene coordinates.
        """
        if not self.drawing_enabled:
            return

        mouse_point = self.view_cam1.map_scene_to_view(event.scenePos())

        if self.start_pos_im1 is None:
            self.start_pos_im1 = mouse_point
        else:
            end_pos = mouse_point
            x0, y0 = self.start_pos_im1.x(), self.start_pos_im1.y()
            x1, y1 = end_pos.x(), end_pos.y()

            # Replace any previously displayed ROI.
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
        """Update the provisional CAM 1 ROI while the second corner is being selected.
        
        Parameters
        ----------
        pos
            Current mouse position in PyQtGraph scene coordinates.
        """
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
        """Handle a manual ROI click in the CAM 2 image view.
        
        The first click stores one corner of the rectangle. The second click defines
        the opposite corner, replaces any previous CAM 2 ROI, displays the completed
        selector, and recomputes the CAM 2 raw fluorescence trace.
        
        Parameters
        ----------
        event
            PyQtGraph mouse event containing the click position in scene coordinates.
        """
        if not self.drawing_enabled:
            return

        mouse_point = self.view_cam2.map_scene_to_view(event.scenePos())

        if self.start_pos_im2 is None:
            self.start_pos_im2 = mouse_point
        else:
            end_pos = mouse_point
            x0, y0 = self.start_pos_im2.x(), self.start_pos_im2.y()
            x1, y1 = end_pos.x(), end_pos.y()

            # Replace any previously displayed ROI.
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
        """Update the provisional CAM 2 ROI while the second corner is being selected.
        
        Parameters
        ----------
        pos
            Current mouse position in PyQtGraph scene coordinates.
        """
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
        """Handle a manual ROI click in the CAM 3 image view.
        
        The first click stores one corner of the rectangle. The second click defines
        the opposite corner, replaces any previous CAM 3 ROI, displays the completed
        selector, and recomputes the CAM 3 raw fluorescence trace.
        
        Parameters
        ----------
        event
            PyQtGraph mouse event containing the click position in scene coordinates.
        """
        if not self.drawing_enabled:
            return

        mouse_point = self.view_cam3.map_scene_to_view(event.scenePos())

        if self.start_pos_im3 is None:
            self.start_pos_im3 = mouse_point
        else:
            end_pos = mouse_point
            x0, y0 = self.start_pos_im3.x(), self.start_pos_im3.y()
            x1, y1 = end_pos.x(), end_pos.y()

            # Replace any previously displayed ROI.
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
        """Update the provisional CAM 3 ROI while the second corner is being selected.
        
        Parameters
        ----------
        pos
            Current mouse position in PyQtGraph scene coordinates.
        """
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
        """Handle a manual ROI click in the CAM 4 image view.
        
        The first click stores one corner of the rectangle. The second click defines
        the opposite corner, replaces any previous CAM 4 ROI, displays the completed
        selector, and recomputes the CAM 4 raw fluorescence trace.
        
        Parameters
        ----------
        event
            PyQtGraph mouse event containing the click position in scene coordinates.
        """
        if not self.drawing_enabled:
            return

        mouse_point = self.view_cam4.map_scene_to_view(event.scenePos())

        if self.start_pos_im4 is None:
            self.start_pos_im4 = mouse_point
        else:
            end_pos = mouse_point
            x0, y0 = self.start_pos_im4.x(), self.start_pos_im4.y()
            x1, y1 = end_pos.x(), end_pos.y()

            # Replace any previously displayed ROI.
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
        """Update the provisional CAM 4 ROI while the second corner is being selected.
        
        Parameters
        ----------
        pos
            Current mouse position in PyQtGraph scene coordinates.
        """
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
        """Extract and display the raw fluorescence trace for the CAM 1 ROI.
        
        The current selector is stored as the active CAM 1 ROI, previous raw and
        processed plots are cleared, and the mean temporal intensity inside the ROI is
        computed from the masked raw stack. The signal is inverted before plotting.
        Any previously processed CAM 1 result is marked as invalid.
        """
        self.roi_used_x_im1 = self.current_roi_im1
        self.plot_rawsignal_im1.clear()
        self.plot_proc_signals_im1.clear()
        self.right1 = False
        x_roi, y_roi, w_roi, h_roi = stackp.compute_roi_coords(self.current_roi_im1.pos(), self.current_roi_im1.size())

        self.rawsignal_im1 = stackp.roi_intensities(self.raw_data[0], center=False, roi_coords=(x_roi, y_roi), roi_size=(w_roi, h_roi))
        self.rawsignal_im1 = 1 - np.array(self.rawsignal_im1)
        self.plot_rawsignal_im1.plot_signal(signal=self.rawsignal_im1, width=self.plot_width)

    def define_roi_im2(self):
        """Extract and display the raw fluorescence trace for the CAM 2 ROI.
        
        The current selector is stored as the active CAM 2 ROI, previous raw and
        processed plots are cleared, and the mean temporal intensity inside the ROI is
        computed from the masked raw stack. The signal is inverted before plotting.
        Any previously processed CAM 2 result is marked as invalid.
        """
        self.roi_used_x_im2 = self.current_roi_im2
        self.plot_rawsignal_im2.clear()
        self.plot_proc_signals_im2.clear()
        self.right2 = False
        x_roi, y_roi, w_roi, h_roi = stackp.compute_roi_coords(self.current_roi_im2.pos(), self.current_roi_im2.size())

        self.rawsignal_im2 = stackp.roi_intensities(self.raw_data[1], center=False, roi_coords=(x_roi, y_roi), roi_size=(w_roi, h_roi))
        self.rawsignal_im2 = 1 - np.array(self.rawsignal_im2)
        self.plot_rawsignal_im2.plot_signal(signal=self.rawsignal_im2, width=self.plot_width)

    def define_roi_im3(self):
        """Extract and display the raw fluorescence trace for the CAM 3 ROI.
        
        The current selector is stored as the active CAM 3 ROI, previous raw and
        processed plots are cleared, and the mean temporal intensity inside the ROI is
        computed from the masked raw stack. The signal is inverted before plotting.
        Any previously processed CAM 3 result is marked as invalid.
        """
        self.roi_used_x_im3 = self.current_roi_im3
        self.plot_rawsignal_im3.clear()
        self.plot_proc_signals_im3.clear()
        self.right3 = False
        x_roi, y_roi, w_roi, h_roi = stackp.compute_roi_coords(self.current_roi_im3.pos(), self.current_roi_im3.size())

        self.rawsignal_im3 = stackp.roi_intensities(self.raw_data[2], center=False, roi_coords=(x_roi, y_roi), roi_size=(w_roi, h_roi))
        self.rawsignal_im3 = 1 - np.array(self.rawsignal_im3)
        self.plot_rawsignal_im3.plot_signal(signal=self.rawsignal_im3, width=self.plot_width)

    def define_roi_im4(self):
        """Extract and display the raw fluorescence trace for the CAM 4 ROI.
        
        The current selector is stored as the active CAM 4 ROI, previous raw and
        processed plots are cleared, and the mean temporal intensity inside the ROI is
        computed from the masked raw stack. The signal is inverted before plotting.
        Any previously processed CAM 4 result is marked as invalid.
        """
        self.roi_used_x_im4 = self.current_roi_im4
        self.plot_rawsignal_im4.clear()
        self.plot_proc_signals_im4.clear()
        self.right4 = False
        x_roi, y_roi, w_roi, h_roi = stackp.compute_roi_coords(self.current_roi_im4.pos(), self.current_roi_im4.size())

        self.rawsignal_im4 = stackp.roi_intensities(self.raw_data[3], center=False, roi_coords=(x_roi, y_roi), roi_size=(w_roi, h_roi))
        self.rawsignal_im4 = 1 - np.array(self.rawsignal_im4)
        self.plot_rawsignal_im4.plot_signal(signal=self.rawsignal_im4, width=self.plot_width)

    def extract_signal_region_im1(self, stack):
        """Store the baseline-corrected CAM 1 stack and update its processed trace.
        
        The mean signal inside the selected CAM 1 ROI is extracted, inverted, and
        plotted. A one-pixel signal at the ROI origin is also retained as the temporal
        reference used for activation-time estimation.
        
        Parameters
        ----------
        stack : numpy.ndarray
            Baseline-corrected CAM 1 stack with shape ``(frames, height, width)``.
        """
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
        """Store the baseline-corrected CAM 2 stack and update its processed trace.
        
        The mean signal inside the selected CAM 2 ROI is extracted, inverted, and
        plotted. Completion is recorded so parameter extraction can begin only after
        all four cameras have been processed.
        
        Parameters
        ----------
        stack : numpy.ndarray
            Baseline-corrected CAM 2 stack with shape ``(frames, height, width)``.
        """
        self.processed_data_im2 = stack
        self.plot_proc_signals_im2.clear()
        x_roi, y_roi, w_roi, h_roi = stackp.compute_roi_coords(self.roi_used_x_im2.pos(), self.roi_used_x_im2.size())

        self.proc_signal_im2 = stackp.roi_intensities(self.processed_data_im2, center=False, roi_coords=(x_roi, y_roi),
                                                      roi_size=(w_roi, h_roi))
        self.proc_signal_im2 = 1 - np.array(self.proc_signal_im2)
        self.plot_proc_signals_im2.plot_signal(signal=self.proc_signal_im2, width=self.plot_width)
        self.right2 = True

    def extract_signal_region_im3(self, stack):
        """Store the baseline-corrected CAM 3 stack and update its processed trace.
        
        The mean signal inside the selected CAM 3 ROI is extracted, inverted, and
        plotted. Completion is recorded so parameter extraction can begin only after
        all four cameras have been processed.
        
        Parameters
        ----------
        stack : numpy.ndarray
            Baseline-corrected CAM 3 stack with shape ``(frames, height, width)``.
        """
        self.processed_data_im3 = stack
        self.plot_proc_signals_im3.clear()
        x_roi, y_roi, w_roi, h_roi = stackp.compute_roi_coords(self.roi_used_x_im3.pos(), self.roi_used_x_im3.size())

        self.proc_signal_im3 = stackp.roi_intensities(self.processed_data_im3, center=False, roi_coords=(x_roi, y_roi),
                                                      roi_size=(w_roi, h_roi))
        self.proc_signal_im3 = 1 - np.array(self.proc_signal_im3)
        self.plot_proc_signals_im3.plot_signal(signal=self.proc_signal_im3, width=self.plot_width)
        self.right3 = True

    def extract_signal_region_im4(self, stack):
        """Store the baseline-corrected CAM 4 stack and update its processed trace.
        
        The mean signal inside the selected CAM 4 ROI is extracted, inverted, and
        plotted. Completion is recorded so parameter extraction can begin only after
        all four cameras have been processed.
        
        Parameters
        ----------
        stack : numpy.ndarray
            Baseline-corrected CAM 4 stack with shape ``(frames, height, width)``.
        """
        self.processed_data_im4 = stack
        self.plot_proc_signals_im4.clear()
        x_roi, y_roi, w_roi, h_roi = stackp.compute_roi_coords(self.roi_used_x_im4.pos(), self.roi_used_x_im4.size())

        self.proc_signal_im4 = stackp.roi_intensities(self.processed_data_im4, center=False, roi_coords=(x_roi, y_roi),
                                                      roi_size=(w_roi, h_roi))
        self.proc_signal_im4 = 1 - np.array(self.proc_signal_im4)
        self.plot_proc_signals_im4.plot_signal(signal=self.proc_signal_im4, width=self.plot_width)
        self.right4 = True

    def update_label_imm1(self):
        """Synchronize the CAM 1 frame-index field with its video timeline."""
        current_frame = int(self.video_view_imm1.currentIndex)
        self.frame_idx_imm1.setText(str(current_frame))

    def update_label_imm2(self):
        """Synchronize the CAM 2 frame-index field with its video timeline."""
        current_frame = int(self.video_view_imm2.currentIndex)
        self.frame_idx_imm2.setText(str(current_frame))

    def update_label_imm3(self):
        """Synchronize the CAM 3 frame-index field with its video timeline."""
        current_frame = int(self.video_view_imm3.currentIndex)
        self.frame_idx_imm3.setText(str(current_frame))

    def update_label_imm4(self):
        """Synchronize the CAM 4 frame-index field with its video timeline."""
        current_frame = int(self.video_view_imm4.currentIndex)
        self.frame_idx_imm4.setText(str(current_frame))

    def browse_file(self):
        """Select and validate an experiment directory, then start preprocessing.
        
        The selected directory must contain exactly four TIFF stacks whose filenames
        identify CAM 1 through CAM 4. The first text log found in the directory is
        parsed for phase information. After the user selects a spatial-binning factor
        between 1 and 4, the stacks are loaded and preprocessing begins.
        """
        initial_directory = QStandardPaths.writableLocation(
            QStandardPaths.StandardLocation.DocumentsLocation
        ) or str(Path.home())
        folder = QFileDialog.getExistingDirectory(
            self, "Select an experiment folder", initial_directory
        )
        if not folder:
            return

        path = Path(folder)
        self.file_line_edit.setText(str(path))
        QApplication.processEvents()

        file_tif = [f for f in path.glob("*.tif") if not f.name.startswith("._")]
        if len(file_tif) == 0:
            QMessageBox.warning(self, "Warning", "No TIF files found in the selected folder!")
            return
        if len(file_tif) != 4:
            QMessageBox.warning(self, "Warning", "The selected folder does not contain 4 TIF files!")
            return

        if self.cam1 is not None or self.raw_data is not None:
            self.reset_gui_state()

        self.cam1 = self.cam2 = self.cam3 = self.cam4 = None
        for file_path in file_tif:
            file_name = file_path.name
            match = re.search(r"CAM(\d)", file_name, re.IGNORECASE)
            if match:
                cam_number = int(match.group(1))
                if 1 <= cam_number <= 4:
                    setattr(self, f"cam{cam_number}", str(file_path))
                else:
                    QMessageBox.warning(self, "Invalid CAM", f"File '{file_name}' has an invalid CAM number.")
            else:
                QMessageBox.warning(self, "Invalid File Name", f"File '{file_name}' does not match pattern 'CAM1', 'CAM2', etc.")

        file_txt = list(path.glob("*.txt"))
        if len(file_txt) == 0:
            QMessageBox.warning(self, "Warning", "No TXT files found in the selected folder!")
        else:
            self.data_infos = expdataman.extract_infos_from_txt(file_txt[0])

        value, ok = QInputDialog.getInt(
            self,
            "Input required",
            "Insert a value:",
            min=1,
            max=4
        )

        if ok:
            self.s_bin_factor = value
            self.binning_value_label.setText(f"Binning: {str(self.s_bin_factor)}")
            self.start_processing()
            #self.folder_path = path
        else:
            return

    def update_video_views(self, colored_data):
        """Load color-mapped stacks into the four synchronized video viewers.
        
        Frame-index fields are reset, each RGB stack is retained by its corresponding
        viewer for export, and the two spatial axes are exchanged to match the display
        orientation expected by PyQtGraph.
        
        Parameters
        ----------
        colored_data : sequence of numpy.ndarray
            Four RGB stacks, one per camera, each with shape
            ``(frames, height, width, 3)``.
        """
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
        """Start synchronized playback of the four video viewers.
        
        Playback advances through ``next_frame`` using a 33 ms Qt timer interval.
        """
        self.timer_to_update_videoview.start(33)

    def stop_videoviewer(self):
        """Stop synchronized playback and return all viewers to frame zero."""
        if not self.timer_to_update_videoview.isActive():
            return

        self.timer_to_update_videoview.stop()
        self.current_frame = 0
        for video_viewer in [self.video_view_imm1, self.video_view_imm2, self.video_view_imm3, self.video_view_imm4]:
            video_viewer.set_current_index(self.current_frame)

    def next_frame(self):
        """Advance all four video viewers by one synchronized frame.
        
        The frame counter wraps to zero after the last frame of the loaded recording.
        """
        for video_viewer in [self.video_view_imm1, self.video_view_imm2, self.video_view_imm3, self.video_view_imm4]:
            video_viewer.set_current_index(self.current_frame)
        self.current_frame += 1
        if self.current_frame >= self.total_frames:
            self.current_frame = 0

    def start_processing(self):
        # Load the four stacks before mask generation and background removal.
        """Load the four TIFF stacks and start mask-based preprocessing.
        
        The method reads the camera files into memory, derives the frame-phase labels
        from the experiment log, warns when no pre-stimulation phase is available, and
        starts ``StackProcessThread`` to perform binning, mask generation, alignment,
        spike correction, and background removal.
        """
        self.data = []
        for path in [self.cam1, self.cam2, self.cam3, self.cam4]:
            stack = tiff.imread(path)
            self.data.append(stack)

        self.data_infos, self.frame_phase, is_pre_stim, self.is_opt_stim = expdataman.characterize_data(self.data[0], self.data_infos)
        if not is_pre_stim:
            QMessageBox.warning(self, "Warning", "The data does not contain pre-stimulation frames!")

        self.stack_process_thread.start()

    def start_video_builder_thread(self):
        """Start asynchronous normalization and color mapping of the four raw stacks."""
        self.video_builder_thread.start()

    def update_imageview(self, ret, mask_data, raw_data, h_threshold_value, masks, y0, translations):
        """Receive stack-preprocessing results and update the four camera displays.
        
        On success, the method stores the aligned masks, masked raw stacks, frequency-
        derived peak-distance threshold, apex coordinate, and camera translations. It
        then transposes the spatial axes for display and starts video generation. A
        negative return code produces a mask-alignment warning.
        
        Parameters
        ----------
        ret : int
            Processing status; negative values indicate failed mask alignment.
        mask_data : sequence of numpy.ndarray
            Four normalized binary masks used to mask the image stacks.
        raw_data : sequence of numpy.ndarray
            Four masked and spike-corrected camera stacks.
        h_threshold_value : float or sequence of float
            Minimum peak-distance value or phase-specific values used during event
            detection.
        masks : sequence of numpy.ndarray
            Four aligned masks in 8-bit representation.
        y0 : int
            Reference apex coordinate used by three-dimensional reconstruction.
        translations : sequence
            Per-camera ``(dx, dy)`` translations produced during mask alignment.
        """
        self.masks = masks
        self.y0 = y0
        self.translations = translations
        if ret < 0:
            QMessageBox.warning(self, "Check Masks", "Heights are too different!")
            return

        self.masks = mask_data
        self.raw_data = raw_data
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

        self.start_video_builder_thread()

    def update_video_view_imm1(self):
        """Set the CAM 1 video viewer to the frame entered by the user."""
        current_frame = int(self.frame_idx_imm1.text())
        self.video_view_imm1.set_current_index(current_frame)

    def update_video_view_imm2(self):
        """Set the CAM 2 video viewer to the frame entered by the user."""
        current_frame = int(self.frame_idx_imm2.text())
        self.video_view_imm2.set_current_index(current_frame)

    def update_video_view_imm3(self):
        """Set the CAM 3 video viewer to the frame entered by the user."""
        current_frame = int(self.frame_idx_imm3.text())
        self.video_view_imm3.set_current_index(current_frame)

    def update_video_view_imm4(self):
        """Set the CAM 4 video viewer to the frame entered by the user."""
        current_frame = int(self.frame_idx_imm4.text())
        self.video_view_imm4.set_current_index(current_frame)

    def define_range(self, start, end):
        """Prepare a selected temporal interval for baseline correction.
        
        The method determines the acquisition phase at the first selected frame,
        extracts the same frame interval from all four masked stacks, optionally
        removes short optical-stimulation transients, computes the four ROI traces,
        and opens the baseline-point selection dialogs in camera order.
        
        Parameters
        ----------
        start : int
            Index of the first selected frame.
        end : int
            Exclusive index of the last selected frame.
        """
        self.processed_counter = 0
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
        """Store baseline points and advance through the four-camera selection workflow.
        
        The selected frame indices are associated with the current camera. The method
        then opens the baseline-selection window for the next camera. After CAM 4 is
        completed, it closes the original zoom window and starts the four independent
        baseline-correction threads.
        
        Parameters
        ----------
        selected_points : list of int
            Frame indices selected as baseline references for the current camera.
        """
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

    def update_ttp_apa_apd_plots(self, ttp_images, apa_images, apd_images, activation_images):
        """Display parameter and activation maps computed for all four cameras.
        
        Shared non-zero display limits are derived for time to peak (TTP), action-
        potential amplitude (APA), and action-potential duration (APD). The method
        updates the corresponding four-camera map widgets, computes mean activation
        maps, sets their common limits, and populates the detected-beat selector.
        
        Parameters
        ----------
        ttp_images : sequence of numpy.ndarray
            TTP maps for CAM 1 through CAM 4, expressed in milliseconds.
        apa_images : sequence of numpy.ndarray
            APA maps for CAM 1 through CAM 4.
        apd_images : sequence of numpy.ndarray
            APD maps for CAM 1 through CAM 4, expressed in milliseconds.
        activation_images : sequence of dict
            Pixelwise activation maps for the four cameras, keyed by detected event
            frame within the selected interval.
        """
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

        values = [self.start + int(x) for x in self.activation_images[0].keys()]
        text = ", ".join(str(x) for x in values)
        self.beat_detected_label.setText(text)
        self.beat_to_show_combobox.clear()
        for val in values:
            self.beat_to_show_combobox.addItem(str(val))

    def extract_parameters(self):
        """Start electrophysiological map extraction after all cameras are processed.
        
        When baseline-corrected stacks are available for CAM 1 through CAM 4, they are
        collected in camera order and passed to ``ExtractApaApdThread``. An error
        message is shown when one or more processed stacks are still unavailable.
        """
        if self.right1 and self.right2 and self.right3 and self.right4:
            self.processed_data = [self.processed_data_im1, self.processed_data_im2, self.processed_data_im3,
                                   self.processed_data_im4]
            #da togliere
            """for idx, dati in enumerate(self.processed_data):
                tiff.imwrite(f"cam_{idx+1}.tif", dati)
            np.save("ref_sognal.npy", self.proc_signal_im1)"""

            self.extract_image_parameters_thread.start()
        else:
            QMessageBox.critical(self, "Error", "Not all processed signals available!")

    def compute_activation_maps(self, new_min=None, new_max=None):
        """Display the pixelwise activation map for the selected detected beat.
        
        The selected CAM 1 event is matched by event-list position to the corresponding
        maps from the other cameras. Shared color limits are computed from all four
        maps unless explicit limits are supplied, after which every activation widget
        and its limit fields are updated.
        
        Parameters
        ----------
        new_min : float, optional
            User-specified lower color limit. If omitted, the finite global minimum is
            computed from the selected four-camera maps.
        new_max : float, optional
            User-specified upper color limit. If omitted, the finite global maximum is
            computed from the selected four-camera maps.
        """
        key_imm1 = int(self.beat_to_show_combobox.currentText()) - self.start
        key_list_imm1 = list(self.activation_images[0].keys())
        key_index_imm1 = key_list_imm1.index(key_imm1)

        key_list_imm2 = list(self.activation_images[1].keys())
        key_imm2 = key_list_imm2[key_index_imm1]

        key_list_imm3 = list(self.activation_images[2].keys())
        key_imm3 = key_list_imm3[key_index_imm1]

        key_list_imm4 = list(self.activation_images[3].keys())
        key_imm4 = key_list_imm4[key_index_imm1]

        activation_values_imm1 = self.activation_images[0][key_imm1]
        activation_values_imm2 = self.activation_images[1][key_imm2]
        activation_values_imm3 = self.activation_images[2][key_imm3]
        activation_values_imm4 = self.activation_images[3][key_imm4]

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
        """Apply the user-entered upper APA color limit to all four APA maps."""
        self.max_apa = float(self.select_apa_cm_max_le.text())

        self.apa_cam1.update_colormap(self.apa_images[0], v_min=self.min_apa, v_max=self.max_apa)
        self.apa_cam2.update_colormap(self.apa_images[1], v_min=self.min_apa, v_max=self.max_apa)
        self.apa_cam3.update_colormap(self.apa_images[2], v_min=self.min_apa, v_max=self.max_apa)
        self.apa_cam4.update_colormap(self.apa_images[3], v_min=self.min_apa, v_max=self.max_apa)

    def change_min_apa_colormap(self):
        """Apply the user-entered lower APA color limit to all four APA maps."""
        self.min_apa = float(self.select_apa_cm_min_le.text())

        self.apa_cam1.update_colormap(self.apa_images[0], v_min=self.min_apa, v_max=self.max_apa)
        self.apa_cam2.update_colormap(self.apa_images[1], v_min=self.min_apa, v_max=self.max_apa)
        self.apa_cam3.update_colormap(self.apa_images[2], v_min=self.min_apa, v_max=self.max_apa)
        self.apa_cam4.update_colormap(self.apa_images[3], v_min=self.min_apa, v_max=self.max_apa)

    def change_max_apd_colormap(self):
        """Apply the user-entered upper APD color limit to all four APD maps."""
        self.max_apd = float(self.select_apd_cm_max_le.text())

        self.apd_cam1.update_colormap(self.apd_images[0], v_min=self.min_apd, v_max=self.max_apd)
        self.apd_cam2.update_colormap(self.apd_images[1], v_min=self.min_apd, v_max=self.max_apd)
        self.apd_cam3.update_colormap(self.apd_images[2], v_min=self.min_apd, v_max=self.max_apd)
        self.apd_cam4.update_colormap(self.apd_images[3], v_min=self.min_apd, v_max=self.max_apd)

    def change_min_apd_colormap(self):
        """Apply the user-entered lower APD color limit to all four APD maps."""
        self.min_apd = float(self.select_apd_cm_min_le.text())

        self.apd_cam1.update_colormap(self.apd_images[0], v_min=self.min_apd, v_max=self.max_apd)
        self.apd_cam2.update_colormap(self.apd_images[1], v_min=self.min_apd, v_max=self.max_apd)
        self.apd_cam3.update_colormap(self.apd_images[2], v_min=self.min_apd, v_max=self.max_apd)
        self.apd_cam4.update_colormap(self.apd_images[3], v_min=self.min_apd, v_max=self.max_apd)

    def change_max_ttp_colormap(self):
        """Apply the user-entered upper TTP color limit to all four TTP maps."""
        self.max_ttp = float(self.select_ttp_cm_max_le.text())

        self.ttp_cam1.update_colormap(self.ttp_images[0], v_min=self.min_ttp, v_max=self.max_ttp)
        self.ttp_cam2.update_colormap(self.ttp_images[1], v_min=self.min_ttp, v_max=self.max_ttp)
        self.ttp_cam3.update_colormap(self.ttp_images[2], v_min=self.min_ttp, v_max=self.max_ttp)
        self.ttp_cam4.update_colormap(self.ttp_images[3], v_min=self.min_ttp, v_max=self.max_ttp)

    def change_min_ttp_colormap(self):
        """Apply the user-entered lower TTP color limit to all four TTP maps."""
        self.min_ttp = float(self.select_ttp_cm_min_le.text())

        self.ttp_cam1.update_colormap(self.ttp_images[0], v_min=self.min_ttp, v_max=self.max_ttp)
        self.ttp_cam2.update_colormap(self.ttp_images[1], v_min=self.min_ttp, v_max=self.max_ttp)
        self.ttp_cam3.update_colormap(self.ttp_images[2], v_min=self.min_ttp, v_max=self.max_ttp)
        self.ttp_cam4.update_colormap(self.ttp_images[3], v_min=self.min_ttp, v_max=self.max_ttp)

    def change_max_mean_act_colormap(self):
        """Apply the user-entered upper limit to all mean-activation maps.
        
        The maps are redrawn with contours using the current lower limit and
        isochrone step.
        """
        self.max_mean_activation = float(self.select_mean_act_cm_max_le.text())

        self.activation_mean_cam1.update_colormap(self.mean_activation_stack[0], self.frame_rate, v_min=self.min_mean_activation, v_max=self.max_mean_activation, show_contours=True, step=self.step)
        self.activation_mean_cam2.update_colormap(self.mean_activation_stack[1], self.frame_rate, v_min=self.min_mean_activation, v_max=self.max_mean_activation, show_contours=True, step=self.step)
        self.activation_mean_cam3.update_colormap(self.mean_activation_stack[2], self.frame_rate, v_min=self.min_mean_activation, v_max=self.max_mean_activation, show_contours=True, step=self.step)
        self.activation_mean_cam4.update_colormap(self.mean_activation_stack[3], self.frame_rate, v_min=self.min_mean_activation, v_max=self.max_mean_activation, show_contours=True, step=self.step)

    def change_min_mean_act_colormap(self):
        """Apply the user-entered lower limit to all mean-activation maps.
        
        The maps are redrawn with contours using the current upper limit and
        isochrone step.
        """
        self.min_mean_activation = float(self.select_mean_act_cm_min_le.text())

        self.activation_mean_cam1.update_colormap(self.mean_activation_stack[0], self.frame_rate, v_min=self.min_mean_activation, v_max=self.max_mean_activation, show_contours=True, step=self.step)
        self.activation_mean_cam2.update_colormap(self.mean_activation_stack[1], self.frame_rate, v_min=self.min_mean_activation, v_max=self.max_mean_activation, show_contours=True, step=self.step)
        self.activation_mean_cam3.update_colormap(self.mean_activation_stack[2], self.frame_rate, v_min=self.min_mean_activation, v_max=self.max_mean_activation, show_contours=True, step=self.step)
        self.activation_mean_cam4.update_colormap(self.mean_activation_stack[3], self.frame_rate, v_min=self.min_mean_activation, v_max=self.max_mean_activation, show_contours=True, step=self.step)

    def change_step_mean_act_colormap(self):
        """Update the isochrone interval used by all mean-activation maps.
        
        The value is read from the interface and the four maps are redrawn with the
        current common color limits.
        """
        self.step = float(self.select_mean_act_cm_step_le.text())

        self.activation_mean_cam1.update_colormap(self.mean_activation_stack[0], self.frame_rate, v_min=self.min_mean_activation, v_max=self.max_mean_activation, show_contours=True, step=self.step)
        self.activation_mean_cam2.update_colormap(self.mean_activation_stack[1], self.frame_rate, v_min=self.min_mean_activation, v_max=self.max_mean_activation, show_contours=True, step=self.step)
        self.activation_mean_cam3.update_colormap(self.mean_activation_stack[2], self.frame_rate, v_min=self.min_mean_activation, v_max=self.max_mean_activation, show_contours=True, step=self.step)
        self.activation_mean_cam4.update_colormap(self.mean_activation_stack[3], self.frame_rate, v_min=self.min_mean_activation, v_max=self.max_mean_activation, show_contours=True, step=self.step)

    def keyPressEvent(self, event: QKeyEvent):
        """Handle the Shift+Enter shortcut for parameter extraction.
        
        Parameters
        ----------
        event : PyQt6.QtGui.QKeyEvent
            Keyboard event received by the main window.
        
        Notes
        -----
        Unhandled keys are delegated to ``QMainWindow.keyPressEvent``.
        """
        if (
                event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter)
                and event.modifiers() & Qt.KeyboardModifier.ShiftModifier
        ):
            self.extract_parameters()
            event.accept()
        else:
            super().keyPressEvent(event)

    def reset_gui_state(self) -> None:
        """Clear data, widgets, and auxiliary windows associated with the current dataset.
        
        The method stops playback, resets analysis state and completion flags, removes
        all ROIs, clears image, signal, video, and map widgets, closes secondary
        selection windows, and restores default labels. Cleanup operations are
        performed defensively so an already-empty or partially initialized widget does
        not prevent the remaining state from being reset.
        """

        def _safe(callable_, *args, **kwargs):
            """Run one cleanup operation without interrupting the global reset.
            
            Parameters
            ----------
            callable_ : callable
                Function or bound method to invoke.
            *args
                Positional arguments forwarded to ``callable_``.
            **kwargs
                Keyword arguments forwarded to ``callable_``.
            
            Returns
            -------
            object or None
                The callable result, or ``None`` if the cleanup operation raises an
                exception.
            """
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
        self.data_infos = None
        self.frame_phase = None
        self.phase = None
        self.h_threshold_value = None
        self.is_opt_stim = False
        self.s_bin_factor = None
        self.processed_counter = 0
        self.selected_points = {}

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

        # Restore standard pan and zoom interaction in the image views.
        for v in (getattr(self, "view_cam1", None),
                  getattr(self, "view_cam2", None),
                  getattr(self, "view_cam3", None),
                  getattr(self, "view_cam4", None)):
            if v is not None:
                _safe(v.set_mouse_enabled, False)

        # pulsante toggle ROI manuale
        if getattr(self, "select_area_btn", None) is not None:
            _safe(self.select_area_btn.setChecked, False)

        # Remove any existing ROI overlays.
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

        # Clear rendered map widgets when the implementation exposes a clear method.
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

        # Close secondary windows that may still reference the previous dataset.
        for wname in ("select_baseline_point_window_im2",
                      "select_baseline_point_window_im3",
                      "select_baseline_point_window_im4",
                      "optical_signal_infos_window"):
            w = getattr(self, wname, None)
            if w is not None:
                if hasattr(w, "close"):
                    _safe(w.close)
            setattr(self, wname, None)

        # Reset the displayed binning value.
        if getattr(self, "binning_value_label", None) is not None:
            _safe(self.binning_value_label.setText, "Binning: NA")

if __name__ == '__main__':
    QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication(sys.argv)
    if LOGO_PATH.exists():
        app.setWindowIcon(QIcon(str(LOGO_PATH)))
    app.setStyle("Fusion")
    application_font = app.font()
    application_font.setPointSize(11)
    app.setFont(application_font)
    window = MainApp()
    window.show()
    sys.exit(app.exec())
