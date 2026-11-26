"""Original module-level dependencies shared by extracted GUI controllers.

Imports deliberately preserve Qt/VTK initialization order and names.
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
import cv2
import tifffile as tiff
import numpy as np
from PyQt6.QtCore import QRectF, QPointF, QTimer, Qt
from PyQt6.QtGui import QFont, QKeyEvent, QIcon
from PyQt6.QtWidgets import QApplication, QMainWindow, QWidget, QVBoxLayout, QGroupBox, QHBoxLayout, QFormLayout, \
    QLineEdit, QPushButton, QFileDialog, QMessageBox, QTabWidget, QGridLayout, QLabel, QComboBox, QInputDialog, QSizePolicy, QDialog, QDialogButtonBox, QDoubleSpinBox
# VTK must use the same Qt binding as the entire application.
# In mixed PyQt6/PySide6 environments automatic detection can select PySide6.
import os
os.environ['QT_API'] = 'pyqt6'
import vtkmodules.qt
vtkmodules.qt.PyQtImpl = 'PyQt6'
import pyqtgraph as pg
import panoramic.processing.stack_processing as stackp
import panoramic.processing.video_builder as vidb
import panoramic.processing.baseline_correction as delb
import panoramic.ui.visualization_widgets as guiftn
import panoramic.analysis.map_parameters as extimpar
import panoramic.processing.experiment_metadata as expdataman
from matplotlib.colors import LinearSegmentedColormap
from panoramic.processing.experiment_metadata import choncator
import matplotlib.pyplot as plt
from panoramic.processing.stack_processing import create_masks, align_masks, align_masks_apex
import panoramic.reconstruction.reconstruction_tasks as tridrec
import pyvista as pv
import panoramic.reconstruction.mesh_signal_maps as tridftn
import pickle as pkl
import os
import shutil
from panoramic.calibration.camera_geometry import CalibratedRig
from panoramic.analysis.activation_alignment import resolve_activation_maps, assert_common_activation_events
from panoramic.ui.calibration_view import ReprojectionDialog
from panoramic.reconstruction.projection_fusion import (DEFAULTS, PreparedProjector, prepare_legacy_mapping,
                              tune_mapping, scalar_map, to_historical_legacy_keys)


