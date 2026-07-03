import math
import os
import imageio
import numpy as np
import pyqtgraph as pg
from PIL import Image
from PyQt6.QtCore import Qt, pyqtSignal, QSize
from PyQt6.QtGui import QAction
from PyQt6.QtWidgets import QMenu, QMainWindow, QWidget, QVBoxLayout, QPushButton, QHBoxLayout, QGroupBox, QFileDialog, \
    QMessageBox, QFormLayout, QLabel, QLineEdit
from matplotlib import pyplot as plt
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.colors import LinearSegmentedColormap, BoundaryNorm
from matplotlib.figure import Figure
import tifffile as tiff
import cv2
from ftn_delete_baseline import SelectBaselinePointWindow


class CustomVideoWidget(pg.ImageView):
    def __init__(self, size, fps, id_cam):
        super().__init__()
        self.size = size
        self.fps = fps
        self.id_cam = id_cam

        self.setFixedSize(QSize(self.size[0], self.size[1]))
        self.ui.roiBtn.hide()
        self.ui.menuBtn.hide()
        self.ui.histogram.hide()

        self.getView().setMenuEnabled(False)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(self.open_context_menu)

        self.stack = None
        self.select_frames_window = None
        self.frame_selection_window = None

    def clear_widget(self):
        self.clear()

    def update_self_stack(self, stack):
        self.stack = stack

    def set_image(self, frame):
        self.setImage(frame)

    def set_current_index(self, frame_index):
        self.setCurrentIndex(frame_index)

    def open_context_menu(self, position):
        menu = QMenu()

        save_video_menu = QMenu("Save Video", self)
        action1a = QAction("Full Video", self)
        action1b = QAction("Selected Range", self)
        save_video_menu.addAction(action1a)
        save_video_menu.addAction(action1b)

        save_frame_menu = QMenu("Save Frames", self)
        action2a = QAction("Actual Frame", self)
        action2b = QAction("Selected Frames", self)
        save_frame_menu.addAction(action2a)
        save_frame_menu.addAction(action2b)

        action1a.triggered.connect(self.save_full_video)
        action1b.triggered.connect(self.save_selected_frames)
        action2a.triggered.connect(self.save_image)
        action2b.triggered.connect(self.save_image_step)

        menu.addMenu(save_video_menu)
        menu.addMenu(save_frame_menu)

        menu.exec(self.mapToGlobal(position))

    def save_image_step(self):
        self.frame_selection_window = FrameSelectionWindow(self.stack.shape[0], self.id_cam)
        self.frame_selection_window.save_parameters_signal.connect(self.save_selected_frames_step)
        self.frame_selection_window.show()

    def save_selected_frames_step(self, start_frame, num_frames, step):
        selected_indices = np.arange(start_frame, start_frame + num_frames * step, step)

        folder = QFileDialog.getExistingDirectory(self, "Select Directory to Save Frames")
        if not folder:
            return

        for i, idx in enumerate(selected_indices):
            frame = self.stack[idx]
            image = Image.fromarray(frame.astype(np.uint8))
            image.save(os.path.join(folder, f'frame_{idx:04d}_cam{self.id_cam}.png'))

        QMessageBox.information(self, "Success", f"{len(selected_indices)} frames saved successfully!")

    def save_full_video(self):
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Video",
            "",
            "MP4 files (*.mp4);;All Files (*)"
        )
        if not file_path:
            return

        start_time = 0
        num_frames, height, width, channels = self.stack.shape
        assert channels == 3, "I frame devono avere 3 canali RGB"

        scale_factor = 4
        new_size = (width * scale_factor, height * scale_factor)

        # Codificatore video: MP4 (H264) - usa 'mp4v' se non funziona
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')

        # Inizializza il writer
        video_writer = cv2.VideoWriter(file_path, fourcc, self.fps, new_size)

        for i in range(num_frames):
            frame = self.stack[i]

            # OpenCV usa BGR, quindi convertiamo da RGB a BGR
            frame_bgr = cv2.cvtColor(frame.astype(np.uint8), cv2.COLOR_RGB2BGR)
            frame_bgr = cv2.resize(frame_bgr, new_size, interpolation=cv2.INTER_NEAREST)

            timestamp_ms = start_time + i
            timestamp = f"{timestamp_ms} ms"

            cv2.putText(
                frame_bgr,
                timestamp,
                (int(5 * scale_factor), int(15 * scale_factor)),  # Posizione proporzionata
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5 * scale_factor,  # Font molto più piccolo in relazione al frame upscalato
                (255, 255, 255),
                max(1, int(1 * scale_factor)),  # Spessore proporzionato
                cv2.LINE_AA
            )

            video_writer.write(frame_bgr)

        video_writer.release()

        QMessageBox.information(self, "Video Saved", "Video Correctly Saved!")

    def save_selected_frames(self):
        stack_to_show = np.swapaxes(self.stack, 1, 2)
        self.select_frames_window = SelectFramesWindow(stack_to_show, self.size, self.id_cam)
        self.select_frames_window.frame_range_selected_signal.connect(self.generate_video)
        self.select_frames_window.show()

    def generate_video(self, starting_index, ending_index):
        self.stack = self.stack[starting_index:ending_index]
        self.save_full_video()

    def save_image(self):
        index = self.currentIndex
        frame_to_save = self.stack[index]

        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Image",
            "",
            "PNG files (*.png);;All Files (*)"
        )
        if file_path:
            imageio.imwrite(file_path, frame_to_save)

            QMessageBox.information(self, "Success", "Image Correctly Saved!")


class FrameSelectionWindow(QWidget):
    save_parameters_signal = pyqtSignal(int, int, int)
    def __init__(self, numb_frames, id_cam):
        super().__init__()
        self.numb_frames = numb_frames
        self.id_cam = id_cam

        self.setWindowTitle(f'Frame Selection CAM {self.id_cam}')
        self.setFixedSize(300, 200)

        # Crea gli elementi grafici
        self.start_frame_label = QLabel('Start Frame:')
        self.start_frame_input = QLineEdit()

        self.num_frames_label = QLabel('Number of Frames to Save:')
        self.num_frames_input = QLineEdit()

        self.step_label = QLabel('Frame Step:')
        self.step_input = QLineEdit()

        self.save_button = QPushButton('Save')
        self.save_button.clicked.connect(self.save_parameters)

        # Layout
        layout = QVBoxLayout()

        layout.addLayout(self._create_input_row(self.start_frame_label, self.start_frame_input))
        layout.addLayout(self._create_input_row(self.num_frames_label, self.num_frames_input))
        layout.addLayout(self._create_input_row(self.step_label, self.step_input))

        layout.addWidget(self.save_button)

        self.setLayout(layout)

    def _create_input_row(self, label, line_edit):
        row = QHBoxLayout()
        row.addWidget(label)
        row.addWidget(line_edit)
        return row

    def save_parameters(self):
        if int(self.start_frame_input.text()) < 0:
            QMessageBox.critical(self, "Error", "Start frame must be a non-negative integer.")
            return
        if int(self.num_frames_input.text()) > self.numb_frames:
            QMessageBox.critical(self, "Error", "Start frame must not exceed total number of frames.")
            return
        if int(self.num_frames_input.text()) > self.numb_frames:
            QMessageBox.critical(self, "Error", "Number of frames to save must not exceed total number of frames.")
            return
        if int(self.start_frame_input.text()) + (int(self.num_frames_input.text()) * int(self.step_input.text())) > self.numb_frames:
            QMessageBox.critical(self, "Error", "Number of frames to save must not exceed total number of frames.")
            return
        self.save_parameters_signal.emit(int(self.start_frame_input.text()), int(self.num_frames_input.text()), int(self.step_input.text()))
        self.close()


class SelectFramesWindow(QMainWindow):
    frame_range_selected_signal = pyqtSignal(int, int)
    def __init__(self, stack, video_view_size, id_cam):
        super().__init__()
        self.stack = stack
        self.video_view_size = video_view_size
        self.id_cam = id_cam

        self.starting_index = None
        self.ending_index = None

        self.setWindowTitle(f"Select Frames Widget CAM {self.id_cam}")

        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        central_layout = QVBoxLayout(self.central_widget)

        self.video_view = pg.ImageView()
        self.video_view.setFixedSize(QSize(self.video_view_size[0], self.video_view_size[1]))
        self.video_view.ui.roiBtn.hide()
        self.video_view.ui.menuBtn.hide()
        self.video_view.ui.histogram.hide()
        self.video_view.setImage(self.stack)

        info_layout = QFormLayout()
        self.starting_frame = QLabel("NA")
        self.ending_frame = QLabel("NA")
        info_layout.addRow("Starting Frame:", self.starting_frame)
        info_layout.addRow("Ending Frame:", self.ending_frame)

        buttons_layout = QHBoxLayout()
        self.select_start_frame = QPushButton("Select Starting Frame")
        self.select_end_frame = QPushButton("Select Ending Frame")
        buttons_layout.addWidget(self.select_start_frame)
        buttons_layout.addWidget(self.select_end_frame)

        self.confirm_choice = QPushButton("Confirm Selection")

        central_layout.addWidget(self.video_view)
        central_layout.addLayout(info_layout)
        central_layout.addLayout(buttons_layout)
        central_layout.addWidget(self.confirm_choice)

        self.select_start_frame.clicked.connect(self.set_starting_frame)
        self.select_end_frame.clicked.connect(self.set_ending_frame)
        self.confirm_choice.clicked.connect(self.save_selected_frames)

    def set_starting_frame(self):
        self.starting_index = self.video_view.currentIndex
        self.starting_frame.setText(str(self.starting_index))

    def set_ending_frame(self):
        self.ending_index = self.video_view.currentIndex
        self.ending_frame.setText(str(self.ending_index))

    def save_selected_frames(self):
        if self.starting_index is None or self.ending_index is None:
            QMessageBox.critical(self, "Error", "Please select both starting and ending frames.")
            return

        if self.starting_index >= self.ending_index:
            QMessageBox.critical(self, "Error", "Starting frame must be less than ending frame.")
            return

        self.frame_range_selected_signal.emit(self.starting_index, self.ending_index)
        self.close()


class CustomImageWidget(pg.ImageView):
    mouse_clicked_signal = pyqtSignal(object)
    mouse_moved_signal = pyqtSignal(object)
    def __init__(self, size):
        super().__init__()

        self.setFixedSize(QSize(size[0], size[1]))
        self.ui.roiBtn.hide()
        self.ui.menuBtn.hide()
        self.ui.histogram.hide()

        self.getView().setMenuEnabled(False)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(self.open_context_menu)

        self.image_stack = None
        self.image_mask = None
        self.processed_stack = None

        self.getView().scene().sigMouseClicked.connect(self.mouse_clicked)
        self.getView().scene().sigMouseMoved.connect(self.mouse_moved)

    def mouse_clicked(self, event):
        self.mouse_clicked_signal.emit(event)

    def mouse_moved(self, event):
        self.mouse_moved_signal.emit(event)

    def open_context_menu(self, position):
        menu = QMenu()
        action1 = QAction("Save Raw Data", self)
        action2 = QAction("Save Processed Data", self)

        action1.triggered.connect(self.save_raw_data)
        action2.triggered.connect(self.save_processed_data)

        menu.addAction(action1)
        menu.addAction(action2)

        menu.exec(self.mapToGlobal(position))

    def save_raw_data(self):
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Image",
            "",
            "TIF files (*.tif);;All Files (*)"
        )
        if file_path:
            try:
                tiff.imwrite(file_path, self.image_stack, photometric='minisblack')
                QMessageBox.information(self, "Success", "Image Stack Correctly Saved!")
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Error in Saving Image Stack:\n{e}")

    def save_processed_data(self):
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Processed Image",
            "",
            "TIF files (*.tif);;All Files (*)"
        )
        if file_path:
            try:
                tiff.imwrite(file_path, self.processed_stack, photometric='minisblack')
                QMessageBox.information(self, "Success", "Processed Image Stack Correctly Saved!")
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Error in Saving Processed Image Stack:\n{e}")

    def set_mouse_enabled(self, enabled):
        self.getView().setMouseEnabled(x=not enabled, y=not enabled)

    def map_scene_to_view(self, pos):
        return self.getView().mapSceneToView(pos)

    def remove_item(self, roi):
        self.getView().removeItem(roi)

    def add_item(self, roi):
        self.getView().addItem(roi)

    def update_self_stack(self, stack_to_show, processed_stack):
        self.image_stack = stack_to_show
        self.processed_stack = processed_stack

    def clear_widget(self, roi):
        if roi is not None:
            self.remove_item(roi)
        self.clear()


class CustomPlotWidget(pg.PlotWidget):
    range_selected_signal = pyqtSignal(int, int)
    def __init__(self, height, cam_idx, processed, parent=None):
        super().__init__(parent)
        self.setBackground('w')
        self.getPlotItem().getAxis('bottom').setPen(pg.mkPen(color='black'))
        self.getPlotItem().getAxis('left').setPen(pg.mkPen(color='black'))

        self.height = height
        self.cam_idx = cam_idx
        self.processed = processed

        self.signal = None
        self.width = None
        self.zoom_window = None

        self.setFixedHeight(self.height)
        self.showGrid(x=True, y=True)

        self.getPlotItem().setMenuEnabled(False)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(self.open_context_menu)

    def clear_all(self):
        self.clear()

    def plot_signal(self, signal, width):
        self.signal = signal
        self.width = width
        self.plot(self.signal, pen=pg.mkPen(color='b', width=width))

    def open_context_menu(self, position):
        menu = QMenu()
        action1 = QAction("Zoom Plot", self)
        action2 = QAction("Save Data", self)

        action1.triggered.connect(self.zoom_plot)
        action2.triggered.connect(self.save_data)

        menu.addAction(action1)
        menu.addAction(action2)

        menu.exec(self.mapToGlobal(position))

    def zoom_plot(self):
        if self.signal is not None:
            self.zoom_window = ZoomWindow(self.signal, self.width, self.cam_idx, self.processed)
            self.zoom_window.range_selected_signal.connect(self.emit_the_other_signal)
            self.zoom_window.show()

    def save_data(self):
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Data",
            "",
            "CSV files (*.csv);;All Files (*)"
        )
        if file_path:
            try:
                np.savetxt(file_path, self.signal, delimiter=",", fmt="%.18g")
                QMessageBox.information(self, "Success", "Data Correctly Saved!")
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Error in Saving Data:\n{e}")

    def emit_the_other_signal(self, x_min, x_max):
        self.range_selected_signal.emit(x_min, x_max)


class ZoomWindow(QMainWindow):
    range_selected_signal = pyqtSignal(int, int)
    def __init__(self, signal, width, cam_idx, processed):
        super().__init__()
        self.signal = signal
        self.width = width
        self.cam_idx = cam_idx
        self.processed = processed
        self.select_baseline_point_window = None
        self.setWindowTitle("Zoom Widget")

        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        central_layout = QVBoxLayout(self.central_widget)

        self.zoom_widget = pg.PlotWidget()
        self.region = pg.LinearRegionItem(values=(2, 4), movable=True, brush=(50, 50, 200, 50))
        self.region.setZValue(10)
        self.zoom_widget.addItem(self.region)
        self.region.setVisible(False)

        if cam_idx == 1 and not processed:
            self.show_region_btn = QPushButton("Select Region")
            self.elaborate_signal_btn = QPushButton("Confirm")

        self.zoom_widget.plot(self.signal, pen=pg.mkPen(color='b', width=self.width))

        # Copia altre impostazioni utili
        self.zoom_widget.showGrid(x=True, y=True)

        central_layout.addWidget(self.zoom_widget)
        if cam_idx == 1 and not processed:
            central_layout.addWidget(self.show_region_btn)
            central_layout.addWidget(self.elaborate_signal_btn)

        self.resize(800, 600)

        if cam_idx == 1 and not processed:
            self.show_region_btn.clicked.connect(self.show_region)
            self.elaborate_signal_btn.clicked.connect(self.confirm_processing)

    def show_region(self):
        if self.region.isVisible():
            self.region.setVisible(False)
        else:
            self.region.setVisible(True)

    def confirm_processing(self):
        self.x_min, self.x_max = self.region.getRegion()
        self.x_min = math.floor(self.x_min)
        self.x_max = math.ceil(self.x_max)
        signal_to_send = self.signal[self.x_min:self.x_max]

        self.range_selected_signal.emit(self.x_min, self.x_max)

    def proceed_with_processing(self, selected_points):
        self.range_selected_signal.emit(selected_points, self.x_min, self.x_max)
        #self.range_selected_signal.emit(x_min, x_max)
        self.close()


class RectSelector(pg.RectROI):
    def __init__(self, pos, size):
        super().__init__(pos, size, pen={'color': 'r', 'width': 2})
        self.setZValue(10)
        self.setAcceptedMouseButtons(Qt.MouseButton.NoButton)  # Non modificabile


class ColorMapWidget(QGroupBox):
    def __init__(self, colormap, plot_type):
        super().__init__()
        self.colormap = colormap
        self.plot_type = plot_type

        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(self.open_context_menu)

        # Box con il titolo
        self.setTitle(f"{self.plot_type}")
        self.setFixedSize(280, 280)
        group_layout = QVBoxLayout(self)

        # Crea una sola Figure con 4 subplot (2x2)
        self.fig = Figure(constrained_layout=True)
        self.fig.patch.set_facecolor('black')
        self.canvas = FigureCanvas(self.fig)
        self.canvas.setStyleSheet("background-color: black;")  # 2x2 array di Axes

        self.canvas.setVisible(False)

        # Aggiungi la canvas al layout
        group_layout.addWidget(self.canvas, stretch=1)

    def open_context_menu(self, position):
        menu = QMenu()
        action1 = QAction("Save Data", self)
        action2 = QAction("Save Image", self)

        action1.triggered.connect(self.save_data)
        action2.triggered.connect(self.save_image)

        menu.addAction(action1)
        menu.addAction(action2)

        menu.exec(self.mapToGlobal(position))

    def save_data(self):
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Save CSV file",
            "",  # directory iniziale
            "CSV Files (*.csv)"
        )

        if file_path:  # se l'utente non ha annullato
            try:
                np.savetxt(file_path, self.value_map, delimiter=",", fmt="%.6f")
                QMessageBox.information(self, "Success", "Data Correctly Saved!")
            except Exception as e:
                QMessageBox.critical(self, "Error", str(e))

    def save_image(self):
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Save PNG file",
            "",
            "PNG Files (*.png)"
        )

        if file_path:
            try:
                # Salvataggio immagine (scala di grigi)
                self.fig.savefig(file_path, dpi=300, facecolor=self.fig.get_facecolor(), bbox_inches='tight', pad_inches=0)
                QMessageBox.information(self, "Success", "Data Correctly Saved!")
            except Exception as e:
                QMessageBox.critical(self, "Error", str(e))

    def update_colormap(self, value_map, v_min, v_max):
        self.value_map = value_map
        value_map[value_map == 0] = np.nan

        self.fig.clear()
        self.canvas.setVisible(True)

        self.ax = self.fig.subplots(1, 1)
        self.ax.axis('off')

        self.imm = self.ax.imshow(value_map, cmap=self.colormap, vmin=v_min, vmax=v_max)
        cbar = self.fig.colorbar(self.imm, ax=self.ax)
        cbar.ax.yaxis.set_tick_params(color='white')
        cbar.ax.yaxis.label.set_color('white')
        cbar.outline.set_edgecolor('white')

        for ticklabel in cbar.ax.get_yticklabels():
            ticklabel.set_color('white')

        self.canvas.draw()

        return v_min, v_max

    def clear_widget(self):
        self.canvas.setVisible(False)


class ActivationMapWidget(QGroupBox):
    def __init__(self, colors, gb_size, plot_type):
        super().__init__()
        self.colors = colors
        self.plot_type = plot_type

        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(self.open_context_menu)

        # Box con il titolo
        self.setTitle(f"{self.plot_type}")
        self.setFixedSize(gb_size, gb_size)
        group_layout = QVBoxLayout(self)

        # Crea una sola Figure con 4 subplot (2x2)
        self.fig = Figure(constrained_layout=True)
        self.fig.patch.set_facecolor('black')
        self.canvas = FigureCanvas(self.fig)
        self.canvas.setStyleSheet("background-color: black;")  # 2x2 array di Axes

        self.canvas.setVisible(False)

        # Aggiungi la canvas al layout
        group_layout.addWidget(self.canvas, stretch=1)

    def open_context_menu(self, position):
        menu = QMenu()

        # --- Save Data
        action_save_data = QAction("Save Data", self)
        action_save_data.triggered.connect(self.save_data)
        menu.addAction(action_save_data)

        # --- Save Image (submenu con due opzioni)
        save_img_menu = QMenu("Save Image", self)
        action_img_with_cb = QAction("With Colorbar", self)
        action_img_without_cb = QAction("Without Colorbar", self)

        action_img_with_cb.triggered.connect(lambda: self.save_image(include_cbar=True))
        action_img_without_cb.triggered.connect(lambda: self.save_image(include_cbar=False))

        save_img_menu.addAction(action_img_with_cb)
        save_img_menu.addAction(action_img_without_cb)
        menu.addMenu(save_img_menu)

        # --- Save Isochrone
        action_isochrone = QAction("Save Isochrone", self)
        action_isochrone.triggered.connect(self.save_isochrone)
        menu.addAction(action_isochrone)

        menu.exec(self.mapToGlobal(position))

    def save_data(self):
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Save CSV file",
            "",  # directory iniziale
            "CSV Files (*.csv)"
        )

        if file_path:  # se l'utente non ha annullato
            try:
                np.savetxt(file_path, self.value_map, delimiter=",", fmt="%.6f")
                QMessageBox.information(self, "Success", "Data Correctly Saved!")
            except Exception as e:
                QMessageBox.critical(self, "Error", str(e))

    def save_image(self, include_cbar=True):
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Save PNG file", "", "PNG Files (*.png)"
        )
        if not file_path:
            return

        try:
            if include_cbar:
                # Salva la figura così com’è (con colorbar)
                self.fig.savefig(file_path, dpi=300, bbox_inches="tight")
            else:
                # Rimuovi momentaneamente la colorbar, salva, poi ripristina
                if hasattr(self, "cbar"):
                    self.cbar.remove()
                    self.canvas.draw()

                self.fig.savefig(file_path, dpi=300, bbox_inches="tight")

                # Ripristina la colorbar
                if hasattr(self, "cbar"):
                    self.cbar = self.fig.colorbar(self.imm, orientation="vertical")
                    self.cbar.ax.yaxis.set_tick_params(color="white")
                    self.cbar.ax.yaxis.label.set_color("white")
                    self.cbar.outline.set_edgecolor("white")
                    for ticklabel in self.cbar.ax.get_yticklabels():
                        ticklabel.set_color("white")
                    self.canvas.draw()

            QMessageBox.information(self, "Success", "Image Correctly Saved!")
        except Exception as e:
            QMessageBox.critical(self, "Error", str(e))

    def save_isochrone(self):
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Save Isochrone PNG", "", "PNG Files (*.png)"
        )
        if not file_path:
            return

        try:
            vm = self.value_map  # matrice con NaN fuori dal cuore
            mask = np.isfinite(vm)  # True dove c'è il cuore

            fig, ax = plt.subplots()
            ax.axis("off")

            # --- Sagoma bianca indipendente dai valori ---
            # RGBA: bianco con alpha=1 dove mask True, alpha=0 altrove
            rgba = np.zeros((vm.shape[0], vm.shape[1], 4), dtype=float)
            rgba[..., 0:3] = 1.0  # R,G,B = 1 (bianco)
            rgba[..., 3] = mask.astype(float)  # A = 1 dentro il cuore, 0 fuori

            ax.imshow(rgba, origin="upper")  # stessa origine della vista nel widget

            # --- Isocrone nere sopra la sagoma ---
            ax.contour(
                self.value_map,
                extend='both',
                colors="black",
                linewidths=0.9,
            )

            fig.savefig(file_path, dpi=300, bbox_inches="tight", transparent=True)
            plt.close(fig)
            QMessageBox.information(self, "Success", "Isochrone Correctly Saved!")
        except Exception as e:
            QMessageBox.critical(self, "Error", str(e))

    def update_colormap(self, value_map, frame_rate, v_min, v_max, show_contours=False, step=1):
        self.value_map = value_map
        value_map = (value_map / frame_rate) * 1000
        v_min = (v_min/frame_rate) * 1000
        v_max = (v_max/frame_rate) * 1000

        self.fig.clear()
        self.canvas.setVisible(True)

        self.ax = self.fig.subplots(1, 1)
        self.ax.axis('off')

        level_values = np.arange(v_min, v_max + 1, 1) #TODO: da cambiare a 0.5 se vuoi 0.5 e anche -3 a n_levels
        n_levels = len(level_values) - 2

        if show_contours:
            vm = np.clip(value_map, v_min, v_max)
            self.ax.contour(vm, levels=level_values, linewidths=0.5, colors="black")

        colormap = LinearSegmentedColormap.from_list("blue_white", self.colors, N=n_levels)
        #colormap = plt.get_cmap("jet")
        self.imm = self.ax.imshow(value_map, cmap=colormap, vmin=v_min, vmax=v_max)

        self.cbar = self.fig.colorbar(self.imm, orientation='vertical')

        self.cbar.ax.yaxis.set_tick_params(color='white')
        self.cbar.ax.yaxis.label.set_color('white')
        self.cbar.outline.set_edgecolor('white')

        for ticklabel in self.cbar.ax.get_yticklabels():
            ticklabel.set_color('white')

        self.canvas.draw()

        return v_min, v_max



