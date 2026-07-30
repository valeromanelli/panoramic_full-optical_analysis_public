"""Interactive baseline-point selection and pixelwise temporal baseline correction."""

import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal, Qt
from PyQt6.QtWidgets import QMainWindow, QWidget, QVBoxLayout, QPushButton
from matplotlib import pyplot as plt
import ruptures as rpt
import pyqtgraph as pg


class ProcessImage1Thread(QThread):
    """Worker that removes the fitted temporal baseline from the CAM 1 stack.
    
    The worker reads the selected frame interval and baseline reference points from
    its parent window, processes every pixel signal, and emits the corrected stack.
    """
    processing_finished_signal = pyqtSignal(object)
    def __init__(self, parent=None):
        """Initialize the CAM 1 baseline-correction worker.
        
        Parameters
        ----------
        parent : QObject, optional
            Main application object that stores the selected CAM 1 frames and the
            baseline points chosen by the user.
        """
        super().__init__(parent)
        self.parent = parent

    def run(self):
        """Correct the CAM 1 stack and emit the resulting float32 array.
        
        The selected points are used to fit a fourth-order polynomial baseline for
        each pixel. The thread emits ``processing_finished_signal`` when complete.
        """
        new_stack = remove_image_baseline(self.parent.selected_frames_im1, self.parent.selected_points[1])

        self.processing_finished_signal.emit(new_stack)

        self.quit()


class ProcessImage2Thread(QThread):
    """Worker that removes the fitted temporal baseline from the CAM 2 stack.
    
    The worker reads the selected frame interval and baseline reference points from
    its parent window, processes every pixel signal, and emits the corrected stack.
    """
    processing_finished_signal = pyqtSignal(object)
    def __init__(self, parent=None):
        """Initialize the CAM 2 baseline-correction worker.
        
        Parameters
        ----------
        parent : QObject, optional
            Main application object that stores the selected CAM 2 frames and the
            baseline points chosen by the user.
        """
        super().__init__(parent)
        self.parent = parent

    def run(self):
        """Correct the CAM 2 stack and emit the resulting float32 array.
        
        The selected points are used to fit a fourth-order polynomial baseline for
        each pixel. The thread emits ``processing_finished_signal`` when complete.
        """
        new_stack = remove_image_baseline(self.parent.selected_frames_im2, self.parent.selected_points[2])

        self.processing_finished_signal.emit(new_stack)

        self.quit()


class ProcessImage3Thread(QThread):
    """Worker that removes the fitted temporal baseline from the CAM 3 stack.
    
    The worker reads the selected frame interval and baseline reference points from
    its parent window, processes every pixel signal, and emits the corrected stack.
    """
    processing_finished_signal = pyqtSignal(object)
    def __init__(self, parent=None):
        """Initialize the CAM 3 baseline-correction worker.
        
        Parameters
        ----------
        parent : QObject, optional
            Main application object that stores the selected CAM 3 frames and the
            baseline points chosen by the user.
        """
        super().__init__(parent)
        self.parent = parent

    def run(self):
        """Correct the CAM 3 stack and emit the resulting float32 array.
        
        The selected points are used to fit a fourth-order polynomial baseline for
        each pixel. The thread emits ``processing_finished_signal`` when complete.
        """
        new_stack = remove_image_baseline(self.parent.selected_frames_im3, self.parent.selected_points[3])

        self.processing_finished_signal.emit(new_stack)

        self.quit()


class ProcessImage4Thread(QThread):
    """Worker that removes the fitted temporal baseline from the CAM 4 stack.
    
    The worker reads the selected frame interval and baseline reference points from
    its parent window, processes every pixel signal, and emits the corrected stack.
    """
    processing_finished_signal = pyqtSignal(object)
    def __init__(self, parent=None):
        """Initialize the CAM 4 baseline-correction worker.
        
        Parameters
        ----------
        parent : QObject, optional
            Main application object that stores the selected CAM 4 frames and the
            baseline points chosen by the user.
        """
        super().__init__(parent)
        self.parent = parent

    def run(self):
        """Correct the CAM 4 stack and emit the resulting float32 array.
        
        The selected points are used to fit a fourth-order polynomial baseline for
        each pixel. The thread emits ``processing_finished_signal`` when complete.
        """
        new_stack = remove_image_baseline(self.parent.selected_frames_im4, self.parent.selected_points[4])

        self.processing_finished_signal.emit(new_stack)

        self.quit()


class SelectBaselinePointWindow(QMainWindow):
    """Interactive plot used to choose temporal samples for baseline fitting.
    
    Left-clicked frame indices are shown as red markers and returned to the main
    workflow when the user confirms the selection.
    """
    points_selected_signal = pyqtSignal(list)
    def __init__(self, signal, x_min, width, cam_idx):
        """Create a baseline-point selection window for one camera signal.
        
        Parameters
        ----------
        signal : array-like
            One-dimensional fluorescence signal displayed for point selection.
        x_min : int
            Starting frame of the selected interval in the original acquisition.
        width : float
            Width of the plotted signal line.
        cam_idx : int
            One-based camera identifier shown in the window title.
        """
        super().__init__()
        self.signal = signal
        self.x_min = x_min
        self.setWindowTitle(f"Select Baseline Points x CAM{cam_idx}")

        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        central_layout = QVBoxLayout(self.central_widget)

        self.zoom_widget = pg.PlotWidget()
        self.elaborate_signal_btn = QPushButton("Extract Values")

        # --- main curve ---
        self.curve = self.zoom_widget.plot(self.signal, pen=pg.mkPen(color="b", width=width))
        self.zoom_widget.showGrid(x=True, y=True)

        # --- selection state ---
        self.selected_x = []  # stores x indices (int)
        self.selected_scatter = pg.ScatterPlotItem(
            size=9,
            pen=pg.mkPen(None),
            brush=pg.mkBrush(255, 0, 0, 200),  # red points
        )
        self.zoom_widget.addItem(self.selected_scatter)
        self.zoom_widget.setTitle("Selected x: NA")

        # click handling (only inside plot area)
        self._scene = self.zoom_widget.plotItem.vb.scene()
        self._scene.sigMouseClicked.connect(self._on_plot_clicked)

        central_layout.addWidget(self.zoom_widget)
        central_layout.addWidget(self.elaborate_signal_btn)

        self.resize(800, 600)
        self.elaborate_signal_btn.clicked.connect(self.proceed_with_processing)

    def _on_plot_clicked(self, ev):
        # left click only
        """Convert a valid left click into a unique signal-sample index.
        
        Clicks outside the plot or outside the signal bounds are ignored. Accepted
        indices are added to the selection and displayed as red markers.
        """
        if ev.button() != Qt.MouseButton.LeftButton:
            return

        # ensure click is inside the ViewBox (plot area)
        vb = self.zoom_widget.plotItem.vb
        if not vb.sceneBoundingRect().contains(ev.scenePos()):
            return

        # map click position to data coordinates
        mouse_point = vb.mapSceneToView(ev.scenePos())
        x = mouse_point.x()

        # we want selection along the signal x-axis as index
        x_idx = int(round(x))
        if x_idx < 0 or x_idx >= len(self.signal):
            return

        # avoid duplicates (optional)
        if x_idx in self.selected_x:
            return

        self.selected_x.append(x_idx)

        # update visible red markers on the curve
        pts = [{"pos": (xi, float(self.signal[xi]))} for xi in self.selected_x]
        self.selected_scatter.setData(pts)

        # optional: show coordinates in title
        self.zoom_widget.setTitle(f"Selected x: {self.selected_x}")

    def proceed_with_processing(self):
        """Emit the selected baseline indices and close the selection window."""
        self.points_selected_signal.emit(self.selected_x)
        self.close()


def change_point_detector(signal):
    # Detect structural changes to identify approximately stable signal intervals.
    """Detect candidate structural changes in a one-dimensional signal.
    
    A radial-basis-function KernelCPD model is fitted and configured to return 27
    breakpoints. The function is intended as a diagnostic aid and also displays
    the detected segments.
    
    Returns
    -------
    list[int]
        End indices of the detected signal segments.
    """
    model = rpt.KernelCPD(kernel="rbf").fit(signal.reshape(-1, 1))
    n_bkps = 27  # Historical diagnostic default; callers should validate it for their data.

    change_points = model.predict(n_bkps=n_bkps)

    print("Change points:", change_points)

    # Visualizza
    rpt.display(signal, change_points)
    plt.title("Change point detection con KernelCPD")
    plt.show()

    return change_points


def lock_signal_to_one(signal, selected_points):
    """Estimate a smooth multiplicative baseline from user-selected reference points.
    
    For every selected point, up to ten preceding samples are collected and used
    to fit a fourth-order polynomial over the complete signal.
    
    Returns
    -------
    numpy.ndarray
        Polynomial baseline evaluated at every signal sample.
    """
    indices_to_fit = []
    values_to_fit = []
    for point in selected_points:
        if point - 10 < 0:
            indices_to_add = np.arange(0, point)
        else:
            indices_to_add = np.arange(point - 10, point)
        values_to_add = signal[indices_to_add]
        indices_to_fit.extend(indices_to_add)
        values_to_fit.extend(values_to_add)
    indices_to_fit = np.array(indices_to_fit)
    values_to_fit = np.array(values_to_fit)

    coeffs = np.polyfit(indices_to_fit, values_to_fit, 4)
    polynomial = np.poly1d(coeffs)

    x_full = np.arange(len(signal))
    baseline = polynomial(x_full)

    return baseline


def remove_image_baseline(stack, selected_points):
    # Output: array della stessa forma
    """Normalize every pixel signal in a time-resolved image stack by its fitted baseline.
    
    Pixels that are constant and equal to one are set to zero. Division is only
    performed where the polynomial baseline is non-zero.
    
    Parameters
    ----------
    stack : numpy.ndarray
        Image stack with shape ``(frames, height, width)``.
    selected_points : sequence[int]
        Temporal samples used to estimate each pixel baseline.
    
    Returns
    -------
    numpy.ndarray
        Baseline-corrected stack with ``float32`` dtype.
    """
    corrected_stack = np.zeros_like(stack, dtype=np.float32)

    height, width = stack.shape[1], stack.shape[2]

    for i in range(height):
        for j in range(width):
            # Segnale temporale del pixel (i, j)
            pixel_signal = stack[:, i, j]

            # Background pixels represented by a constant value of one are set to zero.
            if np.all(pixel_signal == 1):
                corrected_stack[:, i, j] = 0
                continue

            # Calcolo della baseline e normalizzazione
            bl = lock_signal_to_one(pixel_signal, selected_points)
            new_pixel_signal = np.divide(pixel_signal, bl, out=np.zeros_like(pixel_signal, dtype=np.float32), where=bl != 0)

            # Inserimento nel nuovo stack
            corrected_stack[:, i, j] = new_pixel_signal

    return corrected_stack


