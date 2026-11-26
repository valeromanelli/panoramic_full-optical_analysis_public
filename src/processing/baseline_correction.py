import sys
import numpy as np
import pyqtgraph
from PyQt6.QtCore import QThread, pyqtSignal, Qt
from PyQt6.QtWidgets import QMainWindow, QApplication, QWidget, QVBoxLayout, QPushButton
from matplotlib import pyplot as plt
#import ruptures as rpt
import pyqtgraph as pg


class ProcessImage1Thread(QThread):
    processing_finished_signal = pyqtSignal(object)
    def __init__(self, parent=None):
        super().__init__(parent)
        self.parent = parent

    def run(self):
        new_stack = remove_image_baseline(self.parent.selected_frames_im1, self.parent.selected_points[1])

        self.processing_finished_signal.emit(new_stack)

        self.quit()
        self.wait()


class ProcessImage2Thread(QThread):
    processing_finished_signal = pyqtSignal(object)
    def __init__(self, parent=None):
        super().__init__(parent)
        self.parent = parent

    def run(self):
        new_stack = remove_image_baseline(self.parent.selected_frames_im2, self.parent.selected_points[2])

        self.processing_finished_signal.emit(new_stack)

        self.quit()
        self.wait()


class ProcessImage3Thread(QThread):
    processing_finished_signal = pyqtSignal(object)
    def __init__(self, parent=None):
        super().__init__(parent)
        self.parent = parent

    def run(self):
        new_stack = remove_image_baseline(self.parent.selected_frames_im3, self.parent.selected_points[3])

        self.processing_finished_signal.emit(new_stack)

        self.quit()
        self.wait()


class ProcessImage4Thread(QThread):
    processing_finished_signal = pyqtSignal(object)
    def __init__(self, parent=None):
        super().__init__(parent)
        self.parent = parent

    def run(self):
        new_stack = remove_image_baseline(self.parent.selected_frames_im4, self.parent.selected_points[4])

        self.processing_finished_signal.emit(new_stack)

        self.quit()
        self.wait()


class SelectBaselinePointWindow(QMainWindow):
    points_selected_signal = pyqtSignal(list)
    def __init__(self, signal, x_min, width, cam_idx):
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
        self.points_selected_signal.emit(self.selected_x)
        self.close()


def change_point_detector(signal):
    # Identifica cambiamenti strutturali in un segnale per trovare tratti "stabili"
    model = rpt.KernelCPD(kernel="rbf").fit(signal.reshape(-1, 1))
    n_bkps = 27 # 27 perchè per il segnale su cui ho fatto le prove c'erano 13 potenziali d'azione visibili

    change_points = model.predict(n_bkps=n_bkps)

    print("Change points:", change_points)

    # Visualizza
    rpt.display(signal, change_points)
    plt.title("Change point detection con KernelCPD")
    plt.show()

    return change_points


def lock_signal_to_one(signal, selected_points):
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
    corrected_stack = np.zeros_like(stack, dtype=np.float32)

    height, width = stack.shape[1], stack.shape[2]

    for i in range(height):
        for j in range(width):
            # Segnale temporale del pixel (i, j)
            pixel_signal = stack[:, i, j]

            # Se il segnale è completamente piatto (1), lo mettiamo a zero
            if np.all(pixel_signal == 1):
                corrected_stack[:, i, j] = 0
                continue

            # Calcolo della baseline e normalizzazione
            bl = lock_signal_to_one(pixel_signal, selected_points)
            new_pixel_signal = np.divide(pixel_signal, bl, out=np.zeros_like(pixel_signal, dtype=np.float32), where=bl != 0)

            # Inserimento nel nuovo stack
            corrected_stack[:, i, j] = new_pixel_signal

    return corrected_stack


if __name__ == "__main__":

    class Window(QMainWindow):
        def __init__(self, signal, baseline):
            super().__init__()
            self.setWindowTitle("Signal Processing Example")
            self.setGeometry(100, 100, 800, 600)

            self.widget = pyqtgraph.PlotWidget()
            self.setCentralWidget(self.widget)

            self.widget.plot(signal, pen=pyqtgraph.mkPen(color='b', width=1.5))
            self.widget.plot(baseline, pen=pyqtgraph.mkPen(color='y', width=1.5), name='Baseline', alpha=0.5)


    # Esempio di utilizzo

    raw_signal = np.load("rawsignal_im1.npy")

    new_signal, baseline = process_signal_to_remove_baseline(raw_signal, use_savgol_filter=True)

    app = QApplication(sys.argv)
    window = Window(raw_signal, baseline)
    window.show()
    sys.exit(app.exec())

