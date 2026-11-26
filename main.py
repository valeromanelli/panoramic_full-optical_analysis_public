"""Start MappePanoramic (PyCharm Run Configuration: main.py).

Run from the repository root with `python main.py`.
"""
from __future__ import annotations
import sys
from pathlib import Path

# Import the application before making the QApplication, as in the original GUI.
from panoramic.gui_dependencies import QApplication, QFont, QIcon, Qt
from panoramic.ui.main_window import PanoramicMappingWindow


def main() -> int:
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    app = QApplication(sys.argv)
    app.setWindowIcon(QIcon(str(Path(__file__).resolve().parent / "logo optimap.png")))
    app.setStyle("Fusion")
    app.setFont(QFont("Arial", 11))
    window = PanoramicMappingWindow()
    window.show()
    return app.exec()



if __name__ == "__main__":
    sys.exit(main())
