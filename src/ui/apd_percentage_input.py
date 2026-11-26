"""APD input preserving Shift+Enter shortcut."""
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QDoubleSpinBox

class APDPercentageSpinBox(QDoubleSpinBox):
    """Keep the existing Shift+Enter analysis shortcut while APD% has focus."""
    def keyPressEvent(self, event):
        if (event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and
                event.modifiers() & Qt.KeyboardModifier.ShiftModifier):
            self.interpretText()  # Commit an edited percentage before extraction.
            self.window().extract_parameters()
            event.accept()
            return
        super().keyPressEvent(event)

