import sys
import types

import numpy as np

# The numerical helpers are tested without requiring a Qt installation in CI.
qtcore = types.ModuleType("PyQt6.QtCore")


class _DummyThread:
    """Minimal stand-in used only while importing worker modules in tests."""


qtcore.QThread = _DummyThread
qtcore.pyqtSignal = lambda *args, **kwargs: None
pyqt6 = types.ModuleType("PyQt6")
pyqt6.QtCore = qtcore
sys.modules.setdefault("PyQt6", pyqt6)
sys.modules.setdefault("PyQt6.QtCore", qtcore)

from ftn_experiment_data_manager import characterize_data, choncator
from ftn_frequency_analysis import compute_signal_frequency
from ftn_stack_processing import apply_binning, compute_roi_coords


def test_frequency_estimation():
    """The FFT estimator should recover a synthetic 5 Hz oscillation."""
    sampling_rate = 996.3
    time = np.arange(0, 2, 1 / sampling_rate)
    signal = np.sin(2 * np.pi * 5 * time)
    frequency, _, _ = compute_signal_frequency(signal)
    assert abs(frequency - 5) < 0.6


def test_apply_binning_shape():
    """Spatial binning should reduce both image dimensions."""
    stack = np.arange(4 * 8 * 8, dtype=np.float32).reshape(4, 8, 8)
    assert apply_binning(stack, 2).shape == (4, 4, 4)


def test_compute_roi_coords():
    """ROI coordinates should be rounded to integer pixel coordinates."""
    class Point:
        def __init__(self, x, y):
            self._x = x
            self._y = y

        def x(self):
            return self._x

        def y(self):
            return self._y

    assert compute_roi_coords(Point(2.4, 3.6), Point(10.2, 11.8)) == (2, 4, 10, 12)


def test_characterize_data_extends_last_phase():
    """Missing phase labels should be assigned to the final available phase."""
    data = np.zeros((12, 2, 2), dtype=np.float32)
    info = {"pre stimulation frames": 4, "stimulation frames": 3, "repetitions": 1}
    updated, phases, is_pre, is_stim = characterize_data(data, info)
    assert is_pre and is_stim
    assert len(phases) == len(data)
    assert updated["stimulation frames"] == 8


def test_choncator_removes_stimulation_neighbours():
    """Stimulation frames and one neighbouring frame on each side are removed."""
    stack = np.arange(8)[:, None, None]
    phases = np.array([0, 0, 1, 1, 0, 0, 0, 0])
    filtered = choncator(stack, phases, 0, 8)
    assert filtered[:, 0, 0].tolist() == [0, 5, 6, 7]
