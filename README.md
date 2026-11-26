# MappePanoramic

MappePanoramic is a software package for the analysis of fluorescence recordings acquired with four video cameras. It generates optical mapping maps and projects them onto the 3D mesh of the heart.

## Getting started

### Running from PyCharm

1. Open the repository root (`MappePanoramic/`) as a PyCharm project.
2. Select the Python interpreter of the project virtual environment.
3. Set **Script path** to `main.py` in the repository root.
4. Set **Working directory** to the repository root.
5. Run the `MappePanoramic` configuration.

### Running from a terminal

With the virtual environment activated:

```bash
cd path/to/MappePanoramic
python main.py
```

`main.py` is the only entry point for the graphical user interface (GUI).

## Repository structure

```text
MappePanoramic/
├── main.py                        # Single entry point for the GUI
├── panoramic/                     # Application code
│   ├── ui/                        # GUI: main window, Qt signals, visualization widgets, dialogs
│   ├── controllers/               # User workflows: ROI selection, maps, 3D reconstruction, projection
│   │   ├── acquisition.py
│   │   ├── mapping.py
│   │   ├── calibration.py
│   │   ├── reconstruction.py
│   │   └── projection.py
│   ├── analysis/                  # Map and activation parameters
│   ├── processing/                # Preprocessing, metadata, video handling
│   ├── calibration/               # Camera geometry and masks
│   ├── reconstruction/            # Mesh generation and projection methods
│   │   └── uncalibrated_loft.py   # Reconstruction algorithm without calibration (active)
│   └── validation/                # Numerical validation metrics
├── tests/                         # Tests and regression checks (not loaded by the GUI)
│   ├── run_checks.py
│   └── ...
├── requirements.txt               # Dependencies
└── logo optimap.png               # Original icon
```

## Testing

```bash
python tests/run_checks.py
python tests/check_projection_wiring.py --repo .
```

Some tests in `tests/` require `calibration.camset` and `rig_config.json`, which are not included in the public repository. Some original tests have incomplete fixtures and are not part of the standard headless test suite.

The GUI has been tested on Windows with PyQt6, VTK and PyVista using real acquisition data. The automated checks do not replace this test.

## Notes on the codebase

- The `legacy` modes shown in the GUI select the reconstruction method **without calibration**. They are part of the intended behaviour and must be retained.
- The keys `legacy` in the output files and in the internal state are unchanged, to keep exported data compatible.
- The structure and naming of the modules were reorganized. The bodies of the methods in the operational workflow are equivalent at the abstract syntax tree (AST) level to the original version.
- Obsolete launchers, experimental scripts and superseded modules have been removed. All retained tests are located in `tests/`.
