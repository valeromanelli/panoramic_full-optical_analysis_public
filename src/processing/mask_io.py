"""Versioned, lossless interchange for aligned four-camera processing masks.

Masks here belong to the *aligned, spatially binned* image plane.  They are
not the native-resolution/geometry-only masks produced by the 3-D mesher.
The translation vectors are applied to the ORIGINAL binned image stacks
exactly once; the TIFF masks are never translated again during import.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np
import tifffile

SCHEMA = 'mappe-panoramic-aligned-masks-v1'
METADATA_NAME = 'masks_metadata.json'
MASK_NAMES = tuple(f'CAM{i}_mask.tif' for i in range(1, 5))


@dataclass(frozen=True)
class MaskBundle:
    masks: tuple[np.ndarray, ...]
    translations: tuple[tuple[float, float], ...]
    y0: float | None
    binning: int
    calibrated: bool


def _validate_mask(mask, label):
    values = np.asarray(mask)
    if values.ndim != 2 or 0 in values.shape:
        raise ValueError(f'{label}: expected a non-empty 2D TIFF mask.')
    if not (np.issubdtype(values.dtype, np.integer) or
            np.issubdtype(values.dtype, np.floating) or values.dtype == bool):
        raise ValueError(f'{label}: mask must be numeric or boolean.')
    if not np.all(np.isfinite(values)):
        raise ValueError(f'{label}: mask contains non-finite values.')
    if not np.all((values == 0) | (values == 1) | (values == 255)):
        raise ValueError(f'{label}: mask must contain only 0, 1 or 255.')
    binary = (values > 0).astype(np.uint8) * 255
    if not np.any(binary):
        raise ValueError(f'{label}: mask is empty (no foreground pixels).')
    return binary


def validated_bundle(masks, translations, y0, binning, calibrated):
    if len(masks) != 4:
        raise ValueError('Exactly four camera masks (CAM1–CAM4) are required.')
    if len(translations) != 4:
        raise ValueError('Exactly four (dx, dy) translations are required.')
    checked_masks = tuple(_validate_mask(m, f'CAM{i}')
                          for i, m in enumerate(masks, 1))
    checked_translations = []
    for i, pair in enumerate(translations, 1):
        if len(pair) != 2:
            raise ValueError(f'CAM{i}: translation must be [dx, dy].')
        if not all(isinstance(x, (int, float, np.integer, np.floating)) and
                   math.isfinite(float(x)) for x in pair):
            raise ValueError(f'CAM{i}: translation components must be finite numbers.')
        checked_translations.append((float(pair[0]), float(pair[1])))
    if y0 is not None:
        if not isinstance(y0, (int, float, np.integer, np.floating)) or not math.isfinite(float(y0)):
            raise ValueError('y_0 must be a finite number or null.')
        y0 = float(y0)
    if isinstance(binning, bool) or int(binning) != binning or int(binning) < 1:
        raise ValueError('Spatial binning must be a positive integer.')
    if not isinstance(calibrated, bool):
        raise ValueError('Calibrated geometry flag must be boolean.')
    return MaskBundle(checked_masks, tuple(checked_translations), y0,
                      int(binning), calibrated)


def validate_compatibility(bundle, original_stacks, binning, calibrated):
    """Require identical aligned camera grids and processing mode.

    Intentionally do NOT resample masks: doing so could shift the analysis ROI
    and produce plausible-looking yet incorrect physiological maps.
    """
    if bundle.binning != binning:
        raise ValueError(f'Masks were saved with binning {bundle.binning}; current experiment uses {binning}.')
    if bundle.calibrated != bool(calibrated):
        raise ValueError('Masks were saved with a different calibrated/uncalibrated processing mode.')
    if len(original_stacks) != 4:
        raise ValueError('Load all four camera stacks before applying masks.')
    for i, (mask, stack) in enumerate(zip(bundle.masks, original_stacks), 1):
        shape = np.asarray(stack).shape
        if len(shape) != 3:
            raise ValueError(f'CAM{i}: expected a stack with (frames, height, width).')
        expected = (shape[1] // binning, shape[2] // binning)
        if mask.shape != expected:
            raise ValueError(f'CAM{i}: mask {mask.shape}, expected {expected} for current binning {binning}.')


def save_mask_bundle(folder, masks, translations, y0, binning, calibrated, *, overwrite=False):
    """Write four TIFFs and the aligned-geometry metadata as one logical set."""
    bundle = validated_bundle(masks, translations, y0, binning, calibrated)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    filenames = (*MASK_NAMES, METADATA_NAME)
    existing = [name for name in filenames if (folder / name).exists()]
    if existing and not overwrite:
        raise FileExistsError('Mask files already exist: ' + ', '.join(existing))
    metadata = {
        'schema': SCHEMA,
        'mask_coordinate_system': 'aligned_binned_image_plane',
        'binning': bundle.binning,
        'calibrated_geometry': bundle.calibrated,
        'translations': [list(pair) for pair in bundle.translations],
        'y_0': bundle.y0,
        'mask_files': list(MASK_NAMES),
        'mask_shapes': [list(mask.shape) for mask in bundle.masks],
        'mask_encoding': 'uint8: 0=background, 255=foreground',
    }
    # Fully construct and validate the set before publishing any file.
    with tempfile.TemporaryDirectory(prefix='.mask_export_', dir=folder) as tmp:
        temp_dir = Path(tmp)
        for name, mask in zip(MASK_NAMES, bundle.masks):
            tifffile.imwrite(temp_dir / name, mask, photometric='minisblack')
        (temp_dir / METADATA_NAME).write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        for name in filenames:
            os.replace(temp_dir / name, folder / name)
    return folder


def load_mask_bundle(folder):
    """Read an exact named set; other TIFFs and macOS ._ sidecars are ignored."""
    folder = Path(folder)
    meta_path = folder / METADATA_NAME
    try:
        metadata = json.loads(meta_path.read_text(encoding='utf-8'))
    except (OSError, ValueError) as exc:
        raise ValueError(f'Missing/invalid {METADATA_NAME}: {exc}') from exc
    if not isinstance(metadata, dict) or metadata.get('schema') != SCHEMA:
        raise ValueError('Unsupported mask metadata version. Use a Save Masks folder from this software.')
    if metadata.get('mask_coordinate_system') != 'aligned_binned_image_plane':
        raise ValueError('Unsupported mask coordinate system.')
    if metadata.get('mask_files') != list(MASK_NAMES):
        raise ValueError('Mask filenames do not match the CAM1–CAM4 metadata.')
    try:
        masks = [tifffile.imread(folder / name) for name in MASK_NAMES]
        bundle = validated_bundle(masks, metadata['translations'], metadata['y_0'],
                                  metadata['binning'], metadata['calibrated_geometry'])
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        raise ValueError(f'Invalid mask bundle: {exc}') from exc
    if metadata.get('mask_shapes') != [list(m.shape) for m in bundle.masks]:
        raise ValueError('The TIFF dimensions do not match the saved mask metadata.')
    return bundle
