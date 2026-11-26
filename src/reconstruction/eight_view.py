"""V5: eight calibrated silhouettes from a heart rotated on its cannula.

Camera rig is fixed. The *heart* rotates by +/-45 degrees around the normal
through the TOP ellipse center of the primary four-view reconstruction.
Original four time series are used for all electrophysiology; rotated TIFFs
supply only their first frame for geometric reconstruction.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import re
from types import SimpleNamespace

import cv2
import numpy as np
import tifffile
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree

import panoramic.reconstruction.calibrated_surface as calrec


def locate_rotated_tiffs(folder):
    """Strict CAM1..CAM4 lookup, without requiring experiment metadata TXT."""
    folder = Path(folder)
    if not folder.is_dir():
        raise ValueError(f'Rotated acquisition folder not found: {folder}')
    paths = {}
    for file in folder.iterdir():
        if not file.is_file() or file.suffix.lower() not in ('.tif', '.tiff') or file.name.startswith('._'):
            continue
        hit = re.search(r'CAM([1-4])(?!\d)', file.stem, re.IGNORECASE)
        if not hit:
            raise ValueError(f'TIFF without a valid CAM1..CAM4 label: {file.name}')
        idx = int(hit.group(1))
        if idx in paths:
            raise ValueError(f'Duplicate CAM{idx} files in {folder}')
        paths[idx] = file
    if set(paths) != {1, 2, 3, 4}:
        missing = sorted({1, 2, 3, 4} - set(paths))
        raise ValueError(f'Rotated folder must contain CAM1..CAM4 TIFFs; missing: {missing}')
    return [paths[i] for i in range(1, 5)]


def read_first_frame(path):
    """Read just the first TIFF page whenever TIFF storage permits it."""
    with tifffile.TiffFile(path) as tif:
        if not tif.pages:
            raise ValueError(f'Empty TIFF: {path}')
        frame = tif.pages[0].asarray()
    # Single-page TIFFs can occasionally store the complete 3D stack in one
    # page; in that case the decoder may need to read that page as a whole.
    if frame.ndim == 3:
        frame = frame[0]
    if frame.ndim != 2:
        raise ValueError(f'{path}: expected grayscale (Y,X) frame, got {frame.shape}')
    if frame.shape[0] <= 0 or frame.shape[1] <= 0:
        raise ValueError(f'Empty camera frame: {path}')
    return np.asarray(frame)


def preprocess_rotated_first_frames(rig, folder, binning):
    """Calibrated, per-camera independent rotated silhouettes.

    TIFF pixel coordinates remain unchanged. There is NO CAM1/CAM3 or
    CAM2/CAM4 pairing, horizontal flip, apex shift or multi-view pruning.
    This uses the exact same independent mask detector as the first view.
    """
    from panoramic.processing.stack_processing import independent_silhouette_masks

    paths = locate_rotated_tiffs(folder)
    native = [read_first_frame(p) for p in paths]
    rig.validate_acquisition([frame[None, :, :] for frame in native])
    binning = int(binning)
    if binning < 1:
        raise ValueError('Binning must be a positive integer')
    data = [cv2.resize(frame, (frame.shape[1] // binning,
                               frame.shape[0] // binning), interpolation=cv2.INTER_AREA)
            if binning != 1 else frame.copy() for frame in native]
    masks, report = independent_silhouette_masks(data)
    # Refuse to combine this acquisition with a legacy/paired segmentation.
    # Both four-view and rotated masks must share the same independent method.
    expected_method = 'independent_linear_and_log_otsu_seeded_hysteresis'
    if report.get('method') != expected_method:
        raise RuntimeError(
            'Rotated mask algorithm mismatch: expected the independent '
            'linear+log-Otsu segmentation in ftn_stack_processing.py, got '
            f"{report.get('method')!r}. Update both Python files before "
            'running eight-view reconstruction.'
        )
    print('[Rotated mask pipeline] Independent linear+log-Otsu segmentation '
          '(same as original four cameras); no mirroring, pairing, '
          'apex alignment or registration.', flush=True)
    cameras = [replace(cam.scaled(frame.shape), name=f'CAM{i+1}')
               for i, (cam, frame) in enumerate(zip(rig.cameras, data))]
    for i, mask in enumerate(masks):
        if np.count_nonzero(mask) < 10:
            raise ValueError(f'Rotated CAM{i+1}: independent segmentation empty')
    for name, row in report['cameras'].items():
        print('[Rotated independent masks] {}: Otsu={:.0f}, area={} px, '
              'components={}, touches_border={}'.format(
                  name, row['otsu_threshold'], row['foreground_pixels'],
                  row['retained_components'], row['touches_frame_border']),
              flush=True)
    translations = [[0, 0] for _ in range(4)]
    return dict(masks=masks, cameras=cameras, preview_frames=data,
                translations=translations, mask_report=report,
                paths=[str(x) for x in paths])



def cannula_from_first_reconstruction(metadata):
    """Top ellipse center and normal (toward cannula), both in camset world."""
    ell = np.asarray(metadata['ellipses_local'], dtype=float)
    if ell.ndim != 2 or ell.shape[1] != 6 or len(ell) < 2:
        raise ValueError('No elliptical ring metadata to locate cannula')
    center = np.asarray(metadata['centroid_world_metres'], dtype=float)
    up = np.asarray(metadata['longitudinal_world_direction'], dtype=float)
    right = np.asarray(metadata['transverse_right_world'], dtype=float)
    other = np.asarray(metadata['transverse_other_world'], dtype=float)
    up /= np.linalg.norm(up)
    if not np.all(np.isfinite(center)) or not np.all(np.isfinite(up)):
        raise ValueError('Invalid top ellipse/normal')
    # Longitudinal +up points toward the top in the V4 camera-up convention.
    z, xc, yc = ell[-1, :3]
    point = center + z * up + xc * right + yc * other
    return point, up


def rotation_matrix_about_cannula(axis, direction, angle_degrees=45.0):
    axis = np.asarray(axis, dtype=float)
    axis /= np.linalg.norm(axis)
    direction = str(direction).lower().strip()
    if direction not in ('clockwise', 'counterclockwise'):
        raise ValueError('Rotation direction must be clockwise or counterclockwise')
    if not (0 < float(angle_degrees) <= 180):
        raise ValueError('Rotation angle must be in (0,180] degrees')
    # Viewed from +axis looking toward the heart: right-hand positive is CCW.
    signed = -float(angle_degrees) if direction == 'clockwise' else float(angle_degrees)
    return Rotation.from_rotvec(np.deg2rad(signed) * axis).as_matrix(), signed


def move_point_cloud_back(points_b, center, rotation_a_to_b):
    points_b = np.asarray(points_b, dtype=float).reshape(-1, 3)
    center = np.asarray(center, dtype=float)
    return center + (points_b - center) @ rotation_a_to_b


def virtual_rotated_cameras(rotated_cameras, center, rotation_a_to_b):
    """Models that project heart in state A onto physical images of state B."""
    T_a_to_b = np.eye(4, dtype=float)
    T_a_to_b[:3, :3] = rotation_a_to_b
    T_a_to_b[:3, 3] = center - rotation_a_to_b @ center
    return [replace(cam, name=f'{cam.name}_ROT', extrinsic=cam.extrinsic @ T_a_to_b)
            for cam in rotated_cameras]


def reconstruct_eight(rig, primary_masks, rotated_folder, direction, binning=1,
                      axial_slices=100, radial_samples=88, angular_samples=80):
    """Two independent 4-view cloud reconstructions, rigid registration,
    cloud merge and final calibrated 8-silhouette elliptical surface fit.

    Returns final mesh, JSON-serializable metadata and preview/point-cloud
    arrays for optional QC and saving. Original rig is not mutated.
    """
    primary_masks = [np.asarray(m) for m in primary_masks]
    primary_cameras = rig.at_shapes([m.shape for m in primary_masks])
    primary_model = SimpleNamespace(cameras=primary_cameras)
    mesh_a, meta_a = calrec.reconstruct_ellipses(
        primary_model, primary_masks, axial_slices=axial_slices,
        radial_samples=radial_samples, angular_samples=angular_samples)
    center, axis = cannula_from_first_reconstruction(meta_a)
    rotated = preprocess_rotated_first_frames(rig, rotated_folder, binning)
    mesh_b, meta_b = calrec.reconstruct_ellipses(
        SimpleNamespace(cameras=rotated['cameras']), rotated['masks'],
        axial_slices=axial_slices, radial_samples=radial_samples,
        angular_samples=angular_samples)
    R, signed = rotation_matrix_about_cannula(axis, direction)
    points_a = np.asarray(mesh_a.points, dtype=np.float64)
    points_b_registered = move_point_cloud_back(mesh_b.points, center, R)
    merged_points = np.concatenate((points_a, points_b_registered), axis=0)
    # Independent cloud agreement: QC only. Do not use unconstrained ICP to
    # move the second cloud away from the known cannula axis.
    nn_a = cKDTree(points_a).query(points_b_registered, k=1)[0]
    nn_b = cKDTree(points_b_registered).query(points_a, k=1)[0]
    nn = np.concatenate((nn_a, nn_b))
    cloud_agreement = {'median_surface_distance_mm': float(np.median(nn) * 1000.),
                       'p95_surface_distance_mm': float(np.percentile(nn, 95) * 1000.),
                       'maximum_surface_distance_mm': float(np.max(nn) * 1000.)}
    virtual = virtual_rotated_cameras(rotated['cameras'], center, R)
    all_cameras = list(primary_cameras) + virtual
    all_masks = list(primary_masks) + list(rotated['masks'])
    mesh, meta = calrec.reconstruct_ellipses(
        SimpleNamespace(cameras=all_cameras), all_masks,
        axial_slices=axial_slices, radial_samples=radial_samples,
        angular_samples=angular_samples,
        center_hint=np.asarray(meta_a['centroid_world_metres']),
        axis_hint=np.asarray(meta_a['longitudinal_world_direction']),
        cloud_seed=merged_points, silhouette_tolerance_px=1)
    silhouette_iou = calrec.projected_silhouette_iou(mesh, all_cameras, all_masks)
    if min(silhouette_iou.values()) < 0.40:
        raise ValueError('Eight-view geometry incompatible with at least one camera '
                         f'(silhouette IoUs: {silhouette_iou}). Check rotation direction, '
                         'the 45° angle, the selected TIFFs and the cannula axis.')
    meta['silhouette_iou'] = {f'CAM{i}': silhouette_iou[f'CAM{i}'] for i in range(1, 5)}
    meta['rotated_silhouette_iou'] = {f'CAM{i}': silhouette_iou[f'CAM{i}_ROT']
                                       for i in range(1, 5)}
    meta['eight_view'] = {
        'method': 'two four-view ellipse point clouds; fixed-cannula inverse rotation; eight-view silhouette refit',
        'rotation_viewpoint': 'from above, on +upper-cap normal looking toward heart',
        'requested_direction': direction,
        'angle_degrees_nominal': 45.0,
        'signed_angle_about_cap_normal_degrees': float(signed),
        'rotation_axis_point_metres': center.tolist(),
        'rotation_axis_world_direction': axis.tolist(),
        'cloud_A_points': int(points_a.shape[0]),
        'cloud_B_registered_points': int(points_b_registered.shape[0]),
        'merged_cloud_points': int(merged_points.shape[0]),
        'registered_cloud_agreement': cloud_agreement,
        'rotated_tiff_paths': rotated['paths'],
        'rotated_processing_translations_xy': rotated['translations'],
        'rotated_mask_refinement': rotated['mask_report'],
        'source_A': meta_a, 'source_B': meta_b,
        'rotated_frames_used': [0, 0, 0, 0],
        'original_time_series_only_for_electrophysiology': True,
    }
    print('[8-view] registered clouds: '
          f"median distance {cloud_agreement['median_surface_distance_mm']:.3f} mm; "
          f"P95 {cloud_agreement['p95_surface_distance_mm']:.3f} mm")
    print('[8-view] silhouette IoU: '
          + ', '.join(f'{name}={value:.3f}' for name, value in silhouette_iou.items()))
    extras = {'cloud_A': points_a, 'cloud_B_registered': points_b_registered,
              'merged_cloud': merged_points, 'rotated_masks': rotated['masks'],
              'rotated_frames': rotated['preview_frames'],
              'rotated_virtual_cameras': virtual}
    return mesh, meta, extras
