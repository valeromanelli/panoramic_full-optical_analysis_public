"""Calibrated multi-view silhouettes WITH unmodified legacy mask corrections.

The input masks are the original result of create_masks() + align_masks_apex().
Each final pixel must have at least one plausible 3D position on its calibrated
camera ray that is compatible with >=2 of the other 3 silhouette cones.
This is a conservative leave-one-view-out geometric consistency filter; it
cannot fill holes or replace the original segmentation/convex-hull correction.
All masks are in the POST-translate_stack image coordinates; the caller must
supply active cameras with exactly the same image-plane translation.

This is not a photometric multi-view stereo method, and it cannot guarantee
removal of a droplet visible in multiple cameras.
"""
from __future__ import annotations
import numpy as np
import cv2


def _estimate_heart_center_and_extent(cameras, masks):
    """Triangulate silhouette-centroid rays; conservatively bound the heart."""
    A = np.zeros((3, 3), dtype=np.float64)
    b = np.zeros(3, dtype=np.float64)
    for cam, mask in zip(cameras, masks):
        y, x = np.nonzero(mask)
        if len(x) < 20:
            raise ValueError(f'{cam.name}: empty/too small historical mask')
        C, ray = cam.ray((float(np.mean(x)), float(np.mean(y))))
        proj = np.eye(3) - np.outer(ray, ray)
        A += proj
        b += proj @ C
    if np.linalg.cond(A) > 1e9:
        raise ValueError('Calibrated camera rays cannot determine heart position')
    center = np.linalg.solve(A, b)
    diameters = []
    for cam, mask in zip(cameras, masks):
        y, x = np.nonzero(mask)
        depth = float((cam.R @ center + cam.t)[2])
        if depth <= 0:
            raise ValueError(f'{cam.name}: estimated heart is behind the camera')
        diameters.extend(((float(x.max()-x.min()+1) * depth / cam.K[0, 0]),
                          (float(y.max()-y.min()+1) * depth / cam.K[1, 1])))
    # Generous sphere: this bounds search rays, it is NOT a heart shape prior.
    radius = max(1.0*max(diameters), 0.003)
    return center, radius


def _ray_directions(cam, xs, ys):
    pixels = np.column_stack([xs, ys]).astype(np.float64).reshape(-1, 1, 2)
    uv = cv2.undistortPoints(pixels, cam.K, cam.distortion).reshape(-1, 2)
    dirs_cam = np.column_stack([uv, np.ones(len(uv))])
    dirs_world = dirs_cam @ cam.R
    dirs_world /= np.linalg.norm(dirs_world, axis=1, keepdims=True)
    return dirs_world


def _points_supported_by_camera(points, cam, dilated_mask):
    uv, z = cam.project(points)
    x = np.rint(np.nan_to_num(uv[:, 0], nan=-99999)).astype(np.int64)
    y = np.rint(np.nan_to_num(uv[:, 1], nan=-99999)).astype(np.int64)
    h, w = dilated_mask.shape
    valid = (z > 0) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
    hits = np.zeros(len(points), dtype=bool)
    hits[valid] = dilated_mask[y[valid], x[valid]] > 0
    return hits


def calibrated_final_masks(legacy_masks, cameras, *, samples=48,
                           tolerance_px=1, min_other_views=3,
                           min_retained_fraction=0.75, chunk_pixels=700):
    """Return (final_masks_uint8_0_255, report) in original *registered* coords.

    No changes to original create_masks, align_masks_apex or remove_spikes.
    Calibration changes the resulting masks, not merely their diagnostics.
    For a seed pixel of CAMi, seek one 3D ray sample inside silhouettes of
    >=min_other_views other cameras. Dilations tolerate boundary quantisation.
    """
    if len(legacy_masks) != 4 or len(cameras) != 4:
        raise ValueError('Expected exactly four masks and calibrated cameras')
    if samples < 4 or not 1 <= min_other_views <= 3:
        raise ValueError('Invalid mask geometric consistency parameters')
    masks = [(np.asarray(mask) > 0).astype(np.uint8) for mask in legacy_masks]
    for i, (mask, cam) in enumerate(zip(masks, cameras)):
        if mask.shape != (cam.resolution[1], cam.resolution[0]):
            raise ValueError(f'CAM{i+1}: calibrated intrinsics and mask size mismatch')
    center, radius = _estimate_heart_center_and_extent(cameras, masks)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                 (2*tolerance_px+1, 2*tolerance_px+1))
    other_support = [cv2.dilate(m, k) if tolerance_px else m for m in masks]
    z_offsets = np.linspace(-radius, radius, samples)
    result = []
    report = {'method': 'legacy-mask-seeds + calibrated leave-one-out multi-view rays',
              'min_other_views': int(min_other_views),
              'boundary_tolerance_pixels': int(tolerance_px),
              'depth_samples': int(samples),
              'estimated_heart_center_world_metres': center.tolist(),
              'search_radius_metres': float(radius), 'cameras': {}}
    for i, (cam, mask) in enumerate(zip(cameras, masks)):
        ys, xs = np.nonzero(mask)
        kept = np.zeros(len(xs), dtype=bool)
        C = cam.center
        for start in range(0, len(xs), chunk_pixels):
            stop = min(start+chunk_pixels, len(xs))
            dirs = _ray_directions(cam, xs[start:stop], ys[start:stop])
            mid_depth = (center - C) @ dirs.T
            ray_distances = mid_depth[:, None] + z_offsets[None, :]
            ray_distances = np.maximum(ray_distances, 1e-5)
            pts = C[None, None, :] + dirs[:, None, :] * ray_distances[:, :, None]
            pts_flat = pts.reshape(-1, 3)
            support = np.zeros(len(pts_flat), dtype=np.uint8)
            for j, other_cam in enumerate(cameras):
                if i == j:
                    continue
                support += _points_supported_by_camera(pts_flat, other_cam,
                                                        other_support[j]).astype(np.uint8)
            kept[start:stop] = np.any(support.reshape(stop-start, samples)
                                      >= min_other_views, axis=1)
        ratio = float(kept.sum()/len(xs)) if len(xs) else 0.0
        report['cameras'][cam.name] = {
            'legacy_seed_pixels': int(len(xs)),
            'calibrated_mask_pixels': int(kept.sum()),
            'retained_fraction': ratio,
            'rejected_geometrically_inconsistent_pixels': int((~kept).sum()),
        }
        if ratio < min_retained_fraction:
            raise ValueError(
                f'{cam.name}: calibration/legacy-mask mismatch: retained {ratio:.1%} '
                f'of the silhouette (< {min_retained_fraction:.0%}). '
                'Check TIFF-to-CAM names, calibration ROI, legacy image translations, '
                'and mask contours. No partial mask was accepted.')
        final_mask = np.zeros_like(mask, dtype=np.uint8)
        final_mask[ys[kept], xs[kept]] = 255
        result.append(final_mask)
    return result, report
