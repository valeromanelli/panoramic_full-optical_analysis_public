"""Continuous parametric surface sampling for exploratory legacy camera offsets.

The geometric heart (and its per-camera observation dictionaries) are not mutated.
A per-camera 2-D longitudinal/azimuth chart is used to avoid nearest-triangle
or nearest-vertex switching on irregular legacy ellipse meshes.  Only samples
inside the source chart's convex hull are considered observed.

Important: the inverse chart is a *manual registration* approximation, not a
physical camera extrinsic re-estimation.  Do not use unsupervised for quantitative
landmark comparison, particularly near the apex/caps or extreme tilt angles.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import Delaunay, QhullError


def _interp_camera_frame(mapping, camera_index, offset, mode, up, right, points,
                         rotate_vectors, center, lookup):
    keys = list(mapping)
    if not keys:
        empty = np.asarray([], dtype=np.intp)
        return empty, empty.astype(float), empty.astype(float), empty.astype(float), empty.astype(float)
    source_ids = np.fromiter((lookup[key] for key in keys), dtype=np.intp, count=len(keys))
    source = points[source_ids] - center
    initial = np.asarray([float(mapping[k]['weight']) for k in keys], dtype=float)
    angle_src = (np.degrees(np.arccos(np.clip(initial, 0, 1)))
                 if mode == 'calibrated' else
                 np.asarray([mapping[k]['angle_deg'] for k in keys], dtype=float))
    rows = np.asarray([mapping[k]['pixel'][0] for k in keys], dtype=float)
    cols = np.asarray([mapping[k]['pixel'][1] for k in keys], dtype=float)

    # An unshifted camera retains its exact historical vertex/pixel association.
    h, v = offset
    if not h and not v:
        return source_ids, rows, cols, initial, angle_src

    # Local right-handed frame about the longitudinal axis (legacy +Z).
    across = np.cross(up, right)
    across /= np.linalg.norm(across)
    xs = source @ right
    ys = source @ across
    theta_src = np.arctan2(ys, xs)
    theta_mid = np.angle(np.mean(np.exp(1j * theta_src)))

    # Using a radial length scale in millimetres/pixels allows triangulation
    # to treat circumferential and longitudinal directions comparably.
    radius = float(np.median(np.hypot(xs, ys)))
    if not np.isfinite(radius) or radius <= 1e-8:
        raise ValueError('Cannot parameterise camera observations on an axial chart.')

    def chart(relative):
        th = np.arctan2(relative @ across, relative @ right)
        th = np.angle(np.exp(1j * (th - theta_mid)))
        return np.column_stack((th * radius, relative @ up))

    src_uv = chart(source)
    target = points - center
    cam_radial = np.mean(source, axis=0)
    cam_radial -= np.dot(cam_radial, up) * up
    norm = np.linalg.norm(cam_radial)
    if norm <= 1e-8:
        cam_radial = np.array([np.cos(camera_index * np.pi / 2),
                               np.sin(camera_index * np.pi / 2), 0.0])
        cam_radial -= np.dot(cam_radial, up) * up
        norm = np.linalg.norm(cam_radial)
    cam_radial /= norm
    pitch_axis = np.cross(up, cam_radial)
    pitch_axis /= np.linalg.norm(pitch_axis)

    # Undo exactly the forward yaw/pitch adjustment defined by the UI controls.
    target = rotate_vectors(target, up, -h)
    target = rotate_vectors(target, pitch_axis, -v)
    tgt_uv = chart(target)

    # A single Delaunay chart provides continuous affine interpolation.
    # This avoids the k-NN neighbour-switch seams seen on remeshed surfaces.
    try:
        triang = Delaunay(src_uv, qhull_options='Qbb Qc Qz Q12')
    except QhullError as exc:
        raise ValueError(f'CAM{camera_index+1} mapping is too degenerate for continuous sampling') from exc
    simplex = triang.find_simplex(tgt_uv, tol=1e-10)
    inside = np.flatnonzero(simplex >= 0)
    if not inside.size:
        empty = np.asarray([], dtype=np.intp)
        return empty, empty.astype(float), empty.astype(float), empty.astype(float), empty.astype(float)

    simplex_ids = simplex[inside]
    triangle_idx = triang.simplices[simplex_ids]
    affine = triang.transform[simplex_ids]
    bary = np.einsum('nij,nj->ni', affine[:, :2, :], tgt_uv[inside] - affine[:, 2, :])
    coeffs = np.column_stack((bary, 1. - bary.sum(axis=1)))
    # Rounding-tolerance excursions stay bounded; strict outside is rejected.
    coeffs = np.clip(coeffs, 0., 1.)
    coeffs /= coeffs.sum(axis=1, keepdims=True)

    def interp(field):
        return np.einsum('ij,ij->i', field[triangle_idx], coeffs)

    return (inside.astype(np.intp), interp(rows), interp(cols),
            interp(initial), interp(angle_src))


def inverse_uv_samples(mesh, mappings, offsets, mode, metadata, *, vertices,
                       unit_axis, transverse_axis, rotate_vectors):
    """Return the five array fields expected by PreparedProjector per camera."""
    from panoramic.reconstruction.projection_fusion import normalized_camera_offsets
    offsets = normalized_camera_offsets(offsets)
    if len(mappings) != 4:
        raise ValueError('Expected four camera observation dictionaries')
    points = np.asarray(vertices, dtype=float)
    center = points.mean(axis=0)
    lookup = {tuple(p): i for i, p in enumerate(points)}
    results = []
    for cam, (base, offset) in enumerate(zip(mappings, offsets)):
        indices, rr, cc, ww, aa = _interp_camera_frame(
            base, cam, offset, mode, unit_axis, transverse_axis, points,
            rotate_vectors, center, lookup)
        results.append((indices, rr, cc, ww, aa))
    return results


def bilinear_finite(image, rr, cc, *, zero_is_invalid=False):
    """Continuous bilinear pixel interpolation preserving invalid/zero semantics.

    Only valid finite pixel contributions are renormalised; no extrapolation is
    performed outside the image. Both axes support a single-pixel dimension.
    """
    arr = np.asarray(image, dtype=float)
    if arr.ndim != 2:
        raise ValueError('Expected a 2-D camera map')
    y = np.asarray(rr, dtype=float)
    x = np.asarray(cc, dtype=float)
    if y.shape != x.shape:
        raise ValueError('Row/column coordinate arrays have different shapes')
    result = np.full(y.shape, np.nan, dtype=float)
    inside = np.isfinite(x) & np.isfinite(y) & (x >= 0) & (y >= 0) & (x <= arr.shape[1]-1) & (y <= arr.shape[0]-1)
    if not np.any(inside):
        return result
    i = np.flatnonzero(inside)
    yy, xx = y[i], x[i]
    y0 = np.floor(yy).astype(int)
    x0 = np.floor(xx).astype(int)
    y1 = np.minimum(y0 + 1, arr.shape[0] - 1)
    x1 = np.minimum(x0 + 1, arr.shape[1] - 1)
    ay, ax = yy - y0, xx - x0
    top = np.zeros(len(i), float)
    total = np.zeros(len(i), float)
    for row, col, weight in (
        (y0, x0, (1-ay) * (1-ax)),
        (y0, x1, (1-ay) * ax),
        (y1, x0, ay * (1-ax)),
        (y1, x1, ay * ax),
    ):
        v = arr[row, col]
        good = np.isfinite(v) & (weight > 0)
        if zero_is_invalid:
            good &= v != 0
        top += np.where(good, v * weight, 0.)
        total += np.where(good, weight, 0.)
    ok = total > 0
    result[i[ok]] = top[ok] / total[ok]
    return result
