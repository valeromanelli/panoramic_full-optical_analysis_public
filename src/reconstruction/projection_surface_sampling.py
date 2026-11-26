"""Continuous inverse-surface reprojection for *manual* per-camera map offsets.

The zero-offset mapping remains bit-for-bit identical to the historical path.
For nonzero offsets, evaluate each destination vertex against a triangulated,
visible portion of the unmodified source surface instead of assigning source
vertices to the nearest destination vertex (which causes holes and streaks).

This is a surface-registration approximation, NOT physical camera translation,
ray-based occlusion recalculation, or an independent calibration.
"""
from __future__ import annotations

import numpy as np


def _triangle_indices(mesh):
    """Return explicit triangular faces from a PyVista or VTK PolyData."""
    if hasattr(mesh, 'faces'):
        stream = np.asarray(mesh.faces, dtype=np.int64)
    else:
        from vtk.util.numpy_support import vtk_to_numpy
        stream = vtk_to_numpy(mesh.GetPolys().GetData()).astype(np.int64)
    if stream.size == 0 or stream.size % 4 or np.any(stream.reshape(-1, 4)[:, 0] != 3):
        raise ValueError('Smooth offset reprojection requires a triangular surface mesh.')
    return stream.reshape(-1, 4)[:, 1:]


def _closest_barycentric(point, triangle):
    """Barycentric coordinates at a point known to lie within a triangle."""
    v0 = triangle[1] - triangle[0]
    v1 = triangle[2] - triangle[0]
    v2 = point - triangle[0]
    a = np.dot(v0, v0)
    b = np.dot(v0, v1)
    c = np.dot(v1, v1)
    d = np.dot(v2, v0)
    e = np.dot(v2, v1)
    denom = a * c - b * b
    if denom <= 1e-24:
        return None
    v = (c * d - b * e) / denom
    w = (a * e - b * d) / denom
    weights = np.maximum((1. - v - w, v, w), 0.)
    norm = float(np.sum(weights))
    return weights / norm if norm > 0 else None


def _make_locator(points, triangles):
    import vtk
    from vtk.util.numpy_support import numpy_to_vtk
    poly = vtk.vtkPolyData()
    vtkpts = vtk.vtkPoints()
    vtkpts.SetData(numpy_to_vtk(np.ascontiguousarray(points, dtype=np.float64), deep=True))
    poly.SetPoints(vtkpts)
    polys = vtk.vtkCellArray()
    for face in triangles:
        polys.InsertNextCell(3)
        for v in face:
            polys.InsertCellPoint(int(v))
    poly.SetPolys(polys)
    locator = vtk.vtkStaticCellLocator()
    locator.SetDataSet(poly)
    locator.BuildLocator()
    return locator, poly


def inverse_surface_samples(mesh, base_mapping, offsets, mode, metadata,
                            *, vertices, unit_axis, transverse_axis,
                            rotate_vectors):
    """Build dense shifted lookups: (ids, row, col, weight, incidence angle).

    A source triangle participates only when all its vertices were originally
    visible to that camera. A destination vertex is inverse-rotated to the
    source surface, located on a valid triangle, then gets barycentrically
    interpolated *fractional image coordinates*. This avoids nearest-vertex
    collisions and the resulting uncoloured strips. A conservative distance
    gate avoids extrapolating a texture across far-away/occluded regions.
    """
    import vtk
    pts = np.asarray(vertices, dtype=np.float64)
    faces = _triangle_indices(mesh)
    # Use the *whole* surface for closest-point queries. If we instead
    # restrict the locator to a camera's visible patch, a query outside that
    # patch snaps to its boundary and paints distant, unobserved myocardium.
    locator, _poly = _make_locator(pts, faces)
    index = {tuple(p): i for i, p in enumerate(pts)}
    centre = pts.mean(axis=0)
    up = unit_axis
    right = transverse_axis
    other = np.cross(up, right)
    extent = np.ptp(pts, axis=0)
    # The source and virtual surfaces need not coincide exactly (especially
    # on non-axisymmetric hearts), but a distant back-side match is unsafe.
    # Coordinate-unit independent: mesh is either mm, metres or pixels.
    max_distance = 0.20 * float(np.linalg.norm(extent))
    if max_distance <= 0:
        raise ValueError('Degenerate surface bounds')
    out = []
    for cam, (entries, (yaw, pitch)) in enumerate(zip(base_mapping, offsets)):
        if not entries:
            empty_i = np.empty(0, dtype=np.intp)
            empty_f = np.empty(0, dtype=float)
            out.append((empty_i, empty_f, empty_f, empty_f, empty_f))
            continue
        source_ids = np.fromiter((index[key] for key in entries), dtype=np.intp)
        source_rows = np.full(len(pts), np.nan)
        source_cols = np.full(len(pts), np.nan)
        source_weights = np.zeros(len(pts))
        source_angles = np.zeros(len(pts))
        for vid, entry in zip(source_ids, entries.values()):
            source_rows[vid] = entry['pixel'][0]
            source_cols[vid] = entry['pixel'][1]
            base = float(entry['weight'])
            source_weights[vid] = base
            source_angles[vid] = (float(np.degrees(np.arccos(np.clip(base, 0., 1.))))
                                  if mode == 'calibrated' else float(entry['angle_deg']))
        # If one camera was not moved, its original pixels, weights and
        # coverage must remain exactly the same even when other CAMs move.
        if not yaw and not pitch:
            out.append((source_ids.copy(),
                        source_rows[source_ids].copy(),
                        source_cols[source_ids].copy(),
                        source_weights[source_ids].copy(),
                        source_angles[source_ids].copy()))
            continue
        good = np.isfinite(source_rows)
        observed_triangles = np.all(good[faces], axis=1)
        if not np.any(observed_triangles):
            # A camera with insufficient triangulated support must not paint
            # another camera's region by extrapolating from isolated points.
            empty_i = np.empty(0, dtype=np.intp)
            empty_f = np.empty(0, dtype=float)
            out.append((empty_i, empty_f, empty_f, empty_f, empty_f))
            continue
        radial = np.mean(pts[source_ids] - centre, axis=0)
        radial -= np.dot(radial, up) * up
        if np.linalg.norm(radial) < 1e-8:
            radial = (right, other, -right, -other)[cam]
        radial = radial / np.linalg.norm(radial)
        pitch_axis = np.cross(up, radial)
        pitch_axis = pitch_axis / np.linalg.norm(pitch_axis)
        inverse = rotate_vectors(pts - centre, up, -yaw)
        inverse = rotate_vectors(inverse, pitch_axis, -pitch) + centre
        # Lookup is cached by the caller; per map only bilinear sampling runs.
        cell = vtk.vtkGenericCell()
        cell_id = vtk.mutable(0)
        sub_id = vtk.mutable(0)
        dist2 = vtk.mutable(0.)
        closest = [0., 0., 0.]
        out_ids = []
        out_r = []
        out_c = []
        out_w = []
        out_a = []
        for target_id, point in enumerate(inverse):
            locator.FindClosestPoint(point, closest, cell, cell_id, sub_id, dist2)
            distance = np.sqrt(float(dist2))
            if distance >= max_distance:
                continue
            face_id = int(cell_id)
            if not observed_triangles[face_id]:
                continue
            tri = faces[face_id]
            bary = _closest_barycentric(np.asarray(closest), pts[tri])
            if bary is None:
                continue
            conf = np.clip((max_distance - distance) / (0.5 * max_distance), 0., 1.)
            weight = float(np.dot(bary, source_weights[tri])) * conf
            if weight <= 0:
                continue
            out_ids.append(target_id)
            out_r.append(float(np.dot(bary, source_rows[tri])))
            out_c.append(float(np.dot(bary, source_cols[tri])))
            out_w.append(weight)
            out_a.append(float(np.dot(bary, source_angles[tri])))
        out.append((np.asarray(out_ids, dtype=np.intp),
                    np.asarray(out_r, dtype=np.float64),
                    np.asarray(out_c, dtype=np.float64),
                    np.asarray(out_w, dtype=np.float64),
                    np.asarray(out_a, dtype=np.float64)))
    return out


def bilinear_valid_image(image, rows, cols, *, zero_is_invalid=False):
    """Bilinear scalar-image sample without NaN/invalid-zero contamination.

    A pixel is valid only if its observed bilinear footprint has sufficient
    finite support. Never interpret zeros in APA/APD/TTP as real measurements.
    """
    im = np.asarray(image, dtype=np.float64)
    if im.ndim != 2:
        raise ValueError('Expected 2D scalar camera map')
    h, w = im.shape
    rows = np.asarray(rows, dtype=np.float64)
    cols = np.asarray(cols, dtype=np.float64)
    out = np.full(rows.shape, np.nan, dtype=np.float64)
    ok = (np.isfinite(rows) & np.isfinite(cols) &
          (rows >= 0) & (rows <= h - 1) &
          (cols >= 0) & (cols <= w - 1))
    if not np.any(ok):
        return out
    local_rows = rows[ok]
    local_cols = cols[ok]
    r0 = np.floor(local_rows).astype(np.intp)
    c0 = np.floor(local_cols).astype(np.intp)
    r1 = np.minimum(r0 + 1, h - 1)
    c1 = np.minimum(c0 + 1, w - 1)
    dr = local_rows - r0
    dc = local_cols - c0
    weights = ((1 - dr) * (1 - dc), (1 - dr) * dc,
               dr * (1 - dc), dr * dc)
    positions = ((r0, c0), (r0, c1), (r1, c0), (r1, c1))
    numerator = np.zeros(len(local_rows), dtype=np.float64)
    denominator = np.zeros(len(local_rows), dtype=np.float64)
    for weight, (r, c) in zip(weights, positions):
        value = im[r, c]
        valid = np.isfinite(value)
        if zero_is_invalid:
            valid &= (value != 0)
        numerator += weight * np.where(valid, value, 0.)
        denominator += weight * valid
    # Keep true boundaries invalid if the underlying image is predominantly
    # missing; valid pixels within the bilinear footprint are renormalised.
    good = denominator >= 0.5
    data = np.full(len(local_rows), np.nan)
    data[good] = numerator[good] / denominator[good]
    out[ok] = data
    return out
