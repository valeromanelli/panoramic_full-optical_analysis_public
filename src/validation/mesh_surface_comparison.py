"""Additional triangle-surface statistics for the *full*, uncut Mesh 1/2 pair.

Keeps existing compare_meshes() voxel, registration and distance algorithms
unchanged. Mirrors the ASSD/RMS/HD95/Surface Dice definitions in the heart-only
comparison, but does NOT exclude caps because this is the uncut full-surface mode.
All distances are in millimetres, angles are not changed, and inputs are read-only.
"""
from __future__ import annotations

import numpy as np
import vtk
from vtk.util.numpy_support import numpy_to_vtk


def _sample_area(points, faces, count, seed):
    tri = np.asarray(points, float)[np.asarray(faces, dtype=np.int64)]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = 0.5 * np.linalg.norm(cross, axis=1)
    total = float(area.sum())
    if not np.isfinite(total) or total <= 0:
        raise ValueError('Surface is degenerate')
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(area), size=count, replace=True, p=area / total)
    u = np.sqrt(rng.random(count))
    v = rng.random(count)
    t = tri[chosen]
    samples = ((1-u)[:, None] * t[:, 0] + (u*(1-v))[:, None] * t[:, 1]
               + (u*v)[:, None] * t[:, 2])
    return samples, total


def _poly_at_points(mesh, points):
    out = vtk.vtkPolyData()
    out.DeepCopy(mesh.polydata_mm)
    vtk_pts = vtk.vtkPoints()
    vtk_pts.SetData(numpy_to_vtk(np.ascontiguousarray(points, np.float64), deep=True))
    out.SetPoints(vtk_pts)
    out.Modified()
    return out


def full_mesh_surface_metrics(fixed, moving, R, t, *, surface_samples=6000):
    """Compute comparable full-surface metrics for transformed Mesh 2 vs Mesh 1.

    Uses independent deterministic area-weighted samples, triangle surface
    closest distances (not vertex-vertex), and area-weighted Surface Dice.
    Does not mutate fixed or moving. The signed bias uses the same convention
    as heart-only: positive roughly corresponds to Mesh 1 outside Mesh 2.
    """
    if surface_samples < 100:
        raise ValueError('At least 100 surface samples per direction are needed')
    rotation = np.asarray(R, dtype=float)
    translation = np.asarray(t, dtype=float)
    if rotation.shape != (3, 3) or translation.shape != (3,):
        raise ValueError('Expected rotation 3x3 and translation (3,)')
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4) or not np.isclose(
            np.linalg.det(rotation), 1.0, atol=1e-4):
        raise ValueError('Expected a proper rigid rotation with no scaling')
    aligned_points = np.asarray(moving.points_mm, dtype=float) @ rotation.T + translation
    points1, area1 = _sample_area(fixed.points_mm, fixed.faces, surface_samples, 871)
    points2, area2 = _sample_area(aligned_points, moving.faces, surface_samples, 872)
    transformed = _poly_at_points(moving, aligned_points)
    distance_to_2 = vtk.vtkImplicitPolyDataDistance()
    distance_to_2.SetInput(transformed)
    distance_to_1 = vtk.vtkImplicitPolyDataDistance()
    distance_to_1.SetInput(fixed.polydata_mm)
    signed12 = np.array([distance_to_2.EvaluateFunction(p) for p in points1], dtype=float)
    signed21 = np.array([distance_to_1.EvaluateFunction(p) for p in points2], dtype=float)
    if not np.isfinite(signed12).all() or not np.isfinite(signed21).all():
        raise ValueError('Non-finite surface distance encountered')
    d12, d21 = np.abs(signed12), np.abs(signed21)
    result = {
        'surface_samples_per_direction': int(surface_samples),
        'surface_mesh1_area_mm2': area1,
        'surface_mesh2_area_mm2': area2,
        'surface_mesh1_to_mesh2_mean_mm': float(d12.mean()),
        'surface_mesh1_to_mesh2_median_mm': float(np.median(d12)),
        'surface_mesh1_to_mesh2_p95_mm': float(np.percentile(d12, 95)),
        'surface_mesh2_to_mesh1_mean_mm': float(d21.mean()),
        'surface_mesh2_to_mesh1_median_mm': float(np.median(d21)),
        'surface_mesh2_to_mesh1_p95_mm': float(np.percentile(d21, 95)),
        'surface_assd_mm': float((d12.mean() + d21.mean()) / 2.),
        'surface_symmetric_rms_mm': float(np.sqrt((np.mean(d12**2) + np.mean(d21**2)) / 2.)),
        'surface_hd95_mm': float(max(np.percentile(d12, 95), np.percentile(d21, 95))),
        'surface_mesh1_minus_mesh2_signed_bias_mm': float(
            (area1 * signed12.mean() - area2 * signed21.mean()) / (area1 + area2)),
    }
    for tol in (0.10, 0.25, 0.50):
        a = float(np.mean(d12 <= tol))
        b = float(np.mean(d21 <= tol))
        result[f'surface_dice_{tol:.2f}mm'] = (area1 * a + area2 * b) / (area1 + area2)
    return result
