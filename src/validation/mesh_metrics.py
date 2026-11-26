"""Rigid STL-to-calibrated-VTK alignment. All INTERNAL distances are millimetres.

Never change scale during registration. STL is assumed mm, calibrated VTK is m.
Dependencies: numpy, scipy, vtk (already installed with pyvista).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from itertools import permutations, product

import numpy as np
from scipy.spatial import cKDTree
import vtk
from vtk.util.numpy_support import vtk_to_numpy, numpy_to_vtk


@dataclass
class MeshData:
    path: Path
    polydata_mm: vtk.vtkPolyData
    points_mm: np.ndarray
    faces: np.ndarray
    original_units: str

    @property
    def centroid_mm(self):
        return np.mean(self.points_mm, axis=0)


def load_mesh(path: str | Path, units: str) -> MeshData:
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    ext = path.suffix.lower()
    if ext == '.stl':
        reader = vtk.vtkSTLReader()
    elif ext == '.vtk':
        reader = vtk.vtkPolyDataReader()
    elif ext == '.vtp':
        reader = vtk.vtkXMLPolyDataReader()
    elif ext == '.ply':
        reader = vtk.vtkPLYReader()
    else:
        raise ValueError('Supported formats: STL, VTK, VTP, PLY')
    reader.SetFileName(str(path))
    reader.Update()
    triangles = vtk.vtkTriangleFilter()
    triangles.SetInputConnection(reader.GetOutputPort())
    triangles.Update()
    poly = vtk.vtkPolyData()
    poly.DeepCopy(triangles.GetOutput())
    if not poly.GetPoints() or poly.GetNumberOfPolys() < 4:
        raise ValueError(f'No usable triangle surface: {path.name}')
    factor = {'mm': 1.0, 'm': 1000.0}.get(units)
    if factor is None:
        raise ValueError('Units must be mm or m')
    points = np.array(vtk_to_numpy(poly.GetPoints().GetData()), dtype=np.float64, copy=True) * factor
    if not np.all(np.isfinite(points)):
        raise ValueError('Non-finite vertices')
    conn = vtk_to_numpy(poly.GetPolys().GetData()).reshape(-1, 4)
    if not np.all(conn[:, 0] == 3):
        raise ValueError('Only triangular meshes supported')
    faces = np.asarray(conn[:, 1:], dtype=np.int64).copy()
    poly.GetPoints().SetData(numpy_to_vtk(points, deep=True))
    poly.Modified()
    return MeshData(path, poly, points, faces, units)


def area_sample(mesh: MeshData, count: int = 2500, seed: int = 1) -> np.ndarray:
    """Uniform area-weighted deterministic surface samples, not biased by vertices."""
    xyz = mesh.points_mm[mesh.faces]
    edges1, edges2 = xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0]
    areas = 0.5 * np.linalg.norm(np.cross(edges1, edges2), axis=1)
    if not np.isfinite(areas).all() or areas.sum() <= 0:
        raise ValueError('Degenerate mesh')
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(areas), size=count, replace=True, p=areas / areas.sum())
    u = np.sqrt(rng.random(count))
    v = rng.random(count)
    tri = xyz[idx]
    return ((1-u)[:, None]*tri[:, 0] + (u*(1-v))[:, None]*tri[:, 1]
            + (u*v)[:, None]*tri[:, 2])


def pca_frame(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    c = points.mean(axis=0)
    eig, vec = np.linalg.eigh(np.cov((points-c).T))
    frame = vec[:, np.argsort(eig)[::-1]]
    if np.linalg.det(frame) < 0:
        frame[:, -1] *= -1
    return c, frame


def _proper_axis_maps():
    for perm in permutations(range(3)):
        for signs in product((-1., 1.), repeat=3):
            matrix = np.zeros((3, 3))
            matrix[np.arange(3), perm] = signs
            if np.linalg.det(matrix) > 0.5:
                yield matrix


def _kabsch(src: np.ndarray, dst: np.ndarray):
    ca, cb = src.mean(0), dst.mean(0)
    u, _, vh = np.linalg.svd((src-ca).T @ (dst-cb))
    rot = vh.T @ np.diag([1., 1., np.linalg.det(vh.T @ u.T)]) @ u.T
    return rot, cb - rot @ ca


def trimmed_icp(source: np.ndarray, target: np.ndarray, init_R: np.ndarray,
                init_t: np.ndarray, iterations: int = 28, fraction: float = .80):
    R, t = init_R.copy(), init_t.copy()
    tree = cKDTree(target)
    count = max(40, int(len(source) * fraction))
    prev = np.inf
    for _ in range(iterations):
        pts = source @ R.T + t
        distances, nn = tree.query(pts, k=1)
        keep = np.argpartition(distances, count-1)[:count]
        dr, dt = _kabsch(pts[keep], target[nn[keep]])
        R = dr @ R
        t = dr @ t + dt
        err = float(np.mean(distances[keep]**2))
        if abs(prev-err) < 1e-9:
            break
        prev = err
    return R, t


def symmetric_trimmed_error(src_transformed: np.ndarray, dst: np.ndarray,
                            trim: float = .85) -> float:
    a = cKDTree(dst).query(src_transformed, k=1)[0]
    b = cKDTree(src_transformed).query(dst, k=1)[0]
    ka = max(10, int(len(a)*trim))
    kb = max(10, int(len(b)*trim))
    return float(.5 * (np.mean(np.partition(a, ka-1)[:ka])
                        + np.mean(np.partition(b, kb-1)[:kb])))


def automatic_candidates(source: MeshData, reference: MeshData, n_candidates: int = 8):
    """24 proper PCA orientations + trimmed rigid ICP. No reflections/scaling.

    Scores do not establish anatomical orientation. A human MUST inspect apex.
    """
    s = area_sample(source, 2400, 151)
    f = area_sample(reference, 2400, 152)
    cs, Fs = pca_frame(s)
    cf, Ff = pca_frame(f)
    coarse = []
    for idn, P in enumerate(_proper_axis_maps()):
        R = Ff @ P @ Fs.T
        t = cf - R @ cs
        R, t = trimmed_icp(s, f, R, t, iterations=16, fraction=.78)
        score = symmetric_trimmed_error(s @ R.T + t, f)
        coarse.append((score, idn, R, t))
    coarse.sort(key=lambda x: x[0])
    refined = []
    for score, idn, R, t in coarse[:min(12, len(coarse))]:
        R, t = trimmed_icp(s, f, R, t, iterations=42, fraction=.80)
        score = symmetric_trimmed_error(s @ R.T + t, f)
        if all(np.degrees(np.arccos(np.clip((np.trace(R @ c['R'].T)-1)/2, -1, 1))) > 8
               for c in refined):
            refined.append(dict(R=R, t=t, score=score, source_pca_candidate=idn))
    refined.sort(key=lambda c: c['score'])
    return refined[:n_candidates]


def alignment_axis(R: np.ndarray, axis: int, *, frame: str = 'world',
                   pca_axes: np.ndarray | None = None) -> np.ndarray:
    """Unit-length Mesh 1/world-space axis for both rotation and translation.

    World XYZ: fixed Mesh 1 axes.
    Local XYZ: Mesh 2 source-file XYZ carried by its current rotation.
    PCA XYZ: Mesh 2 source geometry principal axes carried by its rotation.

    The same basis is used by the visualisation and by manual corrections;
    translating never changes R, while rotating changes the local/PCA axes.
    """
    R = np.asarray(R, dtype=np.float64).reshape(3, 3)
    if not np.all(np.isfinite(R)):
        raise ValueError('Non-finite rotation matrix')
    if axis not in (0, 1, 2):
        raise ValueError('Axis must be X, Y or Z')
    if frame == 'world':
        direction = np.eye(3, dtype=float)[:, axis]
    elif frame == 'local':
        direction = R[:, axis]
    elif frame == 'pca':
        if pca_axes is None:
            raise ValueError('PCA axes are required in PCA frame')
        B = np.asarray(pca_axes, dtype=float)
        if (B.shape != (3, 3) or not np.all(np.isfinite(B))
                or not np.allclose(B.T @ B, np.eye(3), atol=1e-5)
                or np.linalg.det(B) < 0.999):
            raise ValueError('Invalid orthonormal PCA axes')
        direction = R @ B[:, axis]
    else:
        raise ValueError(f'Unknown alignment frame: {frame}')
    norm = float(np.linalg.norm(direction))
    if not np.isfinite(norm) or norm < 1e-12:
        raise ValueError('Invalid zero-length axis')
    return direction / norm


def shift_translation(R: np.ndarray, t: np.ndarray, axis: int, offset_mm: float,
                      *, frame: str = 'world',
                      pca_axes: np.ndarray | None = None) -> np.ndarray:
    """Translate Mesh 2 by offset_mm along the selected world/local/PCA axis.

    ``R`` stays unchanged and the supplied ``t`` is not modified in-place.
    Internal pose units and offsets are always millimetres.
    """
    if not np.isfinite(offset_mm):
        raise ValueError('Translation offset must be finite')
    t = np.asarray(t, dtype=np.float64).reshape(3)
    if not np.all(np.isfinite(t)):
        raise ValueError('Non-finite translation')
    return t + float(offset_mm) * alignment_axis(R, axis, frame=frame, pca_axes=pca_axes)


def shift_rotation(R: np.ndarray, t: np.ndarray, source_center: np.ndarray,
                   axis: int, angle_deg: float, *, frame: str = 'world',
                   pca_axes: np.ndarray | None = None):
    """Rotate Mesh 2 about its CURRENT centroid in Mesh 1 coordinates.

    ``frame='world'`` uses Mesh 1/world XYZ. ``frame='local'`` uses Mesh 2's
    source-file XYZ, carried by the current R. ``frame='pca'`` uses the
    source mesh's principal directions (columns of pca_axes), likewise carried
    by R. Only the axis direction changes; the pivot, scale and units do not.

    Backwards-compatible with existing 5-argument world-axis callers.
    """
    from scipy.spatial.transform import Rotation

    R = np.asarray(R, dtype=float).reshape(3, 3)
    t = np.asarray(t, dtype=float).reshape(3)
    center = np.asarray(source_center, dtype=float).reshape(3)
    if axis not in (0, 1, 2):
        raise ValueError('Rotation axis must be X, Y or Z')
    if not np.isfinite(angle_deg):
        raise ValueError('Rotation angle must be finite')
    world_axis = alignment_axis(R, axis, frame=frame, pca_axes=pca_axes)
    incremental = Rotation.from_rotvec(np.deg2rad(angle_deg) * world_axis).as_matrix()
    current_pivot = R @ center + t
    new_R = incremental @ R
    # Preserve exactly the same world-space centroid after rotation.
    new_t = current_pivot - new_R @ center
    return new_R, new_t


def diagnostics(source_sample: np.ndarray, target_sample: np.ndarray, R: np.ndarray, t: np.ndarray):
    transformed = source_sample @ R.T + t
    d1 = cKDTree(target_sample).query(transformed, k=1)[0]
    d2 = cKDTree(transformed).query(target_sample, k=1)[0]
    return {'source_to_reference_median_mm': float(np.median(d1)),
            'source_to_reference_p95_mm': float(np.percentile(d1, 95)),
            'reference_to_source_median_mm': float(np.median(d2)),
            'reference_to_source_p95_mm': float(np.percentile(d2, 95)),
            'symmetric_trimmed_mean_mm': symmetric_trimmed_error(transformed, target_sample)}


def camera_up_from_camset(path: str | Path) -> np.ndarray:
    """Calibrated vertical vector in world coordinates (the project up axis)."""
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    vecs = []
    for name in ('CAM1', 'CAM2', 'CAM3', 'CAM4'):
        E = np.asarray(data['cams'][name]['ext'], dtype=float)
        if E.shape != (4, 4):
            raise ValueError(f'{name}: invalid camset extrinsic')
        vecs.append(E[:3, :3].T @ np.array([0., -1., 0.]))
    up = np.mean(vecs, axis=0)
    norm = np.linalg.norm(up)
    if norm < 1e-6:
        raise ValueError('Camera up directions are inconsistent')
    return up / norm


def save_alignment(source: MeshData, reference: MeshData, secondary: MeshData | None,
                   R: np.ndarray, t: np.ndarray, outdir: str | Path,
                   camset_path: str | Path | None = None):
    outdir = Path(outdir).expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    stem = f'{source.path.stem}_aligned_to_{reference.path.stem}'
    target = outdir / (stem + '.vtk')
    info_path = outdir / (stem + '_transform.json')
    if target.exists() or info_path.exists():
        raise FileExistsError('Output already exists: choose an empty directory or move the previous result')
    transformed_mm = source.points_mm @ R.T + t
    transformed_m = transformed_mm * .001
    poly = vtk.vtkPolyData()
    poly.DeepCopy(source.polydata_mm)
    poly.GetPoints().SetData(numpy_to_vtk(transformed_m.astype(np.float64), deep=True))
    poly.Modified()
    writer = vtk.vtkPolyDataWriter()
    writer.SetFileName(str(target))
    writer.SetInputData(poly)
    writer.SetFileTypeToBinary()
    if writer.Write() != 1:
        raise OSError(f'Cannot save mesh to {target}')
    t_mm = np.eye(4)
    t_mm[:3, :3] = R
    t_mm[:3, 3] = t
    t_m = np.eye(4)
    t_m[:3, :3] = R * .001
    t_m[:3, 3] = t * .001
    data = {'source_stl': str(source.path), 'reference_calibrated_vtk': str(reference.path),
            'secondary_calibrated_vtk': str(secondary.path) if secondary else None,
            'camset': str(Path(camset_path).resolve()) if camset_path else None,
            'saved_utc': datetime.now(timezone.utc).isoformat(),
            'reference_world_coordinates': 'camset world frame',
            'source_coordinates_unit': source.original_units,
            'reference_coordinates_unit': reference.original_units,
            'output_mesh_unit': 'm',
            'method': 'user-reviewed rigid alignment (proper rotation + translation; no scale, no mirror)',
            'matrix_source_mm_to_reference_mm': t_mm.tolist(),
            'matrix_source_mm_to_reference_m': t_m.tolist(),
            'rotation_det': float(np.linalg.det(R)),
            'cad_plus_z_dot_camera_up': float(np.dot(R[:, 2], camera_up_from_camset(camset_path)))
                if camset_path else None,
            'scale_factor_applied_during_registration': 1.0,
            'note': 'Manual confirmation of apex / cannula correspondence is required. '
                    'Use this ONE transform for BOTH four-view and eight-view reconstructions.'}
    info_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')
    return target, info_path

# ---------------------------------------------------------------------------
# Integrated MappePanoramic validation: in-memory meshes and physical metrics.
# These functions do not alter the imaging / reconstruction pipeline.
# ---------------------------------------------------------------------------

def mesh_from_calibrated_polydata(polydata, name: str) -> MeshData:
    """Copy an in-memory calibrated PyVista/VTK mesh (metres) into mm."""
    triangles = vtk.vtkTriangleFilter()
    triangles.SetInputData(polydata)
    triangles.Update()
    poly = vtk.vtkPolyData()
    poly.DeepCopy(triangles.GetOutput())
    if poly.GetNumberOfPolys() < 4 or poly.GetPoints() is None:
        raise ValueError('Reconstructed mesh has no usable triangular surface')
    vertices = np.array(vtk_to_numpy(poly.GetPoints().GetData()), dtype=np.float64, copy=True) * 1000.
    cells = vtk_to_numpy(poly.GetPolys().GetData()).reshape(-1, 4)
    if not np.all(cells[:, 0] == 3) or not np.isfinite(vertices).all():
        raise ValueError('Mesh has invalid triangles or non-finite vertices')
    faces = np.array(cells[:, 1:], dtype=np.int64, copy=True)
    poly.GetPoints().SetData(numpy_to_vtk(vertices, deep=True))
    poly.Modified()
    return MeshData(Path(name), poly, vertices, faces, 'm')


def transformed_polydata(source: MeshData, R, t) -> vtk.vtkPolyData:
    """Physical STL in reference coordinates, millimetres, never scaled."""
    poly = vtk.vtkPolyData()
    poly.DeepCopy(source.polydata_mm)
    xyz = source.points_mm @ np.asarray(R).T + np.asarray(t)
    poly.GetPoints().SetData(numpy_to_vtk(xyz.astype(np.float64), deep=True))
    poly.Modified()
    return poly


def mesh_volume_mm3(polydata: vtk.vtkPolyData) -> float:
    props = vtk.vtkMassProperties()
    props.SetInputData(polydata)
    props.Update()
    return float(props.GetVolume())


def _voxel_occupancy(polydata: vtk.vtkPolyData, origin, dimensions, spacing):
    """Fill closed triangulated surface into a common binary voxel lattice.

    vtkImageStencil uses a closed surface and includes a voxel when its centre
    is inside. Both surfaces use exactly the same origin and spacing.
    """
    image = vtk.vtkImageData()
    image.SetOrigin(*origin)
    image.SetSpacing(spacing, spacing, spacing)
    image.SetDimensions(*dimensions)
    image.AllocateScalars(vtk.VTK_UNSIGNED_CHAR, 1)
    vtk_to_numpy(image.GetPointData().GetScalars()).fill(1)

    surface_stencil = vtk.vtkPolyDataToImageStencil()
    surface_stencil.SetInputData(polydata)
    surface_stencil.SetOutputOrigin(*origin)
    surface_stencil.SetOutputSpacing(spacing, spacing, spacing)
    surface_stencil.SetOutputWholeExtent(image.GetExtent())
    surface_stencil.Update()

    stencil = vtk.vtkImageStencil()
    stencil.SetInputData(image)
    stencil.SetStencilConnection(surface_stencil.GetOutputPort())
    stencil.ReverseStencilOff()
    stencil.SetBackgroundValue(0)
    stencil.Update()
    return np.array(vtk_to_numpy(stencil.GetOutput().GetPointData().GetScalars()) > 0,
                    dtype=bool, copy=True)


def absolute_metrics(source: MeshData, recon: MeshData, R, t,
                     voxel_mm: float = .15, surface_samples: int = 4500):
    """Measure shape at a reviewed shared rigid pose.

    Returns volume / voxel overlap and triangle-surface distances in mm.
    Unlike ICP diagnostic distances, uses vtkImplicitPolyDataDistance against
    actual triangles rather than just nearest sampled points.
    """
    if not .075 <= voxel_mm <= .5:
        raise ValueError('Voxel resolution should be 0.075–0.5 mm')
    source_poly = transformed_polydata(source, R, t)
    target_poly = recon.polydata_mm
    original_volume = mesh_volume_mm3(source_poly)
    recon_volume = mesh_volume_mm3(target_poly)

    A = np.array(source_poly.GetBounds()).reshape(3, 2)
    B = np.array(target_poly.GetBounds()).reshape(3, 2)
    minimum = np.minimum(A[:, 0], B[:, 0]) - 2*voxel_mm
    maximum = np.maximum(A[:, 1], B[:, 1]) + 2*voxel_mm
    dims = tuple(int(np.ceil(d / voxel_mm)) + 1 for d in maximum - minimum)
    if np.prod(dims) > 4_000_000:
        raise ValueError('Voxel grid would be too large. Increase voxel step.')
    inside_A = _voxel_occupancy(source_poly, minimum, dims, voxel_mm)
    inside_B = _voxel_occupancy(target_poly, minimum, dims, voxel_mm)
    a = int(np.count_nonzero(inside_A))
    b = int(np.count_nonzero(inside_B))
    intersection = int(np.count_nonzero(inside_A & inside_B))
    union = a + b - intersection
    if a == 0 or b == 0 or union == 0:
        raise ValueError('Empty mesh occupancy. Check the mesh closure and alignment.')

    source_sample = area_sample(source, surface_samples, 142)
    target_sample = area_sample(recon, surface_samples, 143)
    st = source_sample @ np.asarray(R).T + np.asarray(t)
    # Distances to the *triangular mesh*, including sparse tips and caps.
    dist_to_ref = vtk.vtkImplicitPolyDataDistance()
    dist_to_ref.SetInput(target_poly)
    dist_to_source = vtk.vtkImplicitPolyDataDistance()
    dist_to_source.SetInput(source_poly)
    d_src_to_rec = np.array([abs(dist_to_ref.EvaluateFunction(p)) for p in st])
    d_rec_to_src = np.array([abs(dist_to_source.EvaluateFunction(p)) for p in target_sample])
    overlap_mm3 = intersection * voxel_mm**3
    result = {
        'voxel_spacing_mm': float(voxel_mm),
        'voxel_count': int(np.prod(dims)),
        'dice': 2*intersection/(a+b),
        'iou': intersection/union,
        'intersection_volume_mm3': overlap_mm3,
        'reference_volume_mm3': original_volume,
        'reconstruction_volume_mm3': recon_volume,
        'volume_difference_mm3': recon_volume - original_volume,
        'volume_difference_pct': 100*(recon_volume-original_volume)/original_volume,
        'false_positive_volume_mm3': (b-intersection)*voxel_mm**3,
        'missing_volume_mm3': (a-intersection)*voxel_mm**3,
        'reference_coverage_pct': 100*intersection/a,
        'reconstruction_precision_pct': 100*intersection/b,
        'stl_to_reconstruction_median_mm': float(np.median(d_src_to_rec)),
        'stl_to_reconstruction_mean_mm': float(np.mean(d_src_to_rec)),
        'stl_to_reconstruction_p95_mm': float(np.percentile(d_src_to_rec, 95)),
        'reconstruction_to_stl_median_mm': float(np.median(d_rec_to_src)),
        'reconstruction_to_stl_mean_mm': float(np.mean(d_rec_to_src)),
        'reconstruction_to_stl_p95_mm': float(np.percentile(d_rec_to_src, 95)),
        'surface_sample_count_per_direction': int(surface_samples),
        'orientation_verified_by_user': True,
    }
    return result


def compare_meshes(fixed: MeshData, moving: MeshData, R, t,
                   voxel_mm: float = .15, surface_samples: int = 4500) -> dict:
    """Metric names that treat both surfaces symmetrically.

    Mesh 1 (`fixed`) stays in place. Mesh 2 (`moving`) is transformed by
    x_mesh1_mm = R @ x_mesh2_mm + t, with det(R) = +1. No scale change.
    The returned distances, volume and overlap are in mm or mm³.
    """
    if np.asarray(R).shape != (3, 3) or np.asarray(t).shape != (3,):
        raise ValueError('Expected a 3x3 rotation and a 3-element translation')
    if not np.allclose(R.T @ R, np.eye(3), atol=1e-4) or not np.isclose(
            np.linalg.det(R), 1.0, atol=1e-4):
        raise ValueError('Alignment must be a proper rigid rotation (no mirror/scale)')
    old = absolute_metrics(moving, fixed, R, t, voxel_mm, surface_samples)
    one = old['reconstruction_volume_mm3']
    two = old['reference_volume_mm3']
    return {
        'voxel_spacing_mm': old['voxel_spacing_mm'],
        'voxel_count': old['voxel_count'],
        'dice': old['dice'],
        'iou': old['iou'],
        'mesh1_volume_mm3': one,
        'mesh2_volume_mm3': two,
        'mesh2_minus_mesh1_volume_mm3': two - one,
        'mesh2_minus_mesh1_pct_of_mesh1': 100.0 * (two-one) / one if one else None,
        'intersection_volume_mm3': old['intersection_volume_mm3'],
        'mesh1_only_volume_mm3': old['false_positive_volume_mm3'],
        'mesh2_only_volume_mm3': old['missing_volume_mm3'],
        'mesh1_coverage_pct': old['reconstruction_precision_pct'],
        'mesh2_coverage_pct': old['reference_coverage_pct'],
        'mesh1_to_mesh2_median_mm': old['reconstruction_to_stl_median_mm'],
        'mesh1_to_mesh2_mean_mm': old['reconstruction_to_stl_mean_mm'],
        'mesh1_to_mesh2_p95_mm': old['reconstruction_to_stl_p95_mm'],
        'mesh2_to_mesh1_median_mm': old['stl_to_reconstruction_median_mm'],
        'mesh2_to_mesh1_mean_mm': old['stl_to_reconstruction_mean_mm'],
        'mesh2_to_mesh1_p95_mm': old['stl_to_reconstruction_p95_mm'],
        'surface_sample_count_per_direction': old['surface_sample_count_per_direction'],
        'orientation_verified_by_user': old['orientation_verified_by_user'],
    }

# ---------------------------------------------------------------------------
# Heart-only validation. Additive to v5; legacy two-mesh metrics unchanged.
# ---------------------------------------------------------------------------
from scipy.spatial import ConvexHull


def infer_cad_cut_offset(full: MeshData, cut: MeshData, tolerance_mm: float = 0.005) -> dict:
    """Recover Fusion CAD translation from geometrically shared vertices.

    Cutting can shorten X, Y, Z or an oblique combination, depending on the
    printing/cannula pose.  Do not require *particular* coordinate extents to
    match (the old N20-only assumption was XY-equal and Z-shortened).

    The search tests each possible shortened axis, provided the other two
    extents are unchanged.  A high-consensus 3-D vertex match is required.
    The algorithm never applies rotation, reflection or scale adjustment.
    Some unmatched vertices are legitimate new cap vertices from Fusion.
    """
    F, C = np.asarray(full.points_mm, float), np.asarray(cut.points_mm, float)
    if len(C) < 20 or len(F) < len(C):
        raise ValueError('Mesh 3 has too few vertices or more vertices than Mesh 2.')

    tree_full = cKDTree(F)
    full_extents, cut_extents = np.ptp(F, axis=0), np.ptp(C, axis=0)
    results = []
    for free_axis in range(3):
        constrained = [j for j in range(3) if j != free_axis]
        # At least two axes must retain the same overall CAD extents, but
        # neither pair is privileged.  This is not a scale test alone;
        # exact vertex consensus is checked in 3-D below.
        if np.max(np.abs(full_extents[constrained] - cut_extents[constrained])) > tolerance_mm:
            continue
        base_shift = F.min(axis=0)[constrained] - C.min(axis=0)[constrained]
        projected_tree = cKDTree(F[:, constrained])
        k = min(8, len(F))
        distance, indices = projected_tree.query(C[:, constrained] + base_shift, k=k)
        if k == 1:
            distance, indices = distance[:, None], indices[:, None]
        near = distance < max(0.001, tolerance_mm / 3)
        if not np.any(near):
            continue
        differences = F[indices, free_axis] - C[:, None, free_axis]
        binned, counts = np.unique(np.round(differences[near], 4), return_counts=True)
        if len(counts) == 0:
            continue
        mode = float(binned[int(np.argmax(counts))])
        consensus = near & (np.abs(differences - mode) <= tolerance_mm)
        if int(consensus.any(axis=1).sum()) < .95 * len(C):
            continue
        delta = np.zeros(3, dtype=float)
        delta[constrained] = base_shift
        delta[free_axis] = float(np.median(differences[consensus]))
        distances = tree_full.query(C + delta, k=1)[0]
        matched = distances <= tolerance_mm
        results.append((float(np.mean(matched)), float(np.median(distances[matched])) if matched.any() else np.inf,
                        int(free_axis), delta, distances, matched))

    if not results:
        raise ValueError('Could not find a common CAD translation for Mesh 2 and Mesh 3. '
                         'Verify that they were exported in the same orientation and scale from Fusion.')
    results.sort(key=lambda x: (-x[0], x[1]))
    fraction, _, free_axis, delta, errors, matched = results[0]
    if fraction < .975 or np.percentile(errors, 95) > tolerance_mm:
        raise ValueError(f'Mesh 3 does not match Mesh 2 by translation: '
                         f'{fraction:.1%} of vertices match within {tolerance_mm:.3f} mm. '
                         'Check CAD geometry, units, and whether the cut introduced new surfaces.')
    # Report the global maximum too; it can be larger than tolerance because
    # the cutting/export step generates vertices which did not exist before.
    return dict(offset_mm=delta, n_vertices=len(C), matches=int(np.sum(matched)),
                matched_fraction=float(fraction),
                rms_mm=float(np.sqrt(np.mean(errors[matched]**2))),
                p95_mm=float(np.percentile(errors[matched],95)),
                max_mm=float(errors[matched].max()),
                unmatched_vertices=int(np.sum(~matched)),
                unmatched_max_distance_mm=float(errors[~matched].max()) if (~matched).any() else 0.,
                tolerance_mm=float(tolerance_mm),
                shortened_axis='XYZ'[free_axis],
                method='orientation-independent CAD common-vertex translation (no rotation/scale)')


def _detect_exact_cad_cap(cut: MeshData) -> dict | None:
    """Find a genuine planar cap by clustering consistently oriented facets.

    This avoids bias from the older hull refinement's deliberately broad
    (1% diagonal) tolerance, which may mix near-cap *curved* triangles into
    the plane and move the cut.  Candidate faces must be coplanar to sub-
    micron precision and form an external supporting plane.
    """
    V, F = cut.points_mm, cut.faces
    triangles = V[F]
    crosses = np.cross(triangles[:,1]-triangles[:,0], triangles[:,2]-triangles[:,0])
    magnitudes = np.linalg.norm(crosses, axis=1)
    areas = magnitudes * 0.5
    normals = crosses / np.maximum(magnitudes[:,None], 1e-30)
    centers = triangles.mean(axis=1)
    positive = areas > 1e-12
    if positive.sum() < 20:
        return None
    bins, assignment = np.unique(np.round(normals[positive], 2), axis=0,
                                 return_inverse=True)
    face_areas = areas[positive]
    area_sums = np.bincount(assignment, weights=face_areas)
    src_idx = np.flatnonzero(positive)
    best = None
    for key in np.argsort(area_sums)[::-1][:20]:
        if area_sums[key] < 0.005 * areas.sum():
            break
        seed_mask = src_idx[assignment == key]
        seed = np.sum(normals[seed_mask]*areas[seed_mask,None], axis=0)
        if np.linalg.norm(seed) < 1e-12:
            continue
        seed /= np.linalg.norm(seed)
        near_normal = normals @ seed > np.cos(np.deg2rad(3.))
        sd = centers @ seed
        ind = np.flatnonzero(near_normal & positive)
        if len(ind) < 10:
            continue
        order = np.argsort(sd[ind])
        ind = ind[order]
        sorted_weights = areas[ind]
        median_plane_offset = sd[ind[np.searchsorted(np.cumsum(sorted_weights),
                                                     0.5 * sorted_weights.sum())]]
        selected = near_normal & (np.abs(sd-median_plane_offset) < 0.055)
        if selected.sum() < 10:
            continue
        for iteration in range(6):
            weights = areas[selected]
            points = centers[selected]
            center = np.average(points, axis=0, weights=weights)
            _, _, vh = np.linalg.svd((points-center)*np.sqrt(weights[:,None]),
                                     full_matrices=False)
            n = vh[-1]
            if n@seed < 0:
                n = -n
            eps = 0.004 if iteration == 0 else 0.0004
            cos_angle = np.cos(np.deg2rad(2 if iteration == 0 else 1))
            refined = positive & (np.abs((centers-center)@n) < eps) & (normals@n > cos_angle)
            if refined.sum() < 10:
                break
            if np.array_equal(refined, selected):
                break
            selected = refined
        if selected.sum() < 10:
            continue
        weights = areas[selected]
        points = centers[selected]
        center = np.average(points,axis=0,weights=weights)
        _, _, vh = np.linalg.svd((points-center)*np.sqrt(weights[:,None]),
                                 full_matrices=False)
        n = vh[-1]
        if n@seed < 0:
            n = -n
        rms = float(np.sqrt(np.average(((points-center)@n)**2, weights=weights)))
        max_positive = float(np.max((V-center)@n))
        cap_area = float(weights.sum())
        if (rms > .001 or max_positive > .02 or
                cap_area < .01 * float(areas.sum())):
            continue
        info = dict(origin_mm=center, normal=n, planar_area_mm2=cap_area,
                    planar_rms_mm=rms, n_planar_faces=int(selected.sum()),
                    area_fraction=cap_area / float(areas.sum()),
                    max_positive_mm=max_positive,
                    method='high-precision planar STL cap (facet normals + weighted SVD)')
        if best is None or info['planar_area_mm2'] > best['planar_area_mm2']:
            best = info
    return best


def detect_cut_plane_reference(cut: MeshData, planar_tolerance_fraction: float = .01,
                               angle_deg: float = 25.0) -> dict:
    """Detect the largest planar supporting face on the *uncut-heart reference*.

    Based on compare_hearts_epicardium.py's convex-hull/planar-face refinement.
    Plane points to the DISCARDED side; heart remains in signed halfspace <= 0.
    """
    exact = _detect_exact_cad_cap(cut)
    if exact is not None:
        return exact
    # Backward-compatible fallback for less regular CAD surfaces.
    V, F = cut.points_mm, cut.faces
    tri = V[F]
    edges = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    magnitudes = np.linalg.norm(edges, axis=1)
    good = magnitudes > 1e-12
    centers = tri.mean(axis=1)
    areas = magnitudes * .5
    normals = edges / np.maximum(magnitudes[:, None], 1e-30)
    diag = np.linalg.norm(np.ptp(V, axis=0))
    tol = max(2e-5, planar_tolerance_fraction * diag)
    rng = np.random.default_rng(0)
    points = V if len(V) <= 25000 else V[rng.choice(len(V), 25000, replace=False)]
    hull = ConvexHull(points)
    eq = hull.equations
    _, unique_indices = np.unique(np.round(eq[:, :3], 2), axis=0, return_index=True)
    candidates = eq[unique_indices]
    support_counts = []
    for cand in candidates:
        sd = points @ cand[:3] + cand[3]
        support_counts.append(np.count_nonzero((sd <= tol) & (sd >= -tol)))
    chosen = []
    for idx in np.argsort(support_counts)[::-1]:
        n = candidates[idx, :3]
        if all(np.dot(n, candidates[j, :3]) < np.cos(np.deg2rad(3)) for j in chosen):
            chosen.append(int(idx))
        if len(chosen) >= 40:
            break
    best = None
    cosine = np.cos(np.deg2rad(angle_deg))
    for idx in chosen:
        n = candidates[idx, :3].copy()
        d = float(candidates[idx, 3])
        for _ in range(6):
            sd = centers @ n + d
            mask = good & (np.abs(sd) <= tol) & (np.abs(normals @ n) >= cosine)
            if np.count_nonzero(mask) < 10:
                break
            w = areas[mask]
            p = centers[mask]
            c = (p*w[:,None]).sum(axis=0) / w.sum()
            _,_,vt = np.linalg.svd((p-c)*np.sqrt(w[:,None]), full_matrices=False)
            nn = vt[-1]
            n = nn if nn @ n >= 0 else -nn
            n /= np.linalg.norm(n)
            d = -float(c @ n)
        else:
            sd = centers @ n + d
            mask = good & (np.abs(sd) <= tol) & (np.abs(normals @ n) >= cosine)
            if mask.sum() < 10:
                continue
            w = areas[mask]
            c = (centers[mask]*w[:,None]).sum(0)/w.sum()
            origin = c - (c @ n + d)*n
            # Require an actual supporting plane, not an internal flat pocket.
            max_positive = float(np.max((V - origin) @ n))
            if max_positive > max(.05, 2*tol):
                continue
            rms = float(np.sqrt(np.average(sd[mask]**2, weights=w)))
            candidate = dict(origin_mm=origin, normal=n, planar_area_mm2=float(w.sum()),
                             planar_rms_mm=rms, n_planar_faces=int(mask.sum()),
                             area_fraction=float(w.sum()/areas.sum()),
                             max_positive_mm=max_positive,
                             method='convex hull + area-weighted planar SVD (from epicardium script)')
            if best is None or candidate['planar_area_mm2'] > best['planar_area_mm2']:
                best = candidate
    if best is None or best['area_fraction'] < .01:
        raise ValueError('No reliable anatomical cutting plane detected. '
                         'Please check that Mesh 3 has a flat CAD cap.')
    return best


def registered_cut_plane(plane: dict, mesh3_offset_mm: np.ndarray,
                         R: np.ndarray, t: np.ndarray, trim_mm: float = 0.):
    """Cut plane in Mesh 1/world mm. Trim moves inward into anatomical heart."""
    if not np.isfinite(trim_mm) or trim_mm < 0:
        raise ValueError('Additional cut depth must be nonnegative')
    R = np.asarray(R, float)
    n = R @ np.asarray(plane['normal'], float)
    n /= np.linalg.norm(n)
    o = R @ (np.asarray(plane['origin_mm'], float) + mesh3_offset_mm) + t - trim_mm*n
    return o, n


def meshdata_from_mm_poly(poly: vtk.vtkPolyData, name='derived_mesh.vtk') -> MeshData:
    triangles = vtk.vtkTriangleFilter()
    triangles.SetInputData(poly)
    triangles.Update()
    out = vtk.vtkPolyData()
    out.DeepCopy(triangles.GetOutput())
    if not out.GetPoints() or out.GetNumberOfPolys() < 4:
        raise ValueError('Cut produced no usable mesh polygons')
    vertices = np.array(vtk_to_numpy(out.GetPoints().GetData()), dtype=np.float64, copy=True)
    connectivity = vtk_to_numpy(out.GetPolys().GetData()).reshape(-1,4)
    faces = np.asarray(connectivity[:,1:], dtype=np.int64).copy()
    return MeshData(Path(name), out, vertices, faces, 'mm')


# Scalar fields that represent already-computed physiological maps on Mesh 1.
# Deliberately excludes multiframe `values`: this step must not reprocess signals.
PHYSIOLOGICAL_MAP_FIELDS = ("activation", "ttp", "apa", "apd")


def available_physiological_maps(poly: vtk.vtkPolyData) -> list[str]:
    """List finite, scalar vertex maps; never infer a map from RGB or geometry."""
    point_data = poly.GetPointData()
    found = []
    for name in PHYSIOLOGICAL_MAP_FIELDS:
        arr = point_data.GetArray(name)
        if arr is None or arr.GetNumberOfComponents() != 1 or arr.GetNumberOfTuples() != poly.GetNumberOfPoints():
            continue
        values = np.asarray(vtk_to_numpy(arr), float)
        if np.isfinite(values).any():
            found.append(name)
    return found


def _preserve_projected_maps_after_clip(source: MeshData, cropped: MeshData) -> None:
    """Map anatomical point-data from source onto a capped cut without fabricating values.

    vtkClipClosedSurface deliberately discards point-data. The original vertex
    values are retained and new *edge* vertices get exact barycentric values
    from the original triangle. Interior cap vertices remain NaN, because the
    artificial plane was not imaged. Does not affect coordinates or cells.
    """
    names = available_physiological_maps(source.polydata_mm)
    if not names:
        return
    points = np.asarray(cropped.points_mm, dtype=float)
    faces = source.faces
    source_pts = source.points_mm
    point_data = source.polydata_mm.GetPointData()
    data = {name: np.asarray(vtk_to_numpy(point_data.GetArray(name)), float) for name in names}
    results = {name: np.full(len(points), np.nan, dtype=np.float32) for name in names}

    locator = vtk.vtkStaticCellLocator()
    locator.SetDataSet(source.polydata_mm)
    locator.BuildLocator()
    cell = vtk.vtkGenericCell()
    cell_id, sub_id, sq_distance = vtk.mutable(0), vtk.mutable(0), vtk.mutable(0.)
    closest = [0., 0., 0.]
    # 0.01 micrometre relative geometric tolerance is adequate for the
    # double-precision VTK clip; cap interior points are not on source faces.
    geom_tol_sq = 1e-10  # (1e-5 mm)^2
    for i, point in enumerate(points):
        locator.FindClosestPoint(point.tolist(), closest, cell, cell_id, sub_id, sq_distance)
        if float(sq_distance) > geom_tol_sq:
            continue  # artificial cap interior: leave unobserved (NaN)
        tri_ids = faces[int(cell_id)]
        a, b, c = source_pts[tri_ids]
        q = np.asarray(closest, float)
        v0, v1, v2 = b-a, c-a, q-a
        d00, d01, d11 = v0@v0, v0@v1, v1@v1
        d20, d21 = v2@v0, v2@v1
        den = d00*d11-d01*d01
        if abs(den) < 1e-20:
            continue
        w1 = (d11*d20-d01*d21)/den
        w2 = (d00*d21-d01*d20)/den
        weights = np.asarray([1.-w1-w2, w1, w2], float)
        # If the source field is NaN at a vertex that carries positive
        # interpolation weight, do not fabricate a value.
        weights[np.abs(weights) < 1e-9] = 0.
        weights = np.clip(weights, 0., 1.)
        if weights.sum() == 0.:
            continue
        weights /= weights.sum()
        for name in names:
            vals = data[name][tri_ids]
            if np.all(np.isfinite(vals[weights > 0])):
                results[name][i] = float(np.dot(weights[weights > 0], vals[weights > 0]))
    for name in names:
        arr = numpy_to_vtk(results[name], deep=True)
        arr.SetName(name)
        cropped.polydata_mm.GetPointData().AddArray(arr)
    cropped.polydata_mm.Modified()


def clip_closed_heart(mesh: MeshData, origin_mm, outward_normal) -> MeshData:
    """Retain negative halfspace and cap, for physically meaningful voxel Dice."""
    o = np.asarray(origin_mm, float)
    n = np.asarray(outward_normal, float)
    if not np.isfinite(o).all() or not np.isfinite(n).all() or np.linalg.norm(n) < 1e-10:
        raise ValueError('Invalid cutting plane')
    n /= np.linalg.norm(n)
    # vtkClipClosedSurface keeps the region opposite to its supplied normal.
    plane = vtk.vtkPlane()
    plane.SetOrigin(*o)
    plane.SetNormal(*(-n))
    pc = vtk.vtkPlaneCollection()
    pc.AddItem(plane)
    clipper = vtk.vtkClipClosedSurface()
    clipper.SetInputData(mesh.polydata_mm)
    clipper.SetClippingPlanes(pc)
    clipper.SetGenerateFaces(True)
    clipper.Update()
    result = meshdata_from_mm_poly(clipper.GetOutput(), name=f'{mesh.path.stem}_heart_cut.vtk')
    # No volume-based metrics on open/non-manifold surfaces.
    check = vtk.vtkFeatureEdges()
    check.SetInputData(result.polydata_mm)
    check.BoundaryEdgesOn()
    check.NonManifoldEdgesOn()
    check.FeatureEdgesOff()
    check.ManifoldEdgesOff()
    check.Update()
    if check.GetOutput().GetNumberOfCells() != 0:
        raise ValueError('The clipped mesh has open/non-manifold edges. '
                         'Volumetric metrics would be invalid: check reconstruction closure.')
    if not np.isfinite(mesh_volume_mm3(result.polydata_mm)):
        raise ValueError('Non-finite clipped mesh volume')
    _preserve_projected_maps_after_clip(mesh, result)
    return result


def anatomical_map_display_poly(cropped: MeshData, origin_mm, outward_normal,
                                tolerance_mm=0.005) -> vtk.vtkPolyData:
    """Display-only anatomical surface: drop artificial cap *triangles*.

    The closed mesh is retained unchanged for volume / overlap measurements
    and for VTK export. The displayed, open epicardial polydata shares all
    original point-data values, but cannot paint fictitious APD/APA/TTP data
    across the planar cut face.
    """
    o = np.asarray(origin_mm, float)
    n = np.asarray(outward_normal, float)
    n /= np.linalg.norm(n)
    triangles = cropped.points_mm[cropped.faces]
    cross = np.cross(triangles[:,1]-triangles[:,0], triangles[:,2]-triangles[:,0])
    lengths = np.linalg.norm(cross,axis=1)
    normal_cos = np.abs(cross@n)/np.maximum(lengths,1e-20)
    dist = np.abs((triangles-o)@n)
    cap = (np.max(dist,axis=1) <= tolerance_mm) & (normal_cos >= .94)
    if not np.any(cap):
        # Do not falsely remove a valid surface if a CAD export has no cap.
        return cropped.polydata_mm
    faces = cropped.faces[~cap]
    cell_array = vtk.vtkCellArray()
    for row in faces:
        cell_array.InsertNextCell(3)
        for vertex in row:
            cell_array.InsertCellPoint(int(vertex))
    poly = vtk.vtkPolyData()
    poly.SetPoints(cropped.polydata_mm.GetPoints())
    poly.SetPolys(cell_array)
    poly.GetPointData().ShallowCopy(cropped.polydata_mm.GetPointData())
    poly.Modified()
    return poly


def prepare_heart_only(fixed: MeshData, cut: MeshData, offset_mm, R, t, plane,
                       trim_mm=0.0):
    """Construct closed, coplanar Mesh 1 and Mesh 3 in Mesh 1 mm coordinates."""
    o, n = registered_cut_plane(plane, offset_mm, R, t, trim_mm)
    cut_aligned = meshdata_from_mm_poly(
        transformed_polydata(cut, R, R @ offset_mm + t),
        'mesh3_heart_aligned.vtk')
    reconstructed = clip_closed_heart(fixed, o, n)
    if trim_mm > 1e-7:
        reference = clip_closed_heart(cut_aligned, o, n)
    else:
        # The CAD reference already has the exact flat cap. Re-clipping at a
        # coplanar surface can accidentally remove that original cap in VTK.
        reference = cut_aligned
    return reconstructed, reference, o, n


def _epicardial_area_sample(mesh: MeshData, o, n, margin, count, seed):
    """Sample anatomical side wall, excluding CAD cap and near-cut boundary."""
    tri = mesh.points_mm[mesh.faces]
    a = .5*np.linalg.norm(np.cross(tri[:,1]-tri[:,0], tri[:,2]-tri[:,0]),axis=1)
    # Conservative: all vertices must lie safely below the plane.
    kept = ((tri - o) @ n).max(axis=1) <= -margin
    weights = a*kept
    if weights.sum() <= 0:
        raise ValueError('No epicardial surface left after excluding the cutting margin')
    rng = np.random.default_rng(seed)
    inds = rng.choice(len(weights), count, p=weights / weights.sum())
    triangles = tri[inds]
    u = np.sqrt(rng.random(count))
    v = rng.random(count)
    xyz = ((1-u)[:,None]*triangles[:,0] + (u*(1-v))[:,None]*triangles[:,1]
           + (u*v)[:,None]*triangles[:,2])
    return xyz, float(weights.sum())


def _surface_without_cut_cap(mesh: MeshData, origin, normal, tolerance_mm=0.005):
    """Keep all anatomical triangles, exclude ONLY near-coplanar flat cap faces.

    The cap must not be used either as an evaluation sample or as a nearest
    triangle when quantifying epicardial error. The separate edge margin is
    applied to SAMPLES, not to target geometry, to avoid inflating distances.
    """
    triangles = mesh.points_mm[mesh.faces]
    cross = np.cross(triangles[:,1]-triangles[:,0], triangles[:,2]-triangles[:,0])
    lens = np.linalg.norm(cross, axis=1)
    dot = np.abs((cross @ normal)/np.maximum(lens, 1e-20))
    d = np.abs((triangles-origin) @ normal)
    cap = (d.max(axis=1) <= tolerance_mm) & (dot >= .94)
    if cap.sum() < 3:
        raise ValueError('Cannot identify a reliable planar cap on a clipped heart mesh.')
    retained = mesh.faces[~cap]
    if retained.shape[0] < 40:
        raise ValueError('No anatomical side surface after removing the cap.')
    cells = vtk.vtkCellArray()
    for row in retained:
        cells.InsertNextCell(3)
        for vertex in row:
            cells.InsertCellPoint(int(vertex))
    poly = vtk.vtkPolyData()
    points = vtk.vtkPoints()
    points.SetData(numpy_to_vtk(mesh.points_mm.astype(np.float64),deep=True))
    poly.SetPoints(points)
    poly.SetPolys(cells)
    return poly, int(cap.sum())


def heart_only_metrics(fixed: MeshData, cut: MeshData, offset_mm, R, t, plane,
                       voxel_mm=.15, trim_mm=0., margin_mm=.12,
                       surface_samples=6000) -> dict:
    """Volumetric metrics on *closed* heart regions, surface metrics off the cap.

    Mesh 1 remains fixed. Mesh 3 is mapped to Mesh 2 by exact CAD translation,
    then shares Mesh 2's validated rigid pose. The planar cap is excluded from
    the *surface* distances and Surface Dice, but used for voxel occupancy.
    """
    rec, ref, origin, normal = prepare_heart_only(
        fixed, cut, np.asarray(offset_mm, float), R, t, plane, trim_mm)
    core = compare_meshes(rec, ref, np.eye(3), np.zeros(3), voxel_mm, surface_samples)
    pr, area_rec = _epicardial_area_sample(rec, origin, normal, margin_mm, surface_samples, 871)
    pg, area_ref = _epicardial_area_sample(ref, origin, normal, margin_mm, surface_samples, 872)
    ref_anatomical, n_cap_ref = _surface_without_cut_cap(ref, origin, normal)
    rec_anatomical, n_cap_rec = _surface_without_cut_cap(rec, origin, normal)
    imp_r = vtk.vtkImplicitPolyDataDistance()
    imp_r.SetInput(ref_anatomical)
    imp_g = vtk.vtkImplicitPolyDataDistance()
    imp_g.SetInput(rec_anatomical)
    signed_rec_ref = np.asarray([imp_r.EvaluateFunction(p) for p in pr], float)
    signed_ref_rec = np.asarray([imp_g.EvaluateFunction(p) for p in pg], float)
    dr, dg = np.abs(signed_rec_ref), np.abs(signed_ref_rec)
    threshold = (.05, .10, .25, .50, 1.0)
    metrics = dict(core)
    metrics.update({
        'epicardial_margin_mm': float(margin_mm),
        'excluded_cap_triangles_mesh1': n_cap_rec,
        'excluded_cap_triangles_mesh3': n_cap_ref,
        'epicardial_surface_samples_per_direction': int(surface_samples),
        'epicardial_mesh1_area_mm2': area_rec,
        'epicardial_mesh3_area_mm2': area_ref,
        'epicardial_mesh1_to_mesh3_mean_mm': float(dr.mean()),
        'epicardial_mesh1_to_mesh3_median_mm': float(np.median(dr)),
        'epicardial_mesh1_to_mesh3_p95_mm': float(np.percentile(dr,95)),
        'epicardial_mesh3_to_mesh1_mean_mm': float(dg.mean()),
        'epicardial_mesh3_to_mesh1_median_mm': float(np.median(dg)),
        'epicardial_mesh3_to_mesh1_p95_mm': float(np.percentile(dg,95)),
        'epicardial_assd_mm': float((dr.mean()+dg.mean())/2),
        'epicardial_symmetric_rms_mm': float(np.sqrt((np.mean(dr**2)+np.mean(dg**2))/2)),
        'epicardial_hd95_mm': float(max(np.percentile(dr,95),np.percentile(dg,95))),
        'epicardial_mesh1_minus_mesh3_signed_bias_mm': float(
            (area_rec*signed_rec_ref.mean()-area_ref*signed_ref_rec.mean())/(area_rec+area_ref)),
        'heart_cut_additional_depth_mm': float(trim_mm),
    })
    for tol in threshold:
        rec_ok, ref_ok = np.mean(dr <= tol), np.mean(dg <= tol)
        metrics[f'epicardial_surface_dice_{tol:.2f}mm'] = float(
            (area_rec*rec_ok + area_ref*ref_ok)/(area_rec+area_ref))
    return metrics
