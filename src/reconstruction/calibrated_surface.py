"""Calibrated, four-view ellipse reconstruction and 3D/2D sampling.

Silhouette visual hull -> ellipse fitting at fixed longitudinal sections -> triangle mesh.
Inputs are per-camera masks in native/binned IMAGE coordinates; mesh coordinates
are the world frame of the .camset, in METRES. No image mirrors/translations.
"""
from __future__ import annotations
import numpy as np
import cv2
from scipy.ndimage import gaussian_filter1d
import pyvista as pv


def _basis(cameras):
    # Physical 'up' from all cameras. Use their common orientation, not an image-row index.
    up = np.mean([cam.R.T @ [0., -1., 0.] for cam in cameras], axis=0)
    up /= np.linalg.norm(up)
    right = cameras[0].R.T @ np.array([1., 0., 0.])
    right -= np.dot(right, up) * up
    right /= np.linalg.norm(right)
    other = np.cross(up, right)
    return right, other, up


def _ray_intersection(cameras, masks):
    # Closest least-squares point to four silhouette-centre rays.
    A = np.zeros((3, 3), dtype=np.float64)
    b = np.zeros(3, dtype=np.float64)
    diameters = []
    for cam, mask in zip(cameras, masks):
        yy, xx = np.nonzero(mask)
        if len(xx) < 10:
            raise ValueError(f'{cam.name}: missing silhouette (>10 pixels required)')
        C, d = cam.ray((np.mean(xx), np.mean(yy)))
        P = np.eye(3) - np.outer(d, d)
        A += P
        b += P @ C
    centre = np.linalg.solve(A, b)
    for cam, mask in zip(cameras, masks):
        yy, xx = np.nonzero(mask)
        depth = (cam.R @ centre + cam.t)[2]
        if depth <= 0:
            raise ValueError(f'{cam.name}: triangulated centre behind camera')
        # Physical estimate of observed long and transverse diameter.
        diameters.extend([(xx.max()-xx.min()+1) * depth / cam.K[0,0],
                          (yy.max()-yy.min()+1) * depth / cam.K[1,1]])
    return centre, float(max(diameters))


def _is_inside(cameras, masks, points, support_required=None):
    if support_required is None:
        support_required = len(cameras)
    support = np.zeros(points.shape[0], dtype=np.uint8)
    for cam, mask in zip(cameras, masks):
        uv, depth = cam.project(points)
        ix = np.rint(np.nan_to_num(uv[:, 0], nan=-99999)).astype(np.int32)
        iy = np.rint(np.nan_to_num(uv[:, 1], nan=-99999)).astype(np.int32)
        h, w = mask.shape
        valid = (depth > 0) & (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
        hits = np.zeros(points.shape[0], dtype=bool)
        hits[valid] = mask[iy[valid], ix[valid]] > 0
        support += hits.astype(np.uint8)
    return support >= support_required



def _estimate_heart_longitudinal_axis(cameras, masks, initial_center, diameter,
                                      camera_up, grid_samples=44,
                                      minimum_anisotropy=1.15):
    """Estimate the *anatomical* major axis from the four-view visual hull.

    Sample a coarse calibrated 3D occupancy grid, then PCA the supported
    volume. This uses silhouette geometry, NOT the cameras' nominal vertical
    axes. When no dominant major axis exists, use the former calibrated
    camera-up axis and explicitly report the fallback.
    """
    extent = max(1.25 * float(diameter), 0.001)
    coords = np.linspace(-extent, extent, int(grid_samples))
    # Chunk the grid by z plane to bound memory usage.
    x, y = np.meshgrid(coords, coords, indexing='xy')
    xy = np.column_stack((x.ravel(), y.ravel()))
    included = []
    for z in coords:
        xyz = initial_center[None, :] + np.column_stack(
            (xy, np.full(len(xy), z, dtype=float)))
        valid = _is_inside(cameras, masks, xyz)
        if valid.any():
            included.append(xyz[valid])
    count = sum(len(a) for a in included)
    report = {'method': 'four-camera calibrated visual-hull PCA',
              'coarse_grid_samples_per_axis': int(grid_samples),
              'supported_voxels': int(count),
              'fallback': False}
    if count < 100:
        report['fallback'] = True
        report['reason'] = 'insufficient visual-hull volume for PCA'
        return initial_center, camera_up, report
    pts = np.concatenate(included, axis=0)
    revised_center = pts.mean(axis=0)
    centered = pts - revised_center
    covariance = centered.T @ centered / len(centered)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    eigenvalues = eigenvalues[::-1]
    candidate = eigenvectors[:, -1]
    anisotropy = float(eigenvalues[0] / max(eigenvalues[1], 1e-15))
    report['principal_variances_m2'] = eigenvalues.tolist()
    report['major_to_intermediate_variance_ratio'] = anisotropy
    if anisotropy < minimum_anisotropy:
        up = camera_up.copy()
        report['fallback'] = True
        report['reason'] = ('visual hull has no sufficiently distinct '
                            'longitudinal principal axis')
    else:
        up = candidate
        if np.dot(up, camera_up) < 0:
            up = -up
    report['angle_to_nominal_camera_up_deg'] = float(
        np.degrees(np.arccos(np.clip(np.dot(up, camera_up), -1.0, 1.0))))
    report['estimated_axis_world'] = up.tolist()
    report['estimated_center_world_metres'] = revised_center.tolist()
    return revised_center, up, report


def _transverse_basis(up, camera_right):
    right = camera_right - np.dot(camera_right, up) * up
    if np.linalg.norm(right) < 1e-6:
        # Rare: nominal horizontal right aligned with the anatomical axis.
        trial = np.eye(3)[int(np.argmin(np.abs(up)))]
        right = trial - np.dot(trial, up) * up
    right /= np.linalg.norm(right)
    other = np.cross(up, right)
    return right, other



def _adaptive_section_bounds(cameras, masks, center, basis, maximum_radius,
                             samples=64, margin_steps=2.0):
    """Find conservative, axis-aligned (in the anatomical basis) section bounds.

    The legacy algorithm sampled a cube whose X/Y/Z half-width was obtained
    from the *largest* projected silhouette dimension. For a long, narrow
    object this spent most section samples outside the object and made the
    small apical sections extremely coarse. This function finds only a local
    sampling window; occupancy and ellipse fitting are unchanged.

    The coarse occupancy comes from all supplied calibrated silhouettes.
    Projecting a Cartesian coarse cell onto an anatomical axis can expand its
    uncertainty, so each interval gets a generous two-cell safety margin.
    If the occupancy is underdetermined, the caller retains legacy sampling.
    """
    coordinates = np.linspace(-maximum_radius, maximum_radius, int(samples))
    spacing = float(coordinates[1] - coordinates[0])
    gx, gy = np.meshgrid(coordinates, coordinates, indexing='xy')
    xy = np.column_stack((gx.ravel(), gy.ravel()))
    supported_parts = []
    for z in coordinates:
        points = center[None, :] + np.column_stack(
            (xy, np.full(len(xy), z, dtype=float)))
        inside = _is_inside(cameras, masks, points)
        if inside.any():
            supported_parts.append(points[inside])
    supported_count = sum(len(part) for part in supported_parts)
    if supported_count < 32:
        return None, {'method': 'legacy_cube',
                      'reason': 'insufficient calibrated coarse occupancy',
                      'coarse_supported_voxels': int(supported_count)}

    centered = np.concatenate(supported_parts, axis=0) - center
    bounds = []
    for axis in basis:
        local = centered @ axis
        margin = float(margin_steps * spacing * np.abs(axis).sum())
        low = max(float(local.min() - margin), -maximum_radius)
        high = min(float(local.max() + margin), maximum_radius)
        if not np.isfinite([low, high]).all() or high <= low:
            return None, {'method': 'legacy_cube',
                          'reason': 'invalid occupied bounds'}
        bounds.append((low, high))

    return bounds, {
        'method': 'calibrated_anisotropic_section_sampling',
        'coarse_samples_per_axis': int(samples),
        'coarse_supported_voxels': int(supported_count),
        'bounds_local_metres': [[float(low), float(high)] for low, high in bounds],
        'coarse_margin_grid_steps': float(margin_steps)}


def reconstruct_ellipses(rig, masks, axial_slices=100, radial_samples=88,
                         angular_samples=80, *, center_hint=None, axis_hint=None,
                         cloud_seed=None, silhouette_tolerance_px=0,
                         adaptive_sampling=True):
    """Reconstruct ellipse sections from 4 or 8 calibrated silhouettes.

    8-view mode uses the already-registered two-cloud merge as a geometric
    seed; the final surface must satisfy all 8 calibrated silhouettes.
    Optional hints leave all 4-view behaviour unchanged.

    adaptive_sampling=True (default): use the calibrated occupied region to
    place a denser anatomical cross-section grid without changing the ellipse
    fitting, cameras, silhouettes or downstream mapping. Set False to reproduce
    the previous cubic sampling exactly (e.g., for historical comparisons).
    """
    if len(rig.cameras) not in (4, 8) or len(masks) != len(rig.cameras):
        raise ValueError("Expected exactly 4 or 8 matching cameras/masks")
    masks = [np.asarray(m > 0, dtype=np.uint8) for m in masks]
    if any(m.shape != (cam.resolution[1], cam.resolution[0])
           for cam, m in zip(rig.cameras, masks)):
        raise ValueError('Mask and active camera intrinsics resolutions differ')
    # One-pixel tolerance protects against rounding/segmentation mismatches
    # between the two independent acquisitions. Do not alter displayed masks.
    occupancy_masks = ([cv2.dilate(m, np.ones((3, 3), np.uint8)) for m in masks]
                       if silhouette_tolerance_px == 1 else masks)
    if silhouette_tolerance_px not in (0, 1):
        raise ValueError('Silhouette tolerance must be 0 or 1 pixel')
    center, diameter = _ray_intersection(rig.cameras, occupancy_masks)
    camera_right, _, camera_up = _basis(rig.cameras[:4])
    if center_hint is not None:
        center = np.asarray(center_hint, dtype=float).reshape(3)
        if not np.all(np.isfinite(center)):
            raise ValueError('Invalid reconstruction center hint')
    if axis_hint is None:
        center, up, axis_report = _estimate_heart_longitudinal_axis(
            rig.cameras, occupancy_masks, center, diameter, camera_up)
    else:
        up = np.asarray(axis_hint, dtype=float).reshape(3)
        if not np.isfinite(up).all() or np.linalg.norm(up) < 1e-8:
            raise ValueError('Invalid longitudinal axis hint')
        up /= np.linalg.norm(up)
        if np.dot(up, camera_up) < 0:
            up = -up
        axis_report = {'method': 'fixed anatomical axis from 4-view top-cap reconstruction',
                       'fallback': False, 'estimated_axis_world': up.tolist()}
    right, other = _transverse_basis(up, camera_right)
    # Safety bounding box: conservative bounds around the intersection of centroid rays.
    # Each coordinate spans +/- 1.25 times the maximum silhouette diameter.
    radius = max(1.25 * diameter, 0.001)
    if cloud_seed is not None:
        cloud_seed = np.asarray(cloud_seed, dtype=float).reshape(-1, 3)
        if len(cloud_seed) < 10 or not np.all(np.isfinite(cloud_seed)):
            raise ValueError('Invalid point-cloud fusion seed')
        radius = max(radius, float(np.max(np.linalg.norm(cloud_seed-center, axis=1))) * 1.05)
    # Preserve the exact former cube sampler for reproducible legacy studies.
    if adaptive_sampling:
        bounds, sampling_report = _adaptive_section_bounds(
            rig.cameras, occupancy_masks, center, (right, other, up), radius)
    else:
        bounds = None
        sampling_report = {'method': 'legacy_cube',
                           'reason': 'explicit adaptive_sampling=False'}
    if bounds is None:
        xs = np.linspace(-radius, radius, radial_samples)
        ys = np.linspace(-radius, radius, radial_samples)
        zs = np.linspace(-radius, radius, axial_slices)
    else:
        xs = np.linspace(*bounds[0], radial_samples)
        ys = np.linspace(*bounds[1], radial_samples)
        zs = np.linspace(*bounds[2], axial_slices)
    sampling_report['grid_spacing_metres_xyz'] = [
        float(xs[1] - xs[0]), float(ys[1] - ys[0]), float(zs[1] - zs[0])]
    sampling_report['grid_points_xyz'] = [
        int(radial_samples), int(radial_samples), int(axial_slices)]
    xx, yy = np.meshgrid(xs, ys, indexing='xy')
    cross = np.column_stack([xx.ravel(), yy.ravel()])
    rings = []
    measured = []
    for z in zs:
        pts = center + cross[:, 0, None] * right + cross[:, 1, None] * other + z * up
        inside = _is_inside(rig.cameras, occupancy_masks, pts)
        if np.count_nonzero(inside) < 12:
            continue
        planar = cross[inside].astype(np.float32)
        # Largest cross-section silhouette only, to avoid isolated false positives.
        grid = inside.reshape(len(ys), len(xs)).astype(np.uint8)
        nlab, lab, stats, cent = cv2.connectedComponentsWithStats(grid, 8)
        if nlab < 2:
            continue
        best = int(1 + np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        contours, _ = cv2.findContours((lab == best).astype(np.uint8),
                                       cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            continue
        contour = max(contours, key=cv2.contourArea).reshape(-1, 2)
        if len(contour) < 5:
            continue
        coords = np.column_stack([xs[contour[:, 0]], ys[contour[:, 1]]]).astype(np.float32)
        ((xc, yc), (d1, d2), angle) = cv2.fitEllipse(coords)
        a, b = float(d1/2), float(d2/2)
        if min(a,b) < 1e-6:
            continue
        measured.append([float(z), xc, yc, a, b, np.deg2rad(angle)])
    if len(measured) < 8:
        raise ValueError(f'Cannot reconstruct ellipse sections from all {len(masks)} masks. '
                         'Verify camera-to-TIFF labels, segmentation, ROI and calibration.')
    measured = np.array(measured, dtype=float)
    # Keep the longest continuous supported section interval.
    gaps = np.diff(measured[:, 0])
    gap_limit = (zs[1]-zs[0]) * 2.01
    bounds = np.r_[0, np.where(gaps > gap_limit)[0]+1, len(measured)]
    lengths = np.diff(bounds)
    best = np.argmax(lengths)
    measured = measured[bounds[best]:bounds[best+1]]
    if len(measured) < 8:
        raise ValueError('Insufficient contiguous elliptical cross-sections')
    # Angle of fitEllipse can change by pi when crossing axis conventions.
    # Smooth via cos(2theta), sin(2theta) to avoid wrap discontinuities.
    phase = measured[:, 5]
    c2 = gaussian_filter1d(np.cos(2*phase), 1.2)
    s2 = gaussian_filter1d(np.sin(2*phase), 1.2)
    smoothed = measured.copy()
    for col in [1, 2, 3, 4]:
        smoothed[:, col] = gaussian_filter1d(measured[:, col], 1.2)
    smoothed[:, 5] = 0.5 * np.unwrap(np.arctan2(s2, c2), period=2*np.pi)
    # If neighbouring fitted axes swap, harmonise them before interpolation.
    # Cross sections are symmetric; angles are compared modulo pi.
    # Re-fit axes / orientation from the 2D ellipse covariance for continuity.
    measured_cov = []
    for z, xc, yc, a, b, theta in measured:
        v = np.array([[np.cos(theta), -np.sin(theta)],
                      [np.sin(theta),  np.cos(theta)]])
        measured_cov.append(v @ np.diag([a*a, b*b]) @ v.T)
    measured_cov = np.array(measured_cov)
    cov_smooth = gaussian_filter1d(measured_cov, sigma=1.0, axis=0)
    mesh_rings = []
    angles = np.linspace(0, 2*np.pi, angular_samples, endpoint=False)
    for i, (z, xc, yc, a0, b0, _) in enumerate(smoothed):
        eigval, eigvec = np.linalg.eigh(cov_smooth[i])
        eigval = np.maximum(eigval, 1e-12)
        # Symmetric square root of the covariance yields a continuous
        # parameterisation even when eigenvectors swap/sign-flip by section.
        sqrt_cov = (eigvec * np.sqrt(eigval)[None, :]) @ eigvec.T
        ellipse_xy = (sqrt_cov @ np.vstack([np.cos(angles), np.sin(angles)])).T
        # Equivalently: centre plus orthogonal cross-section coordinates.
        verts = (center[None, :] + z*up[None, :]
                 + (xc+ellipse_xy[:,0])[:,None]*right[None,:]
                 + (yc+ellipse_xy[:,1])[:,None]*other[None,:])
        mesh_rings.append(verts)
    points = np.vstack(mesh_rings)
    # Build contiguous, capped triangle rings. The last/first ends are visible
    # approximations of a flat cap, not measured epicardial surface.
    tri = []
    n = angular_samples
    for k in range(len(mesh_rings)-1):
        for j in range(n):
            j2 = (j+1)%n
            a=k*n+j; b=k*n+j2; c=(k+1)*n+j; d=(k+1)*n+j2
            tri.extend([[3,a,b,c],[3,b,d,c]])
    cap0 = len(points)
    cap1 = cap0+1
    points = np.vstack([points, np.mean(mesh_rings[0],axis=0), np.mean(mesh_rings[-1],axis=0)])
    for j in range(n):
        j2=(j+1)%n
        tri.extend([[3,cap0,j2,j],[3,cap1,(len(mesh_rings)-1)*n+j,(len(mesh_rings)-1)*n+j2]])
    mesh = pv.PolyData(points.astype(float), np.asarray(tri, dtype=np.int32).ravel())
    mesh = mesh.clean().compute_normals(auto_orient_normals=True, consistent_normals=True)
    info = {'source': f'{len(masks)}-view calibrated visual-hull elliptical sections',
            'silhouette_count': len(masks),
            'cloud_seed_point_count': int(len(cloud_seed)) if cloud_seed is not None else 0,
            'silhouette_tolerance_px': silhouette_tolerance_px,
            'units': 'metre', 'slice_count': int(len(mesh_rings)),
            'section_sampling': sampling_report,
            'cross_section_samples': int(angular_samples),
            'centroid_world_metres': center.tolist(),
            'longitudinal_world_direction': up.tolist(),
            'transverse_right_world': right.tolist(),
            'transverse_other_world': other.tolist(),
            'upper_ellipse_center_world_metres': (center + measured[-1,0]*up
                + measured[-1,1]*right + measured[-1,2]*other).tolist(),
            'upper_plane_normal_world': up.tolist(),
            'longitudinal_axis_estimation': axis_report,
            'longitudinal_span_metres': [float(measured[0,0]),float(measured[-1,0])],
            'ellipses_local': measured.tolist()}
    return mesh, info


def _camera_zbuffer(mesh, camera):
    """Rasterised closest surface depth at each calibrated image pixel.
    Interpolates reciprocal camera depth in the image plane for perspective.
    """
    H, W = camera.resolution[1], camera.resolution[0]
    zbuf = np.full((H, W), np.inf, dtype=np.float32)
    uv, z = camera.project(mesh.points)
    polys = mesh.faces.reshape(-1,4)[:,1:]
    for ids in polys:
        tri = uv[ids]
        tz = z[ids]
        if np.any(tz <= 1e-8) or not np.all(np.isfinite(tri)):
            continue
        x0 = max(0, int(np.floor(tri[:,0].min())))
        x1 = min(W-1, int(np.ceil(tri[:,0].max())))
        y0 = max(0, int(np.floor(tri[:,1].min())))
        y1 = min(H-1, int(np.ceil(tri[:,1].max())))
        if x0 > x1 or y0 > y1:
            continue
        polygon = tri - [x0,y0]
        mat = np.column_stack((tri[1]-tri[0],tri[2]-tri[0]))
        if abs(np.linalg.det(mat)) < 1e-12:
            continue
        local = np.zeros((y1-y0+1, x1-x0+1),np.uint8)
        cv2.fillConvexPoly(local, np.rint(polygon).astype(np.int32),1)
        ry,rx=np.nonzero(local)
        if len(rx)==0: continue
        uvpos=np.column_stack((rx+x0,ry+y0)) - tri[0]
        coeff=np.linalg.solve(mat,uvpos.T)
        bary0=1.-coeff[0]-coeff[1]
        denom=bary0/tz[0]+coeff[0]/tz[1]+coeff[1]/tz[2]
        valid=denom>0
        xx=rx[valid]+x0; yy=ry[valid]+y0
        zbuf[yy,xx]=np.minimum(zbuf[yy,xx], (1/denom[valid]).astype(np.float32))
    return zbuf


def vertex_camera_mapping(mesh, cameras, masks, occlusion_margin=0.0005, *, min_incidence_cos=0.05):
    """Map each mesh vertex to 0..4 visible camera pixels (row,col,weight).

    Returns list of dicts mapping exact mesh vertex tuples (not rounded voxel Z)
    to {'pixel': (row,col),'weight': float}. Input dimensions may be binned.
    """
    if not mesh.is_all_triangles:
        raise ValueError('Expected triangular surface mesh')
    points=np.asarray(mesh.points)
    normals=np.asarray(mesh.point_data['Normals']) if 'Normals' in mesh.point_data else \
        np.asarray(mesh.compute_normals()['Normals'])
    keys=[tuple(v) for v in points]
    result=[]
    for cam, mask in zip(cameras,masks):
        m=np.asarray(mask)>0
        h,w=m.shape
        uv,depth=cam.project(points)
        ix=np.rint(np.nan_to_num(uv[:,0],nan=-9999)).astype(int)
        iy=np.rint(np.nan_to_num(uv[:,1],nan=-9999)).astype(int)
        ok=(depth>0)&(ix>=0)&(ix<w)&(iy>=0)&(iy<h)
        towards=cam.center[None,:]-points
        towards/=np.maximum(np.linalg.norm(towards,axis=1,keepdims=True),1e-12)
        face_weights=np.sum(normals*towards,axis=1)
        ok &= face_weights>min_incidence_cos
        ok[ok] &= m[iy[ok],ix[ok]]
        zbuf=_camera_zbuffer(mesh,cam)
        ids=np.where(ok)[0]
        ok[ids] &= depth[ids] <= zbuf[iy[ids],ix[ids]] + occlusion_margin
        d={keys[i]: {'pixel': (int(iy[i]),int(ix[i])),
                      'weight': float(max(0,face_weights[i]))} for i in np.flatnonzero(ok)}
        result.append(d)
    return result



def visibility_diagnostics(mesh, dictionaries, attach=True):
    """Per-camera visibility/weights and vertex coverage for mapping QC.

    If attach=True, store diagnostic point arrays alongside 3D maps so they
    can be inspected in ParaView; calibration coordinates are unchanged.
    """
    keys = {tuple(v): i for i, v in enumerate(mesh.points)}
    count = np.zeros(mesh.n_points, dtype=np.uint8)
    cams = {}
    for i, dictionary in enumerate(dictionaries, 1):
        weights = np.zeros(mesh.n_points, dtype=np.float32)
        for key, entry in dictionary.items():
            if key not in keys:
                raise ValueError(f'CAM{i}: dictionary contains unknown vertex')
            v = keys[key]
            weight = float(entry['weight'])
            if not np.isfinite(weight) or not (0 <= weight <= 1.001):
                raise ValueError(f'CAM{i}: invalid camera weight')
            weights[v] = weight
        count += (weights > 0).astype(np.uint8)
        positive = weights[weights > 0]
        cams[f'CAM{i}'] = {
            'visible_vertices': int(positive.size),
            'fraction_of_mesh': float(positive.size / max(mesh.n_points, 1)),
            'mean_incidence_weight': float(np.mean(positive)) if positive.size else None,
            'min_incidence_weight': float(np.min(positive)) if positive.size else None,
            'max_incidence_weight': float(np.max(positive)) if positive.size else None,
        }
        if attach:
            mesh.point_data[f'CAM{i}_visibility_weight'] = weights
    hist = np.bincount(count, minlength=5)
    if attach:
        mesh.point_data['visible_camera_count'] = count
    return {
        'vertex_count': int(mesh.n_points),
        'cameras': cams,
        'cameras_per_vertex_histogram': {str(i): int(hist[i]) for i in range(5)},
        'unobserved_vertices': int(hist[0]),
        'fraction_observed': float(1.0 - hist[0] / max(mesh.n_points, 1)),
        'multi_camera_vertices': int(np.sum(count >= 2)),
    }


def timeseries_on_mesh(mesh, stacks, dictionaries):
    """Blend visible pixel recordings; preserve unknown data as NaN.

    Returns (Nvertices,Nframes), float32. A vertex without camera support is
    NaN, never an artificial flat-zero fluorescence trace.
    """
    N=mesh.n_points
    F=stacks[0].shape[0]
    if any(s.ndim != 3 or s.shape[0]!=F for s in stacks):
        raise ValueError('Four stacks must have same temporal length')
    sums=np.zeros((N,F),dtype=np.float32)
    weights=np.zeros((N,F),dtype=np.float32)
    keys=[tuple(v) for v in mesh.points]
    lookup={key:i for i,key in enumerate(keys)}
    for stack,dic in zip(stacks,dictionaries):
        valid=[(lookup[key],entry) for key,entry in dic.items()
               if key in lookup and entry['weight']>0]
        if not valid: continue
        indices=np.array([i for i,_ in valid],dtype=int)
        yy=np.array([entry['pixel'][0] for _,entry in valid],dtype=int)
        xx=np.array([entry['pixel'][1] for _,entry in valid],dtype=int)
        ww=np.array([entry['weight'] for _,entry in valid],dtype=np.float32)
        values=stack[:,yy,xx].T.astype(np.float32,copy=False)
        finite=np.isfinite(values)
        # Handle sporadic NaNs as missing, do not fabricate signals.
        vals=np.where(finite,values,0.)
        sums[indices]+=vals*ww[:,None]
        weights[indices]+=finite*ww[:,None]
    out=np.full_like(sums, np.nan)
    np.divide(sums, weights, out=out, where=weights>0)
    return out


def map_on_mesh(mesh, image_maps, dictionaries, *, zero_is_invalid=False):
    """Project four scalar 2D maps onto vertices; NaN means no observation.

    Activation time zero is physically meaningful. In the existing 2D APA/APD/
    TTP extraction routines zero encodes missing peaks, so callers explicitly
    request zero_is_invalid for those maps only.
    """
    vals=np.zeros(mesh.n_points,dtype=np.float64)
    weights=np.zeros(mesh.n_points,dtype=np.float64)
    key_idx={tuple(v):i for i,v in enumerate(mesh.points)}
    for im, dic in zip(image_maps,dictionaries):
        if im is None: continue
        im=np.asarray(im,dtype=np.float64)
        if im.ndim != 2:
            raise ValueError('2D map projection expects one (row,column) image per camera')
        for key, entry in dic.items():
            row,col=entry['pixel']
            if not (0<=row<im.shape[0] and 0<=col<im.shape[1]): continue
            value=im[row,col]
            if np.isfinite(value) and (not zero_is_invalid or value != 0) and entry['weight']>0:
                idx=key_idx[key]
                w=entry['weight']
                vals[idx]+=w*value
                weights[idx]+=w
    out=np.full(mesh.n_points,np.nan,dtype=np.float32)
    np.divide(vals,weights,out=out,where=weights>0)
    return out


def projected_silhouette_iou(mesh, cameras, masks):
    """Return four diagnostic silhouette overlaps, NOT a calibration reprojection error."""
    faces=mesh.faces.reshape(-1,4)[:,1:]
    report={}
    for cam,mask in zip(cameras,masks):
        uv,depth=cam.project(mesh.points)
        projected=np.zeros_like(mask,dtype=np.uint8)
        for ids in faces:
            if np.all(depth[ids]>0) and np.all(np.isfinite(uv[ids])):
                cv2.fillConvexPoly(projected,np.rint(uv[ids]).astype(np.int32),1)
        truth=np.asarray(mask)>0
        seen=projected>0
        union=np.count_nonzero(truth|seen)
        report[cam.name]=float(np.count_nonzero(truth&seen)/union) if union else 0.
    return report
