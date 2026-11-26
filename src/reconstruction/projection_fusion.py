"""Shared per-camera angular weighting and scalar projection, calibration agnostic.

With zero manual offsets, preserve the original exact vertex/pixel mapping.
Nonzero offsets reproject the original camera maps via mesh triangles and
fractional image coordinates, without changing the geometry or raw 2D maps.
Offsets are exploratory surface registration, NOT physical camera motion.
"""
import numpy as np


DEFAULTS = {'legacy': (85.0, 0.0),
            'calibrated': (float(np.degrees(np.arccos(0.05))), 0.0)}


def angular_taper(angle_deg, max_angle_deg, fade_deg):
    """1 inside passband, 0 outside cut-off, cubic C1 ramp if fade>0."""
    theta=np.asarray(angle_deg,dtype=float)
    cutoff=float(max_angle_deg); width=float(fade_deg)
    if not (0.0<cutoff<=90.0 and 0.0<=width<=cutoff):
        raise ValueError('Angle must be in (0,90]; fade must be in [0,angle]')
    if width == 0:
        return np.where(theta<=cutoff,1.0,0.0)
    start=cutoff-width
    t=np.clip((cutoff-theta)/width,0.0,1.0)
    return t*t*(3-2*t)


def prepare_legacy_mapping(mesh, ellipses, masks):
    """Uncalibrated CAM1...CAM4, using the original ellipse/pixel conventions.

    Returns four dictionaries keyed by exact mesh vertex tuples with pixel,
    base weight 1 and nominal incidence angle. Faces/caps are not given an
    independent pseudo-observation. No camera extrinsics are inferred.
    """
    if len(masks)!=4:
        raise ValueError('Expected four native masks')
    pts=np.asarray(mesh.points,dtype=float)
    masks=[np.asarray(m)>0 for m in masks]
    if any(m.ndim!=2 for m in masks):
        raise ValueError('Expected four 2D masks')
    zs=np.rint(pts[:,2]).astype(np.int32)
    cx=np.zeros(len(zs)); cy=np.zeros(len(zs)); valid=np.zeros(len(zs),dtype=bool)
    for z in np.unique(zs):
        if not (0<=z<len(ellipses)):
            continue
        ex,ey,a,b,orient=ellipses[z]
        if orient == 'none' or a<=0 or b<=0:
            continue
        sel=(zs==z)
        cx[sel]=ex; cy[sel]=ey; valid[sel]=True
    x,y=pts[:,0],pts[:,1]
    dx=x-cx;dy=y-cy
    # CAM1(+y), CAM2(-x), CAM3(-y), CAM4(+x) match points_to_pixels.
    descriptions=[(dy>0,np.abs(dx),dy,192-np.rint(x)),
                  (dx<0,np.abs(dy),-dx,192-np.rint(y)),
                  (dy<0,np.abs(dx),-dy,np.rint(x)),
                  (dx>0,np.abs(dy),dx,np.rint(y))]
    dictionaries=[]
    for c,(sector,lateral,radial,xpx) in enumerate(descriptions):
        h,w=masks[c].shape
        # Historical code uses img_dim-z as the ROW, even when z is smoothed.
        yp=h-zs
        xp=xpx.astype(np.int32)
        inside=valid&sector&(radial>0)&(yp>=0)&(yp<h)&(xp>=0)&(xp<w)
        ids=np.flatnonzero(inside)
        keep=ids[masks[c][yp[ids],xp[ids]]]
        angles=np.degrees(np.arctan2(lateral[keep],radial[keep]))
        d={tuple(pts[i]): {'pixel':(int(yp[i]),int(xp[i])),
                            'weight':1.0,'angle_deg':float(ang)}
           for i,ang in zip(keep,angles)}
        dictionaries.append(d)
    return dictionaries


def tune_mapping(base, *, max_angle_deg, fade_deg, mode):
    """Apply taper on top of original calibrated cos(incidence) or nominal 1."""
    result=[]
    for dic in base:
        out={}
        for key,entry in dic.items():
            initial=float(entry['weight'])
            if mode=='calibrated':
                theta=np.degrees(np.arccos(np.clip(initial,0.0,1.0)))
            else:
                theta=float(entry['angle_deg'])
            fade=float(angular_taper(theta,max_angle_deg,fade_deg))
            weight=initial*fade
            if weight>0:
                out[key]={'pixel':entry['pixel'],'weight':weight}
        result.append(out)
    return result


def scalar_map(mesh, images, dictionaries, *, zero_is_invalid):
    """Weighted mean of valid camera pixels for each vertex; invalid->NaN."""
    if len(images)!=4 or len(dictionaries)!=4:
        raise ValueError('Expected four camera images and four camera mappings')
    index={tuple(v):i for i,v in enumerate(np.asarray(mesh.points))}
    sums=np.zeros(mesh.n_points,dtype=np.float64)
    weights=np.zeros(mesh.n_points,dtype=np.float64)
    for image,dic in zip(images,dictionaries):
        im=np.asarray(image,dtype=float)
        if im.ndim!=2:
            raise ValueError('Each camera map must be two-dimensional')
        for key,e in dic.items():
            r,c=e['pixel']
            if not (0<=r<im.shape[0] and 0<=c<im.shape[1]):
                continue
            value=im[r,c]
            if not np.isfinite(value) or (zero_is_invalid and value==0):
                continue
            ii=index[key];ww=e['weight']
            sums[ii]+=value*ww;weights[ii]+=ww
    result=np.full(mesh.n_points,np.nan,dtype=np.float32)
    np.divide(sums,weights,out=result,where=weights>0)
    return result


def to_historical_legacy_keys(mesh, mapping):
    """Old trid_functions.mesh_with_values uses (x,y,round(z)) as vertex key."""
    return [{(key[0],key[1],round(key[2])):entry for key,entry in dic.items()}
            for dic in mapping]

class PreparedProjector:
    """Cache camera-to-vertex/pixel lookup for interactive slider updates.

    Unlike tune_mapping+scalar_map, this path does not rebuild dictionaries or
    Python tuple lookups whenever an angle slider moves.
    """
    def __init__(self, mesh, base_mapping, mode, *, metadata=None):
        if mode not in ('legacy','calibrated'):
            raise ValueError(f'Invalid projection mode: {mode}')
        self.n_points=int(mesh.n_points)
        self.mode=mode
        self._mesh=mesh
        self._base_mapping=base_mapping
        self._metadata=metadata
        self._shift_cache_key=None
        self._shift_cache_projector=None
        self._continuous_pixel_sampling=False
        lookup={tuple(p):i for i,p in enumerate(_mesh_points(mesh))}
        self.camera=[]
        for dic in base_mapping:
            ids=[];rows=[];cols=[];weights=[];angles=[]
            for key, entry in dic.items():
                ids.append(lookup[key]);rows.append(entry['pixel'][0]);cols.append(entry['pixel'][1])
                initial=float(entry['weight'])
                weights.append(initial)
                angle=(np.degrees(np.arccos(np.clip(initial,0.,1.)))
                       if mode=='calibrated' else float(entry['angle_deg']))
                angles.append(angle)
            self.camera.append((np.asarray(ids,dtype=np.intp),
                                np.asarray(rows,dtype=np.intp),
                                np.asarray(cols,dtype=np.intp),
                                np.asarray(weights,dtype=np.float64),
                                np.asarray(angles,dtype=np.float64)))

    def project(self, images, max_angle_deg, fade_deg, *, zero_is_invalid=False,
                camera_offsets=None, camera_only=None):
        shifts=normalized_camera_offsets(camera_offsets)
        if any(a or b for a,b in shifts):
            # Cache the continuous inverse-surface mapping. Angle/fade/map
            # changes reuse it; original unshifted cameras stay unchanged.
            if shifts != self._shift_cache_key:
                vertices = _mesh_points(self._mesh)
                _, up, right = _surface_frame(vertices, mode=self.mode,
                                              metadata=self._metadata)
                if self.mode == 'legacy':
                    # The elliptical loft is a single cylindrical surface.
                    # Use its continuous (azimuth, longitudinal) chart rather
                    # than nearest 3-D triangle reattachment: the latter can
                    # switch abruptly across nearly coincident triangles and
                    # produce the visible comb/wrinkle artefacts.
                    from panoramic.reconstruction.projection_surface_uv import (
                        inverse_uv_samples)
                    samples = inverse_uv_samples(
                        self._mesh, self._base_mapping, shifts, self.mode,
                        self._metadata, vertices=vertices, unit_axis=up,
                        transverse_axis=right, rotate_vectors=_rotate_about_axis)
                else:
                    # Keep the physically calibrated sampling method unchanged.
                    from panoramic.reconstruction.projection_surface_sampling import (
                        inverse_surface_samples)
                    samples = inverse_surface_samples(
                        self._mesh, self._base_mapping, shifts, self.mode,
                        self._metadata, vertices=vertices, unit_axis=up,
                        transverse_axis=right, rotate_vectors=_rotate_about_axis)
                shifted = PreparedProjector.__new__(PreparedProjector)
                shifted.n_points = self.n_points
                shifted.mode = self.mode
                shifted.camera = samples
                shifted._continuous_pixel_sampling = ('uv' if self.mode == 'legacy' else True)
                shifted._shift_cache_key = None
                shifted._shift_cache_projector = None
                shifted._mesh = self._mesh
                shifted._base_mapping = self._base_mapping
                shifted._metadata = self._metadata
                self._shift_cache_projector = shifted
                self._shift_cache_key = shifts
            return self._shift_cache_projector.project(
                images,max_angle_deg,fade_deg,zero_is_invalid=zero_is_invalid,
                camera_only=camera_only)
        if len(images)!=len(self.camera):
            raise ValueError('Camera/mapping count mismatch')
        if camera_only is not None and camera_only not in range(4):
            raise ValueError('Selected camera must be one of CAM1..CAM4')
        sums=np.zeros(self.n_points,dtype=np.float64)
        weights=np.zeros(self.n_points,dtype=np.float64)
        for camera_number,(im,(ids,rr,cc,base,angles)) in enumerate(zip(images,self.camera)):
            if camera_only is not None and camera_only != camera_number:
                continue
            arr=np.asarray(im,dtype=float)
            if arr.ndim!=2:
                raise ValueError('Expected a 2D scalar map for each camera')
            inbounds=(rr>=0)&(rr<arr.shape[0])&(cc>=0)&(cc<arr.shape[1])
            if not np.any(inbounds):
                continue
            local_ids=ids[inbounds];local_rr=rr[inbounds];local_cc=cc[inbounds]
            if self._continuous_pixel_sampling == 'uv':
                from panoramic.reconstruction.projection_surface_uv import bilinear_finite
                intensity=bilinear_finite(
                    arr,local_rr,local_cc,zero_is_invalid=zero_is_invalid)
            elif self._continuous_pixel_sampling:
                from panoramic.reconstruction.projection_surface_sampling import (
                    bilinear_valid_image)
                intensity=bilinear_valid_image(
                    arr,local_rr,local_cc,zero_is_invalid=zero_is_invalid)
            else:
                intensity=arr[local_rr,local_cc]
            effective=base[inbounds]*angular_taper(angles[inbounds],max_angle_deg,fade_deg)
            valid=np.isfinite(intensity)&(effective>0)
            if zero_is_invalid:
                valid &= intensity!=0
            if not np.any(valid):
                continue
            vid=local_ids[valid]
            sums[vid]+=effective[valid]*intensity[valid]
            weights[vid]+=effective[valid]
        result=np.full(self.n_points,np.nan,dtype=np.float32)
        np.divide(sums,weights,out=result,where=weights>0)
        return result


# ---------------------------------------------------------------------------
# Manual camera-to-surface correction (presentation/mapping only).
# ---------------------------------------------------------------------------
def normalized_camera_offsets(offsets=None):
    """Four (azimuth, meridional) angular shifts in degrees, CAM1..CAM4.

    A full 360-degree turn is the identity. No modifications are made to raw
    images, camera calibration or the geometry mesh.
    """
    if offsets is None:
        offsets = [(0., 0.)] * 4
    if isinstance(offsets, dict):
        offsets = [offsets.get(f'CAM{i}', (0., 0.)) for i in range(1, 5)]
    if len(offsets) != 4:
        raise ValueError('Expected four independent CAM1..CAM4 offset pairs.')
    normalized = []
    for pair in offsets:
        if len(pair) != 2:
            raise ValueError('Each camera offset must be (horizontal, vertical) degrees.')
        x, y = map(float, pair)
        if not np.isfinite([x, y]).all() or max(abs(x), abs(y)) > 360:
            raise ValueError('Camera offsets must be finite, within -360°..+360°.')
        norm = lambda a: 0. if abs(a % 360.) < 1e-10 else ((a + 180.) % 360.) - 180.
        normalized.append((norm(x), norm(y)))
    return tuple(normalized)


def _mesh_points(mesh):
    if hasattr(mesh, 'points'):
        pts = np.asarray(mesh.points, dtype=float)
    else:
        from vtk.util.numpy_support import vtk_to_numpy
        pts = np.asarray(vtk_to_numpy(mesh.GetPoints().GetData()), dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 3 or not len(pts) or not np.isfinite(pts).all():
        raise ValueError('Expected a finite Nx3 geometry mesh.')
    return pts


def _unit(v):
    v = np.asarray(v, dtype=float).reshape(3)
    n = np.linalg.norm(v)
    if not np.isfinite(n) or n < 1e-10:
        raise ValueError('Cannot infer a valid camera-offset axis.')
    return v / n


def _surface_frame(points, *, mode='legacy', metadata=None):
    """Mesh-centred longitudinal frame: calibrated anatomy when available.

    For legacy geometry, +Z is the documented long-axis convention.
    The centroid is the mesh coordinate centroid, NOT the world origin.
    """
    center = np.mean(points, axis=0)
    if mode == 'calibrated' and isinstance(metadata, dict) and \
            'longitudinal_world_direction' in metadata:
        up = _unit(metadata['longitudinal_world_direction'])
        right = np.asarray(metadata.get('transverse_right_world', (1., 0., 0.)), float)
    else:
        up = np.array([0., 0., 1.])
        right = np.array([1., 0., 0.])
    right = right - np.dot(right, up) * up
    if np.linalg.norm(right) < 1e-10:
        fallback = np.eye(3)[int(np.argmin(np.abs(up)))]
        right = fallback - np.dot(fallback, up) * up
    return center, up, _unit(right)


def _rotate_about_axis(points, axis, degrees):
    """Rodrigues rotation (array-of-vectors), without changing the origin."""
    if not degrees:
        return points
    angle = np.deg2rad(float(degrees))
    cosine, sine = np.cos(angle), np.sin(angle)
    return points * cosine + np.cross(axis, points) * sine + \
           np.outer(points @ axis, axis) * (1.0 - cosine)


def shift_camera_mappings(mesh, base_mapping, offsets=None, *, mode='legacy', metadata=None):
    """Reposition independent camera observations over the existing mesh.

    Rotate only their original vertex-to-image-sample associations, using
    a nearest-vertex surface reattachment. Horizontal shifts use the anatomy's
    longitudinal axis; vertical shifts use a transverse axis tangent to each
    camera's own observation sector. The original 2D image and mesh stay intact.

    This is an *exploratory manual registration*, not a camera recalibration.
    Large shifts can reattach to remote regions or compress coverage; they
    must be validated against camera-image landmarks before scientific use.
    """
    offsets = normalized_camera_offsets(offsets)
    if len(base_mapping) != 4:
        raise ValueError('Expected four per-camera mappings.')
    if not any(x or y for x, y in offsets):
        return base_mapping  # exactly the old scientific mapping / zero-shift contract
    from scipy.spatial import cKDTree

    vertices = _mesh_points(mesh)
    lookup = {tuple(point): i for i, point in enumerate(vertices)}
    center, up, right = _surface_frame(vertices, mode=mode, metadata=metadata)
    surface_tree = cKDTree(vertices)
    output = []
    for cam, (mapping, (horizontal, vertical)) in enumerate(zip(base_mapping, offsets)):
        if not horizontal and not vertical:
            output.append(mapping)  # preserve the unaffected camera byte-for-byte
            continue
        if not mapping:
            output.append({})
            continue
        keys = list(mapping)
        source_ids = np.fromiter((lookup[key] for key in keys), dtype=np.intp, count=len(keys))
        source_points = vertices[source_ids]
        relative = source_points - center
        radial = relative.mean(axis=0)
        radial -= np.dot(radial, up) * up
        if np.linalg.norm(radial) < 1e-8:
            # CAM1..CAM4 nominal quadrants (right, +other, -right, -other).
            other = _unit(np.cross(up, right))
            radial = (right, other, -right, -other)[cam]
        radial = _unit(radial)
        pitch_axis = _unit(np.cross(up, radial))
        displaced = _rotate_about_axis(relative, pitch_axis, vertical)
        displaced = _rotate_about_axis(displaced, up, horizontal) + center
        distances, dest_ids = surface_tree.query(displaced, k=1, workers=1)
        # On a dense mesh, many-to-one collisions at strongly distorted angles
        # are resolved deterministically by the most accurate surface snap.
        indices = np.lexsort((np.arange(len(keys)), distances, dest_ids))
        kept = {}
        for index in indices:
            target = tuple(vertices[dest_ids[index]])
            if target not in kept:
                kept[target] = mapping[keys[index]]
        output.append(kept)
    return output
