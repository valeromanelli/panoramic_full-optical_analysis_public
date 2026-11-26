"""Uncalibrated reconstruction from the established 192-slice ellipse list.

The connectivity matches the toolkit's direct ellipse LOFT. Original image-space
ellipse coordinates are NOT altered or rescaled against an anatomical reference.
VTK WindowedSinc is post-processing with protected end rings.
"""
import numpy as np
import pyvista as pv
import vtk
from vtk.util.numpy_support import vtk_to_numpy, numpy_to_vtk


def ellipse_loft(ellipse_params, *, n_angular=256, smooth_preset='very-strong'):
    valid = []
    for z, row in enumerate(ellipse_params):
        cx, cy, a, b, orient = row
        if str(orient).lower() == 'none' or a <= 0 or b <= 0:
            continue
        ax, by = (a, b) if orient == 'x' else (b, a)
        valid.append((z, float(cx), float(cy), float(ax), float(by)))
    if len(valid) < 3:
        raise ValueError('Not enough valid ellipse sections for LOFT')
    if np.any(np.diff([r[0] for r in valid]) != 1):
        raise ValueError('LOFT requires consecutive ellipse rows; check mask alignment')
    theta = np.arange(n_angular) * (2*np.pi/n_angular)
    rings = [np.column_stack([cx+ax*np.cos(theta),cy+by*np.sin(theta),
                              np.full(n_angular,z,dtype=float)])
             for z,cx,cy,ax,by in valid]
    points = np.vstack(rings)
    faces = []
    for k in range(len(rings)-1):
        low=k*n_angular; high=low+n_angular
        for j in range(n_angular):
            j2=(j+1)%n_angular
            faces.extend(([3, low+j,low+j2,high+j2],
                          [3,low+j,high+j2,high+j]))
    b=len(points); t=b+1
    points=np.vstack([points,[valid[0][1],valid[0][2],valid[0][0]],
                              [valid[-1][1],valid[-1][2],valid[-1][0]]])
    top=(len(rings)-1)*n_angular
    for j in range(n_angular):
        j2=(j+1)%n_angular
        faces.extend(([3,b,j2,j],[3,t,top+j,top+j2]))
    mesh=pv.PolyData(points,np.array(faces,dtype=np.int64).ravel())
    if smooth_preset in (None, 'none'):
        return mesh
    presets={'moderate':(20,0.10),'strong':(30,0.04),
             'very-strong':(45,0.02)}
    if smooth_preset not in presets:
        raise ValueError(f'Invalid smoothing preset: {smooth_preset}')
    iterations,passband=presets[smooth_preset]
    poly=vtk.vtkPolyData();poly.DeepCopy(mesh)
    filt=vtk.vtkWindowedSincPolyDataFilter()
    filt.SetInputData(poly)
    filt.SetNumberOfIterations(iterations)
    filt.SetPassBand(passband)
    filt.NormalizeCoordinatesOn()
    filt.BoundarySmoothingOff()
    filt.FeatureEdgeSmoothingOff()
    filt.NonManifoldSmoothingOff()
    filt.Update()
    output=vtk.vtkPolyData();output.DeepCopy(filt.GetOutput())
    if output.GetNumberOfPoints()!=poly.GetNumberOfPoints() or output.GetNumberOfPolys()!=poly.GetNumberOfPolys():
        raise RuntimeError('LOFT smoothing unexpectedly changed topology')
    p=np.asarray(vtk_to_numpy(poly.GetPoints().GetData()),dtype=float)
    q=np.asarray(vtk_to_numpy(output.GetPoints().GetData()),dtype=float)
    if not np.isfinite(q).all():
        raise RuntimeError('LOFT smoothing produced invalid coordinates')
    # Same six-ring smoothstep protection as validated toolkit v1.6.
    levels=np.unique(np.round(p[:,2],decimals=8))
    step=np.median(np.diff(levels))
    if not np.isfinite(step) or step<=0:
        raise RuntimeError('Invalid LOFT ring levels')
    dist=np.minimum(p[:,2]-levels[0],levels[-1]-p[:,2])/step
    w=np.clip(dist/6.0,0.0,1.0)
    w=w*w*(3.0-2.0*w)
    q=p+w[:,None]*(q-p)
    output.GetPoints().SetData(numpy_to_vtk(q,deep=True))
    output.Modified()
    result=pv.wrap(output)
    return result
