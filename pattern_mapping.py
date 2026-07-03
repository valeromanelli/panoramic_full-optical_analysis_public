import pyvista as pv
import os
import numpy as np
import pickle as pkl
import cv2
import ftn_tridimensional_reconstruction as tridrec
import trid_functions as tridftn


if __name__ == '__main__':
    # fai un round e un gaussian nel tempo con finestra buona e ritrova il codice del video
    base_path = '/Users/vale/Desktop/line'

    dicts_path = [f'dict_{i}.pkl' for i in range(1, 5)]
    dicts_cams = []
    for path in dicts_path:
        path = os.path.join(base_path, path)
        with open(path, 'rb') as f:
            dicts_cams.append(pkl.load(f))

    mesh_path = os.path.join(base_path, 'line.vtk')
    # mesh_path =
    mesh = pv.read(mesh_path)

    patterns_paths = [f'/Volumes/vale1TB/good_data/2026-03-04/new_mask_{i}.png' for i in range(1, 5)]
    pixel_intensities_tot = []

    for path in patterns_paths:
        path = os.path.join(base_path, path)
        pattern = cv2.imread(path, cv2.IMREAD_UNCHANGED)

        if pattern.shape[0] != 192 or pattern.shape[1] != 192:
            pattern = cv2.resize(pattern, (192, 192), interpolation=cv2.INTER_NEAREST)

        pixel_intensities, _ = tridrec.create_pixel_value_dict(pattern)
        pixel_intensities_tot.append(pixel_intensities)

    pattern_values, _ = tridftn.mesh_with_values(mesh, dicts_cams, pixel_intensities_tot, 1)
    mesh.point_data['pattern'] = pattern_values
    name, ext = os.path.splitext(mesh_path)
    output_mesh_path = name + "_pattern" + ext

    mesh.save(os.path.join(output_mesh_path))




