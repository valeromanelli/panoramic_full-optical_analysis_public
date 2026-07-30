"""Command-line utility for projecting four camera pattern masks onto a saved 3D mesh."""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import cv2
import pyvista as pv

import ftn_tridimensional_reconstruction as tridrec
import trid_functions as tridftn


def map_patterns_to_mesh(
    reconstruction_directory: Path,
    pattern_paths: list[Path],
    output_path: Path | None = None,
) -> Path:
    """Project four camera pattern images onto an existing reconstructed mesh.
    
    The function loads the saved camera-to-vertex dictionaries, resizes pattern
    images to 192 x 192 when required, fuses their pixel values on the mesh, and
    writes the result as a ``pattern`` point-data array.
    
    Returns
    -------
    pathlib.Path
        Path of the saved mesh containing the mapped pattern.
    """
    reconstruction_directory = reconstruction_directory.resolve()
    dictionary_paths = [
        reconstruction_directory / f"dict_{index}.pkl" for index in range(1, 5)
    ]
    mesh_candidates = sorted(reconstruction_directory.glob("*.vtk"))
    if not mesh_candidates:
        raise FileNotFoundError("No VTK mesh was found in the reconstruction directory.")
    if len(pattern_paths) != 4:
        raise ValueError("Exactly four pattern images are required.")

    camera_dictionaries = []
    for dictionary_path in dictionary_paths:
        with dictionary_path.open("rb") as file_handle:
            camera_dictionaries.append(pickle.load(file_handle))

    mesh_path = mesh_candidates[0]
    mesh = pv.read(mesh_path)
    pixel_intensities = []
    for pattern_path in pattern_paths:
        pattern = cv2.imread(str(pattern_path), cv2.IMREAD_UNCHANGED)
        if pattern is None:
            raise FileNotFoundError(f"Unable to read pattern image: {pattern_path}")
        if pattern.shape[:2] != (192, 192):
            pattern = cv2.resize(pattern, (192, 192), interpolation=cv2.INTER_NEAREST)
        values, _ = tridrec.create_pixel_value_dict(pattern)
        pixel_intensities.append(values)

    pattern_values, _ = tridftn.mesh_with_values(
        mesh, camera_dictionaries, pixel_intensities, frames_number=1
    )
    mesh.point_data["pattern"] = pattern_values

    if output_path is None:
        output_path = mesh_path.with_name(f"{mesh_path.stem}_pattern{mesh_path.suffix}")
    mesh.save(output_path)
    return output_path


def parse_arguments() -> argparse.Namespace:
    """Parse command-line paths for the reconstruction folder, four pattern images, and output mesh."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reconstruction_directory", type=Path)
    parser.add_argument("patterns", nargs=4, type=Path, metavar="PATTERN")
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def main() -> int:
    """Execute the pattern-to-mesh command-line workflow and report the saved output path."""
    arguments = parse_arguments()
    output_path = map_patterns_to_mesh(
        arguments.reconstruction_directory, arguments.patterns, arguments.output
    )
    print(output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
