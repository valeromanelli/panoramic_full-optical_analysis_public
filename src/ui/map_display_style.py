"""Serializable, display-only map styles shared by the 2D GUI, 3D preview and exports.

No scientific map values are changed. 2D activation widgets display milliseconds
although the source projection/CSV arrays contain frame indices.
"""
from __future__ import annotations

import numpy as np


INVALID_RGB = (174, 174, 174)


def style_from_widget(widget, *, multiplier=1.0, units='source units'):
    """Snapshot the Matplotlib *rendered* style, not uncommitted text fields.

    Assumes each camera for a map type shares the same display style (as the
    current mapping controller sets them together).
    """
    image = getattr(widget, 'imm', None)
    if image is None or not hasattr(widget, 'value_map'):
        return None
    low, high = (float(value) for value in image.get_clim())
    multiplier = float(multiplier)
    if not (np.isfinite(low) and np.isfinite(high) and high > low
            and np.isfinite(multiplier) and multiplier > 0):
        return None
    colormap = image.get_cmap()
    samples = np.asarray(colormap(np.linspace(0, 1, 256)), dtype=float)
    colors = np.clip(np.rint(samples[:, :3] * 255), 0, 255).astype(np.uint8)
    return {
        'display_range': [low, high],
        'color_table_rgb': colors.tolist(),
        'colormap_name': colormap.name,
        'value_multiplier': multiplier,
        'display_units': units,
        'invalid_color_rgb': list(INVALID_RGB),
    }


def rgb_for_values(values, style):
    """Map original scalar values to VTK-compatible RGB tuples (uint8).

    Input NaNs remain invalid. The color range clips values only for display;
    numeric source arrays are never clipped or rescaled in-place.
    """
    scalar = np.asarray(values)
    if scalar.ndim != 1:
        raise ValueError('Expected one scalar value per mesh vertex.')
    colors = np.asarray(style['color_table_rgb'], dtype=np.uint8)
    if colors.shape != (256, 3):
        raise ValueError('A color table must contain exactly 256 RGB entries.')
    low, high = style['display_range']
    multiplier = float(style['value_multiplier'])
    good = np.isfinite(scalar)
    rgb = np.empty((scalar.size, 3), dtype=np.uint8)
    rgb[:] = np.asarray(style['invalid_color_rgb'], dtype=np.uint8)
    if np.any(good):
        normalized = (np.asarray(scalar[good], dtype=float) * multiplier - low) / (high - low)
        indices = np.clip(np.rint(np.clip(normalized, 0.0, 1.0) * 255), 0, 255).astype(np.uint8)
        rgb[good] = colors[indices]
    return rgb


# Numeric source scalar names are stable interfaces, not presentation fields.
PROJECTED_STYLE_ARRAYS = {
    'apa': 'apa', 'apa_2d': 'apa',
    'apd': 'apd', 'apd_2d': 'apd',
    'ttp': 'ttp', 'ttp_2d': 'ttp',
    'activation_mean': 'mean_activation',
    'activation_mean_2d': 'mean_activation',
    'activation_pixelwise': 'pixelwise',
    'activation_pixelwise_2d': 'pixelwise',
}


def add_rgb_arrays(mesh, styles, *, array_mapping=PROJECTED_STYLE_ARRAYS):
    """Append presentation-only *_rgb arrays to a COPY of a PyVista mesh."""
    originally_active = getattr(mesh, 'active_scalars_name', None)
    matched = {}
    for array_name, style_key in array_mapping.items():
        if array_name not in mesh.point_data or style_key not in styles:
            continue
        values = np.asarray(mesh.point_data[array_name])
        if values.ndim != 1 or len(values) != mesh.n_points:
            continue
        rgb_name = f'{array_name}_rgb'
        mesh.point_data[rgb_name] = rgb_for_values(values, styles[style_key])
        matched[array_name] = rgb_name
    if originally_active in mesh.point_data and hasattr(mesh, 'set_active_scalars'):
        mesh.set_active_scalars(originally_active, preference='point')
    return matched
