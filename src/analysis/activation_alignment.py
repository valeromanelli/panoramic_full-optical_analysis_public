"""Unambiguous beat selection for multi-camera activation maps.

Every activation dictionary is keyed by frame number relative to the selected
interval. The experiment has one shared analyzed temporal reference, so only an exact
common key corresponds to the same beat. If stimulation frames were removed,
these keys refer to the compressed analyzed interval, not original TIFF frames. Do not silently pair by list position.
"""


def assert_common_activation_events(activation_images):
    if activation_images is None or len(activation_images) != 4:
        raise ValueError('Expected activation dictionaries for all four cameras')
    sets = [set(d.keys()) for d in activation_images]
    if not sets[0]:
        raise ValueError('No activation events available for CAM1')
    if any(keys != sets[0] for keys in sets[1:]):
        descriptions = [f'CAM{i+1}: {sorted(map(int, keys))}'
                        for i, keys in enumerate(sets)]
        raise ValueError('Activation event frame keys are not synchronized: '
                         + '; '.join(descriptions)
                         + '. Recompute from a common temporal reference.')
    return sorted(sets[0])


def resolve_activation_maps(activation_images, absolute_frame, selection_start):
    """Return all four maps for the same GUI-displayed analysis event frame."""
    assert_common_activation_events(activation_images)
    key = int(absolute_frame) - int(selection_start)
    if any(key not in d for d in activation_images):
        raise ValueError(f'Activation event {absolute_frame} (relative frame '
                         f'{key}) not present in all four cameras. '
                         'Select a common recorded event.')
    return [d[key] for d in activation_images]
