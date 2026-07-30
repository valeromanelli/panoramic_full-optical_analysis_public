"""Parsing and phase labelling utilities for Panoramic experiment logs and image stacks."""

import numpy as np


def extract_infos_from_txt(file_path):
    """Parse phase durations and repetition counts from an experiment log.
    
    The recorded durations are converted to frame counts using the fixed camera
    frame rate used by the acquisition platform.
    
    Returns
    -------
    dict
        Frame counts for the available experiment phases plus the repetition count.
    """
    frame_rate = 996.31
    repetitions = 1

    logfile_infos = {}
    in_experiment_phases_section = False
    with open(file_path, 'r') as file:
        for line in file:
            new_line = line.strip()

            if new_line == "EXPERIMENT PHASES":
                in_experiment_phases_section = True

            if in_experiment_phases_section:
                if new_line.startswith("Pre-Illumination:"):
                    current_phase = "pre illumination frames (fake)"
                    logfile_infos[current_phase] = []
                if new_line.startswith("Pre-Stimulation:"):
                    current_phase = "pre stimulation frames"
                    logfile_infos[current_phase] = []
                elif new_line.startswith("Stimulation:"):
                    current_phase = "stimulation frames"
                    logfile_infos[current_phase] = []
                elif new_line.startswith("Post-Stimulation:"):
                    current_phase = "post stimulation frames"
                    logfile_infos[current_phase] = []
                elif new_line.startswith("- Actual duration of the phase:"):
                    phase_duration = float(new_line.split(":")[1].strip().split()[0])
                    logfile_infos[current_phase] = int(phase_duration * frame_rate)
                elif new_line.startswith("Stimulation and post stimulation repetitions:") or new_line.startswith("Number of repetitions for stimulation and post-stimulation phases:"):
                    repetitions = int(new_line.split(":")[1].strip())

                elif new_line.startswith("="):
                    break
    logfile_infos["repetitions"] = repetitions

    return logfile_infos


def characterize_data(data, experiment_infos):
    """Reconcile log-derived phase lengths with the number of acquired frames.
    
    A label vector is produced using ``0`` for pre-stimulation, ``1`` for
    stimulation, and ``2`` for post-stimulation. Missing trailing labels are
    assigned to the last phase present in the experiment.
    
    Returns
    -------
    tuple
        Updated experiment metadata, frame-phase labels, whether pre-stimulation
        is present, and whether stimulation is present.
    """
    data_frames_numb = data.shape[0]

    frames_numb_computed = 0
    is_pre_stim = is_stim = is_post_stim = False
    if "pre stimulation frames" in experiment_infos.keys():
        frames_numb_computed += experiment_infos["pre stimulation frames"]
        is_pre_stim = True
    if "stimulation frames" in experiment_infos.keys():
        frames_numb_computed += experiment_infos["stimulation frames"] * experiment_infos["repetitions"]
        is_stim = True
    if "post stimulation frames" in experiment_infos.keys():
        frames_numb_computed += experiment_infos["post stimulation frames"] * experiment_infos["repetitions"]
        is_post_stim = True

    experiment_infos["phases"] = [is_pre_stim, is_stim, is_post_stim]

    frame_phase = []
    if is_pre_stim:
        frame_phase += [0] * experiment_infos["pre stimulation frames"]
    for i in range(experiment_infos["repetitions"]):
        if is_stim:
            frame_phase += [1] * experiment_infos["stimulation frames"]
        if is_post_stim:
            frame_phase += [2] * experiment_infos["post stimulation frames"]

    frame_phase = frame_phase[:data_frames_numb]
    frame_phase = np.array(frame_phase)

    difference_value = data_frames_numb - len(frame_phase)

    if difference_value > 0:
        if is_post_stim:
            experiment_infos["post stimulation frames"] += difference_value
            frame_phase = np.concatenate([frame_phase, np.full(difference_value, 2)])
        elif is_stim:
            experiment_infos["stimulation frames"] += difference_value
            frame_phase = np.concatenate([frame_phase, np.full(difference_value, 1)])
        elif is_pre_stim:
            experiment_infos["pre stimulation frames"] += difference_value
            frame_phase = np.concatenate([frame_phase, np.full(difference_value, 0)])

        """    elif difference_value < 0:
        if is_post_stim:
            experiment_infos["post stimulation frames"] += difference_value
        elif is_stim:
            experiment_infos["stimulation frames"] += difference_value
        elif is_pre_stim:
            experiment_infos["pre stimulation frames"] += difference_value"""

    return experiment_infos, frame_phase, is_pre_stim, is_stim


def choncator(stack, frame_phase, start, end):
    """Remove optical-stimulation frames and their immediate temporal neighbours.
    
    The phase labels are restricted to the selected interval, expanded by one
    frame on each side of every stimulation sample, and used to filter the stack.
    """
    new_frame_phase = frame_phase[start:end]
    mask_ones = (new_frame_phase == 1)
    mask_extended = mask_ones.copy()
    shifts = [-1, 0, 1]
    for s in shifts:
        if s < 0:
            mask_extended[:s] |= mask_ones[-s:]
        elif s > 0:
            mask_extended[s:] |= mask_ones[:-s]

    filtered_stack = stack[~mask_extended]

    return filtered_stack
