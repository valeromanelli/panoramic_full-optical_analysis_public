import numpy as np


def extract_infos_from_txt(file_path):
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


    # A TXT containing no recognized phases previously produced a *zero-length*
    # timeline without raising.  Video rendering and ROI selection then indexed
    # that empty array.  Let the acquisition loader use its existing fallback
    # for missing/unusable temporal metadata instead of inventing stim times.
    if not (is_pre_stim or is_stim or is_post_stim):
        raise ValueError(
            "No recognizable temporal phases in acquisition metadata "
            "(Pre-Stimulation / Stimulation / Post-Stimulation)."
        )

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

def find_experiment_info_file(folder):
    """Return only the file literally named 'Experiment Info.txt'.

    Ignore AppleDouble sidecars (._Experiment Info.txt), alternate TXT names,
    and case/spacing variations. Do not infer timing from other log files.
    """
    from pathlib import Path

    folder = Path(folder)
    for candidate in folder.iterdir():
        if candidate.name == 'Experiment Info.txt' and candidate.is_file():
            return candidate
    return None

