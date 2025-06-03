## Imports
# Input
from argparse import ArgumentParser
import copy
from pathlib import Path
from os.path import isfile, isdir, join
from os import listdir, environ, getcwd, makedirs
import re

# Parallel Processing
from concurrent.futures import ThreadPoolExecutor, as_completed
from queue import Queue

# Data
import numpy as np
import pandas as pd
import json

# Util
import datetime as dt
from itertools import groupby

# Logging
from rich.table import Table
from rich.console import Console
from rich.progress import Progress

console = Console()
PW_KEY = "P_WINDOWS"
R_KEY = "RH_R"
L_KEY = "LH_L"
START_KEY = "START"
END_KEY = "END"
PEAK_KEY = "PEAK"
DATA_KEY = "FULL"
TARGET_KEY = "TARGETS"
INITIAL_BALLISTIC_KEY = "BALLISTIC_0"
TERMINAL_BALLISTIC_KEY = "BALLISTIC_1"

class TrialMetadata():
    TRIAL_COLS = [
        "PARTICIPANT",
        "ACC_REQ",
        "FOCUS_REQ",
        "TRIAL_IDX"
    ]
    BEHAVIOUR_COLS = [
        "GESTURE_ORIENTATION_CLASS", 
        "ARM_POSE_CLASS", 
        "FINGER_INCORPORATION_CLASS",
        "HAND",
        "IS_DOMINANT_HAND"
    ]
    POINTING_PHASE_COLS = [
        "GESTURE_START_DELAY_MS",
        "GESTURE_MS",
        "INITIAL_BALLISTIC_MS",
        "TERMINAL_BALLISTIC_MS"
    ]
    TARGET_COLS = [
        "TARGET_ROW",
        "TARGET_COL",
        "TARGET_ROW_NAME",
        "TARGET_COL_NAME",
        "TARGET_NAME",
        "SUB_TARGET_ROW",
        "SUB_TARGET_COL"
    ]
    METADATA_COLS = TRIAL_COLS + BEHAVIOUR_COLS + POINTING_PHASE_COLS + TARGET_COLS        

    def __init__(self, metadata_row):
        # Trial_meta
        self.condition = [
            metadata_row["ACC_REQ"],
            metadata_row["FOCUS_REQ"],
            f'{metadata_row["ACC_REQ"]}_{metadata_row["FOCUS_REQ"]}',
        ]
        self.participant = metadata_row["PARTICIPANT"]
        self.idx = metadata_row["TRIAL_IDX"]
        self.recording_fname = f"{self.condition[2]}_data_{self.idx}.csv"
        self.targets_fname = f"{self.condition[2]}_TARGETS_{self.idx}.json"

        # behaviours
        self.orientation = metadata_row["GESTURE_ORIENTATION_CLASS"]
        self.pose = metadata_row["ARM_POSE_CLASS"]
        self.finger = metadata_row["FINGER_INCORPORATION_CLASS"]
        self.hand = metadata_row["HAND"]
        self.non_pointing_hand = "LEFT" if metadata_row["HAND"] == "RIGHT" else ("RIGHT" if metadata_row["HAND"] == "LEFT" else "UNKNOWN")
        self.side_key = ("l", "LH_L") if self.hand == "LEFT" else ("r", "RH_R")
        self.is_dominant_hand = metadata_row["IS_DOMINANT_HAND"]

        # target
        self.target = [
            metadata_row["TARGET_ROW"], 
            metadata_row["TARGET_COL"], 
            metadata_row["TARGET_NAME"]
        ]
        self.sub_target = [
            metadata_row["SUB_TARGET_ROW"],
            metadata_row["SUB_TARGET_COL"],
            metadata_row["SUB_TARGET_ROW"] + (metadata_row["SUB_TARGET_COL"]*3)
        ]
        self.active_target_str = f"({self.target[0]}{self.target[1]})[{self.sub_target[-1]}]"

        self.augmented_fname = f"{self.condition[-1]}_{self.idx}_Target-{self.target[0]}{self.target[1]}{self.sub_target[0]}{self.sub_target[1]}{self.sub_target[2]}.csv"

        gesture_delay = int(metadata_row["GESTURE_START_DELAY_MS"] / 10)
        gesture_duration = int(metadata_row["GESTURE_MS"] / 10)
        gesture_start = int(metadata_row["INITIAL_BALLISTIC_MS"] / 10)
        gesture_end = int(metadata_row["TERMINAL_BALLISTIC_MS"] / 10)
        self.pointing_start = [gesture_delay, gesture_delay + gesture_start]
        self.pointing_end = [gesture_delay + gesture_duration - gesture_end, gesture_delay + gesture_duration]
        self.pointing_hold = [self.pointing_start[1], self.pointing_end[0]]
        self.data = metadata_row
        
    def metadata_table(self):
        md_table = Table()
        md_table.add_column("Metadata")
        md_table.add_column("Value")
        md_table.add_row("Participant", self.participant)
        md_table.add_row("Condition", self.condition[-1])
        md_table.add_row("Index", str(self.idx))
        md_table.add_section()
        md_table.add_row("Orientation", self.orientation)
        md_table.add_row("Arm Pose", self.pose)
        md_table.add_row("Finger Use", self.finger)
        md_table.add_section()
        md_table.add_row("Target Name", self.target[-1])
        md_table.add_row("Sub Target", str(self.sub_target[-1]))
        md_table.add_section()
        md_table.add_row("Gesture Start", f"{self.pointing_start[0]} - {self.pointing_start[1]}")
        md_table.add_row("Gesture Hold", f"{self.pointing_hold[0]} - {self.pointing_hold[1]}")
        md_table.add_row("Gesture End", f"{self.pointing_end[0]} - {self.pointing_end[1]}")
        return md_table

data_dir = "D:/OneDrive - University of Bath/casual_pointing/interaction_study/training/pointing_dataset"
metadata_path = join(data_dir, "trial_summaries_FINAL.csv")
metadata_json_path = join(data_dir, "trial_summaries.json")
meta_df = pd.read_csv(metadata_path, skipinitialspace=True)#, usecols=TrialMetadata.METADATA_COLS)

# meta_json_df = None
pointing_trials = None
with open(metadata_json_path, 'r') as metadata_file:
    meta_json = json.load(metadata_file)
    pointing_trials = {}
    for participant_meta in meta_json:
        participant = participant_meta["ID"]
        participant_conditions = copy.deepcopy(participant_meta["Conditions"])
        participant_data = {}
        for condition_trials in participant_conditions:
            condition = ("ACCURATE" if condition_trials["ACCURATE"] else "CASUAL", "FOCUSED" if not condition_trials["DISTRACTED"] else "DISTRACTED")
            # print(f"Retrieving data for {participant} - {condition[0]} - {condition[1]}")
            # if not (condition[0] == "ACCURATE" and condition[1] == "DISTRACTOR"):
            #     print(f"Skipping as not accurate and distracted: {condition[0]} - {condition[1]}")
            #     continue

            condition_label = f"{condition[0]}_{condition[1]}"
            trials = condition_trials["TRIALS"]
            condition_data = {}
            for trial in trials:
                trial_data = {}
                trial_idx = trial["TRIAL_IDX"]
                trial_data["IDX"] = trial_idx
                trial_target = trial["TARGET"]
                trial_subtarget = trial["TARGET"]
                trial_target_str = f"Target-{trial_target['ROW']}{trial_target['COLUMN']}{trial_subtarget['ROW']}{trial_subtarget['COLUMN']}{trial_subtarget['ID']}"
                trial_data["TARGET"] = trial_target_str
                trial_data["FRAMES"] = trial["FRAMES"]
                pointing_windows = trial["POINTING_WINDOWS"]
                peaks = None
                hand = None
                flags = {}
                if "FLAGS" in pointing_windows:
                    flags = set([flag for flag, v in pointing_windows["FLAGS"].items() if v is None or v])
                if len(set(flags) - {"NO_GAZE", "B_HANDSHAPE", "TARGET_TRACKING"}) > 0:
                    # console.log(f"{condition} - {trial_idx} | Trial omitted due to present exclusion flags: {flags}")
                    flag = list(set(flags) - {"NO_GAZE", "B_HANDSHAPE"})[-1]

                right = {"START":[], "END": [], "PEAK": []} if R_KEY not in pointing_windows else pointing_windows[R_KEY]
                left = {"START":[], "END": [], "PEAK": []} if L_KEY not in pointing_windows else pointing_windows[L_KEY]
                right_gesture = { }
                left_gesture = { }

                if ("MANUAL" in left and "IGNORE" not in left) and ("MANUAL" in right and "IGNORE" not in right):
                    # console.log(f"{condition} - {trial_idx} | Unable to process as manual overrides given to both hands")
                    pass
                else:
                    if "MANUAL" in right and "IGNORE" not in right: # Manual overrides given
                        if (INITIAL_BALLISTIC_KEY not in right["MANUAL"] and TERMINAL_BALLISTIC_KEY not in right["MANUAL"]):
                            # console.log(f"{condition} - {trial_idx} | Unable to process as no manual overrides given...")
                            pass
                        if INITIAL_BALLISTIC_KEY in right["MANUAL"] and len(right["MANUAL"][INITIAL_BALLISTIC_KEY]):
                            right_gesture[INITIAL_BALLISTIC_KEY] = right["MANUAL"][INITIAL_BALLISTIC_KEY]
                        elif len(right[START_KEY]) > 0 and len(right[END_KEY]) > 0:
                            right_gesture[INITIAL_BALLISTIC_KEY] = [right[START_KEY][0], right[END_KEY][0]]
                        if TERMINAL_BALLISTIC_KEY in right["MANUAL"] and len(right["MANUAL"][TERMINAL_BALLISTIC_KEY]):
                            right_gesture[TERMINAL_BALLISTIC_KEY] = right["MANUAL"][TERMINAL_BALLISTIC_KEY]
                        elif len(right[START_KEY]) > 0 and len(right[END_KEY]) > 0:
                            right_gesture[TERMINAL_BALLISTIC_KEY] = [right[START_KEY][-1], right[END_KEY][-1]]
                    if len(right_gesture) == 0 and ((len(right[START_KEY]) == 2 and len(right[END_KEY]) == 2) and "MANUAL" not in left and ("IGNORE" in left or (len(left[START_KEY]) != 2 and len(left[END_KEY]) != 2))):
                        right_gesture[INITIAL_BALLISTIC_KEY] = [right[START_KEY][0], right[END_KEY][0]]
                        right_gesture[TERMINAL_BALLISTIC_KEY] = [right[START_KEY][-1], right[END_KEY][-1]]

                    if "MANUAL" in left and "IGNORE" not in left:
                        if (INITIAL_BALLISTIC_KEY not in left["MANUAL"] and TERMINAL_BALLISTIC_KEY not in left["MANUAL"]):
                            # console.log(f"{condition} - {trial_idx} | Unable to process as no manual overrides given...")
                            pass
                        if INITIAL_BALLISTIC_KEY in left["MANUAL"] and len(left["MANUAL"][INITIAL_BALLISTIC_KEY]):
                            left_gesture[INITIAL_BALLISTIC_KEY] = left["MANUAL"][INITIAL_BALLISTIC_KEY]
                        elif len(left[START_KEY]) > 0 and len(left[END_KEY]) > 0:
                            left_gesture[INITIAL_BALLISTIC_KEY] = [left[START_KEY][0], left[END_KEY][0]]
                        if TERMINAL_BALLISTIC_KEY in left["MANUAL"] and len(left["MANUAL"][TERMINAL_BALLISTIC_KEY]):
                            left_gesture[TERMINAL_BALLISTIC_KEY] = left["MANUAL"][TERMINAL_BALLISTIC_KEY]
                        elif len(left[START_KEY]) > 0 and len(left[END_KEY]) > 0:
                            left_gesture[TERMINAL_BALLISTIC_KEY] = [left[START_KEY][-1], left[END_KEY][-1]]
                    if len(left_gesture) == 0 and ((len(left[START_KEY]) == 2 and len(left[END_KEY]) == 2) and "MANUAL" not in right and  ("IGNORE" in right or (len(right[START_KEY]) != 2 and len(right[END_KEY]) != 2))):
                        left_gesture[INITIAL_BALLISTIC_KEY] = [left[START_KEY][0], left[END_KEY][0]]
                        left_gesture[TERMINAL_BALLISTIC_KEY] = [left[START_KEY][-1], left[END_KEY][-1]]

                try:
                    if INITIAL_BALLISTIC_KEY in right_gesture and TERMINAL_BALLISTIC_KEY in right_gesture and INITIAL_BALLISTIC_KEY in left_gesture and TERMINAL_BALLISTIC_KEY in left_gesture:
                        # print(f"{condition} - {trial_idx} | Unable to determine hand used for pointing gesture as motion has been detected for both hands.\nright: {right_gesture}, left: {left_gesture}")
                        pass
                    elif INITIAL_BALLISTIC_KEY not in right_gesture and TERMINAL_BALLISTIC_KEY not in right_gesture and INITIAL_BALLISTIC_KEY not in left_gesture and TERMINAL_BALLISTIC_KEY not in left_gesture:
                        # print(f"{condition} - {trial_idx} | Unable to determine hand used for pointing gesture as no motion has been detected for either hand.\nright: {right_gesture}, left: {left_gesture}")#
                        pass
                    elif INITIAL_BALLISTIC_KEY in right_gesture and TERMINAL_BALLISTIC_KEY in right_gesture:
                        hand = "RIGHT"
                        peaks = right_gesture
                    elif INITIAL_BALLISTIC_KEY in left_gesture and TERMINAL_BALLISTIC_KEY in left_gesture:
                        hand = "LEFT"
                        peaks = left_gesture
                    else:
                        print(f"{condition} - {trial_idx} | Unable to determine pointing gesture as missing gesture components.\nright: {right_gesture}, left: {left_gesture}")
                except Exception as pkmn:
                    console.log(f"{condition} - {trial_idx} | Unable to process gesture components", pkmn)
                    # console.log(f"Left peaks: {left}")
                    # console.log(f"Right peaks: {right}")
                    # console.log(f"Left motion: {left_gesture}")
                    # console.log(f"Right motion: {right_gesture}")

                if hand is not None:
                    if peaks[TERMINAL_BALLISTIC_KEY][0] < peaks[INITIAL_BALLISTIC_KEY][1] or peaks[INITIAL_BALLISTIC_KEY][1] < peaks[INITIAL_BALLISTIC_KEY][0] or peaks[TERMINAL_BALLISTIC_KEY][1] < peaks[TERMINAL_BALLISTIC_KEY][0]:
                        # console.log(f"Unable to derive gesture features as at least one identified gesture segment has an invalid range:{f' HOLD: {peaks[INITIAL_BALLISTIC_KEY][1]}-{peaks[TERMINAL_BALLISTIC_KEY][0]}' if peaks[INITIAL_BALLISTIC_KEY][1] > peaks[TERMINAL_BALLISTIC_KEY][0] else ''}{f' BALLISTIC_1: {peaks[INITIAL_BALLISTIC_KEY][0]}-{peaks[INITIAL_BALLISTIC_KEY][1]}' if peaks[INITIAL_BALLISTIC_KEY][1] > peaks[INITIAL_BALLISTIC_KEY][0] else ''}{f' BALLISTIC_2: {peaks[TERMINAL_BALLISTIC_KEY][0]}-{peaks[TERMINAL_BALLISTIC_KEY][1]}' if peaks[TERMINAL_BALLISTIC_KEY][1] > peaks[TERMINAL_BALLISTIC_KEY][0] else ''}")
                        peaks = None
                if peaks is not None:
                    trial_data["PHASES"] = {
                        "START_PHASE": [peaks[INITIAL_BALLISTIC_KEY][0], peaks[INITIAL_BALLISTIC_KEY][1]],
                        "HOLD_PHASE": [peaks[INITIAL_BALLISTIC_KEY][1], peaks[TERMINAL_BALLISTIC_KEY][0]],
                        "END_PHASE": [peaks[TERMINAL_BALLISTIC_KEY][0], peaks[TERMINAL_BALLISTIC_KEY][1]],
                    }
                else:
                    trial_data["PHASES"] = None
                condition_data[trial_idx] = trial_data
            participant_data[condition_label] = condition_data
        pointing_trials[participant] = participant_data

def validation(row):
    # Helpers
    def get_participant_dir(trial_metadata):
        participant_path = [join(data_dir, d) for d in listdir(data_dir) if isdir(join(data_dir, d)) and trial_metadata.participant in d]
        if len(participant_path) < 1:
            console.print(f"[red]Unable to locate trial recording for: {trial_metadata.participant} - {trial_metadata.augmented_fname}[/red]")
            return None
        if len(participant_path) > 1:
            console.print(f"[red]Multiple participant directories found for: {trial_metadata.participant} - {trial_metadata.augmented_fname}[/red]")
            return None
        return participant_path[0]

    def get_augmented_trial(trial_metadata):
        participant_path = get_participant_dir(trial_metadata)
        if participant_path is None:
            return None
        augmented_trial_path = join(
            participant_path, 
            "AUGMENTED", 
            f"{trial_metadata.augmented_fname}"
        )
        if not isfile(augmented_trial_path):
            console.print(f"[orange]Augmented trial not found: {trial_metadata.participant} - {trial_metadata.augmented_fname}[/orange]")
            return None
        
        augmented_trial = pd.read_csv(augmented_trial_path, index_col=0)
        augmented_trial = augmented_trial.set_index(pd.Index(list(range(augmented_trial.shape[0]))))

        return augmented_trial
    
    valid = True
    errors = []
    trial = get_augmented_trial(row)
    meta_data = pointing_trials[row.participant][row.condition[-1]][row.idx]
    # print(meta_data)

    # validate ranges
    ranges_valid = True
    range_errors = []
    for phase_key in ["START_PHASE", "HOLD_PHASE", "END_PHASE"]:
        phase = trial.index[trial["POINTING_PHASE"] == phase_key].tolist()
        # compare phase indices. We subtract 1 from the phase end, as gesture extraction logic used second index as the exclusive 'end', while we use inclusive
        if phase[0] != meta_data["PHASES"][phase_key][0] or phase[-1] != meta_data["PHASES"][phase_key][1]-1:
            # print(f'{phase_key} indices do not match - Trial: [{phase[0]}, {phase[-1]}], Meta: [{meta_data["PHASES"][phase_key][0]}, {meta_data["PHASES"][phase_key][1]}]')
            ranges_valid = False
            range_errors.append((phase_key, [phase[0], phase[-1]], [meta_data["PHASES"][phase_key][0], meta_data["PHASES"][phase_key][1]]))
    if not ranges_valid:
        errors.append(f"Phase indices do not match: {range_errors}")
        valid = False

    hand = row.hand

    # validate angle medians
    medians_valid = True
    median_errors = []
    for augmented_field, meta_field in [
        (f"{hand}_ELBOW_FLEXION VECTOR_COSINE", "PINPOINTING_ELBOW_EXTENSION_MEDIAN"),
        (f"{hand}_FRC ERROR_COSINE", "PINPOINTING_FRC_ERROR_LED_ANGULAR_MEDIAN"),
        (f"{hand}_FRC ERROR_YAW", "PINPOINTING_FRC_ERROR_LED_YAW_MEDIAN"),
        (f"{hand}_FRC ERROR_PITCH", "PINPOINTING_FRC_ERROR_LED_PITCH_MEDIAN"),
        (f"{hand}_IFRC ERROR_COSINE", "PINPOINTING_IFRC_ERROR_LED_ANGULAR_MEDIAN"),
        (f"{hand}_EFRC ERROR_COSINE", "PINPOINTING_EFRC_CYCLOPS_ERROR_LED_ANGULAR_MEDIAN"),
        (f"{hand}_HFRC ERROR_COSINE", "PINPOINTING_HFRC_ERROR_LED_ANGULAR_MEDIAN"),
    ]:
        pointing_median = np.nanmedian(trial.loc[(trial["POINTING_PHASE"] == "HOLD_PHASE"), augmented_field].values) 
        if not np.isclose(pointing_median, row.data[meta_field]):
            medians_valid = False
            median_errors.append((augmented_field, pointing_median, row.data[meta_field]))
    if not medians_valid:
        errors.append(f"Hold phase feature medians do not match: {median_errors}")
        valid = False

    print("\n".join(errors))

    return (valid, errors)

validation(TrialMetadata(meta_df.loc[0,:]))
exit()

def process_row(row, queue):
    try:
        valid, errors = validation(row)
        queue.put(f"Trial for participant {row['PARTICIPANT']} with index {row['TRIAL_IDX']} is {'valid' if valid else f'invalid...{errors}'}")
    except Exception as e:
        queue.put(f"Error processing trial for participant {row['PARTICIPANT']} with index {row['TRIAL_IDX']}: {e}")

# Initialize the queue
completion_queue = Queue()

# Process the DataFrame in parallel using 16 threads
with ThreadPoolExecutor(max_workers=16) as executor:
    futures = [
        executor.submit(process_row, row, completion_queue)
        for _, row in meta_df.iterrows()
    ]

    # Monitor completion
    with Progress() as p_bar:
        c_task = p_bar.add_task(f"Augmenting dataset: ", total=meta_df.shape[0])
        for future in as_completed(futures):
            while not completion_queue.empty():
                message = completion_queue.get()
                if "Error" in message:
                    console.print(f"[red]{message}[/red]")
                # else:
                #     console.print(f"[green]{message}[/green]")
                p_bar.update(c_task, advance=1)