# imports
import sys
from os.path import isfile, isdir, join, realpath, dirname
import traceback

script_root = dirname(dirname(realpath(__file__)))
sys.path.insert(1, script_root)

## Functional
import datetime as dt
from argparse import ArgumentParser
from pathlib import Path
from os import listdir
import os
import re
import numpy as np
import pandas as pd
import json
from itertools import groupby
from functools import reduce
import scipy.ndimage as sn
from scipy.signal import find_peaks

## data
# from visualisation.trialPlotter import TrialVisualiser
from data.readers.markerless_data_reader import MarkerlessDataReader
from data.readers.marker_data_reader import MarkerDataReader
from data.Targets import Target
from data.Trials import Trial

## Usability
from rich.table import Table
from rich.console import Console
from rich.progress import Progress

# Parallel Processing
from concurrent.futures import ThreadPoolExecutor, as_completed
from queue import Queue

# Const
console = Console()
QUESTIONNAIRE_FNAME = "FULL_surveyResults.json"
C3D_FNAME = "pose_0.c3d"
TARGET_FNAME = "Static 1.tsv"

MARKERS_DT = "MARKERS"
RIGID_BODY_DT = "RIGID BODY"
SKELETON_DT = "SKELETON"
MARKERLESS_DT = "MARKERLESS"
TARGET_DT = "TARGET"
MOTION_DT = "MOTION"

CONDITIONS_KEY = "Conditions"
CONDITION_ORDER_KEY = "Condition Order"
ERRORS_KEY = "Errors"
TRIALS_KEY = "Trials"
DEMOGRAPHICS_KEY = "Demographics"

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

## Regex
participant_regex = re.compile(r'^.*[A-Za-z0-9]+[-][A-Za-z0-9]+[-][A-Za-z0-9]+[-][A-Za-z0-9]+[-][A-Za-z0-9]+.*')
date_regex = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")
int_regex = re.compile(r"^[0-9]+$")
range_regex = re.compile(r"^[0-9]+[-][0-9]+$")
not_regex = re.compile(r"^[!].+$")
all_regex = re.compile(r"^[aA](?:[lL]{2})?$")
confirm_regex = re.compile(r"^[yY](?:[eE][sS])?$")
reject_regex = re.compile(r"^[nN][oO]?$")

## Conditions
POINTING_CONDITIONS = [
    "PROXIMAL_FOCUSED",
    "PROXIMAL_DISTRACTED",
    "HIPFIRE_FOCUSED",
    "HIPFIRE_DISTRACTED"
]

GESTURE_CONDITIONS = [
    "WAVE_LEFT",
    "WAVE_RIGHT",
    "DRAW-INFINITY_LEFT",
    "DRAW-INFINITY_RIGHT",
    "SWIPE-LEFT_LEFT",
    "SWIPE-LEFT_RIGHT",
    "SWIPE-RIGHT_LEFT",
    "SWIPE-RIGHT_RIGHT",
    "SWIPE-UP_LEFT",
    "SWIPE-UP_RIGHT",
    "SWIPE-DOWN_LEFT",
    "SWIPE-DOWN_RIGHT",
    "PUSH-OUT_LEFT",
    "PUSH-OUT_RIGHT",
    "PULL-IN_LEFT",
    "PULL-IN_RIGHT",
    "PICK-UP-PHONE_LEFT",
    "PICK-UP-PHONE_RIGHT",
    "REACH-FOR-OBJECT_LEFT",
    "REACH-FOR-OBJECT_RIGHT",
    "DRINK-FROM-CUP_LEFT",
    "DRINK-FROM-CUP_RIGHT",
    "CROSS-BODY-SHOULDER-STRETCH_LEFT",
    "CROSS-BODY-SHOULDER-STRETCH_RIGHT",
    "CIRCLE-CLOCKWISE_LEFT",
    "CIRCLE-CLOCKWISE_RIGHT",
    "CIRCLE-ANTICLOCKWISE_LEFT",
    "CIRCLE-ANTICLOCKWISE_RIGHT",
    "ZIG-ZAG_LEFT",
    "ZIG-ZAG_RIGHT",
    "CLAP_BOTH",
    "LIFT-ARMS_BOTH"
]

# Helpers
class json_serialize(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, dt.datetime):
            return obj.isoformat()
        return json.JSONEncoder.default(self, obj)

def extend_errors(metadata, error_str):
    if ERRORS_KEY in metadata:
        metadata[ERRORS_KEY].append(error_str)
    else:
        metadata[ERRORS_KEY] = [error_str]

def generate_participant_table(root_path, participants):
    participants_table = Table()
    participants_table.add_column("#")
    participants_table.add_column("Selected")
    participants_table.add_column("Participant ID")
    participants_table.add_column("Gesture Aggregated")

    aggregated_trials_path = join(root_path, "AGGREGATED")
    aggregated_trials = set(listdir(aggregated_trials_path)) if isdir(aggregated_trials_path) else set()
    
    for idx, row in enumerate(participants):
        if type(row) is tuple:
            participant = row[0]
            selected = row[1]
        else:
            participant = row
            selected = False
        aggregated = participant in aggregated_trials
        aggregated_colour =  "green" if aggregated else "red"
        selected_colour = "green" if selected else "red"
        participants_table.add_row(
            str(idx),
            f"[{selected_colour}]{selected}[/{selected_colour}]",
            participant,
            f"[{aggregated_colour}]{aggregated}[/{aggregated_colour}]"
        )
    return participants_table

def fetch_metadata(lines, match, on_first=True):
    extracted = []
    for line in lines:
        if line[0] == match:
            if on_first:
                return line[1:]
            if line[1] == "LED Activated":
                extracted.append(line[1:])
        
    return extracted

TRIAL_DATA_PROCESSING = {
    MARKERS_DT: {
        "Header": "Frame",
        "HeaderExtractors": [
            lambda lines: ("StartTimeStamp", dt.datetime.fromisoformat(fetch_metadata(lines, "TIME_STAMP")[0].replace(", ", "T"))),
            lambda lines: ("StartEvents", fetch_metadata(lines, "EVENT", False)),
            lambda lines: ("Frequency", int(fetch_metadata(lines, "FREQUENCY")[0])),
            lambda lines: ("FrameCount", int(fetch_metadata(lines, "NO_OF_FRAMES")[0]))
        ]
    },
    # RIGID_BODY_DT: {
    #     "Header": "Frame",
    #     "HeaderExtractors": [],
    #     "ColumnFilters": None
    # },
    # SKELETON_DT: {
    #     "Header": "Frame",
    #     "HeaderExtractors": [],
    #     "ColumnFilters": None#lambda dataframe: hand_skeleton_relabelling(dataframe)
    # },
    MARKERLESS_DT: {
        "HeaderExtractors": [
            lambda c3d_reader: ("FRAMES", c3d_reader.frame_count)
        ]
    },
    TARGET_DT: {
        "Header": "Frame",
        "HeaderExtractors": [
            lambda lines: ("StartTimeStamp", dt.datetime.fromisoformat(fetch_metadata(lines, "TIME_STAMP")[0].replace(", ", "T"))),
            lambda lines: ("StartEvents", fetch_metadata(lines, "EVENT", False)),
            lambda lines: ("Frequency", int(fetch_metadata(lines, "FREQUENCY")[0])),
            lambda lines: ("FrameCount", int(fetch_metadata(lines, "NO_OF_FRAMES")[0]))
        ]
    }
}

# Given the participant path, extract the ID, get the participant demographics, get the condition order?, 
def get_participant_metadata(metadata_json, participant_id):
    if metadata_json is None:
        return {}

    return metadata_json.get(participant_id, {}).copy()

def process_target_markers(targets_path):
    def get_target_markers(marker_data, marker_positions):
        for target_marker in Target.target_ids.keys():
            for marker in ["X", "Y", "Z"]:
                # print(f'Processing {target_marker}_{marker}: [{marker_data[f"{target_marker}_{marker} X"]}, {marker_data[f"{target_marker}_{marker} Y"]}, {marker_data[f"{target_marker}_{marker} Z"]}]')
                marker_positions[f"{target_marker}_{marker}"] = np.array([
                    0 if f"{target_marker} - {marker} X" not in marker_data else np.nanmean(marker_data[f"{target_marker} - {marker} X"].values),
                    0 if f"{target_marker} - {marker} Y" not in marker_data else np.nanmean(marker_data[f"{target_marker} - {marker} Y"].values),
                    0 if f"{target_marker} - {marker} Z" not in marker_data else np.nanmean(marker_data[f"{target_marker} - {marker} Z"].values)
                ])
    target_extractor = TRIAL_DATA_PROCESSING[TARGET_DT]
    target_markers = MarkerDataReader(targets_path, TARGET_DT, target_extractor["Header"], target_extractor["HeaderExtractors"])
    target_markers.fetch_metadata()
    target_markers.fetch_data()
    target_marker_data = target_markers.data
    
    marker_positions = {}
    get_target_markers(target_marker_data, marker_positions)

    targets = {
        target_id: dict(targets_markers) for target_id, targets_markers in groupby(marker_positions.items(), lambda target_name: target_name[0].split('_')[0])
    }
    # print(targets)
    target_positions = {}
    for target_key, target_markers in targets.items():
        # target_markers = { key: coords for key, coords in marker_positions.items() if key.startswith(target_key) }
        target = Target(Target.target_ids[target_key][0], Target.target_ids[target_key][1])
        # print(target_markers)
        target.init_position_from_marker_set(target_markers)
        target_positions[f"({Target.target_ids[target_key][0]}{Target.target_ids[target_key][1]})"] = target
    # print(target_positions)
    return { key: value for key, value in target_positions.items() }

def estimate_gesture_window(motion_df, threshold = 0.2):
    smoothed_motion = sn.uniform_filter1d(motion_df.values, 20) # motion_df.values
    smoothed_motion[smoothed_motion < threshold] = .0
    # TODO - Filter out low velocity to 0, what threshold, 0.2m/s

    # want to filter out noisy peaks, caused due to tracking errors having markers 'snap' to new location, resulting in huge derived velocity
    # Below is a quick but not brilliant approach, which just removes data from velocity spikes, leaving gaps.
    #  Can result in bad pointing window estimation if spike within pointing gesture.

    spike_filter = np.abs(smoothed_motion - np.roll(smoothed_motion, 1)) > 1
    spike_filter[0] = False
    spike_filter[-1] = False
    smoothed_motion[spike_filter] = .0
    peaks, peak_props = find_peaks(smoothed_motion, height=(None, None), distance=25, prominence=(0.5, 5))

    if peaks.shape[0] > 0:
        # min = np.min(peak_props['peak_heights'])
        # mean = np.mean(peak_props['peak_heights'])
        median = np.median(peak_props['peak_heights'])
        if peaks.shape[0] > 2:
            filter = peak_props['peak_heights'] >= median
            peak_props = { key: value[filter] for key, value in peak_props.items() }
            peaks = peaks[filter]
        
    windows = (peaks, np.array([], dtype=np.int32) if "left_bases" not in peak_props else peak_props["left_bases"], np.array([], dtype=np.int32) if "right_bases" not in peak_props else peak_props["right_bases"])

    return windows

def get_hand_motion(trial_data, indices):
    # print(trial_data)
    markerless_df = [v for k, v in trial_data if k == MARKERLESS_DT]
    # print(frame_count)
    frame_count = np.sum(indices)
    if markerless_df is None:
        motion_df = pd.DataFrame(data = np.zeros((frame_count, 4)), index=list(range(frame_count)), columns=["l_hand_vel", "l_hand_acc", "r_hand_vel", "r_hand_acc"])
        trial_data.append((MOTION_DT, motion_df))
        return motion_df
    markerless_df = markerless_df[0]
    left_hand_pos = markerless_df.loc[:, [f"l_hand {axis}" for axis in ["X", "Y", "Z"]]].values
    # get velocity forward and backwards, take average, adjust to m/s
    left_hand_velocity = np.zeros(frame_count)
    left_hand_velocity[1:] = np.linalg.norm(((left_hand_pos[1:, :] - left_hand_pos[:-1, :]) / 1000.) / (1/100.), axis=1)
    left_hand_velocity[0] = np.linalg.norm(left_hand_pos[1, :] - left_hand_pos[0, :])
    left_hand_acceleration = np.zeros(frame_count)
    left_hand_acceleration[1:] = (left_hand_velocity[1:] - left_hand_velocity[:-1])
    left_hand_acceleration[0] = -(left_hand_velocity[1] - left_hand_velocity[0])
    # left_hand_velocity = sn.uniform_filter1d(left_hand_velocity, 20)
    # left_hand_acceleration = sn.uniform_filter1d(left_hand_acceleration, 20)
    right_hand_pos = markerless_df.loc[:, [f"r_hand {axis}" for axis in ["X", "Y", "Z"]]].values
    right_hand_velocity = np.zeros(frame_count)
    right_hand_velocity[1:] = np.linalg.norm(((right_hand_pos[1:, :] - right_hand_pos[:-1, :]) / 1000.) / (1/100.), axis=1)
    right_hand_velocity[0] = np.linalg.norm(right_hand_pos[1, :] - right_hand_pos[0, :])
    right_hand_acceleration = np.zeros(frame_count)
    right_hand_acceleration[1:] = (right_hand_velocity[1:] - right_hand_velocity[:-1])
    right_hand_acceleration[0] = -(right_hand_velocity[1] - right_hand_velocity[0])
    # right_hand_velocity = sn.uniform_filter1d(right_hand_velocity, 20)
    # right_hand_acceleration = sn.uniform_filter1d(right_hand_acceleration, 20)
    motion_df = {
        "i": np.array(range(frame_count)),
        "l_hand_vel": left_hand_velocity,
        "l_hand_acc": left_hand_acceleration,
        "r_hand_vel": right_hand_velocity,
        "r_hand_acc": right_hand_acceleration,
    }
    motion_df = pd.DataFrame(motion_df)
    trial_data.append((MOTION_DT, motion_df))
    return motion_df

## Pointing Study
def process_pointing_participant(force, participant_id, participant_path, participant_metadata):
    def get_trial_logs_condition(f):
        f_path = Path(join(participant_path, f))
        name = f_path.stem
        timestamp = name.split("_")
        name = "_".join(timestamp[:-1])
        timestamp = timestamp[-1]

        return (name, timestamp, str(f_path.absolute()))
    
    def get_qtm_condition(f):
        f_path = join(participant_path, f)
        name = Path(f_path).stem
        datatype = name.split('.')[0].split("_")
        # print(datatype)

        # Want to change name given the suffix (e.g. swap 2 with "RIGHT" and 1 with either BOTH or LEFT, pending the gesture)
        name = datatype[0].split(" ")
        order = int(name[1])
        name = name[0].replace('-', '_')
        # print(name)
        if len(datatype) > 1:
            # print(datatype)
            datatype = "_".join(datatype[1:]).split(".")[0]
            if "6D" in datatype:
                datatype = RIGID_BODY_DT
            elif "s_LH" in datatype or "s_RH" in datatype:
                datatype = SKELETON_DT
            else:
                datatype = f"ERROR: {datatype}"
        else:
            datatype = MARKERS_DT

        return (name, datatype, order, f_path)
    
    def get_theia_condition(d):
        d_path = join(participant_path, d)
        
        # Want to change name given the suffix (e.g. swap 2 with "RIGHT" and 1 with either BOTH or LEFT, pending the gesture)
        name = Path(d_path).stem.split(" ")
        order = int(name[1])
        name = name[0].replace('-', '_')
        
        f_path = join(d_path, C3D_FNAME)
        if not isfile(f_path):
            print(f"Unable to locate markerless pose data at {d_path}")
            f_path = None
        # f_path = [f for f in listdir(d_path) if isfile(join(d_path, f)) and f == C3D_FNAME]
        # print(listdir(d_path))
        # print([f for f in listdir(d_path) if isfile(join(d_path, f))])
        # print([f for f in listdir(d_path) if isfile(join(d_path, f)) and f == C3D_FNAME])
        # print(C3D_FNAME)
        # if len(f_path) != 1:
        #     print(f"Unable to locate markerless pose data at {d_path}")
        #     f_path = None
        # else:
        #     f_path = join(d_path, f_path[0])

        return (name, MARKERLESS_DT, order, f_path)
    
    print(f"Loading Pointing trial data for participant: {participant_id}, {participant_path}")

    ## Safer, as only grab expected files, and can derive expected file mappings, rather than needing to preprocess file names to get accurate grouping
    # 1. For each expected condition
    # 1.1. find server files (check if any are missing)
    # 1.2. for each server file, find mocap files (check if any missing)
    # 1.3. group files for the same condition

    # 2. Extract the trials (timestamp, gesture, and 'target') for each condition.

    # 3. Match TSV data to trials
    # 3.1. Order TSVs by start time (suffixes should be in correct order, but just to be safe)
    # 3.2. Extract the LED events in the mocap TSV (check if expected count)
    # 3.3. if incorrect count, provide index for first trial (e.g. do we skip first or last trials?)
    # 3.4. otherwise, derive the frames to read for that trial (50 before event, 450 after)
    # 3.5. repeat for next TSV until all trials are accounted for, or found missing.

    # 4. Aggregate
    # 4.1. for each file, read required data from given frames
    # 4.2. Merge into single dataframe
    # 4.3. Export dataframe to AGGREGATED directory, with trial participant, condition, and count in name.
    # 4.4. Create metadata from timestamp, frame count, participant, target, condition, etc or any errors, and add to trial_metadata

    participant_metadata_json = {
        CONDITION_ORDER_KEY: [],
        CONDITIONS_KEY: {},
        DEMOGRAPHICS_KEY: {},
        ERRORS_KEY: []
    }
    participant_output_path = join(output_dir, participant_id)
    os.makedirs(participant_output_path, exist_ok=True)

    # trial_sessions = [(f, join(participant_path, f)) for f in listdir(participant_path) if isfile(join(participant_path, f)) and ".txt" in f and ".stroop" not in f and ".skip" not in f]
    participant_recordings = [f for f in listdir(participant_path) if isfile(join(participant_path, f)) and ".txt" in f and ".stroop" not in f and ".skip" not in f]
    participant_recordings = {condition.replace("_INDIVIDUAL", "").replace("-", ""): (f, timestamp) for condition, timestamp, f in map(get_trial_logs_condition, participant_recordings)}
    
    questionnaire_pth = join(participant_path, QUESTIONNAIRE_FNAME)
    if isfile(questionnaire_pth):
        with open(questionnaire_pth, "r") as questionnaire_file:
            participant_metadata_json[DEMOGRAPHICS_KEY] = json.load(questionnaire_file) #, cls=json_serialize)
    else:
        print(f"Unable to locate demographics at {questionnaire_pth}")
        extend_errors(participant_metadata_json, "Unable to locate demographics.")
        return participant_metadata_json
    
    match participant_metadata_json[DEMOGRAPHICS_KEY]["0_0_hand-dom"]:
        case "I'm Right Handed":
            participant_metadata_json["Dominant Hand"] = "RIGHT"
        case "I'm Left Handed":
            participant_metadata_json["Dominant Hand"] = "LEFT"
        case "I'm Ambidextrous":
             participant_metadata_json["Dominant Hand"] = "BOTH"

    participant_metadata_json["Age"] = participant_metadata_json[DEMOGRAPHICS_KEY]["0_0_age"]
    participant_metadata_json["Gender"] = participant_metadata_json[DEMOGRAPHICS_KEY]["0_0_gender"]
    
    if "0_1_eye-dom" in participant_metadata_json[DEMOGRAPHICS_KEY]:
        match participant_metadata_json[DEMOGRAPHICS_KEY]["0_1_eye-dom"]:
            case "Right Eye Dominant": 
                participant_metadata_json["Eye Dominance"] = "RIGHT"
            case "Left Eye Dominant": 
                participant_metadata_json["Eye Dominance"] = "LEFT"
            case "Unable to Determine": 
                participant_metadata_json["Eye Dominance"] = "UNKNOWN"
    
    else:
        participant_metadata_json["Eye Dominance"] = "NA"

    participant_metadata_json["Eye IPD"] = participant_metadata_json[DEMOGRAPHICS_KEY]["0_1_eye-ipd"] if "0_1_eye-ipd" in participant_metadata_json[DEMOGRAPHICS_KEY] else -1

    ## Safer, as only grab expected files, and can derive expected file mappings, rather than needing to preprocess file names to get accurate grouping
    # 0. Find the folder with the data (will be of the format [0-9]{4}-[0-9]{2}-[0-9]{2}, with c3d data under [0-9]{4}-[0-9]{2}-[0-9]{2}_c3d)
    # 0.1. find server files (check if any are missing)
    # 0.2. find mocap files (check if any missing)
    # 0.3. group files for the same condition
    mocap_dir_re = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")
    mocap_dir = [join(participant_path, d) for d in listdir(participant_path) if isdir(join(participant_path, d)) and mocap_dir_re.match(d) is not None]
    if len(mocap_dir) != 1:
        print(f"Unable to process {participant_id}, as unable to locate Qualisys mocap data")
        extend_errors(participant_metadata_json, f"Unable to locate QTM mocap data within {participant_path}")
    mocap_dir = mocap_dir[0]
    # print(mocap_dir)
    mocap_data = {}
    for condition_key, condition_data in groupby(
        map(
            get_qtm_condition,
            [
                join(mocap_dir, f) for f in listdir(mocap_dir) 
                    if ".tsv" in f and ".skip" not in f and "Static" not in f
            ]
        ), lambda x: (x[0], x[2])
    ):
        # print(list(condition_data))
        if condition_key[0] not in mocap_data:
            mocap_data[condition_key[0]] = {}
        if condition_key[1] not in mocap_data[condition_key[0]]:
            mocap_data[condition_key[0]][condition_key[1]] = []
        # print(condition_key)
        for con_key, datatype, idx, pth in list(condition_data):
            if datatype in TRIAL_DATA_PROCESSING:
                mocap_data[condition_key[0]][condition_key[1]].append((
                    datatype, 
                    MarkerDataReader(pth, datatype, TRIAL_DATA_PROCESSING[datatype]["Header"], TRIAL_DATA_PROCESSING[datatype].get("HeaderExtractors", None), TRIAL_DATA_PROCESSING[datatype].get("ColumnFilters", None))
                ))
    # print(mocap_data)
    theia_data_dirs = [
        join(mocap_dir, d) for d in listdir(mocap_dir) 
                if isdir(join(mocap_dir, d)) and ".skip" not in d
    ]
    for condition_key, condition_data in groupby(
        map(get_theia_condition, theia_data_dirs), 
        lambda x: (x[0], x[2])
    ):
        if condition_key[0] not in mocap_data:
            extend_errors(participant_metadata_json, f"Theia mocap data found but no QTM data available -  {participant_path} - {condition_key[0]}")
            continue
        if condition_key[1] not in mocap_data[condition_key[0]]:
            extend_errors(participant_metadata_json, f"Theia mocap data found but no QTM data available -  {participant_path} - {condition_key[0]} - {condition_key[1]}")
            continue
        for con_key, datatype, idx, pth in list(condition_data):
            if datatype in TRIAL_DATA_PROCESSING:
                mocap_data[condition_key[0]][condition_key[1]].append((
                    datatype, 
                    MarkerlessDataReader(pth, datatype, 1000) # It seems a theia update has changed the scale for this to be meters rather than mm :(
                ))
    # print("Markerless data retrieved")

    for condition_key in mocap_data.keys():
        recording_count = len(mocap_data[condition_key])
        if recording_count != 2:
            extend_errors(participant_metadata_json, f"Condition found without exactly 2 recordings -  {participant_path} - {recording_count}")
        else:
            mocap_data[condition_key] = [
                recording_data for recording_id, recording_data in sorted(mocap_data[condition_key].items(), key=lambda x: x[0])
            ]
    
    # print("MOCAP data ordered")
    # print(mocap_data)

    target_pth = join(mocap_dir, TARGET_FNAME)
    # print(target_pth)
    target_data = None
    if isfile(target_pth):
        target_data = process_target_markers(target_pth)
        if target_data is None:
            extend_errors(participant_metadata_json, f"Unable to extract target data from {target_pth}")
            return participant_metadata_json
    else:
        extend_errors(participant_metadata_json, f"Unable to locate target data at {target_pth}")
        return participant_metadata_json
    
    # print(mocap_data)
    # print(target_data)

    manual_sync_path = join(participant_path, "manual_sync.json")
    manual_sync = None
    # print(manual_sync_path)
    if isfile(manual_sync_path):
        with open(manual_sync_path, 'r') as manual_sync_file:
            manual_sync = json.load(manual_sync_file)
            print(manual_sync)

    # print(mocap_data)

    for condition_key in POINTING_CONDITIONS:
        condition_metadata = {
            TRIALS_KEY: {},
            ERRORS_KEY: []
        }
        print(f"processing {participant_id} - {condition_key}")
        if condition_key in participant_recordings:
            # print(mocap_data[condition_key])
            if condition_key not in mocap_data:
                extend_errors(condition_metadata, f"Unable to locate {condition_key} mocap data")
                continue
            trial_idx = 0
            condition_recordings = mocap_data[condition_key]
            trial_logs_pth = participant_recordings[condition_key][0]
            trials = Trial.load_trials_from_LED_activation_logs(trial_logs_pth)
            timestamp = participant_recordings[condition_key][1]

            for condition_recording in condition_recordings:
                if len(condition_recording) < 1:
                    extend_errors(condition_metadata, f"Unable to locate trials {trial_idx}-{trial_idx+45} for {condition_key} mocap data")
                    continue
                marker_data = [v for k, v in condition_recording if k == MARKERS_DT][0]
                if "StartEvents" not in marker_data.metadata:
                    marker_data.fetch_metadata()
                led_events = marker_data.metadata["StartEvents"]
                start_time = marker_data.metadata["StartTimeStamp"]
                first_capture_event = start_time + dt.timedelta(seconds=float(led_events[0][-1]))
                
                if marker_data.data is None:
                    marker_data.fetch_data()
                markers_df = marker_data.data
                event_count_diff = 45 - len(led_events)
                # print(f"Processing {len(led_events)}, expecting: 45")
                # Extract the LED events in the mocap TSV (check if same count)
                # - if incorrect count, provide index for first trial (e.g. do we skip first or last trials?)
                # - otherwise, derive the frames to read for that trial (50 before event, 400 after)
                tailing_trials_to_skip = 0
                first_event_idx = 0
                if event_count_diff != 0: # A complete recording should contain 45 trials.
                    print(f"Unable to sync recorded data to LED events due to size mismatch (Captured: {len(led_events)}, Expected: 45, Diff: {event_count_diff}).")
                    print(f"First Event in capture: {first_capture_event}, First LED activation: {trials[trial_idx].start_time}")
                    m_sync_provided = False
                    if manual_sync is not None:
                        manual_sync_keys = (condition_key, "RECORDING_LOG_SYNC")
                        if manual_sync_keys[0] in manual_sync and manual_sync_keys[1] in manual_sync[manual_sync_keys[0]]:
                            first_event_idx = manual_sync[manual_sync_keys[0]][manual_sync_keys[1]]
                            m_sync_provided = True

                    if not m_sync_provided:
                        extend_errors(condition_metadata, f"Missing LED events {condition_key} (events: {len(led_events)})")
                        
                        continue 

                # iterate through the trials, grabbing data based on the trial duration, and then grabbing frames from that tsv
                if manual_sync is not None and condition_key in manual_sync and "PREVIOUS_RECORDING_MISSING" in manual_sync[condition_key]:
                    trial_idx += 45

                for _ in range(45 if len(led_events) > 45 else len(led_events)):
                    # TODO: Check that the timestamps make sense
                    print(f"Processing {participant_id} - {condition_key} - {trial_idx}")
                    previous_offset = trials[trial_idx].end_offset
                    # print(previous_offset)
                    capture_frame = int(led_events[(trial_idx-first_event_idx) % 45][1])
                    # print(capture_frame)
                    # print(markers_df)
                    indices = ((markers_df["Frame"] < capture_frame + 450), (markers_df["Frame"] >= capture_frame - 0))
                    # print(indices)
                    # print(capture_frame, capture_frame - 25 , capture_frame + 50)
                    # print(led_events)
                    # print(indices)
                    indices = indices[0] & indices[1]
                    # print(indices)
                    trial_data = []
                    data_alignment_error = False
                    for key, metadata in condition_recording:
                        # print(f"Checking {key} - {metadata}")
                        if metadata.data is None:
                            metadata.fetch_metadata()
                            metadata.fetch_data()
                        if key != "StartEvent" and metadata is not None and metadata.data is not None:
                            df = None
                            try:
                                df = metadata.data.loc[indices].copy()
                            except Exception:
                                # print(f"Unable to get slice: {key}, {indices}, {df}")
                                # print(df.index, indices.index)
                                extend_errors(condition_metadata, f"Unable to read {key} data")
                                data_alignment_error = True
                            df = df.reset_index(drop=True)
                            trial_data.append((key, df)) 
                            # trial_data[key] = trial_data[key].sort_index()
                            # trial_data[key].to_csv(join(participant_root_path, split_trial_name[0], split_trial_name[1], f"{key}_data_{trial_idx}.csv"))
                    # print("Data Read")

                    if data_alignment_error:
                        # print("Unable to align data")
                        extend_errors(condition_metadata, f"Unable to align mocap data.")
                        trial_idx = trial_idx + (45 - trial_idx % 45)
                        continue
                    
                    # print("Read Mocap data for trial")
                    trial_targets = {}
                    active_target_id = f"({trials[trial_idx].y}{trials[trial_idx].x})"
                    # print("Identified Targets")

                    # clone targets for specific trial
                    # check if overrides exist
                    targets_file_path = join(output_dir, participant_id, f"{condition_key}_TARGETS_{trial_idx}.json")
                    target_overrides = {}
                    # print("Processing Targets")
                    if isfile(targets_file_path):
                        with open(targets_file_path, "r") as targets_file:
                            target_overrides = json.load(targets_file)
                        # print("Processing target overrides")
                        for target_id, target in target_data.items():
                            trial_targets[target_id] = Target(target.row, target.column)
                            target_json = target.json_data()
                            overrides = target_overrides.get(target_id, {}).pop("OVERRIDES", {})
                            if len(overrides) > 0:
                                target_json["OVERRIDES"] = overrides
                            trial_targets[target_id].init_from_json(target_json)
                            if target_id == active_target_id:
                                trial_targets[target_id].set_subtarget(int(trials[trial_idx].sub_target_id))
                    else:
                        trial_targets = target_data.copy()
                    
                    trial_targets["ACTIVE"] = active_target_id + f"[{trials[trial_idx].sub_target_id}]"
                    
                    # print("Extracted trial target positions")

                    old_metadata = participant_metadata.get("Conditions", {}).get(condition_key, {}).get("Trials", {}).get(str(trial_idx), {}).copy()
                    trial_metadata = trials[trial_idx].get_metadata()
                    # print("Computed Targets")
                    targets_path = join(participant_output_path, f"{condition_key}_TARGETS_{trial_idx}.json")
                    with open(targets_path, "w") as targets_file:
                        # print(targets_file.name)
                        json.dump({ k: v if k == "ACTIVE" else v.json_data() for k, v in trial_targets.items() }, targets_file)
                        trial_metadata["Target Path"] = join(".", participant_id, f"{condition_key}_TARGETS_{trial_idx}.json")

                    # print("Calculating Hand Motion")
                    
                    motion_df = get_hand_motion(trial_data, indices)
                    # print(motion_df.columns)
                    # try to use hand movement if possible (ignoring fidgeting of fingers or tracking error noise, but use fingers if hand tracking doesn't exist)
                    
                    # Concat the data for the current trial
                    # print("Concatenating data")
                    trials[trial_idx].set_data({
                            "FULL": reduce(lambda l, r: pd.concat([l, r.iloc[:,(2 if "Frame" in r or "SAMPLE" in r else 1):]], axis=1), [v for k, v in trial_data if k != "TARGETS" and k != "P_WINDOWS" and v is not None])
                        }, f"[{float(led_events[(trial_idx-first_event_idx) % 45][2])-0.25}s - {float(led_events[(trial_idx-first_event_idx) % 45][2])+0.5}s]"
                    )

                    # print("estimating gesture frames")
                    if "ESTIMATED_GESTURE_WINDOWS" not in old_metadata or force:
                        estimated_windows = {
                            "LEFT": {"START":[], "END": [], "HOLD": []},
                            "RIGHT": {"START":[], "END": [], "HOLD": []}
                        }
                        peaks_found = False
                        for hand in ["l_hand", "r_hand"]:
                            peaks, peak_starts, peak_ends = estimate_gesture_window(motion_df[f"{hand}_vel"],  0.1)
                            peak_count = len(peak_starts)
                            if 3 > peak_count > 0:
                                peaks_found = True
                                trial_window = {"START": [peak_starts[0], peak_ends[0]]}
                                if peak_count > 1:
                                    trial_window["END"] = [peak_starts[1], peak_ends[1]]
                                    trial_window["HOLD"] = [peak_ends[0], peak_starts[1]]
                                estimated_windows["LEFT" if "l_" in hand else "RIGHT"] = trial_window.copy()
                        if not peaks_found:
                            extend_errors(condition_metadata, f"Could not identify peaks in velocity for either hand")
                    else:
                        estimated_windows = old_metadata["ESTIMATED_GESTURE_WINDOWS"]
                        

                    trial_metadata["ESTIMATED_GESTURE_WINDOWS"] = estimated_windows

                    # print("Finalising metadata")
                    # trial_metadata["Hand"] = condition_key.split("_")[-1]
                    active_target = trial_targets[active_target_id]
                    (target_row_name, target_col_name, target_name) = Target.get_target_label(str(active_target.row), str(active_target.column))
                    acc_req, focus_req = condition_key.split("_")
                    
                    gesture_start_delay = -1
                    gesture_duration = -1
                    start_duration = -1
                    end_duration = -1
                    hand = "NA"
                    is_dom_hand = "NA"

                    if "GESTURE" in old_metadata:
                        trial_metadata["GESTURE"] = old_metadata["GESTURE"]
                        if "START" in old_metadata["GESTURE"] and "END" in old_metadata["GESTURE"]:
                            gesture_start_delay = old_metadata["GESTURE"]["START"][0] * 100
                            gesture_duration = (old_metadata["GESTURE"]["END"][1] * 100) - gesture_start_delay
                            start_duration = (old_metadata["GESTURE"]["START"][1] * 100) - (old_metadata["GESTURE"]["START"][0] * 100)
                            end_duration = (old_metadata["GESTURE"]["END"][1] * 100) - (old_metadata["GESTURE"]["END"][0] * 100)
                        if "HAND" in old_metadata["GESTURE"]:
                            hand = old_metadata["GESTURE"]["HAND"]
                            if participant_metadata_json[DEMOGRAPHICS_KEY].get("0_0_hand-dom", None) == hand:
                                is_dom_hand = "TRUE"

                    if participant_metadata_json[DEMOGRAPHICS_KEY].get("0_0_hand-dom", None) == "BOTH":
                        is_dom_hand = "TRUE"

                    # participant_metadata_csv.append(
                    #     {
                    #         "PARTICIPANT": participant_id,
                    #         "CONDITION": condition_key,
                    #         "ACC_REQ": acc_req,
                    #         "FOCUS_REQ": focus_req,
                    #         "TRIAL_IDX": trial_idx,
                    #         "GESTURE_ORIENTATION_CLASS" : "NA", 
                    #         "ARM_POSE_CLASS" : acc_req, 
                    #         "FINGER_INCORPORATION_CLASS" : "NA",
                    #         "HAND": hand,
                    #         "IS_DOMINANT_HAND": is_dom_hand,
                    #         # Update this to include the gesture start and stop, just no ballistic sections
                    #         "GESTURE_START_DELAY_MS": gesture_start_delay,
                    #         "GESTURE_MS": gesture_duration,
                    #         "INITIAL_BALLISTIC_MS": start_duration,
                    #         "TERMINAL_BALLISTIC_MS": end_duration,
                    #         # Need to go through footage to confirm...
                    #         "TARGET_ROW": active_target.row,
                    #         "TARGET_COL": active_target.column,
                    #         "TARGET_ROW_NAME": target_row_name,
                    #         "TARGET_COL_NAME": target_col_name,
                    #         "TARGET_NAME": target_name,
                    #         "SUB_TARGET_ROW": active_target.sub_row,
                    #         "SUB_TARGET_COL": active_target.sub_col
                    #     }
                    # )

                    # print("Saving data")
                    trial_path = join(participant_output_path, f"{condition_key}_data_{trial_idx}.csv")
                    trial_metadata["Trial Path"] = join(".", participant_id, f"{condition_key}_data_{trial_idx}.csv")
                    if not isfile(trial_path) or force:
                        trials[trial_idx].data["FULL"].to_csv(trial_path, index=True, index_label="index")
                    condition_metadata[TRIALS_KEY][str(trial_idx)] = trial_metadata.copy()
                    trial_idx += 1
                if tailing_trials_to_skip > 0:
                    trial_idx += tailing_trials_to_skip
                
                condition_metadata["Trial Count"] = len(condition_metadata[TRIALS_KEY])
                participant_metadata_json[CONDITION_ORDER_KEY].append((timestamp, condition_key))

                # del participant_recordings[condition_key]
        else:
            print(f"condition key: {condition_key} - recordings: {list(participant_recordings.keys())}")
            extend_errors(condition_metadata, f"Unable to locate data at: {join(participant_path, condition_key)}...")

        participant_metadata_json[CONDITIONS_KEY][condition_key] = condition_metadata.copy()

    # order and remove duplicates
    participant_metadata_json[CONDITION_ORDER_KEY] = list(dict.fromkeys([v[1] for v in sorted(participant_metadata_json[CONDITION_ORDER_KEY], key=lambda kv: kv[0])]))
    return participant_metadata_json

def process_pointing_participants(force, participant_id, participant_path, participant_metadata, queue):
    try:
        print("participant_id")
        trial_metadata = process_pointing_participant(force, participant_id, participant_path, participant_metadata)
        queue.put((participant_id, trial_metadata, None, f"Completed trials for participant {participant_id}"))
    except Exception as e:
        queue.put((participant_id, None, None, f"Error processing trial for participant {participant_id}: {str(traceback.format_exception(e))}"))


## Gesture Study
def process_gesture_participant(force, participant_id, participant_path, participant_metadata):
    def get_trial_logs_condition(f):
        f_path = Path(join(participant_path, f))
        name = f_path.stem
        timestamp = name.split("_")
        name = f'{"-".join(timestamp[:-2])}_{timestamp[-2]}'
        # print(name)
        timestamp = timestamp[-1]
        return (name, timestamp, str(f_path.absolute()))
    
    def get_qtm_condition(f_path):
        name = Path(f_path).stem
        datatype = name.split("_")

        # Want to change name given the suffix (e.g. swap 2 with "RIGHT" and 1 with either BOTH or LEFT, pending the gesture)
        name = datatype[0].split(" ")
        # name[0] = name[0].replace('-', '_')
        if name[1] == "2":
            name = f"{name[0]}_RIGHT"
        elif name[0] in ["CLAP", "LIFT-ARMS"]:
            name = f"{name[0]}_BOTH"
        else:
            name = f"{name[0]}_LEFT"
        # name = f'{"-".join(timestamp[:-2])}_{timestamp[-2]}'
        if len(datatype) > 1:
            datatype = "_".join(datatype[1:]).split(".")[0]
            if "6D" in datatype:
                datatype = RIGID_BODY_DT
            elif "s_LH" in datatype or "s_RH" in datatype:
                datatype = SKELETON_DT
            else:
                datatype = f"ERROR: {datatype} - {len(datatype)}"
        else:
            datatype = MARKERS_DT

        return (name, datatype, f_path)
    
    def get_theia_condition(d_path):       
        # Want to change name given the suffix (e.g. swap 2 with "RIGHT" and 1 with either BOTH or LEFT, pending the gesture)
        name = Path(d_path).stem.split(" ")
        # name[0] = name[0].replace('-', '_')
        if name[1] == "2":
            name = f"{name[0]}_RIGHT"
        elif name[0] in ["CLAP", "LIFT-ARMS"]:
            name = f"{name[0]}_BOTH"
        else:
            name = f"{name[0]}_LEFT"
        
        f_path = join(d_path, C3D_FNAME)
        
        if not isfile(f_path):
            print(f"Unable to locate markerless pose data at {d_path}")
            f_path = None

        return (name, MARKERLESS_DT, f_path)
    
    print(f"Loading Gesture trial data for participant: {participant_id}, {participant_path}")

    participant_metadata_csv = []
    participant_metadata_json = {
        CONDITION_ORDER_KEY: [],
        CONDITIONS_KEY: {},
        DEMOGRAPHICS_KEY: {},
        ERRORS_KEY: []
    }
    participant_output_path = join(output_dir, participant_id)
    os.makedirs(participant_output_path, exist_ok=True)

    participant_recordings = [f for f in listdir(participant_path) if isfile(join(participant_path, f)) and ".txt" in f and ".stroop" not in f and ".skip" not in f]
    participant_recordings = {condition: (f, timestamp) for condition, timestamp, f in map(get_trial_logs_condition, participant_recordings)}

    questionnaire_pth = join(participant_path, QUESTIONNAIRE_FNAME)
    if isfile(questionnaire_pth):
        with open(questionnaire_pth, "r") as questionnaire_file:
            participant_metadata_json[DEMOGRAPHICS_KEY] = json.load(questionnaire_file) #, cls=json_serialize)
            # print(participant_metadata_json[DEMOGRAPHICS_KEY])
    else:
        console.print(f"[red]Unable to locate demographics at {questionnaire_pth}[/red]")
        extend_errors(participant_metadata_json, "Unable to locate demographics.")

    # match participant_metadata_json[DEMOGRAPHICS_KEY]["0_0_hand-dom"]:
    #     case "I'm Right Handed":
    #         participant_metadata_json["Dominant Hand"] = "RIGHT"
    #     case "I'm Left Handed":
    #         participant_metadata_json["Dominant Hand"] = "LEFT"
    #     case "I'm Ambidextrous":
    #          participant_metadata_json["Dominant Hand"] = "BOTH"

    participant_metadata_json["Age"] = participant_metadata_json[DEMOGRAPHICS_KEY]["0_0_age"] if "0_0_age" in participant_metadata_json[DEMOGRAPHICS_KEY] else participant_metadata_json[DEMOGRAPHICS_KEY]["0_age"]
    participant_metadata_json["Gender"] = participant_metadata_json[DEMOGRAPHICS_KEY]["0_0_gender"]

    ## Safer, as only grab expected files, and can derive expected file mappings, rather than needing to preprocess file names to get accurate grouping
    # 0. Find the folder with the data (will be of the format [0-9]{4}-[0-9]{2}-[0-9]{2}, with c3d data under [0-9]{4}-[0-9]{2}-[0-9]{2}_c3d)
    # 0.1. find server files (check if any are missing)
    # 0.2. find mocap files (check if any missing)
    # 0.3. group files for the same condition
    # print("Finding mocap marker data")
    mocap_dir_re = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")
    mocap_dir = [join(participant_path, d) for d in listdir(participant_path) if isdir(join(participant_path, d)) and mocap_dir_re.match(d) is not None]
    if len(mocap_dir) != 1:
        console.print(f"[red]Unable to process {participant_id}, as unable to locate Qualisys mocap data[/red]")
        extend_errors(participant_metadata_json, f"Unable to locate QTM mocap data within {participant_path}")
    mocap_dir = mocap_dir[0]
    mocap_data = {}
    for condition_key, condition_data in groupby(
        map(
            get_qtm_condition,
            [
                join(mocap_dir, f) for f in listdir(mocap_dir) 
                    if ".tsv" in f and ".skip" not in f and "Static" not in f
            ]
        ), lambda x: x[0]
    ):
        # print(list(condition_data))
        if condition_key not in mocap_data:
            mocap_data[condition_key] = []
        # print(condition_key)
        for con_key, datatype, pth in list(condition_data):
            if datatype in TRIAL_DATA_PROCESSING:
                mocap_data[condition_key].append((
                    datatype, 
                    MarkerDataReader(pth, datatype, TRIAL_DATA_PROCESSING[datatype]["Header"], TRIAL_DATA_PROCESSING[datatype].get("HeaderExtractors", None), TRIAL_DATA_PROCESSING[datatype].get("ColumnFilters", None))
                ))
    # print(mocap_dir, mocap_data.keys())

    # print("Finding mocap markerless data")
    theia_data_dirs = [
        join(mocap_dir, d) for d in listdir(mocap_dir) 
                if isdir(join(mocap_dir, d)) and ".skip" not in d
    ]
    for condition_key, condition_data in groupby(
        map(get_theia_condition, theia_data_dirs), 
        lambda x: x[0]
    ):
        if condition_key not in mocap_data:
            console.print(f"[red]Theia mocap data found but no QTM data available - {participant_path} - {condition_key}[/red]")
            extend_errors(participant_metadata_json, f"Theia mocap data found but no QTM data available - {participant_path} - {condition_key}")
            continue
        theia_data_missing = None
        for con_key, datatype, pth in list(condition_data):
            if pth is None:
                theia_data_missing = f"No Theia c3d data could be found - {participant_path} - {condition_key}"
                extend_errors(participant_metadata_json, theia_data_missing)
                continue
            if datatype in TRIAL_DATA_PROCESSING:
                theia_data_missing = None
                mocap_data[condition_key].append((
                    datatype, 
                    MarkerlessDataReader(pth, datatype, 1000) # It seems a theia update has changed the scale for this to be meters rather than mm :(
                ))
        if theia_data_missing is not None:
            console.print(f"[red]{theia_data_missing}[/red]")
            del mocap_data[condition_key]


    # print("Finding target data")
    target_pth = join(mocap_dir, TARGET_FNAME)
    target_data = None
    if isfile(target_pth):
        target_data = process_target_markers(target_pth)
        if target_data is None:
            console.print(f"[red]Unable to extract target data from {target_pth}[/red]")
            extend_errors(participant_metadata_json, f"Unable to extract target data from {target_pth}")
            return participant_metadata_json, participant_metadata_csv
    else:
        console.print(f"[red]Unable to locate target data at {target_pth}[/red]")
        extend_errors(participant_metadata_json, f"Unable to locate target data at {target_pth}")
        return participant_metadata_json, participant_metadata_csv
    
    # print(mocap_data)
    # print(target_data)

    manual_sync_path = join(participant_path, "manual_sync.json")
    manual_sync = None
    # print(manual_sync_path)
    if isfile(manual_sync_path):
        with open(manual_sync_path, 'r') as manual_sync_file:
            manual_sync = json.load(manual_sync_file)
            print(manual_sync)


    # TODO: Add metadata
    # 1. For each expected condition
    # 1.1. Extract the trials and metadata (timestamp, gesture, and 'target')
    # 1.2. Group different datasources into single dataframe
    # 1.3. Extract series from dataframe for each trial
    # 1.4. Save trial dataframe
    # 1.5. Update condition & trial metadata
    # print("Aggregating data")
    for condition_key in GESTURE_CONDITIONS:
        # condition_key = f"{g[0]}_{g[1]}"
        condition_metadata = {
            TRIALS_KEY: {},
            ERRORS_KEY: []
        }
        print(f"processing {participant_id} - {condition_key}")
        if condition_key in participant_recordings.keys():
            if condition_key not in mocap_data:
                console.print(f"\n[red]Unable to locate {condition_key} mocap data[/red]")
                extend_errors(condition_metadata, f"Unable to locate {condition_key} mocap data")
                continue

            trial_idx = 0
            trial_logs_pth = participant_recordings[condition_key][0]
            # print(f"Loading trial logs - {trial_logs_pth}")
            trials = Trial.load_trials_from_LED_activation_logs(trial_logs_pth)
            timestamp = participant_recordings[condition_key][1]
            # print(trials)
            # print(f"Processing {trial_logs_pth}")
            marker_data = [v for k, v in mocap_data[condition_key] if k == MARKERS_DT][0]
            if "StartEvents" not in marker_data.metadata:
                marker_data.fetch_metadata()
            # print(marker_data.metadata)
            led_events = marker_data.metadata["StartEvents"]
            start_time = marker_data.metadata["StartTimeStamp"]
            first_capture_event = start_time + dt.timedelta(seconds=float(led_events[0][-1]))
            
            if marker_data.data is None:
                marker_data.fetch_data()
            markers_df = marker_data.data
            event_count_diff = 10 - len(led_events)
            # print(f"Processing {len(led_events)}, expecting: 10")
            # Extract the LED events in the mocap TSV (check if same count)
            # - if incorrect count, provide index for first trial (e.g. do we skip first or last trials?)
            # - otherwise, derive the frames to read for that trial (50 before event, 400 after)
            tailing_trials_to_skip = 0
            first_event_idx = 0
            if event_count_diff != 0: # A complete recording should contain 10 trials.
                console.print(f"\n[yellow]Unable to sync recorded data to LED events due to size mismatch (Captured: {len(led_events)}, Expected: 10, Diff: {event_count_diff}).[/yellow]")
                console.print(f"[yellow]First Event in capture: {first_capture_event}, First LED activation: {trials[trial_idx].start_time}[/yellow]")
                m_sync_provided = False
                if manual_sync is not None:
                    manual_sync_keys = (condition_key, "RECORDING_LOG_SYNC")
                    if manual_sync_keys[0] in manual_sync and manual_sync_keys[1] in manual_sync[manual_sync_keys[0]]:
                        first_event_idx = manual_sync[manual_sync_keys[0]][manual_sync_keys[1]]
                        m_sync_provided = True

                if not m_sync_provided:
                    console.print(f"\n[red]Missing LED events {condition_key} (events: {len(led_events)}), but no manual sync provided.[/red]")
                    extend_errors(condition_metadata, f"Missing LED events {condition_key} (events: {len(led_events)})")
                    continue 

            # print("Extracting trials from file")
            skipped = []
            for _ in range(first_event_idx, 10 if len(led_events) >= 10 else len(led_events)+first_event_idx):
                # TODO: Check that the timestamps make sense
                print(f"Processing {participant_id} - {condition_key} - {trial_idx}")
                trial_path = join(participant_output_path, f"{condition_key}_data_{trial_idx}.csv")
                
                old_metadata = participant_metadata.get("Conditions", {}).get(condition_key, {}).get("Trials", {}).get(str(trial_idx), {}).copy()
                trial_metadata = trials[trial_idx].get_metadata()
                
                if isfile(trial_path) and not force:
                    condition_metadata[TRIALS_KEY][str(trial_idx)] = old_metadata.copy()
                    # print("Skipping, as trial already processed and '--force' not enabled.")
                    skipped.append(trial_idx)
                    trial_idx = trial_idx+1
                    continue

                # print("Trial not previously processed, or --force given")
                previous_offset = trials[trial_idx].end_offset
                # print(previous_offset)
                capture_frame = int(led_events[(trial_idx-first_event_idx) % 10][1])
                # print(capture_frame)
                # print(markers_df)
                # print(f"Deriving indices - {capture_frame} - {capture_frame + 450} - {markers_df["Frame"].shape}")
                indices = ((markers_df["Frame"] < capture_frame + 450), (markers_df["Frame"] >= capture_frame - 0))
                # print(indices)
                # print(led_events)
                # print(indices)
                # print(f"Getting valid indices")
                indices = indices[0] & indices[1]

                # print(trials[trial_idx])
                # print(start_time)
                # print(trials[trial_idx].start_offset)
                # print(trials[trial_idx].end_offset)
                # print(type(start_time))
                trial_data = []
                data_alignment_error = False
                # print(type(trials[trial_idx].start_offset))
                # print(type(trials[trial_idx].end_offset))
                # print(start_time+trials[trial_idx].start_offset)
                # print(start_time+trials[trial_idx].end_offset)
                # print(f"Fetching data {trial_idx} - Start Offset: {trials[trial_idx].start_offset+start_time}({trials[trial_idx].start_offset}s), End Offset: {trials[trial_idx].end_offset+start_time}({trials[trial_idx].end_offset}s)")
                for key, metadata in mocap_data[condition_key]:
                    # print(f"Checking {key} - {metadata}")
                    if metadata.data is None:
                        # print("Retrieving data")
                        metadata.fetch_metadata()
                        metadata.fetch_data()
                    if key != "StartEvent" and metadata is not None and metadata.data is not None:
                        df = None
                        try:
                            df = metadata.data.loc[indices].copy()
                        except Exception:
                            # print(f"Unable to get slice: {key}, {indices}, {df}")
                            console.print(f"\n[red]{key} data does not have frames for current trial {trial_idx} - {participant_id} - {condition_key}[/red]")
                            extend_errors(condition_metadata, f"{key} data does not have frames for current trial {trial_idx}a")
                            data_alignment_error = True
                            break
                        df = df.reset_index(drop=True)
                        trial_data.append((key, df)) 
                        # trial_data[key] = trial_data[key].sort_index()
                        # trial_data[key].to_csv(join(participant_root_path, split_trial_name[0], split_trial_name[1], f"{key}_data_{trial_idx}.csv"))
                # print("Data Read")

                if data_alignment_error:
                    # print("Unable to align data")
                    console.print(f"\n[red]Unable to align mocap data - {key}[/red]")
                    extend_errors(condition_metadata, f"Unable to align mocap data.")
                    break

                trial_targets = {}
                active_target_id = f"({trials[trial_idx].y}{trials[trial_idx].x})" if trials[trial_idx].x is not None else None
                
                # clone targets for specific trial
                # check if overrides exist
                targets_file_path = join(output_dir, participant_id, f"{condition_key}_TARGETS_{trial_idx}.json")
                target_overrides = {}
                # print("Processing Targets")
                if isfile(targets_file_path):
                    with open(targets_file_path, "r") as targets_file:
                        target_overrides = json.load(targets_file)
                    # print("Processing target overrides")
                    for target_id, target in target_data.items():
                        trial_targets[target_id] = Target(target.row, target.column)
                        target_json = target.json_data()
                        overrides = target_overrides.get(target_id, {}).pop("OVERRIDES", {})
                        if len(overrides) > 0:
                            target_json["OVERRIDES"] = overrides
                        trial_targets[target_id].init_from_json(target_json)
                        if target_id == active_target_id:
                            trial_targets[target_id].set_subtarget(int(trials[trial_idx].sub_target_id))
                else:
                    trial_targets = target_data.copy()
                
                if active_target_id is not None:
                    trial_targets["ACTIVE"] = active_target_id + f"[{trials[trial_idx].sub_target_id}]"
                else:
                    trial_targets["ACTIVE"] = "99999"
                
                # print("Computed Targets")
                with open(join(participant_output_path, f"{condition_key}_TARGETS_{trial_idx}.json"), "w") as targets_file:
                    # print(targets_file.name)
                    json.dump({ k: v if k == "ACTIVE" else v.json_data() for k, v in trial_targets.items() }, targets_file)

                # print("Computing hand motion")
                motion_df = get_hand_motion(trial_data, indices)

                # Concat the data for the current trial
                # print("Concatenating data")
                trials[trial_idx].set_data({
                            "FULL": reduce(lambda l, r: pd.concat([l, r.iloc[:,(2 if "Frame" in r or "SAMPLE" in r else 1):]], axis=1), [v for k, v in trial_data if k != "TARGETS" and k != "P_WINDOWS" and v is not None])
                        }, f"[{float(led_events[(trial_idx-first_event_idx) % 10][2])-0.25}s - {float(led_events[(trial_idx-first_event_idx) % 10][2])+0.5}s]"
                    )
                
                # Update this to only find gesture start and end.
                hand = condition_key.split("_")[-1]
                # print(f"Searching for gesture window - Expected on the '{hand}' hand")
                if "ESTIMATED_GESTURE_WINDOWS" not in old_metadata or force:
                    estimated_windows = {
                        "LEFT": {"START":[], "END": [], "HOLD": []},
                        "RIGHT": {"START":[], "END": [], "HOLD": []}
                    }
                    peaks_found = False
                    for h in ["l_hand", "r_hand"]:
                        peaks, peak_starts, peak_ends = estimate_gesture_window(motion_df[f"{h}_vel"],  0.1)
                        peak_count = len(peak_starts)
                        if peak_count > 0:
                            peaks_found = True
                            trial_window = {"START": [peak_starts[0]], "END": [peak_ends[-1]]}
                            # if peak_count > 1:
                            #     trial_window["END"] = [peak_starts[1], peak_ends[1]]
                            #     trial_window["HOLD"] = [peak_ends[0], peak_starts[1]]
                            estimated_windows["LEFT" if "l_" in h else "RIGHT"] = trial_window.copy()
                    if not peaks_found:
                        extend_errors(condition_metadata, f"Could not identify peaks in velocity for either hand")
                else:
                    estimated_windows = old_metadata["ESTIMATED_GESTURE_WINDOWS"]

                if active_target_id is not None:
                    # print(f"Getting Target Info - {active_target_id}")
                    active_target = trial_targets[active_target_id]
                    (target_row_name, target_col_name, target_name) = Target.get_target_label(str(active_target.row), str(active_target.column))
                else:
                    # print(f"Skipping target, as none in logs")
                    active_target = None
                    target_row_name = "NA"
                    target_col_name = "NA"
                    target_name = "NA"

                # print(f"estimating gesture frames - {estimated_windows}")
                g_start = estimated_windows.get(hand, {}).get("START", [-1])
                g_end = estimated_windows.get(hand, {}).get("END", [-1])
                gesture_start_delay = g_start[0] if len(g_start) > 0 else -1
                gesture_duration = -1 if gesture_start_delay == -1 else (g_end[0] - gesture_start_delay if len(g_end) > 0 else 0)
                if gesture_duration > 0:
                    gesture_duration = gesture_duration * 100
                if gesture_start_delay > 0:
                    gesture_start_delay = gesture_start_delay * 100
                # hand = "NA"
                is_dom_hand = "NA"
                # print(f"Estimated gesture - start: {gesture_start_delay}, length: {gesture_duration}\n{estimated_windows}")
                
                # print("checking if manual gesture frame labelling performed")
                if "GESTURE" in old_metadata:
                    trial_metadata["GESTURE"] = old_metadata["GESTURE"]
                    if "START" in old_metadata["GESTURE"] and "END" in old_metadata["GESTURE"]:
                        gesture_start_delay = old_metadata["GESTURE"]["START"][0] * 100
                        gesture_duration = (old_metadata["GESTURE"]["END"][1] * 100) - gesture_start_delay
                    if "HAND" in old_metadata["GESTURE"]:
                        hand = old_metadata["GESTURE"]["HAND"]
                        if participant_metadata_json[DEMOGRAPHICS_KEY].get("0_0_hand-dom", None) == hand:
                            is_dom_hand = "TRUE"

                if participant_metadata_json[DEMOGRAPHICS_KEY].get("0_0_hand-dom", None) == "BOTH":
                    is_dom_hand = "TRUE"

                trial_metadata["Hand"] = hand
                trial_metadata["ESTIMATED_GESTURE_WINDOWS"] = estimated_windows
                # print("Creating csv metadata")
                participant_metadata_csv.append(
                    {
                        "PARTICIPANT": participant_id,
                        "CONDITION": condition_key,
                        "TRIAL_IDX": trial_idx,
                        "GESTURE_ORIENTATION_CLASS" : "NA", 
                        "ARM_POSE_CLASS" : "NA", 
                        "FINGER_INCORPORATION_CLASS" : "NA",
                        "HAND": trial_metadata["Hand"],
                        "IS_DOMINANT_HAND": is_dom_hand,
                        # Update this to include the gesture start and stop, just no ballistic sections
                        "GESTURE_START_DELAY_MS": 0 if gesture_start_delay == -1 else (gesture_start_delay * 100),
                        "GESTURE_MS": (trial_metadata.get("Total Frames", 0) * 100) if gesture_duration == -1 else (gesture_duration * 100),
                        "INITIAL_BALLISTIC_MS": -1,
                        "TERMINAL_BALLISTIC_MS": -1,
                        # Need to go through footage to confirm...
                        "TARGET_ROW": active_target.row if active_target is not None else 9,
                        "TARGET_COL": active_target.column if active_target is not None else 9,
                        "TARGET_ROW_NAME": target_row_name,
                        "TARGET_COL_NAME": target_col_name,
                        "TARGET_NAME": target_name,
                        "SUB_TARGET_ROW": active_target.sub_row if active_target is not None else 9,
                        "SUB_TARGET_COL": active_target.sub_col if active_target is not None else 9
                    }
                )

                # print("Saving data")
                trial_metadata["Trial Path"] = join(".", participant_id, f"{condition_key}_data_{trial_idx}.csv")
                # print(trial_path, trial_metadata["Trial Path"])
                trial_path = join(participant_output_path, f"{condition_key}_data_{trial_idx}.csv")
                if not isfile(trial_path) or force:
                    # print("Saving aggregated trial")
                    trials[trial_idx].data["FULL"].to_csv(trial_path, index=True, index_label="index")
                condition_metadata[TRIALS_KEY][str(trial_idx)] = trial_metadata.copy()
                trial_idx += 1

            if len(skipped) > 0:
                console.print(f"\n[yellow]Skipping the following trials for {participant_id} - {condition_key} as already processed and --force not provided[/yellow] - {skipped}")

            condition_metadata["Trial Count"] = len(condition_metadata[TRIALS_KEY])
            participant_metadata_json[CONDITION_ORDER_KEY].append((timestamp, condition_key))

            del participant_recordings[condition_key]
        else:
            console.print(f"\n[red]condition key: {condition_key} - Unable to locate data at: {list(participant_recordings.keys())}[/red]")
            extend_errors(condition_metadata, f"Unable to locate data at: {join(participant_path, condition_key)}...")

        participant_metadata_json[CONDITIONS_KEY][condition_key] = condition_metadata.copy()

    participant_metadata_json[CONDITION_ORDER_KEY] = [v[1] for v in sorted(participant_metadata_json[CONDITION_ORDER_KEY], key=lambda kv: kv[0])]
    return participant_metadata_json, participant_metadata_csv
                

def process_gesture_participants(force, participant_id, participant_path, participant_metadata, queue):
    try:
        trial_metadata, trial_metadata_csv = process_gesture_participant(force, participant_id, participant_path, participant_metadata)
        queue.put((participant_id, trial_metadata, trial_metadata_csv, f"Completed trials for participant {participant_id}"))
    except Exception as e:
        console.print(f"\n[red]Failed to process '{participant_id}' - {e.with_traceback()}[/red]")
        queue.put((participant_id, None, None, f"Error processing trial for participant {participant_id}: {e.with_traceback()}"))


# Check if specific participant given, if not, iterate over given path, else use only specific participant
# Program Start
input_dir = "D:/test/GestureEncoding"
output_dir = "D:/test/GestureEncoding"
pointing = None
parser = ArgumentParser(description="Aggregate Data From QTM, Theia, and Target Controller")
parser.add_argument('--pointing', action='store_true')
parser.add_argument('--gesture',  dest="pointing", action='store_false')
parser.set_defaults(pointing=None)
parser.add_argument("-d", "--dir", type=Path, nargs="?", default=None)
parser.add_argument("-o", "--output", type=Path, nargs="?", default=None)
parser.add_argument("-p", "--participants", metavar="P", type=str, nargs="+")
parser.add_argument("-f", "--force", action='store_const', const=True, default=False)

args = parser.parse_args()

# if args.dir is None:
#     print("Input directory missing. Please provide the directory containing the participants with -d.")
#     exit(1)
# if args.output is None:
#     print("Output directory missing. Please provide the directory containing the participants with -d.")
#     exit(1)

if args.pointing is not None:
    pointing = args.pointing
    print(args.pointing, pointing)

if args.dir is not None:
    input_dir = args.dir
    if pointing is None:
        pointing = "NonPointing" not in input_dir
if args.output is not None:
    output_dir = args.output
    
if pointing is None:
    parser.exit(2, "Study type could not be inferred from the path, and none was given. Please explicitly declare with '--study True' if this is a pointing study, or with '--study False' if the is a gesture study")
# print(pointing)

if args.participants is None:
    print(f"No Participants provided, will process all participants found in: {input_dir}")
    participants = [d for d in listdir(input_dir) if isdir(join(input_dir, d)) and participant_regex.search(d)]
    print(participants)
elif type(args.participants) is list:
    participants = args.participants
else:
    participants = [args.participants]

filtered_participants = [p for p in participants if participant_regex.search(p)]

if len(filtered_participants) < 1:
    if args.participants is None:
        print(f"Unable to locate participants in the provided directory: {input_dir}")
    else:
        print(f"Unable to locate the provided participants: {args.participants}, in the provided directory: {input_dir}")
    exit(1)

if args.participants is not None and len(filtered_participants) < len(participants):
    print(f"Identified Participants {list(set(participants)-set(filtered_participants))} will be ignored as they do not conform to the expected participant ID pattern: X-X-X-X-X")

participants_table = generate_participant_table(input_dir, filtered_participants)
console.print(participants_table)
            
selecting_participants = True
chosen_participants = set()
while selecting_participants:
    participant_input = console.input("Please select the participants that you wish to process, or confirm if you're happy with the present ones.\n > ")
    participant_input = participant_input.split()
    if len(participant_input) < 1:
        print("No new participants were provided.")
    else:
        unfound = []
        for participant in participant_input:
            if confirm_regex.search(participant) is not None:
                selecting_participants = False
            elif all_regex.search(participant) is not None:
                chosen_participants = { p for p in filtered_participants }
            else:
                if range_regex.search(participant):
                    p_range = [int(s) for s in participant.split("-")]
                    if (0 <= p_range[0] < len(filtered_participants) and 0 <= p_range[1] < len(filtered_participants) and p_range[0] < p_range[1]):
                        for p_idx in range(p_range[0], p_range[1]+1):
                            if filtered_participants[p_idx] in chosen_participants:
                                chosen_participants.remove(filtered_participants[p_idx])
                            else:
                                chosen_participants.add(filtered_participants[p_idx])
                    else:
                        print(f"Unable to process input '{participant}', as range invalid.")
                else:
                    found_idx = False
                    if int_regex.search(participant) is not None:
                        p_idx = int(participant)
                        if p_idx < len(filtered_participants):
                            if filtered_participants[p_idx] in chosen_participants:
                                chosen_participants.remove(filtered_participants[p_idx])
                            else:
                                chosen_participants.add(filtered_participants[p_idx])
                            found_idx = True
                    if not found_idx:
                        pid_regex = re.compile(participant)
                        matched = [p for p in filtered_participants if pid_regex.search(p) is not None]
                        if len(matched) < 1:
                            unfound.append(participant)
                        if len(matched) > 1:
                            print(f"Multiple participants matched {matched} for given string: '{participant}'")
                        for p in matched:
                            if p in chosen_participants:
                                chosen_participants.remove(p)
                            else:
                                chosen_participants.add(p)
        participants_table = generate_participant_table(input_dir, [(p, p in chosen_participants) for p in filtered_participants])
        console.print(participants_table)
        if len(unfound) > 0:
            print(f"Unable to match participants from given inputs: {unfound}")
            if not selecting_participants:
                print("Please reconfirm if you're happy to use the selected participants.")
        if not selecting_participants:
            print(f"Using the provided participants: {chosen_participants}")
        
participants = [(p, join(input_dir, p)) for p in chosen_participants]
# print(participants)

# Initialize the queue
completion_queue = Queue()

# process participants
# Process the DataFrame in parallel using 4 threads
with ThreadPoolExecutor(max_workers=4) as executor:
    metadata_json_path = join(output_dir, "participant_metadata.json")
    metadata_json = {}
    metadata_csv_path = join(output_dir, "participant_metadata.csv")
    metadata_csv = None
    total_invalid = 0

    if isfile(metadata_json_path):
        with open(metadata_json_path, 'r') as metadata_json_file:
            metadata_json = json.load(metadata_json_file)

    futures = [
        executor.submit(process_pointing_participants if pointing else process_gesture_participants, args.force, participant_id, participant_path, get_participant_metadata(metadata_json, participant_id), completion_queue)
            for (participant_id, participant_path) in participants
    ]

    if isfile(metadata_csv_path):
        metadata_csv = pd.read_csv(metadata_csv_path, index_col=0)

    # Monitor completion
    with Progress() as p_bar:
        c_task = p_bar.add_task(f"Performing trial aggregation: ", total=len(participants))
        for future in as_completed(futures):
            # print(completion_queue.unfinished_tasks)
            while not completion_queue.empty():
                participant_id, participant_metadata_json, participant_metadata_csv, msg = completion_queue.get()
                
                console.print(f"[green]{participant_id} Processed[/green]")

                # participant_metadata_csv = None
                # print(participant_gesture_metadata)
                
                if participant_metadata_json is None or len(participant_metadata_json) < 1:
                    console.print(f"[red]Unable to aggregate data for participant: {participant_id} - {msg}[/red]")

                    participant_metadata_json = {
                        "ID": participant_id,
                        "ConditionOrder": [],
                        "Conditions": [],
                        "ProcessingNotes": msg
                    }
                
                #  Write a file covering the stats for excluded trials, coverage, etc...
                if len(metadata_json) > 0:
                    os.replace(metadata_json_path, f"{metadata_json_path}.bk") # make a backup

                    if participant_metadata_json is not None:
                        metadata_json[participant_id] = participant_metadata_json
                else:
                    if participant_metadata_json is not None:
                        metadata_json = {
                            participant_id: participant_metadata_json
                        }

                if metadata_json is not None:
                    with open(metadata_json_path, "w") as gesture_encodings_file:
                        json.dump(metadata_json, gesture_encodings_file, cls=json_serialize)

                if metadata_csv is not None and len(metadata_csv) > 0:
                    if participant_metadata_csv is not None:
                        metadata_csv = metadata_csv.drop(metadata_csv[metadata_csv["PARTICIPANT"] == participant_id].index)
                        metadata_csv = pd.concat([metadata_csv, pd.DataFrame(participant_metadata_csv)])
                        metadata_csv.reset_index()
                else:
                    if participant_metadata_csv is not None:
                        metadata_csv = pd.DataFrame(participant_metadata_csv)

                
                if metadata_csv is not None:
                    metadata_csv.to_csv(metadata_csv_path, index=True, index_label="index")
            
                p_bar.update(c_task, advance=1)
