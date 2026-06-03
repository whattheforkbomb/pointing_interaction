# 0. Choose augmentations to perform (register them with identifiers (e.g. how to check if already done))
# 1. Find files (given path)
# 2. Batch Trials (by participant, condition, or count?)
# 3. For each trial, 
#   - load csv
#   - For each augmentation
#       - Check if already done
#       - If not, run through logic for each frame (where applicable)
#   - Once trial is processed, write output CSV.
#   - Track progress by sending message to main thread queue
#       - Write changes to file, to potentially enable a way to skip rerunning trials already processed, in the event of a crash.
#   - Pull meta-data (behaviours, pointing phases, etc), from the `trial_summaries_FINAL.csv`
#       By using this file, we ensure we only take trials we have already processed.
#       - We can track the phases from the durations
#           - Start[beginning]: GESTURE_START_DELAY_MS / 10
#           - Start[end]: Start[beginning] + (INITIAL_BALLISTIC_MS / 10)
#           - End[end]: (Start[beginning] + (GESTURE_MS / 10))
#           - End[beginning]: (End[end] - (TERMINAL_BALLISTIC_MS / 10)
#           - Pointing[beginning]: Start[end]
#           - Pointing[end]: End[end]
#       - We can get the behaviours/traits and either the Gesture frames or the Start - End frames:
#           - GESTURE_ORIENTATION_CLASS, ARM_POSE_CLASS, FINGER_INCORPORATION_CLASS
#       - We can get the condition metadata to add as the file_name (should already be in the file name):
#           - PARTICIPANT, ACC_REQ, FOCUS_REQ, TRIAL_IDX
#           - and target info: TARGET_ROW_NAME, TARGET_COL_NAME, TARGET_NAME, SUB_TARGET_ROW, SUB_TARGET_COL (currently only encoded in external files...)
#Gesture- We should also label the pointing hand (and it's dominance) in each frame (could include in filename instead?):
#           - HAND

## Imports
# Input
from argparse import ArgumentParser
from pathlib import Path
import traceback
from os.path import isfile, isdir, join
from os import listdir, getcwd, makedirs
import re
import warnings

# Parallel Processing
from concurrent.futures import ThreadPoolExecutor, as_completed
from queue import Queue

# Data
import numpy as np
import pandas as pd
import json

# Logging
from rich.table import Table
from rich.console import Console
from rich.progress import Progress

## Global Vars
participant_regex = re.compile(r'^.*[A-Za-z0-9]+[-][A-Za-z0-9]+[-][A-Za-z0-9]+[-][A-Za-z0-9]+[-][A-Za-z0-9]+')
int_regex = re.compile(r"^[0-9]+$")
range_regex = re.compile(r"^[0-9]+[-][0-9]+$")
not_regex = re.compile(r"^[!].+$")
all_regex = re.compile(r"^[aA]([lL][lL])?$")
confirm_regex = re.compile(r"^[yY]([eE][sS])?$")
reject_regex = re.compile(r"^[nN][oO]?$")
    
conditions = [
    ("ACCURATE", "FOCUSED"),
    ("ACCURATE", "DISTRACTED"),
    ("CASUAL", "FOCUSED"),
    ("CASUAL", "DISTRACTED")
]
TARGET_NAMES = {
    0: ("TOP", "LEFTMOST"),
    1: ("MIDDLE", "LEFT"),
    2: ("BOTTOM", "CENTRE"),
    3: (None, "RIGHT"),
    4: (None, "RIGHTMOST"),
}
data_dir = None
output_dir = None
metadata_path = None
TRIAL_RECORDINGS_DIR = "AGGREGATED"
AUGMENTED_TRIAL_DIR = "AUGMENTED"
NULL = "NULL"
AXIS_LABELS = ["X", "Y", "Z"]

console = Console()

# Helpers
def generate_participant_table(participants):
    participants_table = Table()
    participants_table.add_column("Selected")
    participants_table.add_column("Participant ID")

    for idx, row in enumerate(participants):
        if type(row) is tuple:
            participant = row[0]
            selected = row[1]
        else:
            participant = row
            selected = False
        selected_colour = "green" if selected else "red"
        participants_table.add_row(
            # str(idx),
            f"[{selected_colour}]{selected}[/{selected_colour}]",
            participant
        )
    return participants_table

## Logic
def get_vector_orientation(v0, inverse = False, normalise=False, account_for_roll=True):
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', r'invalid value encountered in')
        # v0_norm = v0 / np.linalg.norm(v0, axis=1, keepdims=True) if normalise else v0
        # if account_for_roll:
        #     yaw = np.rad2deg(np.arctan2(v0_norm[:,1], v0_norm[:,0]))
        # else:
        #     yaw = np.rad2deg(np.arcsin(v0_norm[:, 0]))
        # pitch = np.rad2deg(np.arcsin(v0_norm[:,2]))
        yaw = np.rad2deg(np.atan2(v0[:, 0], v0[:,1]))
        if inverse:
            yaw = 0 - yaw
        pitch = np.rad2deg(np.atan2(v0[:, 2], np.sqrt(np.square(v0[:,0]) + np.square(v0[:,1]))))
        return yaw, pitch

## Vectorised dot product from copilot
def vectorised_dot(x, y):
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', r'invalid value encountered in')
        norm_x = np.linalg.norm(x, axis=1, keepdims=True)
        norm_y = np.linalg.norm(y, axis=1, keepdims=True)
        unit_x = x / norm_x
        unit_y = y / norm_y
        d = np.clip(np.sum(unit_x * unit_y, axis=1), -1.0, 1.0)
        return d

def get_vector_cosine(x, y):
    d = vectorised_dot(x, y)
    return np.rad2deg(np.arccos(d))

# This is also the ray logic...
def get_unit_vector(out, data_frame, point_0, point_1, transpose = None, invert_about_transverse = False):
    vec = np.zeros((data_frame.shape[0], 3))
    points_exist = get_vector(vec, data_frame, point_0, point_1, transpose)
    if not points_exist:
        return False
    
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', r'invalid value encountered in')
        vec = vec / np.linalg.norm(vec, axis=1, keepdims=True)
        yaw, pitch = get_vector_orientation(vec, inverse=invert_about_transverse, account_for_roll=transpose is not None) # if performing in transposed coords, then can just take x or y to get yaw.
        out[:,0:3] = vec
        out[:,3] = yaw
        out[:,4] = pitch
    return True

def get_vector(out, data_frame, point_0, point_1, transpose = None, invert_about_transverse = False):
    for point_label in set([p for p in [point_0, point_1] if p is not None]):
        if f"{point_label} X" not in data_frame:
            out[:, 0:3] = np.array([np.nan, np.nan, np.nan])
            print(f"Unable to locate: {point_label}")
            return False
    p0 = data_frame[[f"{point_0} {axis}" for axis in AXIS_LABELS]].values if point_0 is not None else np.zeros((data_frame.shape[0], 3))
    p1 = data_frame[[f"{point_1} {axis}" for axis in AXIS_LABELS]].values if point_1 is not None else np.zeros((data_frame.shape[0], 3))
    
    if transpose is not None:
        p0 = np.einsum('nij,nj->ni', transpose, p0)
        p1 = np.einsum('nij,nj->ni', transpose, p1)

    out[:, 0:3] = p1 - p0
    if invert_about_transverse:
        out[:, 1] = 0 - out[:, 1]
    return True

def get_midpoint(out, data_frame, point_0, point_1):
    for point_label in set((point_0, point_1)):
        if f"{point_label} X" not in data_frame:
            out[:, 0:5] = np.array([np.nan, np.nan, np.nan, np.nan, np.nan])
            return False
        
    p0 = data_frame[[f"{point_0} {axis}" for axis in AXIS_LABELS]].values
    p1 = data_frame[[f"{point_1} {axis}" for axis in AXIS_LABELS]].values
    out[:, 0] = (p0[0] + p1[0]) / 2
    out[:, 1] = (p0[1] + p1[1]) / 2
    out[:, 2] = (p0[2] + p1[2]) / 2
    return True

def get_axis_rotation_matrix(x_axis, y_axis, z_axis):
    if x_axis is None or y_axis is None or z_axis is None:
        return None
    
    stacked_rot_mats = np.stack(
        (x_axis[:,0:3], y_axis[:,0:3], z_axis[:,0:3]), axis=-1
    )

    # is_orthogonal = np.allclose(np.matmul(stacked_rot_mats, np.transpose(stacked_rot_mats, (0, 2, 1))), np.eye(3))
    # determinants_near_one = np.allclose(np.linalg.det(stacked_rot_mats), 1) or np.allclose(np.linalg.det(stacked_rot_mats), -1)
    # if not is_orthogonal or not determinants_near_one:
    #     print(f"Some rotation matrices invalid. Is Orthogonal: {is_orthogonal}, Determinants near 1: {determinants_near_one} ({np.linalg.det(stacked_rot_mats)})")

    return stacked_rot_mats

def get_joint_joint_distance(out, joint_frame, joint_0, joint_1, normalised_to = None):
    p0_labels = [f"{joint_0} {axis}" for axis in AXIS_LABELS] if joint_0 is not None else []
    p1_labels = [f"{joint_1} {axis}" for axis in AXIS_LABELS] if joint_1 is not None else []
    for joint_label in set(p0_labels) | set(p1_labels):
        if joint_label not in joint_frame:
            out[:] = np.nan
            return False
    
    p0 = joint_frame[p0_labels].values if joint_0 is not None else np.zeros((joint_frame.shape[0], 3))
    p1 = joint_frame[p1_labels].values if joint_1 is not None else np.zeros((joint_frame.shape[0], 3))
    delta = p0 - p1
    if normalised_to is not None and np.any(normalised_to[:] == 0):
        console.log(f"[red]Distance to normalise by is 0! {joint_0}, {joint_1}[/red]")
    delta = (np.linalg.norm(delta, axis=1) / normalised_to) if normalised_to is not None else np.linalg.norm(delta, axis=1)
    out[:] = np.abs(delta)

    return True

def get_plane_normal(out, joint_frame, origin, joint_0, joint_1):
    for joint_label in set((origin, joint_0, joint_1)):
        if f"{joint_label} X" not in joint_frame:
            out[:, 0:5] = np.array([np.nan, np.nan, np.nan, np.nan, np.nan])
            return False
    yaw = np.nan
    pitch = np.nan
    p0 = joint_frame[[f"{origin} {axis}" for axis in AXIS_LABELS]].values
    v2 = joint_frame[[f"{joint_1} {axis}" for axis in AXIS_LABELS]].values - p0
    v1 = joint_frame[[f"{joint_0} {axis}" for axis in AXIS_LABELS]].values - p0
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', r'invalid value encountered in')
        normal = np.cross(v1, v2)
        normal = normal / np.linalg.norm(normal, axis=1, keepdims=True)
        yaw, pitch = get_vector_orientation(normal)
        out[:, 0:3] = normal
        out[:, 3] = yaw
        out[:, 4] = pitch
    return True

def get_body_derived_axis_vectors(joint_frame, points_on_plane, x_axis_points):
    for x in x_axis_points:
        if x not in points_on_plane:
            return False
    x_axis = np.zeros((joint_frame.shape[0], 5))
    found_x_axis = get_unit_vector(x_axis, joint_frame, *x_axis_points)
    if not found_x_axis:
        return (None, None, None)
    # x_axis[:, 0:3] = 0 - x_axis[:, 0:3]
    
    y_axis = np.zeros((joint_frame.shape[0], 5))
    found_y_axis = get_plane_normal(y_axis, joint_frame, *points_on_plane)
    if not found_y_axis:
        return (None, None, None)
    # y_axis[:,0:3] = 0 - y_axis[:,0:3]
    
    z_axis = np.zeros((joint_frame.shape[0], 5))
    z_axis[:,0:3] = np.cross(x_axis[:,0:3], y_axis[:,0:3])
    z_axis[:,0:3] = z_axis[:,0:3] / np.linalg.norm(z_axis[:,0:3], axis=1, keepdims=True)
    z_axis_yaw, z_axis_pitch = get_vector_orientation(z_axis[:,0:3])
    z_axis[:, 3] = z_axis_yaw
    z_axis[:, 4] = z_axis_pitch

    # Re-orthogonalise
    y_axis[:,0:3] = np.cross(x_axis[:,0:3], z_axis[:,0:3])
    y_axis[:,0:3] = y_axis[:,0:3] / np.linalg.norm(y_axis[:,0:3], axis=1, keepdims=True)
    y_axis_yaw, y_axis_pitch = get_vector_orientation(y_axis[:,0:3])
    y_axis[:, 3] = y_axis_yaw
    y_axis[:, 4] = y_axis_pitch

    return x_axis, y_axis, z_axis

# def get_body_derived_axis_vectors(joint_frame, left_shoulder, right_shoulder, pelvis):
#     for x in [*left_shoulder, *right_shoulder, *pelvis]:
#         if x not in points_on_plane:
#             return False
#     x_axis = np.zeros((joint_frame.shape[0], 5))
#     found_x_axis = get_unit_vector(x_axis, joint_frame, *x_axis_points)
#     if not found_x_axis:
#         return (None, None, None)
#     x_axis[:, 0:3] = 0 - x_axis[:, 0:3]
  
#     y_axis = np.zeros((joint_frame.shape[0], 5))
#     found_y_axis = get_plane_normal(y_axis, joint_frame, *points_on_plane)
#     if not found_y_axis:
#         return (None, None, None)
#     y_axis[:,0:3] = 0 - y_axis[:,0:3]
  
#     z_axis = np.zeros((joint_frame.shape[0], 5))
#     z_axis[:,0:3] = -np.cross(x_axis[:,0:3], y_axis[:,0:3])
#     z_axis[:,0:3] = z_axis[:,0:3] / np.linalg.norm(z_axis[:,0:3], axis=1, keepdims=True)
#     z_axis_yaw, z_axis_pitch = get_vector_orientation(z_axis[:,0:3])
#     z_axis[:, 3] = z_axis_yaw
#     z_axis[:, 4] = z_axis_pitch
#     return x_axis, y_axis, z_axis

def get_vector_cosine_from_angles(a, b):
    a_yaw = np.deg2rad(a[0])
    a_pitch = np.deg2rad(a[1])
    b_yaw = np.deg2rad(b[0])
    b_pitch = np.deg2rad(b[1])
    x = np.column_stack([np.cos(a_pitch) * np.cos(a_yaw), np.cos(a_pitch) * np.sin(a_yaw), np.sin(a_pitch)])
    y = np.column_stack([np.cos(b_pitch) * np.cos(b_yaw), np.cos(b_pitch) * np.sin(b_yaw), np.sin(b_pitch)])
    return get_vector_cosine(x, y)

def get_ray_accuracy(out, err, data, metadata, ray_origin, ray_direction, ray_key, invert_about_transverse = False):
    # get pointing region
    pointing_region = ((data.index >= metadata.pointing_start[0]) & (data.index < metadata.pointing_hold[1]))
    pointing_frame = data.loc[pointing_region]

    # get rays
    ray_to_target = np.zeros((pointing_frame.shape[0], 5)) 
    cast_ray = np.zeros((pointing_frame.shape[0], 5)) 
    target_ray_computed = get_unit_vector(ray_to_target, pointing_frame, ray_origin, "SUBTARGET", invert_about_transverse = invert_about_transverse)
    cast_ray_computed = get_unit_vector(cast_ray, pointing_frame, ray_origin, ray_direction, invert_about_transverse = invert_about_transverse)
    if not target_ray_computed or not cast_ray_computed:
        err.append(f"Unable to compute rays to get accuracy for {ray_key} (target: {target_ray_computed}, cast: {cast_ray_computed})")
        return False
    
    # calc accuracy
    out[pointing_region, 0:5] = cast_ray
    out[pointing_region, 5] = get_vector_cosine(ray_to_target[:,0:3], cast_ray[:,0:3])
    out[pointing_region, 6] = cast_ray[:, 3] - ray_to_target[:, 3]
    out[pointing_region, 7] = cast_ray[:, 4] - ray_to_target[:, 4]

    return True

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

    def __init__(self, metadata_row, mirror=False):
        # Trial_meta
        self.metadata_row = metadata_row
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
        if (self.hand not in ["LEFT", "RIGHT", "BOTH"]):
            self.hand = None
        if self.hand in ["LEFT", "RIGHT"] and mirror:
            self.hand = "LEFT" if self.hand == "RIGHT" else "RIGHT"
        self.non_pointing_hand = "LEFT" if metadata_row["HAND"] == "RIGHT" else ("RIGHT" if metadata_row["HAND"] == "LEFT" else "UNKNOWN")
        self.side_key = ("l", "LH_L") if self.hand == "LEFT" or (self.hand == "BOTH" and not mirror) else ("r", "RH_R")
        # self.is_dominant_hand = metadata_row["IS_DOMINANT_HAND"]
        self.is_pointing = self.pose in ["OUTSTRETCHED", "PROXIMAL", "HIPFIRE", "HIP-FIRE"]
        # target
        self.target = [
            metadata_row["TARGET_ROW"], 
            metadata_row["TARGET_COL"], 
            metadata_row["TARGET_NAME"]
        ]
        self.sub_target = [
            metadata_row["SUB_TARGET_ROW"],
            metadata_row["SUB_TARGET_COL"],
            metadata_row["SUB_TARGET_ROW"] + (metadata_row["SUB_TARGET_COL"]*3) if metadata_row["SUB_TARGET_ROW"] > -1 else -1
        ]
        self.active_target_str = "NA" if self.target[-1] == "NA" else f"({self.target[0]}{self.target[1]})[{self.sub_target[-1]}]"

        # Pointing Phases
#           - Start[beginning]: GESTURE_START_DELAY_MS / 10
#           - Start[end]: Start[beginning] + (INITIAL_BALLISTIC_MS / 10)
#           - End[end]: (Start[beginning] + (GESTURE_MS / 10))
#           - End[beginning]: (End[end] - (TERMINAL_BALLISTIC_MS / 10)
#           - Pointing[beginning]: Start[end]
#           - Pointing[end]: End[start]
        gesture_delay = int(metadata_row["GESTURE_START_DELAY_MS"] / 10)
        gesture_duration = int(metadata_row["GESTURE_MS"] / 10)
        gesture_start = int(metadata_row["INITIAL_BALLISTIC_MS"] / 10)
        gesture_end = int(metadata_row["TERMINAL_BALLISTIC_MS"] / 10)

        if gesture_start < 0 or gesture_end < 0:
            # not a pointing gesture, bad naming...
            self.pointing_start = [gesture_delay]
            self.pointing_end = [gesture_delay + gesture_duration]
            self.pointing_hold = [gesture_delay, gesture_delay + gesture_duration]
        else:
            self.pointing_start = [gesture_delay, gesture_delay + gesture_start]
            self.pointing_end = [gesture_delay + gesture_duration - gesture_end, gesture_delay + gesture_duration]
            self.pointing_hold = [self.pointing_start[1], self.pointing_end[0]]
        if (self.pointing_hold[0] == self.pointing_hold[1]) and (self.pointing_hold[0] > 0 and self.pointing_hold[1] > 0):
            self.pointing_hold[1] = self.pointing_hold[1]+1
            self.pointing_end[0] = self.pointing_end[0]+1
        
        self.augmented_fname = f"{self.participant}_{self.condition[-1]}_{self.idx}.csv" if not mirror else f"{self.participant}_{self.condition[-1]}_{self.idx}_mirror.csv"
        self.trial_annotations = {
            "Target": "NA" if self.target[-1] == "NA" else f"{self.target[0]}{self.target[1]}{self.sub_target[0]}{self.sub_target[1]}{self.sub_target[2]}",
            "Behaviour": [self.orientation, self.pose, self.finger],
            "Gesture Hand": self.hand,
            # "Dominant Hand": self.hand if self.is_dominant_hand else self.non_pointing_hand,
            "Gesture Frames": self.pointing_hold[1]-self.pointing_hold[0],
            "First Hold Frame": self.pointing_hold[0],
            "Last Hold Frame": self.pointing_hold[1],
            "First Gesture Frame": self.pointing_start[0],
            "Last Gesture Frame": self.pointing_end[-1]
        }

    def mirror(self):
        return TrialMetadata(self.metadata_row, True)
        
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
        md_table.add_row("Gesture Start", f"{self.pointing_start[0]} - {self.pointing_start[-1]}")
        md_table.add_row("Gesture Hold", f"{self.pointing_hold[0]} - {self.pointing_hold[-1]}")
        md_table.add_row("Gesture End", f"{self.pointing_end[0]} - {self.pointing_end[-1]}")
        return md_table

class TrialAugmenter():
    def get_participant_dir(self, trial_metadata):
        participant_path = [join(self.data_dir, d) for d in listdir(self.data_dir) if isdir(join(self.data_dir, d)) and trial_metadata.participant in d]
        if len(participant_path) < 1:
            console.print(f"[red]Unable to locate trial recording for: {trial_metadata.participant} - {trial_metadata.recording_fname}[/red]")
            return None, [f"Unable to locate trial recording for: {trial_metadata.participant} - {trial_metadata.recording_fname}"]
        if len(participant_path) > 1:
            console.print(f"[red]Multiple participant directories found for: {trial_metadata.participant} - {trial_metadata.recording_fname}[/red]")
            return None, [f"Multiple participant directories found for: {trial_metadata.participant} - {trial_metadata.recording_fname}"]
        return participant_path[0], []

    def get_recording(self, trial_metadata):
        participant_path, err_msg = self.get_participant_dir(trial_metadata)
        if participant_path is None:
            return None, err_msg
        trial_recording_path = join(
            participant_path, 
            f"{trial_metadata.recording_fname}"
        ) if study_level_aggregation else join(
            participant_path, 
            TRIAL_RECORDINGS_DIR, 
            f"{trial_metadata.recording_fname}"
        )
        if not isfile(trial_recording_path):
            console.print(f"[red]Trial recording not found: {trial_metadata.participant} - {trial_metadata.recording_fname} - {trial_recording_path}[/red]")
            return None, [f"Trial recording not found: {trial_metadata.participant} - {trial_metadata.recording_fname} - {trial_recording_path}"]
        
        trial_recording = pd.read_csv(trial_recording_path, index_col=0)
        trial_recording = trial_recording.set_index(np.arange(trial_recording.shape[0]))

        return trial_recording, []
    
    def get_augmented_trial(self, trial_metadata):
        augmented_trial_path = join(
            self.output_dir, # participant_path, 
            AUGMENTED_TRIAL_DIR, 
            trial_metadata.augmented_fname
        )
        if not isfile(augmented_trial_path):
            return None
        
        augmented_trial = pd.read_csv(augmented_trial_path, index_col=0)
        augmented_trial = augmented_trial.set_index(pd.Index(list(range(augmented_trial.shape[0]))))

        return augmented_trial
    
    def save_augmented_trial(self, augmented_trial, trial_metadata):
        augmented_dir = join(self.output_dir, AUGMENTED_TRIAL_DIR)

        augmented_trial_path = join(
            augmented_dir,
            trial_metadata.augmented_fname
        )
        augmented_trial.to_csv(augmented_trial_path, index=True)
        return True

    def augment(self, trial_metadata):
        trial, err_msg = self.get_recording(trial_metadata)

        processed_trials = {
            #           path, annotations, errors
            "ORIGINAL": (None, None, err_msg),
            "MIRROR": (None, None, err_msg)
        }

        # skip if cannot find trial
        if trial is None:
            return processed_trials
        
        # Due to imbalance of left and right handed gestures (at least for pointing), we double the data by reprocessing with the transverse axis inverted.
        for mirrored in [False, True]:
            pt_key = "MIRROR" if mirrored else "ORIGINAL"
            t_meta = trial_metadata
            if mirrored:
                t_meta = trial_metadata.mirror()
            augmented_path = t_meta.augmented_fname
            try:
                augmented_trial = self.get_augmented_trial(t_meta)
                
                # skip if no need to reprocess
                if augmented_trial is not None and self.force_augmentation is None:
                    processed_trials[pt_key] = (augmented_path, t_meta.trial_annotations.copy() | {"Total Frames": augmented_trial.shape[0]}, [])
                
                if augmented_trial is None:
                    augmented_trial = trial.copy(deep=True)
                else:
                    trial.drop([c for c in augmented_trial.columns if c in trial], axis=1, inplace=True)
                    augmented_trial = pd.concat([trial, augmented_trial], axis=1)
                errors = []
                
                # Process augmentations
                for k, augmentation in self.augmentations:
                    augmented_trial, err = augmentation(augmented_trial, mirrored, t_meta, self.force_augmentation is not None and (len(self.force_augmentation) < 1 or k in self.force_augmentation), self.study_level_aggregation)
                    errors += err
                augmented_trial, err = TrialAugmenter.remove_unused(augmented_trial, trial, t_meta, True, self.study_level_aggregation)
                errors += err

                # Save
                if augmented_trial is not None:
                    saved = self.save_augmented_trial(augmented_trial, t_meta)
                    if not saved:
                        processed_trials[pt_key] = (None, t_meta.trial_annotations.copy() | {"Total Frames": augmented_trial.shape[0]}, errors + [f"Unable to save the augmented trial at the given location: {augmented_path}"])
                    else:
                        processed_trials[pt_key] = (augmented_path, t_meta.trial_annotations.copy() | {"Total Frames": augmented_trial.shape[0]}, errors)
                else:
                    processed_trials[pt_key] = (None, t_meta.trial_annotations.copy(), errors + [f"Trial not saved as data was None: {t_meta.participant} - {augmented_path}"])
            except Exception as ex:
                processed_trials[pt_key] = (None, t_meta.trial_annotations.copy(), ["\n".join(traceback.format_exception(ex))])
                
        return processed_trials
    
    def __init__(self, data_dir, output_dir, augmentation_keys = [], force_augmentation = [], study_level_aggregation = False):
        self.data_dir = data_dir
        self.output_dir = output_dir
        self.study_level_aggregation = study_level_aggregation
        self.augmentations = [
            ("TARGET", TrialAugmenter.target_augmentation),
            ("TRANSLATE", TrialAugmenter.torso_origin_positions),
            ("JOINTS", TrialAugmenter.joint_features),
            ("HFRC", TrialAugmenter.hfrc),
            ("EFRC-C", TrialAugmenter.efrc),
            ("IFRC", TrialAugmenter.ifrc),
            ("FRC", TrialAugmenter.frc),
            # ("ALIGNMENT", TrialAugmenter.ray_alignment),
            ("TORSO_RAY", TrialAugmenter.optimal_torso_ray),
            ("HEAD_RAY", TrialAugmenter.optimal_head_ray),
            ("HAND_RAY", TrialAugmenter.optimal_hand_ray),
            ("FINGER_RAY", TrialAugmenter.optimal_finger_ray),
            ("ANGLE_NORM", TrialAugmenter.normalise_angles),
            ("POINTING", TrialAugmenter.pointing_labelling),
            ("BEHAVIOURS", TrialAugmenter.behaviour_labelling),
            ("ABSOLUTE_MOTION", TrialAugmenter.absolute_motion),
            ("RELATIVE_MOTION", TrialAugmenter.relative_motion),
            # ("BEST_RAY", TrialAugmenter.best_ray),
            # ("FIXATIONS", TrialAugmenter.fixations), # label each frame's fixation (if present) and the median position of the fixation with error to target (maybe label saccades?)
        ]
        self.force_augmentation = force_augmentation
        
        if len(augmentation_keys) > 0:
            for augmentation in self.augmentations:
                if augmentation not in augmentation_keys:
                    del self.augmentations[augmentation]

    ## Motion
    # for simpler classifiers, we may want to use motion features, as these might better describe the transitions of states, rather than just pose. Likely we would want both, as pose is also important for detecting pointing specifically, compared to other gestures, but positional data alone may be lacking as people with different proportions may result in different data for the 'same' pose, but equally could also have different velocities...

    # Get the velocity, acceleration, and jerk? of joints, relative to coordinate system and origin (e.g. given data normalised to participant, how fast are they moving)
    def absolute_motion(augmented_trial, mirror, metadata, force_augmentation, study_level_aggregation):
        # do we just want speed, or velocity in x, y, and z coords? could alternatively do magnitude and provide a yaw and pitch?
        features = [augmented_trial]
        joints = [
            *[f"{side}_{marker}" for side in ["RIGHT", "LEFT"] for marker in ["INDEX_TIP", "INDEX_BASE", "PINKY_BASE", "HAND", "ELBOW", "SHOULDER"]], # Hands
            *["HEAD", "PELVIS", "CHIN"]  # Body
        ]

        for joint in joints:
            joint_labels = [f"{joint} {axis}" for axis in AXIS_LABELS]
            if f"{joint_labels[0]}_VELOCITY" not in augmented_trial or force_augmentation:
                joint_pos = augmented_trial.loc[:, joint_labels].values
                joint_motion = np.zeros((augmented_trial.shape[0], 8))
                joint_motion[1:, :3] = (joint_pos[1:, :] - joint_pos[:-1, :]) / (1/100.) # adjust to per second
                joint_motion[0, :3] = joint_pos[1, :] - joint_pos[0, :]
                joint_motion[:, 3] = np.linalg.norm(joint_motion[:, :3], axis=1) # get magnitude
                joint_motion[1:, 4:] = joint_motion[1:, :4] - joint_motion[:-1, :4]
                joint_motion[0, 4:] = joint_motion[1, :4] - joint_motion[0, :4]
                features.append(pd.DataFrame(joint_motion, columns=[
                    *[f"{j}_VELOCITY" for j in joint_labels],
                    f"{joint}_VELOCITY_MAGNITUDE",
                    *[f"{j}_ACCELERATION" for j in joint_labels],
                    f"{joint}_ACCELERATION_MAGNITUDE"
                ]))

        if len(features) > 0:
            existing_cols = [c for frames in features[1:] for c in frames.columns if c in augmented_trial]
            if len(existing_cols) > 0:
                augmented_trial.drop(existing_cols, axis=1, inplace=True)
        
        # features to add, errors
        return (pd.concat(features, axis=1), [])
    
    # While the previous function looks at motion of joints compared to origin, this looks at motion of joints relative to each other (e.g. how fast is one joint approaching or leaving another?)
    def relative_motion(augmented_trial, mirror, metadata, force_augmentation, study_level_aggregation):
        # Will require having motion in each coordinate axis to get relative motion...
        features = [augmented_trial]
        joint_pairs = [
            *[f"{side}_{marker}" for side in ["RIGHT", "LEFT"] for marker in ["INDEX_TIP", "INDEX_BASE", "PINKY_BASE", "HAND", "ELBOW", "SHOULDER"]], # Hands
            *["HEAD", "PELVIS", "CHIN"]  # Body
        ]

        # for joint1, joint2 in joint_pairs:
        #     joint_labels = [f"{joint} {axis}" for axis in AXIS_LABELS]
        #     joint_pos = augmented_trial.loc[:, joint_labels]
        #     joint_motion = np.zeros((augmented_trial.shape[0], 8))
        #     joint_motion[1:, 0:3] = (joint_pos[1:, :] - joint_pos[:-1, :]) / (1/100.) # adjust to per second
        #     joint_motion[0, 0:3] = joint_pos[1, :] - joint_pos[0, :]
        #     joint_motion[:, 3] = np.linalg.norm(joint_motion[:, 0:3], axis=1) # get magnitude
        #     joint_acceleration = np.zeros((augmented_trial.shape[0], 4))
        #     joint_acceleration[1:, 4:] = joint_motion[1:, 0:4] - joint_pos[:-1, 0:4]
        #     joint_acceleration[0, 4:] = joint_motion[1, 0:4] - joint_motion[0, 0:4]
        #     features.append(pd.DataFrame(joint_motion, columns=[
        #         *[f"{j}_VELOCITY" for j in joint_labels],
        #         f"{joint}_VELOCITY_MAGNITUDE"
        #         *[f"{j}_ACCELERATION" for j in joint_labels],
        #         f"{joint}_ACCELERATION_MAGNITUDE"
        #     ]))

        # features to add, errors
        # return (pd.concat(features, axis=1), [])
        return (augmented_trial, [])

    ## Normalise data to coordinate system derived from participant body landmarks.
    def torso_origin_positions(augmented_trial, mirror, metadata, force_augmentation, study_level_aggregation):
        axis_labels = ["X", "Y", "Z"]
        features = [augmented_trial]
        left_forearm = np.zeros(augmented_trial.shape[0])
        left_found = get_joint_joint_distance(left_forearm, augmented_trial, "l_larm", "l_hand")
        right_forearm = np.zeros(augmented_trial.shape[0])
        right_found = get_joint_joint_distance(right_forearm, augmented_trial, "r_larm", "r_hand")
        axis_labels = ["X", "Y", "Z"]

        if "MEAN_FOREARM_LENGTH" not in augmented_trial or force_augmentation:
            mean_forearm = np.nanmean(np.column_stack((right_forearm, left_forearm)), axis=1)
            features.append(pd.DataFrame(mean_forearm, columns = ["MEAN_FOREARM_LENGTH"], index=augmented_trial.index.copy()))
            if "MEAN_FOREARM_LENGTH" in augmented_trial:
                augmented_trial.drop(["MEAN_FOREARM_LENGTH"], axis=1, inplace=True)
        else:
            mean_forearm = augmented_trial["MEAN_FOREARM_LENGTH"].values
        
        position_scaler = mean_forearm * 6.6

        # if metadata.hand == "RIGHT":
        # TODO: Invert Data and rerun augmentations
        left_side_key = "LEFT" if not mirror else "RIGHT"
        right_side_key = "RIGHT" if not mirror else "LEFT"
        # else:
        #     invert_transverse = True
        #     left_side_key = "DOMINANT_HAND"
        #     right_side_key = "NONDOMINANT_HAND"

        trial_median_forearm_length = np.nanmedian(mean_forearm)
        
        # Define useful Axes
        body_axis_labels = ["X", "Y", "Z", "YAW", "PITCH"]
        # Derive Sagittal axis (unit vector, origin from torso)
        if f"SAGITTAL_AXIS {body_axis_labels[0]}" not in augmented_trial or \
            f"TRANSVERSE_AXIS {body_axis_labels[0]}" not in augmented_trial or \
            f"FRONTAL_AXIS {body_axis_labels[0]}" not in augmented_trial or \
            force_augmentation:
            transverse_axis, sagittal_axis, frontal_axis = get_body_derived_axis_vectors(augmented_trial, ("pelvis", "r_uarm", "l_uarm"), ("r_uarm", "l_uarm"))

            if sagittal_axis is None:
                console.print("[red]Unable to derive torso axes[/red]")
                return

            features.append(pd.DataFrame(sagittal_axis, index=augmented_trial.index.copy(), columns=[f"SAGITTAL_AXIS {a}" for a in body_axis_labels]))
            if f"SAGITTAL_AXIS {body_axis_labels[0]}" in augmented_trial:
                augmented_trial.drop([f"SAGITTAL_AXIS {a}" for a in body_axis_labels], axis=1, inplace=True)

            features.append(pd.DataFrame(transverse_axis, index=augmented_trial.index.copy(), columns=[f"TRANSVERSE_AXIS {a}" for a in body_axis_labels]))
            if f"TRANSVERSE_AXIS {body_axis_labels[0]}" in augmented_trial:
                augmented_trial.drop([f"TRANSVERSE_AXIS {a}" for a in body_axis_labels], axis=1, inplace=True)

            features.append(pd.DataFrame(frontal_axis, index=augmented_trial.index.copy(), columns=[f"FRONTAL_AXIS {a}" for a in body_axis_labels]))
            if f"FRONTAL_AXIS {body_axis_labels[0]}" in augmented_trial:
                augmented_trial.drop([f"FRONTAL_AXIS {a}" for a in body_axis_labels], axis=1, inplace=True)
        else:
            sagittal_axis = augmented_trial[[f"SAGITTAL_AXIS {a}" for a in body_axis_labels]].to_numpy()
            transverse_axis = augmented_trial[[f"TRANSVERSE_AXIS {a}" for a in body_axis_labels]].to_numpy()
            frontal_axis = augmented_trial[[f"FRONTAL_AXIS {a}" for a in body_axis_labels]].to_numpy()

        body_plane_rotation_matrix = get_axis_rotation_matrix(transverse_axis, sagittal_axis, frontal_axis)
        torso = augmented_trial[[f"torso {a}" for a in axis_labels]].to_numpy()

        # for each positional value (e.g. joint, target), derive it's location relative to the participant's torso in the coordinates derived from the participant's body-plane axes.
        for pos_label, normalised_label in [ 
            ("head", "HEAD"),
            ("pelvis", "PELVIS"),
            ("chin", "CHIN"),
            *[
                (f"{side[0]}_{joint[0]}", f"{side[1]}_{joint[1]}") 
                    for side in [("l", left_side_key), ("r", right_side_key)] 
                    for joint in [("larm", "ELBOW"), ("uarm", "SHOULDER"), ("hand", "HAND")]
            ],
            *[
                (f"{side[0]}{joint[0]}", f"{side[1]}_{joint[1]}") 
                    for side in [("LH_L", left_side_key), ("RH_R", right_side_key)] 
                    for joint in [("IndexTip", "INDEX_TIP"), ("HandIn", "INDEX_BASE"), ("HandOut", "PINKY_BASE"), ("WristIn", "WRIST_IN"), ("WristOut", "WRIST_OUT")]
            ],
            ("ACTIVE_LED", "SUBTARGET"),
            *[(f"RAW_TARGET_{x}{y}_{component}", f"TARGET_{x}{y}_{component}") for component in ["CENTRE", "TOP_LEFT", "TOP_RIGHT", "BOTTOM_LEFT", "BOTTOM_RIGHT"] for x in range(5) for y in range(3) ]
        ]:
            if f"{normalised_label} X" not in augmented_trial or force_augmentation:
                output_labels = ["X", "Y", "Z"]
                if f"{pos_label} X" in augmented_trial:
                    # print(f"Normalising {normalised_label} from {pos_label}")
                    point = augmented_trial.loc[:, [f"{pos_label} {axis}" for axis in axis_labels]].to_numpy() - torso
                    normalised_point = np.einsum('nij,nj->ni', body_plane_rotation_matrix, point)
                    normalised_point = normalised_point / position_scaler[:,None]
                    if mirror:
                        normalised_point[:, 0] = 0 - normalised_point[:, 0]
                    features.append(pd.DataFrame(normalised_point, index=augmented_trial.index.copy(), columns=[f"{normalised_label} {axis}" for axis in output_labels]))
                else:
                    # if metadata.is_pointing or  pos_label != "ACTIVE_LED":
                    #     print(f"Unable to locate {pos_label} in trial data...")
                    features.append(pd.DataFrame(np.zeros((augmented_trial.shape[0], 3)) + np.nan, index=augmented_trial.index.copy(), columns=[f"{normalised_label} {axis}" for axis in output_labels]))
                if f"{normalised_label} X" in augmented_trial:
                    augmented_trial.drop([f"{normalised_label} {a}" for a in output_labels], axis=1, inplace=True)

        # Get Cyclops eye
        if f"CYCLOPS X" not in augmented_trial or force_augmentation:
            if "Tobii3-Set-L2-R2 - 1 X" in augmented_trial: # Derived from Tobii glasses rigid body
                tobii_1_4 = (augmented_trial[[f"Tobii3-Set-L2-R2 - 1 {j}" for j in axis_labels]].values + augmented_trial[[f"Tobii3-Set-L2-R2 - 4 {j}" for j in axis_labels]].values) / 2
                tobii_3_6 = (augmented_trial[[f"Tobii3-Set-L2-R2 - 3 {j}" for j in axis_labels]].values + augmented_trial[[f"Tobii3-Set-L2-R2 - 6 {j}" for j in axis_labels]].values) / 2

                line_to_eye = tobii_1_4 - tobii_3_6
                line_to_eye = line_to_eye / np.linalg.norm(line_to_eye, axis=1, keepdims=True)
                line_to_eye = line_to_eye*20

                cyclops = (tobii_3_6 + line_to_eye) - torso
                cyclops = np.einsum('nij,nj->ni', body_plane_rotation_matrix, cyclops)
                cyclops = cyclops / position_scaler[:, None]

                features.append(pd.DataFrame(cyclops, index=augmented_trial.index.copy(), columns=[f"CYCLOPS {axis}" for axis in axis_labels]))
            elif "Cyclops X" in augmented_trial: # Derived from custom glasses rigid body
                cyclops = augmented_trial[[f"Cyclops {j}" for j in axis_labels]].values - torso
                cyclops = np.einsum('nij,nj->ni', body_plane_rotation_matrix, cyclops)
                cyclops = cyclops / position_scaler[:, None]

                features.append(pd.DataFrame(cyclops, index=augmented_trial.index.copy(), columns=[f"CYCLOPS {axis}" for axis in axis_labels]))
            if f"CYCLOPS X" in augmented_trial:
                augmented_trial.drop([f"CYCLOPS {a}" for a in axis_labels], axis=1, inplace=True)
        
        features = pd.concat(features, axis=1)

        return (features, [])

    def joint_features(augmented_trial, mirror, metadata, force_augmentation, study_level_aggregation):
        def get_joint_plane_distance(out, joint_frame, joint_0, joint_1, transpose, axis=0, normalised_to = None):
            dist_vec = np.zeros((joint_frame.shape[0], 3))
            could_compute = get_vector(dist_vec, joint_frame, joint_0, joint_1, transpose)
            if not could_compute:
                out[:] = np.nan
                return False
            if normalised_to is not None and np.any(normalised_to[:] == 0):
                console.log(f"[red]Distance to normalise by is 0! {joint_0}, {joint_1}[/red]")
            out[:] = dist_vec[:,axis] / normalised_to if normalised_to is not None else dist_vec[:,axis]

            return True
        
        def get_joint_angles(out, joint_frame, origin_0, origin_1, joint_0, joint_1, transposed, inverse_yaw, abs_yaw):
            for joint_label in set([j for j in [origin_0, origin_1, joint_0, joint_1] if j is not None]):
                if f"{joint_label} X" not in joint_frame:
                    out[:, 0:3] = np.array([np.nan, np.nan, np.nan])
                    return False
            
            normalise_0 = True
            v_0 = np.zeros((joint_frame.shape[0], 5))
            if origin_0 is not None:
                get_vector(v_0, joint_frame, origin_0, joint_0, transposed, invert_about_transverse=inverse_yaw)
            else:
                v_0[:,0:3] = joint_frame.loc[:, [f"{joint_0} {axis}" for axis in AXIS_LABELS]].to_numpy()
                normalise_0 = False

            normalise_1 = True
            v_1 = np.zeros((joint_frame.shape[0], 5))
            if origin_1 is not None:
                get_vector(v_1, joint_frame, origin_1, joint_1, transposed, invert_about_transverse=inverse_yaw)
            else:
                v_1[:,0:3] = joint_frame.loc[:, [f"{joint_1} {axis}" for axis in AXIS_LABELS]].to_numpy()
                normalise_1 = False
            
            v_0_yaw, v_0_pitch = get_vector_orientation(v_0, inverse_yaw, normalise=normalise_0, account_for_roll=False)
            v_1_yaw, v_1_pitch = get_vector_orientation(v_1, inverse_yaw, normalise=normalise_1, account_for_roll=False)
            v_0[:, 3:5] = np.column_stack([v_0_yaw, v_0_pitch])
            v_1[:, 3:5] = np.column_stack([v_1_yaw, v_1_pitch])

            out[:, 0] = v_0[:,3] - v_1[:,3]
            if abs_yaw:
                out[:, 0] = np.abs(out[:, 0])
            out[:, 1] = v_0[:,4] - v_1[:,4]
            out[:, 2] = get_vector_cosine(v_0[:,0:3], v_1[:,0:3])
            return True

        features = [augmented_trial]

        # if metadata.hand == "RIGHT":
        left_side_key = "LEFT"
        right_side_key = "RIGHT"
        # else:
        #     left_side_key = "DOMINANT_HAND"
        #     right_side_key = "NONDOMINANT_HAND"

        # TODO: load if already generated and not overwriting? Do we need to save these for later use, not currently stored?
        left_forearm_axis = get_body_derived_axis_vectors(augmented_trial, ("l_larm", "LH_LWristIn", "LH_LWristOut"), ("LH_LWristIn", "LH_LWristOut"))
        left_forearm_axis = (left_forearm_axis[0], 0 - left_forearm_axis[1], left_forearm_axis[2])
        left_forearm_rotation_matrix = get_axis_rotation_matrix(left_forearm_axis[1], left_forearm_axis[2], left_forearm_axis[0])

        right_forearm_axis = get_body_derived_axis_vectors(augmented_trial, ("r_larm", "RH_RWristIn", "RH_RWristOut"), ("RH_RWristIn", "RH_RWristOut"))
        right_forearm_axis = (right_forearm_axis[0], 0 - right_forearm_axis[1], right_forearm_axis[2])
        right_forearm_rotation_matrix = get_axis_rotation_matrix(right_forearm_axis[1], right_forearm_axis[2], right_forearm_axis[0])

        left_hand_axis = get_body_derived_axis_vectors(augmented_trial, ("LH_LHandIn", "LH_LWristIn", "LH_LHandOut"), ("LH_LHandIn", "LH_LHandOut"))
        left_hand_axis = (left_hand_axis[0], 0 - left_hand_axis[1], left_hand_axis[2])
        left_hand_rotation_matrix = get_axis_rotation_matrix(left_hand_axis[1], left_hand_axis[2], left_hand_axis[0])
        
        right_hand_axis = get_body_derived_axis_vectors(augmented_trial, ("RH_RHandIn", "RH_RWristIn", "RH_RHandOut"), ("RH_RHandIn", "RH_RHandOut"))
        right_hand_axis = (right_hand_axis[0], 0 - right_hand_axis[1], right_hand_axis[2])
        right_hand_rotation_matrix = get_axis_rotation_matrix(right_hand_axis[1], right_hand_axis[2], right_hand_axis[0])

        joint_angle_labels = ["YAW", "PITCH", "VECTOR_COSINE"]

        # joint angles
        for label, origin_0, origin_1, joint_0, joint_1, axis, abs_yaw in [
            # Yaw and pitch for elbow are useless
            (f"{left_side_key}_ELBOW_FLEXION", f"{left_side_key}_ELBOW", f"{left_side_key}_ELBOW", f"{left_side_key}_SHOULDER", f"{left_side_key}_HAND", None, False),
            (f"{right_side_key}_ELBOW_FLEXION", f"{right_side_key}_ELBOW", f"{right_side_key}_ELBOW", f"{right_side_key}_SHOULDER", f"{right_side_key}_HAND", None, False),
            # Yaw is shoulder flexion, pitch is abduction, cosine is angle between upper arm and transverse axis
            (f"{left_side_key}_SHOULDER_FLEXION", f"{left_side_key}_SHOULDER", f"{left_side_key}_SHOULDER", f"{right_side_key}_SHOULDER", f"{left_side_key}_ELBOW", None, False),
            (f"{right_side_key}_SHOULDER_FLEXION", f"{right_side_key}_SHOULDER", f"{right_side_key}_SHOULDER", f"{left_side_key}_SHOULDER", f"{right_side_key}_ELBOW", None, False),
            # Taking values from non-normalised positions as computing with respect to different coord axis.
            (f"{left_side_key}_WRIST_FLEXION", "l_hand", "LH_LWristIn", "l_larm", "LH_LHandIn", left_forearm_rotation_matrix, False),
            (f"{right_side_key}_WRIST_FLEXION", "r_hand", "RH_RWristIn", "r_larm", "RH_RHandIn", right_forearm_rotation_matrix, False),
            (f"{left_side_key}_FINGER_FLEXION", "LH_LHandIn", "LH_LHandIn", "LH_LWristIn", "LH_LIndexTip", left_hand_rotation_matrix, False),
            (f"{right_side_key}_FINGER_FLEXION", "RH_RHandIn", "RH_RHandIn", "RH_RWristIn", "RH_RIndexTip", right_hand_rotation_matrix, False),
            ## non-limb angles
            # head
            ("HEAD", None, "head", "SAGITTAL_AXIS", "chin", None, True),
            (f"{left_side_key}_FOREARM_HEAD_ALIGNMENT", "HEAD", f"{left_side_key}_ELBOW", "chin", f"{left_side_key}_HAND", None, False),
            (f"{right_side_key}_FOREARM_HEAD_ALIGNMENT", "HEAD", f"{right_side_key}_ELBOW", "chin", "r_hand", None, False),
            (f"{left_side_key}_FINGER_HEAD_ALIGNMENT", "HEAD", f"{left_side_key}_INDEX_BASE", "chin", f"{left_side_key}_INDEX_TIP", None, False),
            (f"{right_side_key}_FINGER_HEAD_ALIGNMENT", "HEAD", f"{right_side_key}_INDEX_BASE", "chin", f"{right_side_key}_INDEX_TIP", None, False),
            # hand
            (f"{right_side_key}_HAND_ALIGNMENT", f"{right_side_key}_SHOULDER", f"{right_side_key}_SHOULDER", f"{left_side_key}_SHOULDER", f"{right_side_key}_HAND", None, False),
            (f"{left_side_key}_HAND_ALIGNMENT", f"{left_side_key}_SHOULDER", f"{left_side_key}_SHOULDER", f"{right_side_key}_SHOULDER", f"{left_side_key}_HAND", None, False),
        ]:
            angles = np.zeros((augmented_trial.shape[0], 3))
            if f"{label} {joint_angle_labels[0]}" not in augmented_trial or force_augmentation:
                alignment_computed = get_joint_angles(angles, augmented_trial, origin_0, origin_1, joint_0, joint_1, axis, False, abs_yaw)
                features.append(pd.DataFrame(angles, index=augmented_trial.index.copy(), columns=[f"{label} {a}" for a in joint_angle_labels]))
                if f"{label} {joint_angle_labels[0]}" in augmented_trial:
                    augmented_trial.drop([f"{label} {a}" for a in joint_angle_labels], axis=1, inplace=True)

        joint_distance_labels = ["DISTANCE"]
        # joint-joint distances
        for label, joint_0, joint_1 in [
            (f"{left_side_key}_SHOULDER_TO_{left_side_key}_HAND", f"{left_side_key}_SHOULDER", f"{left_side_key}_HAND"),
            (f"{right_side_key}_SHOULDER_TO_{right_side_key}_HAND", f"{right_side_key}_SHOULDER", f"{right_side_key}_HAND"),
            (f"{left_side_key}_SHOULDER_TO_{right_side_key}_HAND", f"{left_side_key}_SHOULDER", f"{right_side_key}_HAND"),
            (f"{right_side_key}_SHOULDER_TO_{left_side_key}_HAND", f"{right_side_key}_SHOULDER", f"{left_side_key}_HAND"),
            (f"{left_side_key}_HAND_{right_side_key}_HAND", f"{left_side_key}_HAND", f"{right_side_key}_HAND"),
            (f"TORSO_{right_side_key}_HAND", None, f"{right_side_key}_HAND"),
            (f"TORSO_{left_side_key}_HAND", None, f"{left_side_key}_HAND"),
            (f"HEAD_{right_side_key}_HAND", "HEAD", f"{right_side_key}_HAND"),
            (f"HEAD_{left_side_key}_HAND", "HEAD", f"{left_side_key}_HAND"),
            (f"PELVIS_{left_side_key}_HAND", "PELVIS", f"{left_side_key}_HAND"),
            (f"PELVIS_{right_side_key}_HAND", "PELVIS", f"{right_side_key}_HAND"),
            (f"PELVIS_{left_side_key}_ELBOW", "PELVIS", f"{left_side_key}_ELBOW"),
            (f"PELVIS_{right_side_key}_ELBOW", "PELVIS", f"{right_side_key}_ELBOW")
        ]:
            distance = np.zeros(augmented_trial.shape[0])
            if f"{label} {joint_distance_labels[0]}" not in augmented_trial or force_augmentation:
                get_joint_joint_distance(distance, augmented_trial, joint_0, joint_1)
                features.append(pd.DataFrame(distance, index=augmented_trial.index.copy(), columns=[f"{label} {a}" for a in joint_distance_labels]))
                if f"{label} {joint_distance_labels[0]}" in augmented_trial:
                    augmented_trial.drop([f"{label} {a}" for a in joint_distance_labels], axis=1, inplace=True)

        # joint-plane distances
        for label, joint_0, joint_1, axis_rotation_matrix, axis in [
            (f"{right_side_key}_HAND_TORSO_FRONTAL", None, f"{right_side_key}_HAND", None, 2),
            (f"{left_side_key}_HAND_TORSO_FRONTAL", None, f"{left_side_key}_HAND", None, 2),
            (f"{right_side_key}_ELBOW_TORSO_FRONTAL", None, f"{right_side_key}_ELBOW", None, 2),
            (f"{left_side_key}_ELBOW_TORSO_FRONTAL", None, f"{left_side_key}_ELBOW", None, 2),
            (f"{right_side_key}_HAND_TORSO_TRANSVERSE", None, f"{right_side_key}_HAND", None, 1),
            (f"{left_side_key}_HAND_TORSO_TRANSVERSE", None, f"{left_side_key}_HAND", None, 1),
            (f"{right_side_key}_ELBOW_TORSO_TRANSVERSE", None, f"{right_side_key}_ELBOW", None, 1),
            (f"{left_side_key}_ELBOW_TORSO_TRANSVERSE", None, f"{left_side_key}_ELBOW", None, 1),
            (f"{right_side_key}_HAND_TORSO_SAGITTAL", None, f"{right_side_key}_HAND", None, 0),
            (f"{left_side_key}_HAND_TORSO_SAGITTAL", None, f"{left_side_key}_HAND", None, 0),
            (f"{right_side_key}_HAND_{right_side_key}_SHOULDER_FRONTAL", f"{right_side_key}_SHOULDER", f"{right_side_key}_HAND", None, 2),
            (f"{left_side_key}_HAND_{left_side_key}_SHOULDER_FRONTAL", f"{left_side_key}_SHOULDER", f"{left_side_key}_HAND", None, 2),
            (f"{right_side_key}_HAND_HEAD_FRONTAL", "HEAD", f"{right_side_key}_HAND", None, 2),
            (f"{left_side_key}_HAND_HEAD_FRONTAL", "HEAD", f"{left_side_key}_HAND", None, 2),
        ]:
            distance = np.zeros(augmented_trial.shape[0])
            if f"{label} {joint_distance_labels[0]}" not in augmented_trial or force_augmentation:
                get_joint_plane_distance(distance, augmented_trial, joint_0, joint_1, axis_rotation_matrix, axis)
                features.append(pd.DataFrame(distance, index=augmented_trial.index.copy(), columns=[f"{label} {a}" for a in joint_distance_labels]))
                if f"{label} {joint_distance_labels[0]}" in augmented_trial:
                    augmented_trial.drop([f"{label} {a}" for a in joint_distance_labels], axis=1, inplace=True)

        return (pd.concat(features, axis=1), [])
    
    def ray_alignment(augmented_trial, mirror, metadata, force_augmentation, study_level_aggregation):
        axis_labels = ["X", "Y", "Z"]
        joint_angle_labels = ["YAW", "PITCH", "VECTOR_COSINE"]
        pointing_region = ((augmented_trial.index >= metadata.pointing_start[0]) & (augmented_trial.index < metadata.pointing_hold[-1]))
        pointing_frame = augmented_trial.loc[pointing_region]
        features = [augmented_trial]

        if pointing_frame.shape[0] < 1 or not metadata.is_pointing: # no pointing hand, no rays to calc
            return (augmented_trial, [])

        for label_0, label_1 in [
            ("HFRC", "IFRC"),
            ("HFRC", "HEAD"),
            ("HFRC", "EFRC"),
            ("HFRC", "FRC"),
            ("FRC", "IFRC"),
            ("FRC", "EFRC"),
            ("FRC", "HEAD"),
            ("IFRC", "EFRC"),
            ("IFRC", "HEAD"),
            ("EFRC", "HEAD"),
        ]:
            angles = np.zeros((augmented_trial.shape[0], 3))
            angles[:,:] = np.nan
            label = f"{label_0}_{label_1}"
            if f"{label} {joint_angle_labels[0]}" not in augmented_trial or force_augmentation:
                pointing_alignment = np.zeros((pointing_frame.shape[0], 3))
                ray_0 = augmented_trial.loc[pointing_region, [f"{label_0} {a}" for a in axis_labels + joint_angle_labels[0:2]]].values
                ray_1 = augmented_trial.loc[pointing_region, [f"{label_1} {a}" for a in axis_labels + joint_angle_labels[0:2]]].values
                pointing_alignment[:, 0] = ray_0[:, 3] - ray_1[:, 3]
                pointing_alignment[:, 1] = ray_0[:, 4] - ray_1[:, 4]
                pointing_alignment[:, 2] = get_vector_cosine(ray_0[:, 0:3], ray_1[:, 0:3])
                angles[pointing_region, :] = pointing_alignment
                features.append(pd.DataFrame(angles, index=augmented_trial.index.copy(), columns=[f"{label} {a}" for a in joint_angle_labels]))
                if f"{label} {joint_angle_labels[0]}" in augmented_trial:
                    augmented_trial.drop([f"{label} {a}" for a in joint_angle_labels], axis=1, inplace=True)
        
        return (pd.concat(features, axis=1), [])

    def behaviour_labelling(augmented_trial, mirror, metadata, force_augmentation, study_level_aggregation):
        behaviour_df = pd.DataFrame(index=augmented_trial.index.copy())
        for behaviour_key, behaviour in [("GESTURE_ORIENTATION", metadata.orientation), ("ARM_POSE", metadata.pose), ("FINGER_INCORPORATION", metadata.finger), ("HAND", metadata.hand)]:
            if behaviour_key not in augmented_trial or force_augmentation:
                behaviour_series = pd.Series(data=["NULL" for i in range(behaviour_df.shape[0])], index=behaviour_df.index.copy(), dtype=str)
                # gesture_start = metadata.pointing_hold[0] if len(metadata.pointing_hold) > 0 else metadata.gesture_start[0]
                # gesture_end = metadata.pointing_hold[1] if len(metadata.pointing_hold) > 1 else metadata.gesture_end[0]
                behaviour_series[((augmented_trial.index >= metadata.pointing_hold[0]) & (augmented_trial.index < metadata.pointing_hold[-1]))] = behaviour
                behaviour_df[behaviour_key] = behaviour_series
                if behaviour_key in augmented_trial:
                    augmented_trial.drop(behaviour_key, axis=1, inplace=True)
        
        return (pd.concat([augmented_trial, behaviour_df], axis=1), [])

    def pointing_labelling(augmented_trial, mirror, metadata, force_augmentation, study_level_aggregation):
        pointing_phase_df = pd.DataFrame(index=augmented_trial.index.copy())
        pointing_phases = pd.Series(data=["NULL" for i in range(pointing_phase_df.shape[0])], index=pointing_phase_df.index.copy(), dtype=str)
        pointing_phases_numeric = pd.Series(data=[0 for i in range(pointing_phase_df.shape[0])], index=pointing_phase_df.index.copy(), dtype=int)
        is_null_phase = pd.Series(data=[1 for i in range(pointing_phase_df.shape[0])], index=pointing_phase_df.index.copy(), dtype=int)
        is_start_phase = pd.Series(data=[0 for i in range(pointing_phase_df.shape[0])], index=pointing_phase_df.index.copy(), dtype=int)
        is_pointing_phase = pd.Series(data=[0 for i in range(pointing_phase_df.shape[0])], index=pointing_phase_df.index.copy(), dtype=int)
        left_pointing_phases_numeric = pd.Series(data=[0 for i in range(pointing_phase_df.shape[0])], index=pointing_phase_df.index.copy(), dtype=int)
        handed_pointing_phases_numeric = pd.Series(data=[0 for i in range(pointing_phase_df.shape[0])], index=pointing_phase_df.index.copy(), dtype=int)
        right_pointing_phases_numeric = pd.Series(data=[0 for i in range(pointing_phase_df.shape[0])], index=pointing_phase_df.index.copy(), dtype=int)
        left_is_null_phase = pd.Series(data=[1 for i in range(pointing_phase_df.shape[0])], index=pointing_phase_df.index.copy(), dtype=int)
        right_is_null_phase = pd.Series(data=[1 for i in range(pointing_phase_df.shape[0])], index=pointing_phase_df.index.copy(), dtype=int)
        left_is_start_phase = pd.Series(data=[0 for i in range(pointing_phase_df.shape[0])], index=pointing_phase_df.index.copy(), dtype=int)
        right_is_start_phase = pd.Series(data=[0 for i in range(pointing_phase_df.shape[0])], index=pointing_phase_df.index.copy(), dtype=int)
        left_is_pointing_phase = pd.Series(data=[0 for i in range(pointing_phase_df.shape[0])], index=pointing_phase_df.index.copy(), dtype=int)
        right_is_pointing_phase = pd.Series(data=[0 for i in range(pointing_phase_df.shape[0])], index=pointing_phase_df.index.copy(), dtype=int)
        handed_is_pointing_phase = pd.Series(data=[0 for i in range(pointing_phase_df.shape[0])], index=pointing_phase_df.index.copy(), dtype=int)
        
        if metadata.is_pointing:
            for phase_key, phase_num, region in [("START_PHASE", 1, metadata.pointing_start), ("HOLD_PHASE", 2, metadata.pointing_hold), ("END_PHASE", 0, metadata.pointing_end)]:
                pointing_phases[((augmented_trial.index >= region[0]) & (augmented_trial.index < region[1]))] = phase_key
                pointing_phases_numeric[((augmented_trial.index >= region[0]) & (augmented_trial.index < region[1]))] = phase_num
                match phase_key:
                    case "START_PHASE":
                        is_start_phase[((augmented_trial.index >= region[0]) & (augmented_trial.index < region[1]))] = 1
                        is_null_phase[((augmented_trial.index >= region[0]) & (augmented_trial.index < region[1]))] = 0
                    case "HOLD_PHASE":
                        is_pointing_phase[((augmented_trial.index >= region[0]) & (augmented_trial.index < region[1]))] = 1
                        is_null_phase[((augmented_trial.index >= region[0]) & (augmented_trial.index < region[1]))] = 0

                if metadata.hand is not None:
                    is_right_hand = metadata.hand == "RIGHT"
                    handed_pointing_phases_numeric[((augmented_trial.index >= region[0]) & (augmented_trial.index < region[1]))] = phase_num + 2 if is_right_hand and phase_num > 0 else phase_num
                    (right_pointing_phases_numeric if is_right_hand else left_pointing_phases_numeric)[((augmented_trial.index >= region[0]) & (augmented_trial.index < region[1]))] = phase_num
                    
                    match phase_key:
                        case "START_PHASE":
                            (right_is_start_phase if is_right_hand else left_is_start_phase)[((augmented_trial.index >= region[0]) & (augmented_trial.index < region[1]))] = 1
                            (right_is_null_phase if is_right_hand else left_is_null_phase)[((augmented_trial.index >= region[0]) & (augmented_trial.index < region[1]))] = 0
                        case "HOLD_PHASE":
                            (right_is_pointing_phase if is_right_hand else left_is_pointing_phase)[((augmented_trial.index >= region[0]) & (augmented_trial.index < region[1]))] = 1
                            (right_is_null_phase if is_right_hand else left_is_null_phase)[((augmented_trial.index >= region[0]) & (augmented_trial.index < region[1]))] = 0
                            handed_is_pointing_phase[((augmented_trial.index >= region[0]) & (augmented_trial.index < region[1]))] = 2 if is_right_hand else 1

        if "POINTING_PHASE" not in augmented_trial or force_augmentation:
            pointing_phase_df["POINTING_PHASE"] = pointing_phases
            pointing_phase_df["POINTING_PHASE_NUMERIC"] = pointing_phases_numeric
            pointing_phase_df["IS_NULL_PHASE"] = is_null_phase
            pointing_phase_df["IS_START_PHASE"] = is_start_phase
            pointing_phase_df["IS_POINTING_PHASE"] = is_pointing_phase
            pointing_phase_df["HANDED_POINTING_PHASE_NUMERIC"] = handed_pointing_phases_numeric
            pointing_phase_df["HANDED_IS_POINTING_PHASE"] = handed_is_pointing_phase
            pointing_phase_df["LEFT_POINTING_PHASE_NUMERIC"] = left_pointing_phases_numeric
            pointing_phase_df["LEFT_IS_NULL_PHASE"] = left_is_null_phase
            pointing_phase_df["LEFT_IS_START_PHASE"] = left_is_start_phase
            pointing_phase_df["LEFT_IS_POINTING_PHASE"] = left_is_pointing_phase
            pointing_phase_df["RIGHT_POINTING_PHASE_NUMERIC"] = right_pointing_phases_numeric
            pointing_phase_df["RIGHT_IS_NULL_PHASE"] = right_is_null_phase
            pointing_phase_df["RIGHT_IS_START_PHASE"] = right_is_start_phase
            pointing_phase_df["RIGHT_IS_POINTING_PHASE"] = right_is_pointing_phase

            existing_cols = [col for col in 
                [
                    "POINTING_PHASE", "POINTING_PHASE_NUMERIC", "IS_NULL_PHASE", "IS_START_PHASE", "IS_POINTING_PHASE", 
                    "HANDED_POINTING_PHASE_NUMERIC", "LEFT_POINTING_PHASE_NUMERIC", "LEFT_IS_NULL_PHASE", "LEFT_IS_START_PHASE", 
                    "LEFT_IS_POINTING_PHASE", "RIGHT_POINTING_PHASE_NUMERIC", "RIGHT_IS_NULL_PHASE", "RIGHT_IS_START_PHASE", 
                    "RIGHT_IS_POINTING_PHASE", "HANDED_IS_POINTING_PHASE"
                ] if col in augmented_trial
            ]
            if len(existing_cols) > 0:
                augmented_trial.drop(existing_cols, axis=1, inplace=True)
        return (pd.concat([augmented_trial, pointing_phase_df], axis=1), [])

    def hfrc(augmented_trial, mirror, metadata, force_augmentation, study_level_aggregation):
        ray_labels = ["X", "Y", "Z", "YAW", "PITCH", "ERROR_COSINE", "ERROR_YAW", "ERROR_PITCH", "ERROR_LINEAR"]
        ray_key = "HFRC"
        ray_origin = "HEAD"
        pointing_region = ((augmented_trial.index >= metadata.pointing_start[0]) & (augmented_trial.index < metadata.pointing_end[0]))
        pointing_frame = augmented_trial.loc[pointing_region]
        if pointing_frame.shape[0] < 0 or not metadata.is_pointing:
            # skip, as no HFRC, as no pointing
            return (augmented_trial, [])
        
        ray_direction = f"{metadata.hand}_INDEX_TIP"
        features = [augmented_trial]
        errors = []

        if f"{ray_key} {ray_labels[0]}" not in augmented_trial or force_augmentation:
            ray_accuracy = np.zeros((augmented_trial.shape[0], len(ray_labels)))
            ray_accuracy.fill(np.nan)
            cast_ray = np.zeros((pointing_frame.shape[0], len(ray_labels)))
            ray_accuracy_computed = get_ray_accuracy(cast_ray, errors, pointing_frame, metadata, ray_origin, ray_direction, ray_key)
            ray_accuracy[pointing_region, :] = cast_ray
            features.append(pd.DataFrame(ray_accuracy, index=augmented_trial.index.copy(), columns=[f"{ray_key} {a}" for a in ray_labels]))
            if f"{ray_key} {ray_labels[0]}" in augmented_trial:
                augmented_trial.drop([f"{ray_key} {a}" for a in ray_labels], axis=1, inplace=True)
        
        return (pd.concat(features, axis=1), errors)

    def efrc(augmented_trial, mirror, metadata, force_augmentation, study_level_aggregation):
        ray_labels = ["X", "Y", "Z", "YAW", "PITCH", "ERROR_COSINE", "ERROR_YAW", "ERROR_PITCH", "ERROR_LINEAR"]
        ray_key = "EFRC"
        ray_origin = "CYCLOPS"
        pointing_region = ((augmented_trial.index >= metadata.pointing_start[0]) & (augmented_trial.index < metadata.pointing_end[0]))
        pointing_frame = augmented_trial.loc[pointing_region]
        if pointing_frame.shape[0] < 0 or not metadata.is_pointing:
            # skip, as no HFRC, as no pointing
            return (augmented_trial, [])
        
        ray_direction = f"{metadata.hand}_INDEX_TIP"
        features = [augmented_trial]
        errors = []
        
        if f"{ray_key} {ray_labels[0]}" not in augmented_trial or force_augmentation:
            ray_accuracy = np.zeros((augmented_trial.shape[0], len(ray_labels)))
            ray_accuracy.fill(np.nan)
            cast_ray = np.zeros((pointing_frame.shape[0], len(ray_labels)))
            ray_accuracy_computed = get_ray_accuracy(cast_ray, errors, pointing_frame, metadata, ray_origin, ray_direction, ray_key)
            ray_accuracy[pointing_region, :] = cast_ray
            features.append(pd.DataFrame(ray_accuracy, index=augmented_trial.index.copy(), columns=[f"{ray_key} {a}" for a in ray_labels]))
            if f"{ray_key} {ray_labels[0]}" in augmented_trial:
                augmented_trial.drop([f"{ray_key} {a}" for a in ray_labels], axis=1, inplace=True)
        
        return (pd.concat(features, axis=1), errors)

    def ifrc(augmented_trial, mirror, metadata, force_augmentation, study_level_aggregation):
        ray_labels = ["X", "Y", "Z", "YAW", "PITCH", "ERROR_COSINE", "ERROR_YAW", "ERROR_PITCH", "ERROR_LINEAR"]
        ray_key = "IFRC"
        pointing_region = ((augmented_trial.index >= metadata.pointing_start[0]) & (augmented_trial.index < metadata.pointing_end[0]))
        pointing_frame = augmented_trial.loc[pointing_region]
        if pointing_frame.shape[0] < 0 or not metadata.is_pointing:
            # skip, as no HFRC, as no pointing
            return (augmented_trial, [])
        
        ray_origin = f"{metadata.hand}_INDEX_BASE"
        ray_direction = f"{metadata.hand}_INDEX_TIP"
        features = [augmented_trial]
        errors = []
        
        if f"{ray_key} {ray_labels[0]}" not in augmented_trial or force_augmentation:
            ray_accuracy_computed = ray_accuracy = np.zeros((augmented_trial.shape[0], len(ray_labels)))
            ray_accuracy.fill(np.nan)
            cast_ray = np.zeros((pointing_frame.shape[0], len(ray_labels)))
            get_ray_accuracy(cast_ray, errors, pointing_frame, metadata, ray_origin, ray_direction, ray_key)
            ray_accuracy[pointing_region, :] = cast_ray
            features.append(pd.DataFrame(ray_accuracy, index=augmented_trial.index.copy(), columns=[f"{ray_key} {a}" for a in ray_labels]))
            if f"{ray_key} {ray_labels[0]}" in augmented_trial:
                augmented_trial.drop([f"{ray_key} {a}" for a in ray_labels], axis=1, inplace=True)
        
        return (pd.concat(features, axis=1), errors)

    def frc(augmented_trial, mirror, metadata, force_augmentation, study_level_aggregation):
        ray_labels = ["X", "Y", "Z", "YAW", "PITCH", "ERROR_COSINE", "ERROR_YAW", "ERROR_PITCH", "ERROR_LINEAR"]
        ray_key = "FRC"
        pointing_region = ((augmented_trial.index >= metadata.pointing_start[0]) & (augmented_trial.index < metadata.pointing_end[0]))
        pointing_frame = augmented_trial.loc[pointing_region]
        if pointing_frame.shape[0] < 0 or not metadata.is_pointing:
            # skip, as no HFRC, as no pointing
            return (augmented_trial, [])
        
        ray_origin = f"{metadata.hand}_ELBOW"
        ray_direction = f"{metadata.hand}_HAND"
        features = [augmented_trial]
        errors = []
        
        if f"{ray_key} {ray_labels[0]}" not in augmented_trial or force_augmentation:
            ray_accuracy = np.zeros((augmented_trial.shape[0], len(ray_labels)))
            ray_accuracy.fill(np.nan)
            cast_ray = np.zeros((pointing_frame.shape[0], len(ray_labels)))
            ray_accuracy_computed = get_ray_accuracy(cast_ray, errors, pointing_frame, metadata, ray_origin, ray_direction, ray_key)
            ray_accuracy[pointing_region, :] = cast_ray
            features.append(pd.DataFrame(ray_accuracy, index=augmented_trial.index.copy(), columns=[f"{ray_key} {a}" for a in ray_labels]))
            if f"{ray_key} {ray_labels[0]}" in augmented_trial:
                augmented_trial.drop([f"{ray_key} {a}" for a in ray_labels], axis=1, inplace=True)
        
        return (pd.concat(features, axis=1), errors)

    def optimal_torso_ray(augmented_trial, mirror, metadata, force_augmentation, study_level_aggregation):
        ray_labels = ["X", "Y", "Z", "YAW", "PITCH"]
        ray_key = "OPTIMAL_TORSO"
        ray_direction = "SUBTARGET"
        features = [augmented_trial]
        errors = []
        
        if metadata.is_pointing and f"{ray_key} {ray_labels[0]}" not in augmented_trial or force_augmentation:
            # get pointing region
            pointing_region = ((augmented_trial.index >= metadata.pointing_start[0]) & (augmented_trial.index < metadata.pointing_end[0]))
            pointing_frame = augmented_trial.loc[pointing_region]
            
            # get ray
            ray = np.zeros((augmented_trial.shape[0], len(ray_labels)))
            ray.fill(np.nan)
            cast_ray = np.zeros((pointing_frame.shape[0], len(ray_labels)))
            ray_accuracy_computed = get_unit_vector(cast_ray, pointing_frame, None, ray_direction)

            ray[pointing_region, :] = cast_ray
            features.append(pd.DataFrame(ray, index=augmented_trial.index.copy(), columns=[f"{ray_key} {a}" for a in ray_labels]))
            if f"{ray_key} {ray_labels[0]}" in augmented_trial:
                augmented_trial.drop([f"{ray_key} {a}" for a in ray_labels], axis=1, inplace=True)
        
        return (pd.concat(features, axis=1), errors)
    
    def optimal_head_ray(augmented_trial, mirror, metadata, force_augmentation, study_level_aggregation):
        ray_labels = ["X", "Y", "Z", "YAW", "PITCH"]
        ray_key = "OPTIMAL_HEAD"
        ray_origin = "HEAD"
        ray_direction = "SUBTARGET"
        features = [augmented_trial]
        errors = []
        
        if metadata.is_pointing and f"{ray_key} {ray_labels[0]}" not in augmented_trial or force_augmentation:
            # get pointing region
            pointing_region = ((augmented_trial.index >= metadata.pointing_start[0]) & (augmented_trial.index < metadata.pointing_end[0]))
            pointing_frame = augmented_trial.loc[pointing_region]
            
            # get ray
            ray = np.zeros((augmented_trial.shape[0], len(ray_labels)))
            ray.fill(np.nan)
            cast_ray = np.zeros((pointing_frame.shape[0], len(ray_labels)))
            ray_accuracy_computed = get_unit_vector(cast_ray, pointing_frame, ray_origin, ray_direction)
            ray[pointing_region, :] = cast_ray
            features.append(pd.DataFrame(ray, index=augmented_trial.index.copy(), columns=[f"{ray_key} {a}" for a in ray_labels]))
            if f"{ray_key} {ray_labels[0]}" in augmented_trial:
                augmented_trial.drop([f"{ray_key} {a}" for a in ray_labels], axis=1, inplace=True)
        
        return (pd.concat(features, axis=1), errors)
    
    def optimal_hand_ray(augmented_trial, mirror, metadata, force_augmentation, study_level_aggregation):
        ray_labels = ["X", "Y", "Z", "YAW", "PITCH"]
        ray_key = "OPTIMAL_HAND"
        pointing_region = ((augmented_trial.index >= metadata.pointing_start[0]) & (augmented_trial.index < metadata.pointing_end[0]))
        pointing_frame = augmented_trial.loc[pointing_region]
        if pointing_frame.shape[0] < 0:
            # skip, as no HFRC, as no pointing
            return (augmented_trial, [])
        ray_origin = f"{metadata.hand}_HAND"
        ray_direction = "SUBTARGET"
        features = [augmented_trial]
        errors = []
        
        if metadata.is_pointing and f"{ray_key} {ray_labels[0]}" not in augmented_trial or force_augmentation:            
            # get ray
            ray = np.zeros((augmented_trial.shape[0], len(ray_labels)))
            ray.fill(np.nan)
            cast_ray = np.zeros((pointing_frame.shape[0], len(ray_labels)))
            ray_accuracy_computed = get_unit_vector(cast_ray, pointing_frame, ray_origin, ray_direction)
            ray[pointing_region, :] = cast_ray
            features.append(pd.DataFrame(ray, index=augmented_trial.index.copy(), columns=[f"{ray_key} {a}" for a in ray_labels]))
            if f"{ray_key} {ray_labels[0]}" in augmented_trial:
                augmented_trial.drop([f"{ray_key} {a}" for a in ray_labels], axis=1, inplace=True)
        
        return (pd.concat(features, axis=1), errors)
    
    def optimal_finger_ray(augmented_trial, mirror, metadata, force_augmentation, study_level_aggregation):
        ray_labels = ["X", "Y", "Z", "YAW", "PITCH"]
        ray_key = "OPTIMAL_FINGER"
        pointing_region = ((augmented_trial.index >= metadata.pointing_start[0]) & (augmented_trial.index < metadata.pointing_end[0]))
        pointing_frame = augmented_trial.loc[pointing_region]
        if pointing_frame.shape[0] < 0 or not metadata.is_pointing:
            # skip, as no HFRC, as no pointing
            return (augmented_trial, [])
        ray_origin = f"{metadata.hand}_INDEX_TIP"
        ray_direction = "SUBTARGET"
        features = [augmented_trial]
        errors = []
        
        if f"{ray_key} {ray_labels[0]}" not in augmented_trial or force_augmentation:
            # get ray
            ray = np.zeros((augmented_trial.shape[0], len(ray_labels)))
            ray.fill(np.nan)
            cast_ray = np.zeros((pointing_frame.shape[0], len(ray_labels)))
            ray_accuracy_computed = get_unit_vector(cast_ray, pointing_frame, ray_origin, ray_direction)
            ray[pointing_region, :] = cast_ray
            features.append(pd.DataFrame(ray, index=augmented_trial.index.copy(), columns=[f"{ray_key} {a}" for a in ray_labels]))
            if f"{ray_key} {ray_labels[0]}" in augmented_trial:
                augmented_trial.drop([f"{ray_key} {a}" for a in ray_labels], axis=1, inplace=True)
        
        return (pd.concat(features, axis=1), errors)

    def best_ray(augmented_trial, mirror, metadata, force_augmentation, study_level_aggregation):
        # TODO:
        #   - For each cast ray, determine which is best
        #       - Split by origin (head or arm)
        #       - Get overall best
        return (augmented_trial, [])
    
    # 
    def normalise_angles(augmented_trial, mirror, metadata, force_augmentation, study_level_aggregation):
        features = [augmented_trial]
        for angle_label in augmented_trial.columns.tolist():
            if angle_label.endswith(("YAW", "PITCH")) and not angle_label.startswith("RAW"):
                angle = augmented_trial.loc[:, angle_label].to_numpy()
                normalised_angle = (angle + 180.) / 360.
                # augmented_trial[angle_label] = normalised_angle
                features.append(pd.DataFrame(normalised_angle, index=augmented_trial.index.copy(), columns=[f"{angle_label}_NORMALISED"]))
                # unnormalised_angles = (normalised_angle[:] > 1) | (normalised_angle[:] < 0)
                # if (np.any(unnormalised_angles)):
                #     print(f"Failed to normalise '{angle_label}': {angle[unnormalised_angles]}")
        
        if len(features) > 1:
            return (pd.concat(features, axis=1), [])
        
        return (augmented_trial, [])

    def remove_unused(augmented_trial, mirror, metadata, force_augmentation, study_level_aggregation):
        axis_labels = ["X", "Y", "Z"]
        cols_to_drop = []

        # Old Cyclops (unused in actual gesture analysis...)
        cols_to_drop.extend([f"CYCLOPS_{axis}" for axis in axis_labels])
        cols_to_drop.extend([f"CYCLOPS_{axis}_VEC" for axis in axis_labels])
        cols_to_drop.extend([c for c in augmented_trial.columns if c.startswith("LEFT_CYCLOPS")])
        cols_to_drop.extend([c for c in augmented_trial.columns if c.startswith("RIGHT_CYCLOPS")])

        # Tobii Markers
        cols_to_drop.extend([c for c in augmented_trial.columns if c.startswith("Tobii3-Set")])

        # Theia joint matricies
        cols_to_drop.extend([
            f"{landmark} {idx}" for idx in [*axis_labels, *range(16)] for landmark in [
                "r_hand",
                "r_larm",
                "r_uarm",
                "l_hand",
                "l_larm",
                "l_uarm",
                "torso",
                "head",
                "r_toes",
                "r_foot",
                "r_shank",
                "r_thigh",
                "l_toes",
                "l_foot",
                "l_shank",
                "l_thigh",
                "pelvis",
                "worldbody",
                "l_clavicle",
                "r_clavicle",
                "pelvis_shifted",
                "scalp",
                "chin"
            ]
        ])

        # Finger Markers
        cols_to_drop.extend(
            [landmark for landmark in augmented_trial.columns if landmark.startswith(("LH_L", "RH_R"))]
        )

        # Raw target positions
        cols_to_drop.extend([c for c in augmented_trial.columns if c.startswith("RAW")])
        cols_to_drop.extend(["ACTIVE_LED X", "ACTIVE_LED Y", "ACTIVE_LED Z"])

        # Raw Target markers
        cols_to_drop.extend([
            c for c in augmented_trial.columns if c.startswith((
                "TLM_",
                "MLM_",
                "BLM_",
                "TL_",
                "ML_",
                "BL_",
                "TC_",
                "MC_",
                "BC_",
                "TR_",
                "MR_",
                "BR_",
                "TRM_",
                "MRM_",
                "BRM_",
                "BOTTOM_RIGHTMOST_TARGET_REFINED",
                "MID_CENTRE_TARGET_REFINED"
            )) and c.endswith((" X", " Y", " Z", "X.1", "Y.1", "Z.1"))
        ])
        cols_to_drop.extend(augmented_trial.columns[augmented_trial.columns.str.match('Unnamed')])
        augmented_trial.drop([c for c in cols_to_drop if c in augmented_trial], axis=1, inplace=True)
        return (augmented_trial, [])
    
    def target_augmentation(augmented_trial, mirror, metadata, force_augmentation, study_level_aggregation):#
        length = 190
        led_separation = 85
        def rotate_about_point(c_x, c_y, c_z, origin, yaw, pitch, roll):
            yaw_rad = np.deg2rad(yaw)
            pitch_rad = np.deg2rad(pitch)
            roll_rad = np.deg2rad(roll)
            rot_arr = np.array([
                [ (np.cos(yaw_rad) * np.cos(pitch_rad)), (np.cos(yaw_rad) * np.sin(pitch_rad) * np.sin(roll_rad)) - (np.sin(yaw_rad) * np.cos(roll_rad)), (np.cos(yaw_rad) * np.sin(pitch_rad) * np.cos(roll_rad)) + (np.sin(yaw_rad) * np.sin(roll_rad)) ],
                [ (np.sin(yaw_rad) * np.cos(pitch_rad)), (np.sin(yaw_rad) * np.sin(pitch_rad) * np.sin(roll_rad)) + (np.cos(yaw_rad) * np.cos(roll_rad)), (np.sin(yaw_rad) * np.sin(pitch_rad) * np.cos(roll_rad)) - (np.cos(yaw_rad) * np.sin(roll_rad)) ],
                [ -np.sin(pitch_rad), np.cos(pitch_rad) * np.sin(roll_rad), np.cos(pitch_rad) * np.cos(roll_rad) ]
            ])
            rotated = np.dot(rot_arr, np.array([c_x, c_y, c_z]))
            corner = origin + rotated
            return np.copy(corner)
        
        def get_corners(corners, x, y, z, roll, pitch, yaw):
            origin = np.array([x, y, z])
            
            top_left = rotate_about_point(0, length/2, length/2, origin, yaw, pitch, roll)
            top_right = rotate_about_point(0, -length/2, length/2, origin, yaw, pitch, roll)
            bottom_left = rotate_about_point(0, length/2, -length/2, origin, yaw, pitch, roll)
            bottom_right = rotate_about_point(0, -length/2, -length/2, origin, yaw, pitch, roll)
            corners[:, 0:3] = top_left
            corners[:, 3:6] = top_right
            corners[:, 6:9] = bottom_left
            corners[:, 9:12] = bottom_right

        def get_subtarget(subtarget, id, x, y, z, roll, pitch, yaw):
            origin = np.array([x, y, z])
            sub_col = (id % 3)
            sub_row = (id // 3)
            subtarget[:] = rotate_about_point(0, (1-sub_col) * -led_separation, (1-sub_row) * led_separation, origin, yaw, pitch, roll)

        participant_path = [join(data_dir, d) for d in listdir(data_dir) if isdir(join(data_dir, d)) and metadata.participant in d]
        if len(participant_path) < 1:
            err = f"Unable to locate trial recording for: {metadata.participant} - {metadata.targets_fname}"
            # console.print(f"[red]{err}[/red]")
            return (augmented_trial, [err])
        if len(participant_path) > 1:
            err = f"Multiple participant directories found for: {metadata.participant} - {metadata.targets_fname}"
            # console.print(f"[red]{err}[/red]")
            return (augmented_trial, [err])
        trial_targets_path = join(
            participant_path[0], 
            f"{metadata.targets_fname}"
        ) if study_level_aggregation else join(
            participant_path[0], 
            TRIAL_RECORDINGS_DIR, 
            f"{metadata.targets_fname}"
        )
        if not isfile(trial_targets_path):
            err = f"Trial targets not found: {metadata.participant} - {trial_targets_path}"
            # console.print(f"[red]{err}[/red]")
            return (augmented_trial, [err])

        trial_targets_json = None
        with open(trial_targets_path, 'r') as trial_targets_file:
            trial_targets_json = json.load(trial_targets_file)

        if trial_targets_json is None:
            err = f"Unable to load trial targets {metadata.participant} - {metadata.targets_fname}"
            # console.print(f"[red]{err}[/red]")
            return (augmented_trial, [err])
        
        if "ACTIVE" in trial_targets_json and (trial_targets_json["ACTIVE"] != metadata.active_target_str and trial_targets_json["ACTIVE"] != "99999"):
            # err = f"Trial metadata does not match target data ({trial_targets_json['ACTIVE']} != {metadata.active_target_str}): {metadata.participant} - {metadata.targets_fname}"
            # console.print(f"[red]{err}[/red]")
            metadata.active_target_str = trial_targets_json["ACTIVE"] # e.g. (13)[0]
            metadata.target[0] = int(metadata.active_target_str[1])
            metadata.target[1] = int(metadata.active_target_str[2])
            metadata.target[2] = f"{TARGET_NAMES[metadata.target[0]][0]} - {TARGET_NAMES[metadata.target[1]][1]}"
            st = int(metadata.active_target_str[-2])
            metadata.sub_target = [
                st % 3,
                st // 3,
                st
            ]
            metadata.trial_annotations["Target"] = f"{metadata.target[0]}{metadata.target[1]}{metadata.sub_target[0]}{metadata.sub_target[1]}{metadata.sub_target[2]}"
        active_target = (metadata.target[0], metadata.target[1])

            # return (augmented_trial, [err])
        
        target_dfs = [augmented_trial]
        for row in range(3):
            for col in range(5):
                target_key = f"({row}{col})"
                field_prefix = f"RAW_TARGET_{row}{col}"
                target = trial_targets_json[target_key]
                overrides = {}
                if "OVERRIDES" in target:
                    overrides = dict(target["OVERRIDES"])
                fields = ["X", "Y", "Z", "ROLL", "PITCH", "YAW"]
                vals = np.zeros((augmented_trial.shape[0], 6))
                # skip = True
                for i, field in enumerate(fields):
                    augmented_field_name = f"{field_prefix}_CENTRE {field}"
                    if augmented_field_name not in augmented_trial or force_augmentation:
                        val = overrides[field][0] if field in overrides else target[field]

                        # Not strictly necessary, but would rather have yaw be continuous regarding the angle about the user.
                        if field == "YAW" and val < 0: 
                            val = 360+val
                        vals[:, i] = val
                        # skip = False
                        if augmented_field_name in augmented_trial:
                            augmented_trial.drop(augmented_field_name, axis=1, inplace=True)

                # if not skip:
                target_df = pd.DataFrame(vals, index=augmented_trial.index.copy(), columns = [f"{field_prefix}_CENTRE {field}" for field in fields])
                target_dfs.append(target_df) 
                target_centre = target_df.loc[0, [f"{field_prefix}_CENTRE {f}" for f in fields]].tolist()
                corners = np.zeros((target_df.shape[0], 12))
                get_corners(corners, *target_centre)
                corner_cols = [f"{field_prefix}_{c} {f}" for c in ["TOP_LEFT", "TOP_RIGHT", "BOTTOM_LEFT", "BOTTOM_RIGHT"] for f in AXIS_LABELS]
                target_dfs.append(pd.DataFrame(corners, index = augmented_trial.index.copy(), columns = corner_cols))
                if corner_cols[0] in augmented_trial:
                    augmented_trial.drop(corner_cols, axis=1, inplace=True)

                if active_target == (row, col):
                    subtarget = np.zeros((augmented_trial.shape[0], 3))
                    get_subtarget(subtarget, metadata.sub_target[-1], *target_centre)
                    target_dfs.append(pd.DataFrame(subtarget, index = augmented_trial.index.copy(), columns = [f"ACTIVE_LED {a}" for a in AXIS_LABELS]))
                    if f"ACTIVE_LED X" in augmented_trial:
                        augmented_trial.drop([f"ACTIVE_LED {a}" for a in AXIS_LABELS], axis=1, inplace=True)

        return (pd.concat(target_dfs, axis=1), [])


## Program Start
parser = ArgumentParser(description="Extract features needed for ML training from the processed trial data")
parser.add_argument("-d", "--dir", type=Path, nargs="?", default=None)
parser.add_argument("-m", "--meta", type=Path, nargs="?", default=None)
parser.add_argument("-f", "--force", type=str, nargs="*", default=None)
parser.add_argument("-o", "--output", type=Path, nargs="?", default=None)
parser.add_argument("-s", "--aggregation", action='store_const', const=True, default=False)

args = parser.parse_args()
force_augmentation = args.force
# if force_augmentation is not None and len(force_augmentation) < 1:
#     force_augmentation = True
dir_provided = args.dir is not None
meta_provided = args.meta is not None

study_level_aggregation = args.aggregation

data_dir = args.dir

if args.output is not None:
    if isdir(args.output):
        output_dir = args.output
    else:
        print(f"Provided output dir ({args.output}) is not valid. Defaulting to data dir: {data_dir}")

if output_dir is None:
    output_dir = join(data_dir, AUGMENTED_TRIAL_DIR)

if isdir(data_dir):
    if args.aggregation and TRIAL_RECORDINGS_DIR != data_dir.stem:
        data_dir = join(data_dir, TRIAL_RECORDINGS_DIR)

augmented_dir = join(output_dir, AUGMENTED_TRIAL_DIR)

if not isdir(augmented_dir):
    try:
        makedirs(augmented_dir)
    except Exception as ex:
        console.print_exception()
# dir_valid = False
# dir_contains_participants = False
# while not dir_contains_participants:
#     while not dir_valid:
#         if not dir_provided:
#             args.dir = console.input(f"Please provide a directory, either a root path, or relative to this location ({getcwd()}).\n > ")
#             dir_provided = True

#         if not isdir(args.dir):
#             print(f"Provided directory '{args.dir}' is not a valid directory")
#             dir_provided = False
#         else:
#             dir_valid = True

#     data_dir = args.dir
    
#     if args.output is not None:
#         if isdir(args.output):
#             output_dir = args.output
#         else:
#             print(f"Provided output dir ({args.output}) is not valid. Defaulting to data dir: {data_dir}")
    
#     if output_dir is None:
#         output_dir = join(data_dir, AUGMENTED_TRIAL_DIR)


#     participants = [d for d in listdir(data_dir) if isdir(join(data_dir, d)) and participant_regex.search(d)]

#     if len(participants) < 1:
#         print(f"Unable to locate participants in the provided directory: {data_dir}")
#         dir_valid = False
#     else: 
#         print(f"Participants identified in provided directory: {data_dir}")
#         p_table = Table("Participants")
#         for p in participants:
#             p_table.add_row(p)
#         console.print(p_table)
#         dir_contains_participants = True
## Copilot code to parallelise processing the data
# Function to process a single row
def process_row(row, augmenter, queue):
    try:
        processed_trials = augmenter.augment(TrialMetadata(row))
        for _, (trial_key, trial_annotations, errors) in processed_trials.items():
            queue.put((trial_key, trial_annotations, f"Completed trial for participant {row['PARTICIPANT']} with index {row['TRIAL_IDX']}", errors))
    except Exception as e:
        queue.put((None, None, f"Error processing trial for participant {row['PARTICIPANT']} with index {row['TRIAL_IDX']}", ["\n".join(traceback.format_exception(e))]))

if __name__ == "__main__":
    meta_valid = False
    while not meta_valid:
        if not meta_provided:
            args.meta = console.input(f"Please provide the path to the metadata file, either a root path, or relative to this location ({getcwd()}).\n > ")
            meta_provided = True

        if isfile(args.meta):
            metadata_path = args.meta
        else:
            rel_meta = join(data_dir, args.meta)
            if isfile(rel_meta):
                metadata_path = rel_meta

        if metadata_path is None:
            print(f"Provided metadata file '{args.meta}' is not a valid file")
            meta_provided = False
        else:
            meta_valid = True

    ## Run augmentation
    meta_df = pd.read_csv(metadata_path, skipinitialspace=True, usecols=TrialMetadata.METADATA_COLS)
    augmenter = TrialAugmenter(data_dir, output_dir, force_augmentation=force_augmentation, study_level_aggregation=study_level_aggregation)

    ## Test solo
    # test_row = TrialMetadata(meta_df.loc[0,:])
    # augmenter.augment(test_row)
    # print(test_row.participant, test_row.augmented_fname)
    # exit()


    # Initialize the queue
    completion_queue = Queue()

    selecting_participants = True
    possible_participants = meta_df["PARTICIPANT"].unique().tolist()
    console.print(generate_participant_table([(p, False) for p in possible_participants]))
    chosen_participants = set()
    while selecting_participants:
        participant_input = input("Please select the participants that you wish to process, or confirm if you're happy with the present ones.\n > ")
        participant_input = participant_input.split()
        if len(participant_input) < 1:
            print("No new participants were provided.")
        else:
            unfound = []
            for participant in participant_input:
                if confirm_regex.search(participant) is not None:
                    selecting_participants = False
                elif all_regex.search(participant) is not None:
                    chosen_participants = { p for p in possible_participants }
                else:
                    if range_regex.search(participant):
                        p_range = [int(s) for s in participant.split("-")]
                        if (0 <= p_range[0] < len(possible_participants) and 0 <= p_range[1] < len(possible_participants) and p_range[0] < p_range[1]):
                            for p_idx in range(p_range[0], p_range[1]+1):
                                if possible_participants[p_idx] in chosen_participants:
                                    chosen_participants.remove(possible_participants[p_idx])
                                else:
                                    chosen_participants.add(possible_participants[p_idx])
                        else:
                            print(f"Unable to process input '{participant}', as range invalid.")
                    else:
                        found_idx = False
                        if int_regex.search(participant) is not None:
                            p_idx = int(participant)
                            if p_idx < len(possible_participants):
                                if possible_participants[p_idx] in chosen_participants:
                                    chosen_participants.remove(possible_participants[p_idx])
                                else:
                                    chosen_participants.add(possible_participants[p_idx])
                                found_idx = True
                        if not found_idx:
                            pid_regex = re.compile(participant)
                            matched = [p for p in possible_participants if pid_regex.search(p) is not None]
                            if len(matched) < 1:
                                unfound.append(participant)
                            if len(matched) > 1:
                                print(f"Multiple participants matched {matched} for given string: '{participant}'")
                            for p in matched:
                                if p in chosen_participants:
                                    chosen_participants.remove(p)
                                else:
                                    chosen_participants.add(p)
            participants_table = generate_participant_table([(p, p in chosen_participants) for p in possible_participants])
            console.print(participants_table)
            if len(unfound) > 0:
                print(f"Unable to match participants from given inputs: {unfound}")
                if not selecting_participants:
                    print("Please reconfirm if you're happy to use the selected participants.")
            if not selecting_participants:
                print(f"Using the provided participants: {chosen_participants}")
            
    # process participants
    if len(chosen_participants) < 1:
        print("No participants selected.")
        exit()

    if len(chosen_participants) != len(possible_participants):
        full_data_count = meta_df.shape[0]
        meta_df = meta_df.loc[meta_df["PARTICIPANT"].isin(chosen_participants)]
        # meta_df = meta_df.loc[(meta_df["TRIAL_IDX"] < 5)] # Useful for testing
        print(f"Trimmed data frame by selected participants ({full_data_count} -> {meta_df.shape[0]})")
    # Process the DataFrame in parallel using 16 threads
    with ThreadPoolExecutor(max_workers=16) as executor:
        futures = [
            executor.submit(process_row, row, augmenter, completion_queue)
            for _, row in meta_df.iterrows()
        ]

        dataset_annotations = {}
        if isfile(join(output_dir, "Annotations.json")):
            with open(join(output_dir, "Annotations.json"), 'r') as dataset_annotations_file:
                dataset_annotations = json.load(dataset_annotations_file)

        # Monitor completion
        idx = 0
        with Progress() as p_bar:
            c_task = p_bar.add_task(f"Augmenting dataset: ", total=meta_df.shape[0]*2) # *2 due to mirroring the data
            for future in as_completed(futures):
                while not completion_queue.empty():
                    trial_key, trial_annotations, message, errors = completion_queue.get()
                    if trial_key is None or (errors is not None and len(errors) > 0):
                        console.print(f"[red]{message}[/red]\n{errors}")
                    if trial_key is not None:
                        dataset_annotations[trial_key] = trial_annotations
                    idx += 1
                    if idx % 135 == 0:
                        with open(join(output_dir, "Annotations.json"), 'w') as dataset_annotations_file:
                            json.dump(dataset_annotations, dataset_annotations_file)
                    p_bar.update(c_task, advance=1)
        with open(join(output_dir, "Annotations.json"), 'w') as dataset_annotations_file:
            json.dump(dataset_annotations, dataset_annotations_file)