# TODO (Not necessarily in this file, or ideally can do column by column):
# - Targets
#   - Add target positions for each frame (add active target to file name)
#   - Remove old target columns (raw markers)
# - Features
#   - Translate joint coordinates to place torso as 0,0,0 
#        - Normalise relative joint positions by the length of the forearm (e.g. average the forearm length and divide all coords by it. Which arm?).
#   - Calculate Joint Angles for all frames (all joints?)
#   - Calculate Joint Distances for all frames (all joints?)
#   - Calculate Joint Alignments (Plane orientation) for all frames (all joints?)
#   - Calculate the torso vector (normal of plane defined by shoulders and pelvis landmarks) for all frames
#   - Calculate each ray (HFRC, EFRC-C, FRC, IFRC, all normalised by the torso vector) when pointing (NULL if non-pointing), for the pointing hand.
# - Segmentation / Labelling / Predictions
#   - Calculate vector pointing to target for each ray origin, the torso, and the head?
#   - Classes
#       - Label frames with pointing phase (NULL if not pointing)
#       - Label pointing hand for frames where pointing occurs (NULL if not pointing)
#       - Label frames with the pointing poses/behaviours (NULL if not pointing)
#       - Should behaviour / pose / hand labels be assigned to frames for the whole gesture, or just for the hold-phase?
#       - Label frames with the best ray (for each origin: arm, head) in the hold-phase (NULL otherwise)
#       - Label frames with the best ray (overall) in the hold-phase (NULL otherwise)
# - Data Validation and Tidying-up...
#   - What to do with NaNs... Don't want system to learn NaN means pointing (due to poor labelling of non-pointing hand...)
#       - Might need to finish-up labelling non-pointing hands?
#   - Retry some clustering, as some behaviour traits are hard to classify (un-occluded pointing)?

# Logic TODO:
# - Only update missing columns / files (unless explicitly forced)
# - Try to process multiple participants / trials simultaneously
# - Track progress, to allow an auto-resume in the event of a crash for a given participant / batch
# - Need the main thread to report progress and allow stopping, shift processing to threads which can push to queue to track completion.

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
#       - We can get the behaviours/traits and either the Pointing frames or the Start - End frames:
#           - GESTURE_ORIENTATION_CLASS, ARM_POSE_CLASS, FINGER_INCORPORATION_CLASS
#       - We can get the condition metadata to add as the file_name (should already be in the file name):
#           - PARTICIPANT, ACC_REQ, FOCUS_REQ, TRIAL_IDX
#           - and target info: TARGET_ROW_NAME, TARGET_COL_NAME, TARGET_NAME, SUB_TARGET_ROW, SUB_TARGET_COL (currently only encoded in external files...)
#       - We should also label the pointing hand (and it's dominance) in each frame (could include in filename instead?):
#           - HAND

## Imports
# Input
from argparse import ArgumentParser
from pathlib import Path
from os.path import isfile, isdir, join
from os import listdir, environ, getcwd, makedirs
import re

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
data_dir = None
metadata_path = None
TRIAL_RECORDINGS_DIR = "AGGREGATED"
AUGMENTED_TRIAL_DIR = "AUGMENTED"
NULL = "NULL"

console = Console()
parser = ArgumentParser(description="Aggregate Data From QTM, Theia, and Target Controller")
parser.add_argument("-d", "--dir", type=Path, nargs="?", default=None)
parser.add_argument("-m", "--meta", type=Path, nargs="?", default=None)
parser.add_argument("-f", "--force", action='store_const', const=True, default=False)


## Logic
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
        self.pointing_start = [gesture_delay, gesture_delay + gesture_start]
        self.pointing_end = [gesture_delay + gesture_duration - gesture_end, gesture_delay + gesture_duration]
        self.pointing_hold = [self.pointing_start[1], self.pointing_end[0]]
        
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

class TrialAugmenter():
    def get_participant_dir(self, trial_metadata):
        participant_path = [join(self.data_dir, d) for d in listdir(self.data_dir) if isdir(join(self.data_dir, d)) and trial_metadata.participant in d]
        if len(participant_path) < 1:
            console.print(f"[red]Unable to locate trial recording for: {trial_metadata.participant} - {trial_metadata.recording_fname}[/red]")
            return None
        if len(participant_path) > 1:
            console.print(f"[red]Multiple participant directories found for: {trial_metadata.participant} - {trial_metadata.recording_fname}[/red]")
            return None
        return participant_path[0]

    def get_recording(self, trial_metadata):
        participant_path = self.get_participant_dir(trial_metadata)
        if participant_path is None:
            return None
        trial_recording_path = join(
            participant_path, 
            TRIAL_RECORDINGS_DIR, 
            f"{trial_metadata.recording_fname}"
        )
        if not isfile(trial_recording_path):
            console.print(f"[red]Trial recording not found: {trial_metadata.participant} - {trial_metadata.recording_fname}[/red]")
            return None
        
        trial_recording = pd.read_csv(trial_recording_path, index_col=0)
        trial_recording = trial_recording.set_index(pd.Index(list(range(trial_recording.shape[0]))))

        return trial_recording
    
    def get_augmented_trial(self, trial_metadata):
        participant_path = self.get_participant_dir(trial_metadata)
        if participant_path is None:
            return None
        augmented_trial_path = join(
            participant_path, 
            AUGMENTED_TRIAL_DIR, 
            f"{trial_metadata.augmented_fname}"
        )
        if not isfile(augmented_trial_path):
            console.print(f"[orange]Augmented trial not found: {trial_metadata.participant} - {trial_metadata.augmented_fname}[/orange]")
            return None
        
        augmented_trial = pd.read_csv(augmented_trial_path, index_col=0)
        augmented_trial = augmented_trial.set_index(pd.Index(list(range(augmented_trial.shape[0]))))

        return augmented_trial
    
    def save_augmented_trial(self, augmented_trial, trial_metadata):
        participant_path = self.get_participant_dir(trial_metadata)
        if participant_path is None:
            return False
        augmented_trial_path = join(
            participant_path, 
            AUGMENTED_TRIAL_DIR
        )
        
        if not isdir(augmented_trial_path):
            try:
                makedirs(augmented_trial_path)
            except Exception as ex:
                console.print_exception(ex)
                return False

        augmented_trial_path = join(
            augmented_trial_path, 
            f"{trial_metadata.augmented_fname}"
        )
        augmented_trial.to_csv(augmented_trial_path, index=True)
        return True

    def augment(self, trial_metadata):
        trial = self.get_recording(trial_metadata)
        augmented_trial = self.get_augmented_trial(trial_metadata)
        if trial is None:
            return None
        if augmented_trial is None:
            augmented_trial = trial.copy(deep=True)
        errors = []
        # print(trial)
        for k, augmentation in self.augmentations.items():
            augmented_trial, err = augmentation(augmented_trial, trial, trial_metadata, self.force_augmentation == True or k in self.force_augmentation)
            errors += err
        # print(trial)
        if augmented_trial is not None:
            saved = self.save_augmented_trial(augmented_trial, trial_metadata)
            if not saved:
                console.print(f"[red]Unable to successfully save augmented trial data: {trial_metadata.participant} - {trial_metadata.augmented_fname}")
        return augmented_trial # ?
    
    def __init__(self, data_dir, augmentation_keys = [], force_augmentation = []):
        self.data_dir = data_dir
        self.augmentations = {
            "TARGET": TrialAugmenter.target_augmentation,
            "JOINTS": TrialAugmenter.joint_features,
            "TRANSLATE": TrialAugmenter.torso_origin_positions,
            "BEHAVIOURS": TrialAugmenter.behaviour_labelling,
            "POINTING": TrialAugmenter.pointing_labelling,
            "HFRC": TrialAugmenter.hfrc,
            "EFRC-C": TrialAugmenter.efrc,
            "IFRC": TrialAugmenter.ifrc,
            "FRC": TrialAugmenter.frc,
            "TRC": TrialAugmenter.optimal_torso_ray,
            "HRC": TrialAugmenter.optimal_head_ray,
            "BEST_RAY": TrialAugmenter.best_ray,
            # "FIXATIONS": TrialAugmenter.fixations, # label each frame's fixation (if present) and the median position of the fixation with error to target (maybe label saccades?)
            "TIDY": TrialAugmenter.remove_unused,
        }
        self.force_augmentation = force_augmentation
        
        if len(augmentation_keys) > 0:
            for augmentation in self.augmentations:
                if augmentation not in augmentation_keys:
                    del self.augmentations[augmentation]

    def joint_features(augmented_trial, recording, metadata, force_augmentation):
        # TODO: 
        #   - Get Cyclops eye
        #   - Get body axes: Sagittal, Transverse, Frontal
        #   - Average Forearm Length
        #   - Distances (normalised by average forearm length) between pairwise joints
        #   - Angles between pairwise (about a third), e.g. elbow flexion
        #   - Angles between vectors (relative to Sagittal axis <=> torso normal), e.g. angle of forearm to spine, finger and head
        return (augmented_trial, [])

    def torso_origin_positions(augmented_trial, recording, metadata, force_augmentation):
        # TODO:
        #   - Joint positions (and targets?) translated to have torso as origin 
        #       - subtract torso position from all points
        #       - 'Rotate' each point about the torso
        #       - Divide each point by average forearm magnitude 
        #   Only necessary if passing raw points into models, as need to make sure model doesn't learn based on user positioning or size (can't avoid learning from proportions...)
        return (augmented_trial, [])

    def behaviour_labelling(augmented_trial, recording, metadata, force_augmentation):
        behaviour_df = pd.DataFrame(index=augmented_trial.index.copy())
        for behaviour_key, behaviour in [("GESTURE_ORIENTATION", metadata.orientation), ("ARM_POSE", metadata.pose), ("FINGER_INCORPORATION", metadata.finger), ("HAND", metadata.hand), ("IS_DOMINANT_HAND", metadata.is_dominant_hand)]:
            if behaviour_key not in augmented_trial or force_augmentation:
                behaviour_series = pd.Series(data=["NULL" for i in range(behaviour_df.shape[0])], index=behaviour_df.index.copy(), dtype=str)
                behaviour_series[((augmented_trial.index >= metadata.pointing_hold[0]) & (augmented_trial.index < metadata.pointing_hold[1]))] = behaviour
                behaviour_df[behaviour_key] = behaviour_series
        
        return (pd.concat([augmented_trial, behaviour_df], axis=1), [])

    def pointing_labelling(augmented_trial, recording, metadata, force_augmentation):
        pointing_phase_df = pd.DataFrame(index=augmented_trial.index.copy())
        pointing_phases = pd.Series(data=["NULL" for i in range(pointing_phase_df.shape[0])], index=pointing_phase_df.index.copy(), dtype=str)
        for phase_key, region in [("START_PHASE", metadata.pointing_start), ("HOLD_PHASE", metadata.pointing_hold), ("END_PHASE", metadata.pointing_end)]:
            pointing_phases[((augmented_trial.index >= region[0]) & (augmented_trial.index < region[1]))] = phase_key
            if phase_key == "HOLD_PHASE":
                if "IS_POINTING" not in augmented_trial or force_augmentation:
                    pointing_phase_df["IS_POINTING"] = ((augmented_trial.index >= region[0]) & (augmented_trial.index < region[1]))
        
        if "POINTING_PHASE" not in augmented_trial or force_augmentation:
            pointing_phase_df["POINTING_PHASE"] = pointing_phases
        return (pd.concat([augmented_trial, pointing_phase_df], axis=1), [])

    def hfrc(augmented_trial, recording, metadata, force_augmentation):
        # TODO:
        #   - For each pointing frame:
        #       - calculate HFRC ray relative to the Sagittal axis
        #       - get the error
        return (augmented_trial, [])

    def efrc(augmented_trial, recording, metadata, force_augmentation):
        # TODO:
        #   - For each pointing frame:
        #       - calculate EFRC-C ray relative to the Sagittal axis
        #       - get the error
        return (augmented_trial, [])

    def ifrc(augmented_trial, recording, metadata, force_augmentation):
        # TODO:
        #   - For each pointing frame:
        #       - calculate IFRC ray relative to the Sagittal axis
        #       - get the error
        return (augmented_trial, [])

    def frc(augmented_trial, recording, metadata, force_augmentation):
        # TODO:
        #   - For each pointing frame:
        #       - calculate FRC ray relative to the Sagittal axis
        #       - get the error
        return (augmented_trial, [])

    def optimal_torso_ray(augmented_trial, recording, metadata, force_augmentation):
        # TODO:
        #   - For each pointing frame:
        #       - calculate the ray from the torso that goes to the target
        return (augmented_trial, [])
    
    def optimal_head_ray(augmented_trial, recording, metadata, force_augmentation):
        # TODO:
        #   - For each pointing frame:
        #       - calculate the ray from the head that goes to the target
        return (augmented_trial, [])

    def best_ray(augmented_trial, recording, metadata, force_augmentation):
        # TODO:
        #   - For each cast ray, determine which is best
        #       - Split by origin (head or arm)
        #       - Get overall best
        return (augmented_trial, [])

    def remove_unused(augmented_trial, recording, metadata, force_augmentation):
        # TODO:
        #   - Identify any columns that we should drop
        #       - Old Target markers
        #       - Tobii markers
        #       - velocity?
        #       - ...
        return (augmented_trial, [])
    
    def target_augmentation(augmented_trial, recording, metadata, force_augmentation):#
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
        
        def get_corners(corners, x, y, z, yaw, pitch, roll):
            origin = np.array([x, y, z])
            
            top_left = rotate_about_point(0, length/2, length/2, origin, yaw, pitch, roll)
            top_right = rotate_about_point(0, -length/2, length/2, origin, yaw, pitch, roll)
            bottom_left = rotate_about_point(0, length/2, -length/2, origin, yaw, pitch, roll)
            bottom_right = rotate_about_point(0, -length/2, -length/2, origin, yaw, pitch, roll)
            corners[:, 0:3] = top_left
            corners[:, 3:6] = top_right
            corners[:, 6:9] = bottom_left
            corners[:, 9:12] = bottom_right
            # return (top_left, top_right, bottom_left, bottom_right)

        def get_subtarget(subtarget, id, x, y, z, yaw, pitch, roll):
            origin = np.array([x, y, z])
            sub_col = (id % 3)
            sub_row = (id // 3)
            subtarget[:] = rotate_about_point(0, (1-sub_col) * -led_separation, (1-sub_row) * led_separation, origin, yaw, pitch, roll)

        participant_path = [join(data_dir, d) for d in listdir(data_dir) if isdir(join(data_dir, d)) and metadata.participant in d]
        if len(participant_path) < 1:
            err = f"Unable to locate trial recording for: {metadata.participant} - {metadata.targets_fname}"
            console.print(f"[red]{err}[/red]")
            return (augmented_trial, [err])
        if len(participant_path) > 1:
            err = f"Multiple participant directories found for: {metadata.participant} - {metadata.targets_fname}"
            console.print(f"[red]{err}[/red]")
            return (augmented_trial, [err])
        trial_targets_path = join(
            participant_path[0], 
            TRIAL_RECORDINGS_DIR, 
            f"{metadata.targets_fname}"
        )
        if not isfile(trial_targets_path):
            err = f"Trial targets not found: {metadata.participant} - {metadata.targets_fname}"
            console.print(f"[red]{err}[/red]")
            return (augmented_trial, [err])

        trial_targets_json = None
        with open(trial_targets_path, 'r') as trial_targets_file:
            trial_targets_json = json.load(trial_targets_file)

        if trial_targets_json is None:
            err = f"Unable to load trial targets {metadata.participant} - {metadata.targets_fname}"
            console.print(f"[red]{err}[/red]")
            return (augmented_trial, [err])
        
        active_target = (metadata.target[0], metadata.target[1])
        if trial_targets_json["ACTIVE"] != metadata.active_target_str:
            err = f"Trial metadata does not match target data ({trial_targets_json['ACTIVE']} != {metadata.active_target_str}): {metadata.participant} - {metadata.targets_fname}"
            console.print(f"[red]{err}[/red]")
            return (augmented_trial, [err])
        
        target_df = pd.DataFrame(index=augmented_trial.index.copy())
        for row in range(3):
            for col in range(5):
                target_key = f"({row}{col})"
                field_prefix = f"TARGET_{row}{col}"
                target = trial_targets_json[target_key]
                overrides = {}
                if "OVERRIDES" in target:
                    overrides = dict(target["OVERRIDES"])
                fields = ["X", "Y", "Z", "ROLL", "PITCH", "YAW"]
                for field in fields:
                    augmented_field_name = f"{field_prefix}_CENTRE_{field}"
                    if augmented_field_name not in augmented_trial or force_augmentation:
                        vals = np.zeros(target_df.shape[0])
                        vals[:] = overrides[field][0] if field in overrides else target[field]
                        target_df[augmented_field_name] = vals[:]
                        if augmented_field_name in augmented_trial:
                            target_df.drop(augmented_field_name, axis=1, inplace=True)

                target_centre = target_df.loc[0, [f"{field_prefix}_CENTRE_{f}" for f in fields]].tolist()
                corners = np.zeros((target_df.shape[0], 12))
                get_corners(corners, *target_centre)
                target_df[[f"{field_prefix}_{c}_{f}" for f in fields for c in ["TOP_LEFT", "TOP_RIGHT", "BOTTOM_LEFT", "BOTTOM_RIGHT"]]] = corners

                if active_target == (row, col):
                    subtarget = np.zeros((target_df.shape[0], 3))
                    get_subtarget(subtarget, metadata.sub_target[-1], *target_centre)
                    target_df[[f"ACTIVE_LED_{a}" for a in ["X", "Y", "Z"]]] = subtarget
        # print(target_df)
        return (pd.concat([augmented_trial, target_df], axis=1), [])


## Program Start
args = parser.parse_args()
force_augmentation = args.force
dir_provided = args.dir is not None
meta_provided = args.meta is not None

dir_valid = False
dir_contains_participants = False
while not dir_contains_participants:
    while not dir_valid:
        if not dir_provided:
            args.dir = console.input(f"Please provide a directory, either a root path, or relative to this location ({getcwd()}).\n > ")
            dir_provided = True

        if not isdir(args.dir):
            print(f"Provided directory '{args.dir}' is not a valid directory")
            dir_provided = False
        else:
            dir_valid = True

    data_dir = args.dir

    participants = [d for d in listdir(data_dir) if isdir(join(data_dir, d)) and participant_regex.search(d)]

    if len(participants) < 1:
        print(f"Unable to locate participants in the provided directory: {data_dir}")
        dir_valid = False
    else: 
        print(f"Participants identified in provided directory: {data_dir}")
        p_table = Table("Participants")
        for p in participants:
            p_table.add_row(p)
        console.print(p_table)
        dir_contains_participants = True

meta_valid = False
while not meta_valid:
    if not meta_provided:
        args.meta = console.input(f"Please provide the path to the metadata file, either a root path, or relative to this location ({getcwd()}).\n > ")
        meta_provided = True

    if not isfile(args.meta):
        print(f"Provided metadata file '{args.meta}' is not a valid file")
        meta_provided = False
    else:
        meta_valid = True
        metadata_path = args.meta

# TODO:
# - Batch processing into chunks from metadata csv
#   - Will want a thread safe queue that threads can write to to report complete trials, main thread can the report progress and errors?
# - Finish writing augmentations
# - Verify labels with metadata json files (should be the same regions...)

meta_df = pd.read_csv(metadata_path, skipinitialspace=True, usecols=TrialMetadata.METADATA_COLS)
augmenter = TrialAugmenter(data_dir)
md_test = TrialMetadata(meta_df.loc[0,:])
console.print(md_test.metadata_table())
augmenter.augment(md_test)
