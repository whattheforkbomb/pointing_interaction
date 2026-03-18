# imports
import traceback
from os.path import isfile, join, dirname

## Functional
import datetime as dt
from argparse import ArgumentParser
from pathlib import Path
from os import listdir
import os
import re
from functools import reduce

## data
import pandas as pd
import numpy as np
import json

## Usability
from rich.table import Table
from rich.console import Console
from rich.progress import Progress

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
    
# consts
console = Console()
pointing = None
parser = ArgumentParser(description="Aggregate Data From QTM, Theia, and Target Controller")
parser.add_argument("-o", "--output", type=Path, nargs="?", default=None)
parser.add_argument("-s", "--src", type=Path, nargs="?", default=None)
parser.add_argument("-f", "--force", action='store_const', const=True, default=False)

args = parser.parse_args()

target_position_relabelling_dict = {
    "0": ("TOP", "LEFTMOST"),
    "1": ("MIDDLE", "LEFT"),
    "2": ("BOTTOM", "CENTRE"),
    "3": (None, "RIGHT"),
    "4": (None, "RIGHTMOST")
}

# Program Start
study_manifest_path = None
output_path = None
old_metadata = None
old_trials = set()
# validate manifest

study_manifest = None

if args.src is None:
    parser.exit(1, f"'src' not provided.\n{parser.format_help()}")
study_manifest_path = args.src

if isfile(study_manifest_path):
    with open(study_manifest_path, 'r') as study_manifest_file:
        try:
            study_manifest = json.load(study_manifest_file)
        except Exception as ex:
            parser.exit(1, f"Provided 'src' could not be read. {study_manifest_path} - {''.join(traceback.format_exception(ex))}.\n{parser.format_help()}")
else:
    parser.exit(1, f"Provided 'src' could not be located. {study_manifest_path} .\n{parser.format_help()}")

if study_manifest is None:
    parser.exit(1, f"Provided 'src' could not be read. {study_manifest_path} .\n{parser.format_help()}")

if args.output is None:
    output_path = join(dirname(study_manifest_path), "metadata.csv")
else:
    output_path = args.output
    
if isfile(output_path):
    old_metadata = pd.read_csv(output_path)
    os.replace(output_path, f"{output_path}.bk") # make a backup
    if not args.force:
        old_trials = set(old_metadata.apply(lambda row: f'{row["PARTICIPANT"]}_{row["CONDITION"]}_{row["TRIAL_IDX"]}', axis=1).to_list())

invalid_trials = []
omitted_trials = {
    "CORRECTION": [],
    "NO_GESTURE": [],
    "WRONG_TARGET": [],
    "MULTIPLE_GESTURES": [],
    "WRONG_GESTURE": [],
    "BODY_TRACKING": [],
    "GESTURE_CLIPPED": [],
    "MISSING_LABELS": []
}
metadata_rows = []
for participant_id, participant_metadata in study_manifest.items():
    # print(participant_id)
    conditions = participant_metadata["Conditions"]
    if isinstance(conditions, list):
        print(f"For some reason the conditions are not a dictionary - {participant_id}")
        continue
    for condition_key, condition_metadata in participant_metadata["Conditions"].items():
        # print(condition_key)
        for trial_id, trial_metadata in condition_metadata["Trials"].items():
            trial_key = f'{participant_id}_{condition_key}_{trial_id}'
            # print(trial_key)
            if args.force or trial_key not in old_trials:
                acc_req, focus_req = condition_key.split("_")
                gesture_metadata = trial_metadata.get("GESTURE", None)
                arm_pose = acc_req # if acc_req in ["PROXIMAL", "HIPFIRE"] else "NA"
                hand = "NA"
                is_dom_hand = False

                target_key = "NA"
                target_row = "-1"
                target_col = "-1"
                target_row_name = "NA"
                target_col_name = "NA"
                subtarget_row = -1
                subtarget_col = -1

                if "TARGET" in trial_metadata:
                    target_key = trial_metadata["Target"]
                    # f"{self.y}{self.x}{self.sub_target_id%3}{self.sub_target_id//3}{self.sub_target_id}"
                    target_row = target_key[0]
                    target_col = target_key[1]
                    target_row_name = target_position_relabelling_dict[target_row][0]
                    target_col_name = target_position_relabelling_dict[target_col][1]
                    subtarget_row = target_key[2]
                    subtarget_col = target_key[3]

                start = -1
                gesture_duration = -1
                start_duration = -1
                end_duration = -1
                if gesture_metadata is not None:
                    flags = gesture_metadata["FLAGS"]
                    if len(flags) > 0:
                        for flag in flags.keys():
                            omitted_trials[flag].append(trial_key)
                        continue
                    
                    if "HAND" not in gesture_metadata:
                        # print(participant_id, condition_key, trial_id, gesture_metadata)
                        omitted_trials["MISSING_LABELS"].append(trial_key)
                        continue
                    hand = gesture_metadata["HAND"]
                    
                    is_dom_hand = ("Dominant Hand" in participant_metadata and (hand == participant_metadata["Dominant Hand"] or participant_metadata["Dominant Hand"] == "BOTH")) or hand == "BOTH"
                    
                    
                    start_frames = gesture_metadata["START"] # if len(gesture_metadata["START"]) == 2 else trial_metadata["ESTIMATED_GESTURE_WINDOWS"][hand]["START"]
                    end_frames = gesture_metadata["END"] # if len(gesture_metadata["END"]) == 2 else trial_metadata["ESTIMATED_GESTURE_WINDOWS"][hand]["END"]

                    if len(start_frames) > 1 and len(end_frames) > 1:
                        start = start_frames[0] * 10
                        start_duration = (start_frames[1] * 10) - start
                        end = end_frames[1] * 10
                        end_duration = end - (end_frames[0] * 10)
                        gesture_duration = end - start + 10 # fencepost problem, want to include both the first and last frames
                    elif len(start_frames) == 1 and len(end_frames) == 1:
                        start = start_frames[0] * 10
                        start_duration = -10
                        end = end_frames[0] * 10
                        end_duration = -10
                        gesture_duration = end - start + 10 # fencepost problem, want to include both the first and last frames
                    else:
                        # print(gesture_metadata)
                        invalid_trials.append(f'Missing Phase Annotations - {trial_key} - Start: {start_frames}, End {end_frames}')
                else:
                    # print(f"Omitting trial as gesture not annotated - {trial_key}")
                    invalid_trials.append(f'Missing Gesture Annotation - {trial_key}')
                    continue

                metadata_rows.append(
                    {
                        "PARTICIPANT": participant_id,
                        "CONDITION": condition_key,
                        "ACC_REQ": acc_req,
                        "FOCUS_REQ": focus_req,
                        "TRIAL_IDX": trial_id,
                        "GESTURE_ORIENTATION_CLASS" : "NA", 
                        "ARM_POSE_CLASS" : arm_pose, 
                        "FINGER_INCORPORATION_CLASS" : "NA",
                        "HAND": hand,
                        "IS_DOMINANT_HAND": is_dom_hand,
                        # Update this to include the gesture start and stop, just no ballistic sections
                        "GESTURE_START_DELAY_MS": start,
                        "GESTURE_MS": gesture_duration,
                        "INITIAL_BALLISTIC_MS": start_duration,
                        "TERMINAL_BALLISTIC_MS": end_duration,
                        # Need to go through footage to confirm...
                        "TARGET_ROW": target_row,
                        "TARGET_COL": target_col,
                        "TARGET_ROW_NAME": target_row_name,
                        "TARGET_COL_NAME": target_col_name,
                        "TARGET_NAME": f"{target_row_name}_{target_col_name}",
                        "SUB_TARGET_ROW": subtarget_row,
                        "SUB_TARGET_COL": subtarget_col
                    }
                )

if len(metadata_rows) > 0:
    new_metadata = pd.DataFrame(metadata_rows)
    pd.concat([old_metadata, new_metadata], axis=1).reset_index().to_csv(output_path, index=False)

print("Invalid Trials:")
print("\n".join(invalid_trials))
print("\n\n#########################\n\n")

print("Omitted Trials:")
for flag in omitted_trials.keys():
    print(f"{flag} - {len(omitted_trials[flag])}")
    print(', '.join(omitted_trials[flag]))

for flag in omitted_trials.keys():
    print(f"{flag} - {len(omitted_trials[flag])}")