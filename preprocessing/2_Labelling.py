# imports
import traceback
from functools import reduce
import sys
from os.path import isfile, isdir, join, realpath, dirname

from matplotlib import pyplot as plt

script_root = dirname(dirname(realpath(__file__)))
sys.path.insert(1, script_root)

## Functional
from argparse import ArgumentParser
from pathlib import Path
from os import listdir
import re
import copy
import pandas as pd
import json

## data
from preprocessing.visualisation.trialPlotter import TrialVisualiser
from data.Targets import Target

## Usability
from rich.table import Table
from rich.console import Console
from rich.progress import Progress

# Static
## Regex
participant_regex = re.compile(r'^[A-Za-z0-9]+[-][A-Za-z0-9]+[-][A-Za-z0-9]+[-][A-Za-z0-9]+[-][A-Za-z0-9]+')
int_regex = re.compile(r"^[0-9]+$")
range_regex = re.compile(r"^[0-9]+[-][0-9]+$")
not_regex = re.compile(r"^[!].+$")
all_regex = re.compile(r"^[aA]([lL][lL])?$")
confirm_regex = re.compile(r"^[yY]([eE][sS])?$")
reject_regex = re.compile(r"^[nN][oO]?$")

console = Console()

# Helpers
def generate_participant_table(root_path, participants):
    participants_table = Table()
    participants_table.add_column("Selected")
    participants_table.add_column("Participant ID")
    participants_table.add_column("Aggregated")
    participants_table.add_column("Pre-Processed")
    participants_table.add_column("Features Extracted")

    summarised_path = join(root_path, "trial_summaries.json")
    summarised_trials_data = {}
    if isfile(summarised_path):
        try:
            with open(summarised_path, 'r') as summarised_trials_file:
                summarised_trials_data = json.load(summarised_trials_file)
                summarised_trials_data = {p["ID"] for p in summarised_trials_data}
        except Exception:
            print(f"Unable to load 'trial_summaries' file, expected at: {summarised_path}")

    for idx, row in enumerate(participants):
        if type(row) is tuple:
            participant = row[0]
            selected = row[1]
        else:
            participant = row
            selected = False
        pid = participant.split("_")[1] if "_" in participant else participant
        aggregated_trials_path = join(root_path, participant, "AGGREGATED")
        aggregated_trials = listdir(aggregated_trials_path) if isdir(aggregated_trials_path) else []
        aggregated = len(aggregated_trials) > 0
        aggregated_colour = "green" if aggregated else "red"
        preprocessed_trials_path = join(root_path, participant, "manifest.json")
        preprocessed = isfile(preprocessed_trials_path)
        preprocessed_colour = "green" if preprocessed else "red"
        summarised = pid in summarised_trials_data
        summarised_colour =  "green" if summarised else "red"
        selected_colour = "green" if selected else "red"
        participants_table.add_row(
            # str(idx),
            f"[{selected_colour}]{selected}[/{selected_colour}]",
            participant,
            f"[{aggregated_colour}]{aggregated}[/{aggregated_colour}]",
            f"[{preprocessed_colour}]{preprocessed}[/{preprocessed_colour}]",
            f"[{summarised_colour}]{summarised}[/{summarised_colour}]"
        )
    return participants_table

def load_participant_data(participant, participant_path, global_metadata):
    metadata = global_metadata[participant]
    participant_condition_keys = copy.deepcopy(metadata["Condition Order"])
    condition_levels = (list(set([c.split("_")[0] for c in participant_condition_keys])), list(set([c.split("_")[1] for c in participant_condition_keys])))
    participant_conditions = copy.deepcopy(metadata["Conditions"])

    pointing_trials = {}
    with Progress() as p_bar:
        # Load from premade CSVs
        p_task = p_bar.add_task(f"Loading data for participant: {participant} - {participant_path}", total=4)
        con_task = None
        for condition_key, condition_data in participant_conditions.items():
            # read trials in conditions, load the dataframes
            condition = tuple(condition_key.split("_"))
            print(f"Retrieving data for {participant} - {condition[0]} - {condition[1]}")
            
            trials = condition_data["Trials"]
            if con_task is None:
                con_task = p_bar.add_task(f"Loading trials for condition: {condition}", total=len(trials))
            else:
                p_bar.reset(con_task, description=f"Loading trials for condition: {condition}", total=len(trials))

            for trial_idx, trial in trials.items():
                if "Trial Path" in trial:
                    # path is relative
                    trial_path = join(args.dir, trial["Trial Path"])
                else:
                    # print(participant_path, condition_key)
                    trial_path = join(participant_path, f"{condition_key}_data_{int(trial_idx)-1}.csv")
                    # print(trial_path)
                    
                if isfile(trial_path):
                    trial["DATA"] = pd.read_csv(trial_path)
                    active_target = f'({trial["Target"][0:2]})[{trial["Target"][-1]}]'
                    if "Target Path" in trial:
                        targets_path = join(args.dir, trial["Target Path"])
                    else:
                        targets_path = join(participant_path, f"{condition_key}_TARGETS_{int(trial_idx)-1}.json")
                    if isfile(targets_path):
                        with open(targets_path, 'r') as targets_file:
                            trial["TARGETS"] = json.load(targets_file)
                            trial["TARGETS"]["ACTIVE"] = active_target
                            for target_id in trial["TARGETS"].keys():
                                target = trial["TARGETS"][target_id]
                                if target_id != "ACTIVE":
                                    trial["TARGETS"][target_id] = Target(int(target_id[1]), int(target_id[2]))
                                    trial["TARGETS"][target_id].init_from_json(target)
                                    if trial["TARGETS"]["ACTIVE"][0:4] == target_id:
                                        trial["TARGETS"][target_id].set_subtarget(int(trial["TARGETS"]["ACTIVE"][-2]))
                    else:
                        print(f"Unable to locate target file at: {targets_path}")
                else:
                    print(f"Unable to find file at: {trial_path}")
                    trial["DATA"] = None
                p_bar.update(con_task, advance = 1)

            # print(trials)
            pointing_trials[(condition[0], condition[1])] = trials.copy()
            p_bar.update(p_task, advance = 1)
    
    return pointing_trials, metadata, condition_levels

def save_override(participant_id, condition, trial_idx, overrides, path, metadata):
    metadata_updated = False

    trial_meta = metadata[participant_id]["Conditions"][f"{condition[0]}_{condition[1]}"]["Trials"][str(trial_idx)]
    if "GESTURE" in trial_meta and trial_meta["GESTURE"] != overrides["GESTURE"]:
        metadata_updated = True
    elif trial_meta["ESTIMATED_GESTURE_WINDOWS"] != overrides["ESTIMATED_GESTURE_WINDOWS"]:
        metadata_updated = True
    else:
        metadata_updated = True

    if metadata_updated:
        metadata[participant_id]["Conditions"][f"{condition[0]}_{condition[1]}"]["Trials"][str(trial_idx)]["GESTURE"] = overrides["GESTURE"]
        with open(path, 'w') as manifest_file:
            manifest_str = json.dumps(metadata)
            manifest_file.writelines(manifest_str)
    
# Program Start
# Check if specific participant given, if not, iterate over given path, else use only specific participant
parser = ArgumentParser(description="Visualise aggregated trial data and provide labelling for when gestures occur")
parser.add_argument("-d", "--dir", type=Path, nargs="?", default=None)
parser.add_argument("-m", "--metadata", type=Path, nargs="?", default=None)
parser.add_argument("-p", "--participants", metavar="P", type=str, nargs="+")

args = parser.parse_args()

file_arg_errors = []
participants = []
metadata = {}

dirMissing = args.dir is None
if dirMissing:
    file_arg_errors.append("The participant directory has not been provided.")
else:
    dirValid = False
    dirValid = isdir(args.dir)
    if dirValid:
        participants = [p for p in listdir(args.dir) if isdir(join(args.dir, p)) and participant_regex.search(p)]
        if len(participants) < 1:
            file_arg_errors.append(f"Could not find participants in the provided directory ({args.dir}).")
    else:
        file_arg_errors.append(f"Path for participant directory ({args.dir}) is not a directory or does not exist.")


metadataMissing = args.metadata is None
if metadataMissing:
    file_arg_errors.append("The metadata file has not been provided.")
else:
    metadataValid = False
    metadataValid = isfile(args.metadata)
    if metadataValid:
        try:
            with open(args.metadata, 'r') as m_path:
                metadata = json.load(m_path)

            if len(participants) > 0:
                missingParticipants = map(lambda p: p not in metadata, participants)
                if reduce(lambda p1, p2: p1 or p2, missingParticipants):
                    file_arg_errors.append(f"Could not find participants ({[p for i, p in enumerate(participants) if missingParticipants[i]]}) in the metadata ({args.metadata}).")
        except Exception as ex:
            file_arg_errors.append(f"Failed to parse provide metadata json ({args.metadata}) - {str(traceback.format_exception(ex))}")

if len(file_arg_errors) > 0:
    parser.exit(1, "\n".join(file_arg_errors + [parser.format_help()]))
            
selecting_participants = True
console.print(generate_participant_table(args.dir, [(p, False) for p in participants]))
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
                chosen_participants = { p for p in participants }
            else:
                if range_regex.search(participant):
                    p_range = [int(s) for s in participant.split("-")]
                    if (0 <= p_range[0] < len(participants) and 0 <= p_range[1] < len(participants) and p_range[0] < p_range[1]):
                        for p_idx in range(p_range[0], p_range[1]+1):
                            if participants[p_idx] in chosen_participants:
                                chosen_participants.remove(participants[p_idx])
                            else:
                                chosen_participants.add(participants[p_idx])
                    else:
                        print(f"Unable to process input '{participant}', as range invalid.")
                else:
                    found_idx = False
                    if int_regex.search(participant) is not None:
                        p_idx = int(participant)
                        if p_idx < len(participants):
                            if participants[p_idx] in chosen_participants:
                                chosen_participants.remove(participants[p_idx])
                            else:
                                chosen_participants.add(participants[p_idx])
                            found_idx = True
                    if not found_idx:
                        pid_regex = re.compile(participant)
                        matched = [p for p in participants if pid_regex.search(p) is not None]
                        if len(matched) < 1:
                            unfound.append(participant)
                        if len(matched) > 1:
                            print(f"Multiple participants matched {matched} for given string: '{participant}'")
                        for p in matched:
                            if p in chosen_participants:
                                chosen_participants.remove(p)
                            else:
                                chosen_participants.add(p)
        participants_table = generate_participant_table(args.dir, [(p, p in chosen_participants) for p in participants])
        console.print(participants_table)
        if len(unfound) > 0:
            print(f"Unable to match participants from given inputs: {unfound}")
            if not selecting_participants:
                print("Please reconfirm if you're happy to use the selected participants.")
        if not selecting_participants:
            print(f"Using the provided participants: {chosen_participants}")
        
# process participants
participants = [(p, join(args.dir, p)) for p in chosen_participants]

for participant, participant_path in participants:
    participant = participant.split("_")[1] if "_" in participant else participant
    print(f"Loading trial data for participant: {participant}, {participant_path}")
    participant_data, participant_metadata, condition_levels = load_participant_data(participant, participant_path, metadata)

    # print(participant_data[("PROXIMAL", "FOCUSED")])

    plotter = TrialVisualiser(fig_size=(16,9), match_participant_perspective=False, condition_levels=condition_levels)
    data_to_visualise = {
        condition: [
            {
                "FULL": trial["DATA"], 
                "TARGETS": trial["TARGETS"], 
                "P_WINDOWS": {"ESTIMATED_GESTURE_WINDOWS": trial["ESTIMATED_GESTURE_WINDOWS"]}
            } for trial_id, trial in data.items() if trial["DATA"] is not None]
            for condition, data in participant_data.items()
        }
    plotter_controls = plotter.show(data_to_visualise, participant, list(data_to_visualise.keys())[0], 0, 0, hand_dominance=participant_metadata["Dominant Hand"], eye_dominance=participant_metadata["Eye Dominance"], override_callback=lambda participant_id, condition, trial_idx, overrides, path=args.metadata, metadata=metadata: save_override(participant_id, condition, trial_idx, overrides, path, metadata))
    plt.show(block = True)