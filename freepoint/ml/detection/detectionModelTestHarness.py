import sys
from os.path import isdir, realpath, dirname, join, basename, isfile
script_root = dirname(dirname(dirname(realpath(__file__))))
sys.path.insert(1, script_root)

## Util
import traceback
import sys
import argparse
import datetime
from rich.progress import Progress
from datetime import datetime
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, precision_recall_fscore_support
import matplotlib.pyplot as plt
import matplotlib as mpl
from typing import Callable
from functools import reduce
# from torchsummary import summary

## Data
from os import getpid, mkdir, listdir
from pathlib import Path
from collections import OrderedDict
import numpy as np
from ml.common.pointing_dataset import PointingDataset, PointingDatasetBuilder
from ml.common.core_model_training import load_input_features, load_output_features, pad_tailing, save_logs, fill_nan, drop_nan
from ml.detection.detection_model_training import GraphPointingRecognition, LSTMPointingRecognition, TCNPointingRecognition

## Torch ML
### Model
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.utils.data import DataLoader

### Training
import torch.optim as optim
import scipy.stats as stats

def process_args():
    parser = argparse.ArgumentParser(description="Train models for predicting when pointing occurs", fromfile_prefix_chars='@')
    parser.add_argument("--checkpoint", type=Path, nargs="?",   help="REQUIRED | Path to checkpoint of model to run. Model type will be inferred from the checkpoint.", default=None)
    args = parser.parse_args()

    checkpoint_dir = None
    checkpoint_path = None
    fetch_model_args = False
    architecture = None
    if args.checkpoint:
        if args.checkpoint.name.endswith(".pt") or args.checkpoint.name.endswith(".pt2"):
            checkpoint_path = args.checkpoint
            checkpoint_dir = checkpoint_path.parent
            fetch_model_args = True
            architecture = "NN"
        # elif args.checkpoint.name.endswith(".npz"): # need to determine if this is an adaboost, hmm, or other...
        else:
            args.exit(1, f"Unexpected checkpoint path provided {args.checkpoint}")
    else:
        args.print_help()
        exit()

    if checkpoint_dir is not None and isdir(checkpoint_dir):
        if fetch_model_args:
            args_file = join(checkpoint_dir, "args.txt")
            if isfile(args_file):
                args = parser.parse_args([f'@{args_file}'])
            else:
                args.exit(1, f"The provided model ({args.checkpoint}) requires args to be reloaded, but they cannot be found: {args_file}")
    else:
        args.exit(1, f"Unable to find checkpoint path provided {args.checkpoint}")

    input_feature_lists = load_input_features(args.input_features, args.lstm)
    
    if len(input_feature_lists) < 1:
        parser.exit(1, f"Unable to locate input feature lists at given path/s: {args.input_features}")

    output_features = load_output_features(args.output_features, classification=True)

    if len(output_features) < 1:
        parser.exit(1, f"Unable to locate output features at given path: {args.output_features}")

    if args.export_dir is None:
        print("Export dir not given.")
        parser.print_help()
        exit(1)

    if architecture == "NN":
        architecture = "TCN"
        if args.lstm:
            architecture = "LSTM"
        elif args.stgcn:
            architecture = "STGCN"

    
    
    expected_trial_length = 450

    if checkpoint_dir is None:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        checkpoint_dir = Path(join(args.export_dir, f'{timestamp}-{architecture}-Recognition'))
        mkdir(checkpoint_dir)
        with open(join(checkpoint_dir, "args.txt"), "w") as args_file:
            args_file.write('\n'.join(sys.argv[1:]))

    return checkpoint_dir, args.resample, architecture, expected_trial_length, input_feature_lists, output_features, args.eval_only, checkpoint_path, args

def main():
    
    # TODO
    #   For a given model, evaluate accuracy metrics.
    #   - Per-Frame Metrics (F1 Score, Precision, Recall) -- Necessary to understand how accurate the model is at classifying pointing phases
    #   
    #   - Per Window Metrics (Any-Hit Rate vs False Positive Rate) 
    #       While it would be good to have a model that is good per-frame, this isn't strictly necessary for practical use.
    #       In order to process a pointing gesture, what we need is to accurately detect at least 'one' valid pointing frame, with a low false-positive rate.
    #       As such, for each window, we should evaluate:
    #           - If a pointing frame was present, was a valid pointing prediction also made?
    #           - What is the false-positive rate for the hold-phase?
    #       A good model will have a low FP and detect at least one hold-phase per pointing gesture.
    #       To complement this, we could also look at the start-phase accuracy. If this is good, we can use as a prior/predicate for detecting pointing
    #        gestures, e.g. a hold-phase must be detected within x frames of a window containing >70% Start phase, or other similar heuristics.
    #       
    #   - Per Trial Metrics -- Same as above, but looking at the whole trial
    #       Not sure how feasible at the moment, since the dataset doesn't contain the trial id in the annotations, just the participant ID,
    #        so there's presently no way to check which frames belong to which trial, or how to line them up.
    #       That said, the idea is that we want to see that we have a low false-positive rate during rest and in non-pointing trials, but 
    #        successful detection of a pointing frame in the vast majority of trials
    #       - Extend to check if hold detected within start or hold phase.
    #       - What is the latency in the hit being detected

    # test against `whole' system, not the model.
    #   - Run against a trial, with no overlapping predicted frames
    #   - Can include additional heuristics to reduce FP error

    # Predicated on pointing data
    #   - Success (TP) - hold detected in hold or start 
    #       - Extend to ensure detected after start phase detected
    #   - Failure (FN) - Didn't predict in start or hold
    #   - Failure (FP) - Did the model detect hold in Null phases?
    #   - Success (TN) - Didn't detect hold inside the null phases

    # Predicated on Non-Pointing data
    #   - Success - Didn't detect hold
    #   - Failure - Detect Hold Phase

    # Success Latency
    #   - How delayed is the Hold phase hit after pointing starts

    # Percentage of frames correctly labelled
    
    
    pass

if __name__ == '__main__':
    checkpoint_dir, resample, architecture, expected_trial_length, input_feature_lists, output_features, skip_training, checkpoint_path, args = process_args()
    try:
        main(checkpoint_dir, resample, architecture, expected_trial_length, input_feature_lists, output_features, skip_training, checkpoint_path, args)
    except Exception as pkmn_ex:
        trace_file = join(checkpoint_dir, "err.log")
        print(f"Unexpected error encountered. Writing trace to: {trace_file}")
        tb = traceback.format_exception(pkmn_ex)
        with open(trace_file, 'a') as err_file:
            err_file.writelines(tb)
            err_file.write("\n")
        print('\n'.join(tb))