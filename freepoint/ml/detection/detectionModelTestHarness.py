import sys
from os.path import isdir, realpath, dirname, join, basename, isfile, relpath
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
import json
# from torchsummary import summary

## Data
from os import getpid, mkdir, listdir
from pathlib import Path
from collections import OrderedDict
import numpy as np
from ml.common.pointing_dataset import PointingDataset, PointingDatasetBuilder
from ml.common.core_model_training import ModelKeys, load_input_features, load_output_features, unpack_batch, UPPER_BODY_SKELETON_JOINTS, EASY_NON_POINTING, HARD_NON_POINTING
from ml.detection.detection_model_training import get_features, GraphPointingRecognition, LSTMPointingRecognition, TCNPointingRecognition

## Torch ML
### Model
import torch

class PointingDetection():
    def __init__(self, raw_labels, detected_pointing_phases, pointing_event):
        self.raw_labels = raw_labels
        self.detected_pointing_phases = detected_pointing_phases
        self.pointing_event = pointing_event

class DetectionModel():
    def __init__(self, model: LSTMPointingRecognition | GraphPointingRecognition | TCNPointingRecognition, window_size, prediction_length, device='cuda:0'):
        self.model = model
        self.window_size = window_size
        self.prediction_length = prediction_length
        self.device = device

    def make_prediction(self, window):
        raise NotImplementedError("Please Implement this method")

class HMMWrapper(DetectionModel):
    pass

class NetworkWrapper(DetectionModel):
    def __init__(self, model: LSTMPointingRecognition | GraphPointingRecognition | TCNPointingRecognition, window_size, prediction_length, device='cuda:0'):
        super().__init__(model, window_size, prediction_length, device)
        self.nan_strategy = self.model.nan_strategy

    # Given a window of input frames, return class probabilities for predicted frames
    def make_prediction(self, window):
        assert window.shape[0] == self.window_size
        assert window.shape[1] == self.model._input_size

        win = torch.tensor(window, device=self.device)
        # we can ignore using padding/packing as there is not need to batch process the input.
        predictions = self.model(win)
        predictions = torch.sigmoid(predictions)
    
        if predictions is not None:
            if 'cuda' in self.device:
                return predictions.cpu().numpy()
            else:
                return predictions.numpy()
        else:
            return predictions
        
class PostHocHeuristics():
    def apply_heuristics(self, prediction_labels, max_non_pointing_phase):
        raise NotImplementedError("Please Implement this method")

class NaiveModelHeuristics(PostHocHeuristics):
    def __init__(self):
        super().__init__()

    # Find the first pointing frame
    def apply_heuristics(self, prediction_labels, max_non_pointing_phase):
        is_pointing = np.zeros(prediction_labels.shape[0])
        if prediction_labels.ndim == 1 or prediction_labels.shape[1] == 1:
            is_pointing[:] = np.rint(prediction_labels).astype(int)
        else:
            is_pointing[:] = np.argmax(prediction_labels, axis=1)

        detected_pointing_phases = is_pointing[:] > max_non_pointing_phase

        pointing_event = np.nonzero(detected_pointing_phases)
        if len(pointing_event) < 1 or pointing_event[0].shape[0] < 1:
            pointing_event = None
        else:
            pointing_event = pointing_event[0][0]

        return PointingDetection(prediction_labels, detected_pointing_phases, pointing_event) 

class FreepointDetection():
    @staticmethod
    def get_feature_indices(input_features):
        provided_joints = set([j for j in UPPER_BODY_SKELETON_JOINTS if f"{j} Y" in set(input_features)])
        feature_indices = []

        for idx, j in enumerate(input_features):
            joint_split = j.split(" ")
            joint = joint_split[0]
            if len(joint_split) > 1 and joint in provided_joints and joint_split[1] == "Y":
                feature_indices.append(idx)

        return feature_indices
    
    @staticmethod
    def mirror_input(window, feature_indices):
        mirrored_window = np.copy(window)
        mirrored_window[:, feature_indices] = -mirrored_window[:, feature_indices]
        return mirrored_window
    
    def __init__(self, detection_models:list[DetectionModel], post_hoc_heuristics:PostHocHeuristics, input_features, class_sizes, buffer_len=2):
        if len(detection_models) > 1:
            self.detection_model = None
            self.left_handed_detection_model = detection_models[0]
            self.right_handed_detection_model = detection_models[1]
            self.feature_indices = self.get_feature_indices(input_features)
            # Track output from previous predictions
            self.left_buffer = np.zeros(self.left_handed_detection_model.prediction_length*buffer_len)
            self.right_buffer = np.zeros(self.right_handed_detection_model.prediction_length*buffer_len)
        else:
            self.detection_model = detection_models[0]
            self.left_buffer = np.zeros(self.detection_model.prediction_length*buffer_len)
            self.right_buffer = np.zeros(self.detection_model.prediction_length*buffer_len)

        self.post_hoc_heuristics = post_hoc_heuristics
        self.input_feature_count = len(input_features)
        self.class_sizes = class_sizes

        # TODO - setup queues for receiving input and for passing along labelled frames and detected gestures.

    def detect_pointing(self, window, max_non_pointing_phase):
        left_predictions = None
        right_predictions = None

        if self.detection_model is None:
            right_win = window
            left_win = self.mirror_input(window, self.feature_indices)

            # TODO - Make this run each hand concurrently
            left_predictions = self.left_handed_detection_model.make_prediction(left_win)
            assert left_predictions.shape[0] == self.left_handed_detection_model.prediction_length
            right_predictions = self.right_handed_detection_model.make_prediction(right_win)
            assert left_predictions.shape[0] == self.left_handed_detection_model.prediction_length
        else:
            predictions = self.detection_model.make_prediction(window)
            assert predictions.shape[0] == self.detection_model.prediction_length
            match self.class_sizes:
                case 5:
                    left_predictions = np.zeros((predictions.shape[0], 3))
                    left_predictions[:, 1:] = predictions[1:3]
                    left_predictions[:, 0] = np.max(predictions[:, [0,3,4]], dim=1)

                    right_predictions = np.zeros((predictions.shape[0], 3))
                    right_predictions[:, 1:] = predictions[3:]
                    right_predictions[:, 0] = np.max(predictions[:, [0,1,2]], dim=1)
                case 3:
                    left_predictions = predictions[:, :3]
                    right_predictions = predictions[:, 3:]
                case _:
                    left_predictions = predictions[:, 0]
                    right_predictions = predictions[:, 1]
        
        # TODO - Ideally, once frames are labelled, post-hoc processing should be handled in another thread, processing off a queue.
        #   Detected pointing frames should then also be sent over queue to be processed for vector estimation
        left_pointing = None
        right_pointing = None
        if left_predictions is not None and right_predictions is not None:
            left_pointing = self.post_hoc_heuristics.apply_heuristics(left_predictions, max_non_pointing_phase)
            right_pointing = self.post_hoc_heuristics.apply_heuristics(right_predictions, max_non_pointing_phase)
        else:
            print("Unable to make predictions with given input")
        
        # Return details on detected pointing gestures (_pointing is None if no pointing detected) and phase labels (_predictions, possibly smoothed after heuristics)
        return left_pointing, right_pointing

def get_file_path(path, local_override=None):
    if local_override is None:
        return path
    else:
        path_head = relpath(path, "/app/data/")
        return join(local_override, path_head)

def process_args():
    model_args = None
    model_args_parser = argparse.ArgumentParser(description="", fromfile_prefix_chars='@')
    model_args_parser.add_argument("-d", "--training_data_dir",        type=Path, nargs="+",   help="Path to directory containing training data.")
    model_args_parser.add_argument("-i", "--input_features",           type=Path, nargs="+",   help="Paths to files containing input features",        default=None)
    model_args_parser.add_argument("-o", "--output_features",          type=Path, nargs="?",   help="Path to file containing output features",         default=None)
    model_args_parser.add_argument("-s", "--split",                    type=int,  nargs="?",   help="Percentage of trials for testing.",               default=30)
    model_args_parser.add_argument("-r", "--resample",                 type=int,  nargs="?",   help="Factor with which to downsample data.",           default=None)
    model_args_parser.add_argument("-p", "--padding_allowed",          default=False, action='store_const', const=True, help="Allow trials shorter than window to be padded")
    model_args_parser.add_argument("--lstm",                                                   help="Use LSTM network",                                default=False, action='store_const', const=True)
    model_args_parser.add_argument("--tcn",                                                    help="Use TCN network",                                 default=False, action='store_const', const=True)
    model_args_parser.add_argument("--stgcn",                                                  help="Use STGCN network",                               default=False, action='store_const', const=True)
    ## Gesture Recognition only
    model_args_parser.add_argument("-1", "--one_handed",               default=False, action='store_const', const=True, help="Restrict data to just one handed")
    ## Pointing Vector Prediction only
    model_args_parser.add_argument("--gnn",                                                    help="Use GNN network",                               default=False, action='store_const', const=True)
    model_args_parser.add_argument("--distribution",                                           help="Predict distribution rather than point values",   default=False, action='store_const', const=True)
    
    parser = argparse.ArgumentParser(description="Train models for predicting when pointing occurs", fromfile_prefix_chars='@')
    parser.add_argument("checkpoint", type=Path, nargs="?",   help="REQUIRED | Path to checkpoint of model to run. Model type will be inferred from the checkpoint.", default=None)
    parser.add_argument("--local_path_override", type=Path, nargs="?",   help="If running locally (not on hex), provide a path to replace '/app/data'", default=None)
    parser.add_argument("--trial_limit", type=int, nargs="?",   help="FOR TESTING | Limit the number of trials to load, to speed-up getting to model testing.", default=-1)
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
            print(f"Using provided checkpoint to load Neural Network model: {checkpoint_path}")
        # elif args.checkpoint.name.endswith(".npz"): # need to determine if this is an adaboost, hmm, or other...
        else:
            parser.exit(1, f"Unexpected checkpoint path provided {args.checkpoint}")
    else:
        parser.print_help()
        exit()

    if checkpoint_dir is not None and isdir(checkpoint_dir):
        if fetch_model_args:
            args_file = join(checkpoint_dir, "args.txt")
            if isfile(args_file):
                print(f"Loading model args from: {args_file}")
                model_args, _ = model_args_parser.parse_known_args([f'@{args_file}'])
            else:
                parser.exit(1, f"The provided model ({args.checkpoint}) requires args to be reloaded, but they cannot be found: {args_file}")
    else:
        parser.exit(1, f"Unable to find checkpoint path provided {args.checkpoint}")

    if model_args is None:
        parser.exit(2, "Unable to locate args for provided model.")

    # if args.local_path_override is not None:
    model_args.input_features = [get_file_path(ifp, args.local_path_override) for ifp in model_args.input_features]
    model_args.training_data_dir = [get_file_path(tdd, args.local_path_override) for tdd in model_args.training_data_dir]
    model_args.output_features = get_file_path(model_args.output_features, args.local_path_override)

    if architecture == "NN":
        architecture = "TCN"
        if model_args.lstm:
            architecture = "LSTM"
        elif model_args.stgcn:
            architecture = "STGCN"

    input_feature_lists = load_input_features(model_args.input_features, architecture == "LSTM")
    if len(input_feature_lists) < 1:
        parser.exit(1, f"Unable to locate output features at given path: {model_args.output_features}")

    output_features = load_output_features(model_args.output_features, classification=True)

    if len(output_features) < 1:
        parser.exit(1, f"Unable to locate output features at given path: {model_args.output_features}")

    expected_trial_length = 450

    return checkpoint_dir, checkpoint_path, architecture, expected_trial_length, input_feature_lists, output_features, model_args, args.trial_limit

def load_dataset(data_dirs, one_handed, input_features, output_features, expected_trial_length, model_params, model, args, trial_limit):
    # right_handed_data = lambda _, trial_annotations: trial_annotations[PointingDatasetBuilder.POINTING_HAND] == "RIGHT"
    
    trials = PointingDatasetBuilder.__fetchtrials__(data_dirs, limit=trial_limit) #, restrictions = right_handed_data if one_handed else None)

    _train_trials, _validate_trials, test_trials, excluded_trial_groups = PointingDataset.lno_test_train_trial_split(
        trials, args.split/100.0,
        lambda a: a[PointingDatasetBuilder.DATASET_ID],
        lambda a: a[PointingDatasetBuilder.PARTICIPANT]
    )

    data_cache = OrderedDict()
    test_dataset_builder = PointingDatasetBuilder(
        args.training_data_dir,
        data_cache,
        model.nan_strategy(input_features, output_features, None, expected_trial_length),
        lambda df, _: get_features(df, input_features, output_features, model_params.get("window_size", expected_trial_length // args.resample) if (args.lstm or args.padding_allowed) else None, model_params.get("predicted_frames", -1), cadence=args.resample), 
        model_params.get("predicted_frames", -1), 
        model_params.get("window_size", -1), 
        5000,
        allow_padded_trials=args.padding_allowed,
        frame_restrictions=PointingDatasetBuilder.ANY_PHASE,
        overlapping=True,
        omit_nearby_windows=False,
        sample_rate=args.resample,
        trials=test_trials
    )
    with Progress() as p_bar:
        test_dataset, test_dataset_breakdown, test_excluded_breakdown = test_dataset_builder.build(progress_bar=p_bar, log_file="")

    return test_trials, test_dataset, test_dataset_breakdown, test_excluded_breakdown

## Classical ML
def load_hmm(model_path, hyper_params, args): # hidden markov model
    pass

def load_adt(model_path, hyper_params, args): # adaboosted decision tree
    pass

# Neural networks
def load_nn(model_path, checkpoint_dir, architecture, output_class_sizes): # Long-Short Term Memory
    output_channels = reduce(lambda x, y: x + y, output_class_sizes)
    model_params_path = join(checkpoint_dir, "hyperparams.json")
    model_params = {}
    if isfile(model_params_path):
        with open(model_params_path, 'r') as model_params_file:
            model_params = json.load(model_params_file)
    model_params = model_params | {"output_channels": output_channels}

    model = None
    match architecture:
        case "LSTM":
            model = LSTMPointingRecognition(None)
        case "TCN":
            model = TCNPointingRecognition(None)
        case "STGCN":
            model = GraphPointingRecognition(None)

    if model is not None and model_params is not None and len(model_params) > 0:
        model.build_network(model_params)
    else:
        print(f"Unable to load model ({architecture}) or model params ({model_params_path})")
        exit(3)

    if model_path.name.endswith(".pt2"):
        print(f"Loading checkpoint from: {model_path}")
        checkpoint_data = torch.load(model_path, weights_only=True)
        model.load_state_dict(checkpoint_data[ModelKeys.MODEL_WEIGHTS])
        print(f"Model weights loaded for epoch: {checkpoint_data[ModelKeys.EPOCH_NUM]}")
    else:
        print(f"Loading model weights from: {model_path}")
        model.load_state_dict(torch.load(model_path, weights_only=True))

    # Disable training specific features (e.g. dropout)
    model.eval()
    # disable gradients
    for param in model.parameters():
        param.requires_grad_(False)

    return NetworkWrapper(model, model_params.get("window_size", 1), model_params.get("predicted_frames", 1)), model_params

def load_model_and_dataset(checkpoint_dir, model_path, architecture, expected_trial_length, input_features, output_features, args, trial_limit):
    '''
        Load the model from the provided checkpoint path
    '''

    output_feature_names = [x[0] for x in output_features]
    output_class_sizes = [x[1] for x in output_features] # drop the weights

    model_classes = output_class_sizes[0]

    models = []
    model_params = None
    # load 2 instances of the model (one for each hand) if only trained on the right handed data
    for model_name in (["Left Hand Model", "Right Hand Model"] if args.one_handed else ["Two Handed Model"]):
        print(f"Loading {model_name}")
        match architecture:
            case "LSTM" | "TCN" | "STGCN":
                model, model_params = load_nn(model_path, checkpoint_dir, architecture, output_class_sizes)
            case "HMM":
                model, model_params = load_hmm()
            case "ADT":
                model, model_params = load_adt()
        models.append(model)
        print()
        
    if "input_features" in model_params:
        input_features = model_params["input_features"]

    test_trials, test_dataset, test_dataset_breakdown, test_excluded_breakdown = load_dataset(args.training_data_dir, args.one_handed, input_features, output_feature_names, expected_trial_length, model_params, models[0], args, trial_limit)

    dataset_breakdown_ppstr = json.dumps(test_dataset_breakdown, indent=1)
    print(f"\nTest Dataset Class Breakdown:\n{dataset_breakdown_ppstr}")
    dataset_excluded_breakdown_ppstr = json.dumps(test_excluded_breakdown, indent=1)
    print(f"\nExcluded Test Data Breakdown:\n{dataset_excluded_breakdown_ppstr}")

    grouped_test_trials = {} # {t: (a[1], []) for t, a in test_trials.items()}

    for idx in range(len(test_dataset)):
        trial_key, _file, window, annotations = test_dataset.data[idx]
        window_start_idx = window[0]
        window_end_idx = window[-1]
        # Track the window start and end (within the trial) and the index within the dataset for the window data
        if trial_key not in grouped_test_trials:
            grouped_test_trials[trial_key] = (annotations, [])
        grouped_test_trials[trial_key][1].append((window_start_idx, window_end_idx, idx))

    return models, grouped_test_trials, test_dataset, input_features, model_classes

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
def main(checkpoint_dir, model_path, architecture, expected_trial_length, input_features, output_features, model_args, trial_limit):
    def pointing_detection(on_hand, off_hand, gt, anyHit, anyMiss, trial_true_positive, trial_false_positive, trial_false_negative, frame_true_positives, handed_frame_true_positives, frame_false_positives, handed_frame_false_positives, frame_false_negatives, model_classes):
        # TP (Hold Phase detected, for valid frames, on left hand)
        # FP (Hold Phase detected, for invalid frames, on left hand)
        # Handed TP (Hold Phase detected, for valid frames, on left hand only)
        # Handed FP (Hold Phase detected, for invalid frames, on either hand)
        window_contains_pointing = (gt[:] > (0 if model_classes < 3 else 1))

        frame_true_positives = frame_true_positives + np.sum(on_hand.detected_pointing_phases[window_contains_pointing])
        handed_frame_true_positives = handed_frame_true_positives + np.sum(on_hand.detected_pointing_phases[window_contains_pointing] & ~off_hand.detected_pointing_phases[window_contains_pointing])
        
        frame_false_positives = frame_false_positives + np.sum(on_hand.detected_pointing_phases[~window_contains_pointing])
        handed_frame_false_positives = handed_frame_false_positives + np.sum(on_hand.detected_pointing_phases[~window_contains_pointing] | off_hand.detected_pointing_phases[~window_contains_pointing]) + np.sum(off_hand.detected_pointing_phases[window_contains_pointing])

        frame_false_negatives = frame_false_negatives + np.sum(~on_hand.detected_pointing_phases[window_contains_pointing])

        # if np.any(window_contains_pointing) and frame_true_positives > 0:
        #     anyHit = True
        #     if trial_true_positive is None:
        #         trial_true_positive = True
        #         trial_false_positive = False

        # if frame_false_positives > 0:
        #     anyMiss = True
        #     trial_true_positive = False
        #     trial_false_positive = True

        if on_hand.pointing_event is not None and window_contains_pointing[on_hand.pointing_event]:
            # Track when pointing event detected when expected
            anyHit = True
            if not trial_false_positive and not trial_false_negative:
                trial_true_positive = True
                trial_false_positive = False
                trial_false_negative = False
        elif (on_hand.pointing_event is not None and not (window_contains_pointing[on_hand.pointing_event])):
            # Track when pointing event occurs when unexpected
            anyMiss = True
            trial_true_positive = False
            trial_false_positive = True
            trial_false_negative = False
        elif (on_hand.pointing_event is None and np.any(window_contains_pointing)):
            anyMiss = True
            if not trial_false_positive:
                trial_true_positive = False
                trial_false_positive = False
                trial_false_negative = True

        return anyHit, anyMiss, trial_true_positive, trial_false_positive, trial_false_negative, frame_true_positives, handed_frame_true_positives, frame_false_positives, handed_frame_false_positives, frame_false_negatives
    
    def non_pointing_detection(left_hand, right_hand, anyHit, anyMiss, trial_true_negative, trial_false_positive, frame_true_negatives, handed_frame_true_negatives, frame_false_positives, handed_frame_false_positives, model_classes):
        pointing_label = 0 if model_classes < 3 else 1
        pointing_predicted = (left_hand.detected_pointing_phases[:] > pointing_label) | (right_hand.detected_pointing_phases[:] > pointing_label)

        frame_true_negatives = frame_true_negatives + np.sum(~pointing_predicted)
        handed_frame_true_negatives = frame_true_negatives
        
        frame_false_positives = frame_false_positives + np.sum(pointing_predicted)
        handed_frame_false_positives = frame_false_positives

        if left_hand.pointing_event is None and right_hand.pointing_event is None:
            anyHit = True 
            if trial_true_negative is None:
                trial_true_negative = True
                trial_false_positive = False
        else:
            anyMiss = True
            trial_true_negative = False
            trial_false_positive = True

        return anyHit, anyMiss, trial_true_negative, trial_false_positive, frame_true_negatives, handed_frame_true_negatives, frame_false_positives, handed_frame_false_positives

    models, grouped_trial_windows, dataset, input_features, model_classes = load_model_and_dataset(checkpoint_dir, model_path, architecture, expected_trial_length, input_features, output_features, model_args, trial_limit)

    valid_pointing_detection_labels = ["START & HOLD", "HOLD"]

    print("\n########## Model Evaluation ##########\n")

    for wrapper_name, wrapper in [
        ("Naive Model", FreepointDetection(models, NaiveModelHeuristics(), input_features, model_classes if model_classes < 5 else 3)),
        # ("Require Start Phase", FreepointDetection(models, NaiveModelHeuristics(), input_features, model_classes if model_classes < 5 else 3)),
    ]:
        class_size = 2 if wrapper.class_sizes < 3 else wrapper.class_sizes
        print(f"Evaluating {wrapper_name} trial level performance")
        for valid_pointing_phase in range(1, class_size):
            pointing_phase_label = valid_pointing_detection_labels[-valid_pointing_phase]
            max_non_pointing_phase = class_size-valid_pointing_phase
            # evaluate post-hoc
            trial_metrics = {
                "Behaviour": [], # The type of gesture performed, for grouping
                "Any Hit": [], # where the hold phase was correctly identified for at least one valid frame, or null for non-pointing gesture
                "Any Miss": [], # where the hold phase was incorrectly identified for any invalid frame
                "True Positives": [], # Where gesture detected, for valid frames only, for pointing gestures
                "True Negatives": [], # Where gesture not detected, for any frame, for non-pointing gestures
                "False Positives": [], # Where pointing is detected for invalid frames (non-pointing and rest frames in pointing gestures)
                "False Negatives": [], # where pointing is not detected for a pointing gesture
                "Frame-Level TP Rate": [],
                "Frame-Level TN Rate": [],
                "Frame-Level FP Rate": [],
                "Frame-Level FN Rate": [],
                # We could have pointing correctly labelled for the pointing/non-pointing hand, but then incorrectly detecting on the off-hand
                # Same as above, but for where hold_detection in the offhand is treated as failure (more strict)
                "Handed True Positives": [], 
                "Handed True Negatives": [], 
                "Handed False Positives": [], 
                # "Handed False Negatives": [], 
                "Handed Frame-Level TP Rate": [],
                "Handed Frame-Level TN Rate": [],
                "Handed Frame-Level FP Rate": [],
                "Handed Frame-Level FN Rate": [],
            }
            print(f"-- where pointing detected during {pointing_phase_label} phase/s")
            with Progress() as p_bar:
                t_task = p_bar.add_task("Evaluating trial level performance", total=len(grouped_trial_windows))
                w_task = p_bar.add_task("Processing input windows against model")
                for trial in grouped_trial_windows.keys():
                    frame_true_positives = 0
                    frame_true_negatives = 0
                    frame_false_positives = 0
                    frame_false_negatives = 0
                    handed_frame_true_positives = 0
                    handed_frame_true_negatives = 0
                    handed_frame_false_positives = 0
                    predicted_frame_count = 0
                    handed_trial_true_positive = False
                    trial_true_positive = False
                    trial_true_negative = False
                    trial_false_positive = False
                    handed_trial_false_positive = False
                    trial_false_negative = False
                    anyHit = False
                    anyMiss = False

                    trial_annotations, trial_windows = grouped_trial_windows[trial]
                    trial_windows = sorted(trial_windows, key=lambda x: x[0])
                    p_bar.reset(w_task, total=len(trial_windows))

                    behaviour = trial_annotations[PointingDatasetBuilder.BEHAVIOUR_INFO][1]
                    is_pointing_gesture = trial_annotations[PointingDatasetBuilder.BEHAVIOUR_INFO][1] in PointingDatasetBuilder.POINTING_BEHAVIOURS
                    is_left_pointing_gesture = is_pointing_gesture and (trial_annotations[PointingDatasetBuilder.POINTING_HAND] == "LEFT")
                    is_right_pointing_gesture = is_pointing_gesture and (trial_annotations[PointingDatasetBuilder.POINTING_HAND] == "RIGHT")
                        
                    if len(trial_windows) < 1:
                        print(f"Skipping {trial} as no windows generated")
                        continue

                    # TODO - Use frame indices to determine TP latency
                    for first_frame, last_frame, idx in trial_windows:
                        input_window, ground_truth, _, annotations = dataset[idx]
                        gt_left = np.zeros(ground_truth.shape[0])
                        gt_right = np.zeros(ground_truth.shape[0])
                        if ground_truth.ndim == 1 or ground_truth.shape[1] == 1:
                            if model_classes == 5:
                                gt_left[ground_truth[:]<3] = ground_truth[ground_truth[:]<3, 0]
                                gt_right[ground_truth[:]>2] = ground_truth[(ground_truth[:]>2), 0]-2
                            else:
                                if "mirror" in trial:
                                    gt_left[:] = ground_truth[:, 0]
                                else:
                                    gt_right[:] = ground_truth[:, 0]
                        else:
                            gt_left[:] = ground_truth[:, 0]
                            gt_right[:] = ground_truth[:, 1]
                
                        left_pointing, right_pointing = wrapper.detect_pointing(input_window, max_non_pointing_phase)
                        predicted_frame_count = predicted_frame_count + np.max((left_pointing.raw_labels.shape[0], right_pointing.raw_labels.shape[0]))

                        # check if a hold phase was present, if so, was a hold phase detected correctly, early, or not at all
                        if is_left_pointing_gesture:
                            anyHit, anyMiss, trial_true_positive, trial_false_positive, trial_false_negative, frame_true_positives, handed_frame_true_positives, frame_false_positives, handed_frame_false_positives, frame_false_negatives = pointing_detection(
                                    left_pointing, right_pointing, gt_left, anyHit, anyMiss, 
                                    trial_true_positive, trial_false_positive, trial_false_negative,
                                    frame_true_positives, handed_frame_true_positives, 
                                    frame_false_positives, handed_frame_false_positives, 
                                    frame_false_negatives,
                                    model_classes
                                )
                        elif is_right_pointing_gesture:
                            anyHit, anyMiss, trial_true_positive, trial_false_positive, trial_false_negative, frame_true_positives, handed_frame_true_positives, frame_false_positives, handed_frame_false_positives, frame_false_negatives = pointing_detection(
                                    right_pointing, left_pointing, gt_right, anyHit, anyMiss, 
                                    trial_true_positive, trial_false_positive, trial_false_negative,
                                    frame_true_positives, handed_frame_true_positives, 
                                    frame_false_positives, handed_frame_false_positives, 
                                    frame_false_negatives,
                                    model_classes
                                )
                        else:
                            # TN (No hold phase detected)
                            # FP (Hold Phase detected)
                            anyHit, anyMiss, trial_true_negative, trial_false_positive, frame_true_negatives, handed_frame_true_negatives, frame_false_positives, handed_frame_false_positives = non_pointing_detection(
                                    left_pointing, right_pointing, anyHit, anyMiss, 
                                    trial_true_negative, trial_false_positive, 
                                    frame_true_negatives, handed_frame_true_negatives, 
                                    frame_false_positives, handed_frame_false_positives, 
                                    model_classes
                                )

                        p_bar.advance(w_task)
                    
                    # If pointing is not detected for the trial, treat as a miss
                    if not anyHit and not anyMiss:
                        anyMiss = True

                    trial_metrics["Behaviour"].append(behaviour)

                    trial_metrics["Any Hit"].append(anyHit)
                    trial_metrics["Any Miss"].append(anyMiss)

                    trial_metrics["True Positives"].append(trial_true_positive)
                    trial_metrics["True Negatives"].append(trial_true_negative)
                    trial_metrics["False Positives"].append(trial_false_positive)
                    trial_metrics["False Negatives"].append(trial_false_negative)

                    trial_metrics["Frame-Level TP Rate"].append(frame_true_positives / predicted_frame_count)
                    trial_metrics["Frame-Level TN Rate"].append(frame_true_negatives / predicted_frame_count)
                    trial_metrics["Frame-Level FP Rate"].append(frame_false_positives / predicted_frame_count)
                    trial_metrics["Frame-Level FN Rate"].append(frame_false_negatives / predicted_frame_count)
                    
                    trial_metrics["Handed Frame-Level TP Rate"].append(handed_frame_true_positives / predicted_frame_count)
                    trial_metrics["Handed Frame-Level TN Rate"].append(handed_frame_true_negatives / predicted_frame_count)
                    trial_metrics["Handed Frame-Level FP Rate"].append(handed_frame_false_positives / predicted_frame_count)
                    # trial_metrics["Handed Frame-Level FN Rate"].append(handed_frame_false_negatives / predicted_frame_count)

                    p_bar.advance(t_task)
            
            trial_count = len(trial_metrics["Behaviour"])
            any_hit = np.array(trial_metrics["Any Hit"]).sum()
            any_miss = np.array(trial_metrics["Any Miss"]).sum()
            print(f'  | Any Hit:  {any_hit} ({(any_hit/trial_count)*100:.2f}) -- At least one pointing event detected during pointing')
            print(f'  | Any Miss: {any_miss} ({(any_miss/trial_count)*100:.2f})')

            trial_true_positive = np.array(trial_metrics["True Positives"]).sum()
            trial_true_negatives = np.array(trial_metrics["True Negatives"]).sum()
            trial_false_positive = np.array(trial_metrics["False Positives"]).sum()
            trial_false_negatives = np.array(trial_metrics["False Negatives"]).sum()
            print(f'  | True Positives:  {trial_true_positive} ({(trial_true_positive/trial_count)*100:.2f}) -- Pointing event/s detected during pointing AND not at rest')
            print(f'  | True Negatives:  {trial_true_negatives} ({(trial_true_negatives/trial_count)*100:.2f}) -- Pointing event not detected, where pointing did not occur')
            print(f'  | False Positives: {trial_false_positive} ({(trial_false_positive/trial_count)*100:.2f}) -- Pointing event/s detected during rest or non-pointing gestures')
            print(f'  | False Negatives: {trial_false_negatives} ({(trial_false_negatives/trial_count)*100:.2f}) -- No pointing event/s detected during pointing')
            print()

            # trial_metrics["Frame-Level TP Rate"].append(frame_true_positives / predicted_frame_count)
            # trial_metrics["Frame-Level TN Rate"].append(frame_true_negatives / predicted_frame_count)
            # trial_metrics["Frame-Level FP Rate"].append(frame_false_positives / predicted_frame_count)
            # trial_metrics["Frame-Level FN Rate"].append(frame_false_negatives / predicted_frame_count)
            
            # trial_metrics["Handed Frame-Level TP Rate"].append(handed_frame_true_positives / predicted_frame_count)
            # trial_metrics["Handed Frame-Level TN Rate"].append(handed_frame_true_negatives / predicted_frame_count)
            # trial_metrics["Handed Frame-Level FP Rate"].append(handed_frame_false_positives / predicted_frame_count)

if __name__ == '__main__':
    checkpoint_dir, model_path, architecture, expected_trial_length, input_features, output_features, model_args, trial_limit = process_args()
    try:
        main(checkpoint_dir, model_path, architecture, expected_trial_length, input_features, output_features, model_args, trial_limit)
    except Exception as pkmn_ex:
        trace_file = join(checkpoint_dir, "test_err.log")
        print(f"Unexpected error encountered. Writing trace to: {trace_file}")
        tb = traceback.format_exception(pkmn_ex)
        with open(trace_file, 'a') as err_file:
            err_file.writelines(tb)
            err_file.write("\n")
        print('\n'.join(tb))