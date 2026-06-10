import sys
from os.path import isdir, realpath, dirname, join, basename, isfile, relpath
script_root = dirname(dirname(dirname(realpath(__file__))))
sys.path.insert(1, script_root)

## Util
from rich.progress import Progress, TaskID
from rich.console import Console
from rich.table import Table
from datetime import datetime
import traceback
import sys
import argparse
import datetime
from typing import Callable, Any
from functools import reduce

# Parallel Processing
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Event
from queue import Queue
import signal

## Data
from pathlib import Path
from os import mkdir, listdir
import json
import numpy as np
import pandas as pd
from collections import OrderedDict
from ml.common.pointing_dataset import PointingDataset, PointingDatasetBuilder
from ml.common.core_model_training import ModelKeys, load_input_features, load_output_features, unpack_batch, fill_nan, UPPER_BODY_SKELETON_JOINTS, EASY_NON_POINTING, HARD_NON_POINTING
from ml.detection.detection_model_training import get_features, GraphPointingRecognition, LSTMPointingRecognition, TCNPointingRecognition

## Eval and plotting
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, precision_recall_fscore_support
from scipy.ndimage import median_filter
import matplotlib.pyplot as plt
import matplotlib as mpl

## Models
# from torchsummary import summary
import torch
from hmmlearn.hmm import GaussianHMM

console = Console(width=140)

class PointingDetection():
    def __init__(self, raw_labels, detected_pointing_phases, possible_events, pointing_event):
        self.raw_labels: np.ndarray[int] = raw_labels
        self.detected_pointing_phases: np.ndarray[bool] = detected_pointing_phases
        self.possible_events: np.ndarray[bool] = possible_events
        self.pointing_event: int = pointing_event

class DetectionModel():
    def __init__(self, model_name, window_size, prediction_length):
        self.window_size = window_size
        self.prediction_length = prediction_length
        self.model_name = model_name

    def make_prediction(self, window):
        raise NotImplementedError("Please Implement this method")

class HMMWrapper(DetectionModel):
    def __init__(self, model_path:Path, window_size, prediction_length, covariance_type='diag'):
        super().__init__("HMM", window_size, prediction_length)
        self.model = None
        if isfile(model_path) and "npz" in model_path.suffixes:
            with np.load(model_path) as model_matrices:
                initial_distribution = model_matrices.get("initial_distribution", None)
                normalised_transition_matrix = model_matrices.get("normalised_transition_matrix", None)
                means = model_matrices.get("means", None)
                covariances = model_matrices.get("covariances", None)
                self.input_size = means.shape[1]

                self.model = GaussianHMM(
                    n_components=len(initial_distribution),
                    covariance_type=covariance_type,
                    init_params='', params=''  # do not overwrite our estimates
                )
                self.startprob_ = initial_distribution
                self.transmat_  = normalised_transition_matrix
                self.means_     = means
                self.covars_    = covariances

    @staticmethod
    def nan_strategy(input_features, output_features, gap_fill_log_file, expected_trial_length):
        return lambda df, trial_key, phase_frame_indices: fill_nan(df, input_features, output_features, expected_trial_length, log=(gap_fill_log_file, trial_key) if gap_fill_log_file is not None else gap_fill_log_file, phase_frame_indices=phase_frame_indices)

    # Given a window of input frames, return class probabilities for predicted frames
    def make_prediction(self, window):
        def viterbi_decode(X):
            logprob, states = self.model.decode(X, algorithm='viterbi')
            return logprob, states
        
        def get_class_probabilities(X):
            return self.model.predict_proba(X)
        
        assert window.shape[0] == self.window_size
        assert window.shape[1] == self.input_size

        # logprob, predictions = viterbi_decode(window)
        predictions = get_class_probabilities(window)

        # HMMs predict the state for each input frame in a sequence.
        # Where the sequence starts can affect where it predicts, as such, we may want to give it more frames than we want predicted
        # As such, we only take the prediction_length number of frames from the predictions

        return predictions[:-self.prediction_length]

# If we have already precomputed model output, we can mock the model wrapper, as long as we can call 
class MockWrapper(DetectionModel):
    @staticmethod
    def load_precomputed_model_output(precomputed_output_dir:str|Path, progress:tuple[Progress,TaskID]|None=None):
        grouped_trial_windows = {}
        if isdir(precomputed_output_dir):
            precomputed_trial_data = listdir(precomputed_output_dir)
            if progress is not None:
                progress[0].reset(progress[1], total=len(precomputed_trial_data))
            for f in precomputed_trial_data:
                trial = pd.read_csv(join(precomputed_output_dir, f), index_col=[0,1])
                trial_windows = trial.index.levels[0].tolist()
                trial_key = f.removesuffix("_PC.csv")
                grouped_trial_windows[trial_key] = [
                    trial.loc[i].values for i in trial_windows
                ]
                if progress is not None:
                    progress[0].advance(progress[1])
        return grouped_trial_windows

    '''
        @argument indices: Which indices from the model output should be used (dependent on the hand)
    '''
    def __init__(self, grouped_trial_windows, precomputed_output_dir:Path, output_shape:str, model_params):
        super().__init__(precomputed_output_dir.stem, model_params.get("window_size", 1), model_params.get("predicted_frames", 1))
        self.model = precomputed_output_dir
        self.grouped_trial_windows = grouped_trial_windows
        self.mocked_response = None
        self.indices = None
        self.output_shape = output_shape
        match output_shape:
            case "LEFT":
                self.indices = [0,1,2]
            case "RIGHT":
                self.indices = [3,4,5]
            case _:
                self.indices = [0,1,2,3,4,5]

    def prepare_mock(self, trial_key:str|None=None, window_idx:int|None=None):
        if trial_key is None:
            self.mocked_response = np.zeros((window_idx, 6))
            self.mocked_response[:,[0,3]] = 0.95
            return None
        
        if trial_key not in self.grouped_trial_windows:
            self.mocked_response = None
            return f"Unable to locate precomputed {self.model} data for {trial_key}"
        
        windows = self.grouped_trial_windows[trial_key]
        if len(windows) <= window_idx:
            self.mocked_response = None
            return f"Unable to locate precomputed {self.model} data for window {window_idx} in {trial_key}"
        
        self.mocked_response = windows[window_idx]
        return None

    def make_prediction(self, window):
        if self.output_shape == "JOINT":
            mock_resp = np.zeros((self.mocked_response.shape[0], 5))
            # null is the lowest values for null on the two hands, since the null is derived from the max probability that doesn't belong to the hand
            mock_resp[:, 0] = np.nanmin(self.mocked_response[:, [0,3]])
            mock_resp[:, 1:] = self.mocked_response[:, [1,2,4,5]]
            return mock_resp
        else:
            return self.mocked_response[:, self.indices]
    
    @staticmethod
    def nan_strategy(input_features, output_features, gap_fill_log_file, expected_trial_length):
        return lambda df, trial_key, phase_frame_indices: fill_nan(df, input_features, output_features, expected_trial_length, log=(gap_fill_log_file, trial_key) if gap_fill_log_file is not None else gap_fill_log_file, phase_frame_indices=phase_frame_indices)

class NetworkWrapper(DetectionModel):
    def __init__(self, model: LSTMPointingRecognition | GraphPointingRecognition | TCNPointingRecognition, model_params, model_path, device='cuda:0'):
        self.model = model(None)
        super().__init__(self.model.name if self.model is not None else "NA", model_params.get("window_size", 1), model_params.get("predicted_frames", 1))
        if self.model is not None and model_params is not None and len(model_params) > 0:
            self.model.build_network(model_params)
        else:
            print(f"Unable to load model ({architecture}) or model params ({model_path})")
            exit(3)

        if model_path.name.endswith(".pt2"):
            print(f"Loading checkpoint from: {model_path}")
            checkpoint_data = torch.load(model_path, weights_only=True)
            self.model.load_state_dict(checkpoint_data[ModelKeys.MODEL_WEIGHTS])
            print(f"Model weights loaded for epoch: {checkpoint_data[ModelKeys.EPOCH_NUM]}")
        else:
            print(f"Loading model weights from: {model_path}")
            self.model.load_state_dict(torch.load(model_path, weights_only=True))

        # Disable training specific features (e.g. dropout)
        self.model.eval()
        # disable gradients
        for param in self.model.parameters():
            param.requires_grad_(False)
        
        self.device = device
        self.nan_strategy = self.model.nan_strategy

    # Given a window of input frames, return class probabilities for predicted frames
    def make_prediction(self, window):
        assert window.shape[0] == self.window_size
        assert window.shape[1] == self.model._input_size

        win = torch.tensor(window, device=self.device)
        # we can ignore using padding/packing as there is not need to batch process the input.
        predictions = self.model(win)
        predictions = torch.sigmoid(predictions)

        assert predictions.shape[0] == self.prediction_length

        if predictions is not None:
            if 'cuda' in self.device:
                return predictions.cpu().numpy()
            else:
                return predictions.numpy()
        else:
            return predictions

# TODO - Add decoder to handle two-handed predictions
#   - Treat as is (false positive if predicted on both hands)
#   - Take the first one and ignore the second (pick first one)
#   - Dual detections cancel out
class OutputDecoder():
    def __init__(self, pointing_label:int, description:str):
        self.pointing_label = pointing_label
        self.description = description

    def decode_output(self, prediction_labels) -> PointingDetection:
        raise NotImplementedError("Please Implement this method")
    
class OverlappingPredictionEnsemble(OutputDecoder):
    '''
        Since some models may make predictions for multiple frames, for a given input, we can overlap these to require a min of 2 agreeing predictions.
    '''
    def __init__(self, pointing_label:int, buffer_size:int):
        super().__init__(pointing_label, f"Take the mode prediction for a frame from {buffer_size} predictions for the frame.")
        self.left_buffer = np.zeros(buffer_size)
        self.right_buffer = np.zeros(buffer_size)

class RequirePrecedingStartPhases(OutputDecoder):
    '''
        Rather than accepting hold-phase predictions as they come, enforce that a sequence of start phase predictions have been made before hand.
        Will track previous predictions to do so, as not all models will output greater than the necessary amount of frames.
    '''
    def __init__(self, pointing_label:int, start_phase_threshold:int, distance:int, treat_hold_as_start:bool=False):
        super().__init__(pointing_label, f"Selecting the first detected pointing event, if any, in each processed window, where it is preceded by {start_phase_threshold} predicted START frames within the {distance} frames of the hold frame")
        self.start_phase_threshold = start_phase_threshold
        self.treat_hold_as_start = treat_hold_as_start
        # Will just contain True if frame contained a start phase
        self.buffer = np.zeros(start_phase_threshold+distance, dtype=bool)

    def decode_output(self, prediction_labels) -> PointingDetection:
        buffer_size = self.buffer.shape[0]
        predicted_pointing_class = np.zeros(prediction_labels.shape[0])
        # Will only be enabled if we have a start and hold phase to predict
        predicted_pointing_class[:] = np.argmax(prediction_labels, axis=1)
        hold_prob = prediction_labels[:, self.pointing_label]
        
        detected_pointing_phases = predicted_pointing_class[:] == self.pointing_label
        possible_pointing_events = np.copy(detected_pointing_phases)
        
        # Find frames for which pointing was predicted and adjust for buffer length
        hold_phase_indices = (np.nonzero(possible_pointing_events)[0] + buffer_size).tolist()
        # Get buffer + current predictions
        is_start = np.zeros(buffer_size + predicted_pointing_class.shape[0])
        is_start[:buffer_size] = self.buffer
        is_start[buffer_size:] = (predicted_pointing_class > 0) if self.treat_hold_as_start else (predicted_pointing_class != 0) & (predicted_pointing_class != self.pointing_label) 
        # For each pointing prediction, validate that start_phase_threshold frames were predicted as start phase prior to it
        for idx in hold_phase_indices:
            start_count = np.sum(is_start[idx-buffer_size:idx])
            # Remove pointing detections if there is less than the required number of the start phase being predicted
            if start_count < self.start_phase_threshold:
                possible_pointing_events[idx-buffer_size] = False
        
        # Update buffer with current start phase predictions
        self.buffer = np.array(is_start[is_start.shape[0]-buffer_size:])

        # Extract pointing detection (if any)
        pointing_event = np.nonzero(possible_pointing_events)
        if len(pointing_event) < 1 or pointing_event[0].shape[0] < 1:
            pointing_event = None
        else:
            best = 0
            for i in pointing_event[0]:
                if hold_prob[i] > best:
                    pointing_event = i
                    best = hold_prob[i]

        return PointingDetection(prediction_labels, detected_pointing_phases, possible_pointing_events, pointing_event)

class RequireMinimumHoldDuration(OutputDecoder):
    '''
        Rather than accepting hold-phase predictions as they come, enforce that a sequence of hold phase predictions have been made before hand.
    '''
    def __init__(self, pointing_label:int, threshold:int, hold_phase_count:int, distance:int):
        super().__init__(pointing_label, f"Selecting the first detected pointing event, if any, in each processed window, where it is preceded by {hold_phase_count} predicted HOLD frames within the last {distance} frames")
        self.hold_phase_count = hold_phase_count
        self.threshold = threshold
        self.valid_sequence_mask = np.full(self.hold_phase_count, 1)
        # Will just contain True if frame contained a start phase
        self.buffer = np.zeros(hold_phase_count+distance, dtype=bool)

    def decode_output(self, prediction_labels) -> PointingDetection:
        buffer_size = self.buffer.shape[0]
        predicted_pointing_class = np.zeros(prediction_labels.shape[0])
        # Will only be enabled if we have a start and hold phase to predict
        if prediction_labels.ndim == 1 or prediction_labels.shape[1] == 1:
            predicted_pointing_class[:] = np.rint(prediction_labels).astype(int)
            detected_pointing_phases = (prediction_labels[:, self.pointing_label] >= self.threshold)
            hold_prob = prediction_labels
        else:
            predicted_pointing_class[:] = np.argmax(prediction_labels, axis=1)
            detected_pointing_phases = (predicted_pointing_class[:] == self.pointing_label) & (prediction_labels[:, self.pointing_label] >= self.threshold)
            hold_prob = prediction_labels[:, self.pointing_label]
        possible_pointing_events = np.copy(detected_pointing_phases)
        
        # Find frames for which pointing was predicted and adjust for buffer length
        hold_phase_indices = (np.nonzero(possible_pointing_events)[0] + buffer_size).tolist()
        # Get buffer + current predictions
        is_hold = np.zeros(buffer_size + possible_pointing_events.shape[0])
        is_hold[:buffer_size] = self.buffer
        is_hold[buffer_size:] = possible_pointing_events # We will include hold and hold phases (we should allow pointing if multiple pointing precedes current)
        # For each pointing prediction, validate that hold_phase_threshold frames were predicted as hold phase prior to it
        for idx in hold_phase_indices:
            found_hold_sequences = np.correlate(is_hold[idx-buffer_size:idx] > 0, self.valid_sequence_mask) == self.hold_phase_count
            # Remove pointing detections if there is less than the required number of the hold phase being predicted
            if not np.any(found_hold_sequences):
                possible_pointing_events[idx-buffer_size] = 0
        
        # Update buffer with current hold phase predictions
        self.buffer = np.array(is_hold[is_hold.shape[0]-buffer_size:])

        # Extract pointing detection (if any)
        pointing_event = np.nonzero(possible_pointing_events)
        if len(pointing_event) < 1 or pointing_event[0].shape[0] < 1:
            pointing_event = None
        else:
            best = 0
            for i in pointing_event[0]:
                if hold_prob[i] > best:
                    pointing_event = i
                    best = hold_prob[i]

        return PointingDetection(prediction_labels, detected_pointing_phases, possible_pointing_events, pointing_event)

class RequirePrecedingStartPhasesWithThreshold(OutputDecoder):
    '''
        Rather than accepting hold-phase predictions as they come, enforce that a sequence of start phase predictions have been made before hand.
        Will track previous predictions to do so, as not all models will output greater than the necessary amount of frames.
    '''
    def __init__(self, pointing_label:int, threshold:float, start_phase_count:int, distance:int, treat_hold_as_start:bool=False, start_threshold:float|None=None):
        super().__init__(pointing_label, f"Selecting the first detected pointing event, if any, in each processed window, where it is preceded by {start_phase_count} predicted START frames within the last {distance} frames")
        self.start_phase_count = start_phase_count
        self.threshold = threshold
        self.treat_hold_as_start = treat_hold_as_start
        self.start_threshold=start_threshold

        # Will just contain True if frame contained a start phase
        self.buffer = np.zeros(start_phase_count+distance, dtype=bool)

    def decode_output(self, prediction_labels) -> PointingDetection:
        buffer_size = self.buffer.shape[0]
        predicted_pointing_class = np.zeros(prediction_labels.shape[0])
        detected_pointing_phases = np.zeros(prediction_labels.shape[0], dtype=bool)
        # Will only be enabled if we have a start and hold phase to predict
        predicted_pointing_class[:] = np.argmax(prediction_labels, axis=1)
        # detected_pointing_phases[:] = (predicted_pointing_class[:] == self.pointing_label) & (prediction_labels[:, self.pointing_label] >= self.threshold)
        detected_pointing_phases[:] = (prediction_labels[:, self.pointing_label] >= self.threshold)
        hold_prob = prediction_labels[:, self.pointing_label]
        possible_pointing_events = np.copy(detected_pointing_phases)
        
        # Find frames for which pointing was predicted and adjust for buffer length
        hold_phase_indices = (np.nonzero(possible_pointing_events)[0] + buffer_size).tolist()
        # Get buffer + current predictions
        is_start = np.zeros(buffer_size + predicted_pointing_class.shape[0])
        is_start[:buffer_size] = self.buffer
        if self.treat_hold_as_start:
            if self.start_threshold is not None:
                is_start[buffer_size:] = (predicted_pointing_class[:] == self.pointing_label-1) | ((predicted_pointing_class[:] == self.pointing_label) & (prediction_labels[:, self.pointing_label-1] >= self.start_threshold))
            else:
                is_start[buffer_size:] = (predicted_pointing_class[:] > 0)
        else:
            is_start[buffer_size:] = ((predicted_pointing_class[:] == self.pointing_label-1) | (prediction_labels[:, self.pointing_label-1] >= self.start_threshold)) if self.start_threshold is not None else (predicted_pointing_class[:] == self.pointing_label-1)
        # For each pointing prediction, validate that start_phase_count frames were predicted as start phase prior to it
        for idx in hold_phase_indices:
            start_count = np.sum(is_start[idx-buffer_size:idx])
            # Remove pointing detections if there is less than the required number of the start phase being predicted
            if start_count < self.start_phase_count:
                possible_pointing_events[idx-buffer_size] = False
        
        # Update buffer with current start phase predictions
        self.buffer = np.array(is_start[is_start.shape[0]-buffer_size:])

        # Extract pointing detection (if any)
        pointing_event = np.nonzero(possible_pointing_events)
        if len(pointing_event) < 1 or pointing_event[0].shape[0] < 1:
            pointing_event = None
        else:
            best = 0
            for i in pointing_event[0]:
                if hold_prob[i] > best:
                    pointing_event = i
                    best = hold_prob[i]

        return PointingDetection(prediction_labels, detected_pointing_phases, possible_pointing_events, pointing_event)
    
class RequireContiguousPrecedingStartPhases(OutputDecoder):
    '''
        Rather than accepting hold-phase predictions as they come, enforce that a sequence of start phase predictions have been made before hand.
        Will track previous predictions to do so, as not all models will output greater than the necessary amount of frames.
    '''
    def __init__(self, pointing_label:int, threshold:float, min_start_sequence_length:int, distance:int, treat_hold_as_start:bool=False, start_threshold:float|None=None):
        super().__init__(pointing_label, f"Selecting the first detected pointing event, if any, in each processed window, where it is preceded by {min_start_sequence_length} predicted START frames within {distance} frames")
        self.threshold = threshold
        self.start_threshold = start_threshold
        self.min_start_sequence_length = min_start_sequence_length
        self.valid_sequence_mask = np.full(self.min_start_sequence_length, 1)
        self.treat_hold_as_start = treat_hold_as_start
        # Will just contain True if frame contained a start phase
        self.buffer = np.zeros(min_start_sequence_length+distance, dtype=bool)

    def decode_output(self, prediction_labels) -> PointingDetection:
        buffer_size = self.buffer.shape[0]
        predicted_pointing_class = np.zeros(prediction_labels.shape[0])
        detected_pointing_phases = np.zeros(prediction_labels.shape[0], dtype=bool)
        # Will only be enabled if we have a start and hold phase to predict
        predicted_pointing_class[:] = np.argmax(prediction_labels, axis=1)
        # detected_pointing_phases[:] = (predicted_pointing_class[:] == self.pointing_label) & (prediction_labels[:, self.pointing_label] >= self.threshold)
        detected_pointing_phases[:] = (prediction_labels[:, self.pointing_label] >= self.threshold)
        hold_prob = prediction_labels[:, self.pointing_label]
        possible_pointing_events = np.copy(detected_pointing_phases)
        pointing_event = None
        # Find frames for which pointing was predicted and adjust for buffer length
        hold_phase_indices = (np.nonzero(possible_pointing_events)[0] + buffer_size).tolist()
        if len(hold_phase_indices) > 0:
            # Get buffer + current predictions
            is_start = np.zeros(buffer_size + predicted_pointing_class.shape[0])
            is_start[:buffer_size] = self.buffer
            if self.treat_hold_as_start:
                if self.start_threshold is not None:
                    # is_start[buffer_size:] = (predicted_pointing_class[:] == self.pointing_label-1) | ((predicted_pointing_class[:] == self.pointing_label) & (prediction_labels[:, self.pointing_label-1] >= self.start_threshold))
                    is_start[buffer_size:] = (prediction_labels[:, self.pointing_label-1] >= self.start_threshold) | ((predicted_pointing_class[:] == self.pointing_label) & (prediction_labels[:, self.pointing_label-1] >= (self.start_threshold/2)))
                else:
                    is_start[buffer_size:] = (predicted_pointing_class[:] > 0)
            else:
                # is_start[buffer_size:] = ((predicted_pointing_class[:] == self.pointing_label-1) | (prediction_labels[:, self.pointing_label-1] >= self.start_threshold)) if self.start_threshold is not None else (predicted_pointing_class[:] == self.pointing_label-1)
                is_start[buffer_size:] = (prediction_labels[:, self.pointing_label-1] >= self.start_threshold) if self.start_threshold is not None else (predicted_pointing_class[:] == self.pointing_label-1)
            # For each pointing prediction, validate that start_phase_count frames were predicted as start phase prior to it
            # smoothed = median_filter(is_start, 3)
            for idx in hold_phase_indices:
                # found_start_sequences = np.correlate(smoothed[idx-buffer_size:idx] > 0, self.valid_sequence_mask) >= self.min_start_sequence_length
                found_start_sequences = np.correlate(is_start[idx-buffer_size:idx] > 0, self.valid_sequence_mask) >= self.min_start_sequence_length
                # Remove pointing detections if there is less than the required number of the start phase being predicted
                if not np.any(found_start_sequences):
                    possible_pointing_events[idx-buffer_size] = False
            
            # Update buffer with current start phase predictions
            self.buffer = np.array(is_start[is_start.shape[0]-buffer_size:])

            # Extract pointing detection (if any)
            pointing_event = np.nonzero(possible_pointing_events)
            if len(pointing_event) < 1 or pointing_event[0].shape[0] < 1:
                pointing_event = None
            else:
                best = 0
                for i in pointing_event[0]:
                    if hold_prob[i] > best:
                        pointing_event = i
                        best = hold_prob[i]

        return PointingDetection(prediction_labels, detected_pointing_phases, possible_pointing_events, pointing_event)

class NaiveModelHeuristics(OutputDecoder):
    def __init__(self, pointing_label:int):
        super().__init__(pointing_label, f"Selecting the first detected pointing event, if any, in each processed window. Requires pointing class ({pointing_label}) to have greatest class probability")
        
    # Find the first pointing frame
    def decode_output(self, prediction_labels) -> PointingDetection:
        is_pointing = np.zeros(prediction_labels.shape[0])
        if prediction_labels.ndim == 1 or prediction_labels.shape[1] == 1:
            is_pointing[:] = np.rint(prediction_labels).astype(int)
            hold_prob = prediction_labels
        else:
            is_pointing[:] = np.argmax(prediction_labels, axis=1)
            hold_prob = prediction_labels[:, self.pointing_label]

        detected_pointing_phases = is_pointing[:] == self.pointing_label

        pointing_event = np.nonzero(detected_pointing_phases)
        if len(pointing_event) < 1 or pointing_event[0].shape[0] < 1:
            pointing_event = None
        else:
            best = 0
            for i in pointing_event[0]:
                if hold_prob[i] > best:
                    pointing_event = i
                    best = hold_prob[i]

        return PointingDetection(prediction_labels, detected_pointing_phases, detected_pointing_phases, pointing_event)

class PointingClassThresholdHeuristics(OutputDecoder):
    def __init__(self, pointing_label:int, threshold:float):
        super().__init__(pointing_label, f"Selecting the first detected pointing event, if any, in each processed window. Requires pointing class ({pointing_label}) to have greatest class probability and that the probability is above {threshold}")
        self.threshold = threshold

    # Find the first pointing frame with a class probability exceeding the given threshold
    def decode_output(self, prediction_labels) -> PointingDetection:
        is_pointing = np.zeros(prediction_labels.shape[0])
        if prediction_labels.ndim == 1 or prediction_labels.shape[1] == 1:
            is_pointing[:] = prediction_labels
            hold_prob = prediction_labels
        else:
            pointing_class_most_likely = np.argmax(prediction_labels, axis=1) == self.pointing_label
            is_pointing[pointing_class_most_likely] = prediction_labels[pointing_class_most_likely, self.pointing_label]
            hold_prob = prediction_labels[:, self.pointing_label]

        # detected_pointing_phases = is_pointing[:] >= self.threshold
        detected_pointing_phases = prediction_labels[:, self.pointing_label] >= self.threshold

        pointing_event = np.nonzero(detected_pointing_phases)
        if len(pointing_event) < 1 or pointing_event[0].shape[0] < 1:
            pointing_event = None
        else:
            best = 0
            for i in pointing_event[0]:
                if hold_prob[i] > best:
                    pointing_event = i
                    best = hold_prob[i]

        return PointingDetection(prediction_labels, detected_pointing_phases, detected_pointing_phases, pointing_event)

# TODO
# - Add pointing detection cool down, e.g. ignore subsequent pointing events if detected within x frames
class FreePointDetection():
    FIRST_EVENT = "FIRST"
    HIGHEST_CONFIDENCE = "CONFIDENCE"
    OMIT = "OMIT"

    @staticmethod
    def get_feature_indices(input_features: list[str]) -> list[int]:
        provided_joints = set([j for j in UPPER_BODY_SKELETON_JOINTS if f"{j} Y" in set(input_features)])
        feature_indices = []

        for idx, j in enumerate(input_features):
            joint_split = j.split(" ")
            joint = joint_split[0]
            if len(joint_split) > 1 and joint in provided_joints and joint_split[1] == "Y":
                feature_indices.append(idx)

        return feature_indices
    
    @staticmethod
    def mirror_input(window: np.ndarray, feature_indices: list[int]) -> np.ndarray:
        mirrored_window = np.copy(window)
        mirrored_window[:, feature_indices] = -mirrored_window[:, feature_indices]
        return mirrored_window
    
    def free(self):
        if self.detection_model is not None:
            del self.detection_model
        if self.left_handed_detection_model is not None:
            del self.left_handed_detection_model
        if self.right_handed_detection_model is not None:
            del self.right_handed_detection_model
        if self.internal_pool:
            self.pool.shutdown()

    def __init__(self, detection_models:list[Callable[[],DetectionModel]], output_decoder_builder:Callable[[],OutputDecoder], input_features, class_sizes, pointing_class:int, resample:int, one_handed=False, two_hand_strategy:str|None=None, pool:ThreadPoolExecutor|None=None):
        self.two_hand_strategy = two_hand_strategy
        self.internal_pool = False
        if len(detection_models) > 1 and not one_handed:
            self.detection_model = None
            self.left_handed_detection_model = detection_models[0]()
            self.right_handed_detection_model = detection_models[1]()
            self.feature_indices = self.get_feature_indices(input_features)
            self.prediction_length = self.left_handed_detection_model.prediction_length
            if pool is None:
                self.pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="Detection")
                self.internal_pool = True
            else:
                self.pool = pool
        else:
            self.detection_model = detection_models[0]()
            self.left_handed_detection_model = None
            self.right_handed_detection_model = None
            self.prediction_length = self.detection_model.prediction_length
            self.pool = None

        self.left_output_decoder = output_decoder_builder()
        self.right_output_decoder = output_decoder_builder()
        self.input_feature_count = len(input_features)
        self.class_sizes = class_sizes
        self.pointing_class = pointing_class
        self.one_handed = one_handed
        frame_ms = 10*resample
        selection_time_min = 728.61 - 105.63 # median and IQR of the start phase in Casual Pointing from (Whiffing. J, et. al, 2025)
        event_buffer_len = int(np.ceil(selection_time_min / (frame_ms * self.prediction_length))) # get the number of windows that represents the 'minimum' selection duration
        self.event_buffer = np.zeros(event_buffer_len)
        model_description = f"using an underlying {'1' if one_handed else '2'} handed {self.detection_model.model_name} model" if self.detection_model is not None else f"using 2 underlying (Left: {self.left_handed_detection_model.model_name}, Right: {self.right_handed_detection_model.model_name}) models, one for each hand"
        self.description = f"{self.left_output_decoder.description}\n\t{model_description}"

    def detect_pointing(self, window) -> tuple[PointingDetection|None, PointingDetection|None]:
        def concurrent_detection(model: DetectionModel, window: np.ndarray, is_left_hand: bool):
            return is_left_hand, model.make_prediction(window)

        left_predictions = None
        right_predictions = None

        if self.detection_model is None:
            right_win = window

            left_win = self.mirror_input(window, self.feature_indices)
            futures = [
                self.pool.submit(concurrent_detection, self.left_handed_detection_model, left_win, True),
                self.pool.submit(concurrent_detection, self.right_handed_detection_model, right_win, False)
            ]
            for prediction in as_completed(futures):
                hand, p = prediction.result()
                if hand:
                    left_predictions = p
                else:
                    right_predictions = p

        else:
            predictions = self.detection_model.make_prediction(window)
            assert predictions.shape[0] == self.detection_model.prediction_length
            if len(self.class_sizes) > 1:
                left_size = self.class_sizes[0]
                right_size = self.class_sizes[1]
                # print(f"splitting model output - Left: {left_size}, Right: {right_size}")
                if left_size > 2:
                    left_predictions = np.zeros((predictions.shape[0], left_size)) if self.one_handed else predictions[:, :left_size]
                else:
                    left_predictions = np.zeros(predictions.shape[0]) if self.one_handed else predictions[:, 0]
                # print(f"Left Predictions: {left_predictions.shape}")
                if self.one_handed:
                    right_predictions = predictions 
                else:
                    right_predictions = predictions[:, left_size:] if right_size > 2 else predictions[:, left_size]
                # print(f"Right Predictions: {right_predictions.shape}")
                    
            else:
                # joint labels (5 classes)
                left_predictions = np.zeros((predictions.shape[0], 3))
                left_predictions[:, 1:] = predictions[:, 1:3]
                left_predictions[:, 0] = np.max(predictions[:, [0,3,4]], axis=1)

                right_predictions = np.zeros((predictions.shape[0], 3))
                right_predictions[:, 1:] = predictions[:, 3:]
                right_predictions[:, 0] = np.max(predictions[:, [0,1,2]], axis=1)

        # TODO - Ideally, once frames are labelled, post-hoc processing should be handled in another thread, processing off a queue.
        #   Detected pointing frames should then also be sent over queue to be processed for vector estimation
        left_pointing = None
        right_pointing = None
        if (left_predictions is not None or not self.one_handed) and right_predictions is not None:
            # We have 2 of these in case there is an internal state to the decoder, that shouldn't be shared between hands
            if not self.one_handed:
                left_pointing = self.left_output_decoder.decode_output(left_predictions)
            right_pointing = self.right_output_decoder.decode_output(right_predictions)
        else:
            print("Unable to make predictions with given input")
        
        # Return details on detected pointing gestures (_pointing is None if no pointing detected) and phase labels (_predictions, possibly smoothed after heuristics)

        if left_pointing is not None and right_pointing is not None:
            if left_pointing.pointing_event is not None and right_pointing.pointing_event is not None:
                # how to choose the correct event
                match self.two_hand_strategy:
                    case self.FIRST_EVENT:
                        # Pick first
                        if left_pointing.pointing_event < right_pointing.pointing_event:
                            right_pointing.pointing_event = None
                        else:
                            left_pointing.pointing_event = None

                    case self.HIGHEST_CONFIDENCE:
                        if left_pointing.raw_labels[left_pointing.pointing_event, self.pointing_class] > right_pointing.raw_labels[left_pointing.pointing_event, self.pointing_class]:
                            right_pointing.pointing_event = None
                        else:
                            left_pointing.pointing_event = None

                    case self.OMIT: # OMIT
                        # Find the next valid event
                        next_lefts = None
                        next_rights = None
                        if left_pointing.pointing_event < left_pointing.possible_events.shape[0]-1:
                            next_lefts = np.nonzero(left_pointing.possible_events[left_pointing.pointing_event+1:])
                            if next_lefts[0].shape[0] < 1:
                                next_lefts = None
                            else:
                                next_lefts = next_lefts[0]
                        if right_pointing.pointing_event < right_pointing.possible_events.shape[0]-1:
                            next_rights = np.nonzero(right_pointing.possible_events[right_pointing.pointing_event+1:])
                            if next_rights[0].shape[0] < 1:
                                next_rights = None
                            else:
                                next_rights = next_rights[0]
                        
                        if next_lefts is not None and next_rights is not None:
                            for i in range(max(next_lefts.shape[0], next_lefts.shape[0])):
                                l = next_lefts[i] if i < next_lefts.shape[0] else left_pointing.possible_events.shape[0]+1
                                r = next_rights[i] if i < next_rights.shape[0] else right_pointing.possible_events.shape[0]+1
                                if l == r:
                                    continue
                                
                                if l < r:
                                    left_pointing.pointing_event = l
                                    right_pointing.pointing_event = None
                                else:
                                    left_pointing.pointing_event = None
                                    right_pointing.pointing_event = r
                                break
                    case _:
                        # Do nothing
                        pass

            if left_pointing.pointing_event is not None and np.any(self.event_buffer[:] > left_pointing.raw_labels[left_pointing.pointing_event, self.pointing_class]):
                left_pointing.pointing_event = None
            if right_pointing.pointing_event is not None and np.any(self.event_buffer[:] > right_pointing.raw_labels[right_pointing.pointing_event, self.pointing_class]):
                right_pointing.pointing_event = None
            
            self.event_buffer[:self.event_buffer.shape[0]-1] = self.event_buffer[1:]
            self.event_buffer[-1] = np.max([
                0. if left_pointing.pointing_event is None else left_pointing.pointing_event, 
                0. if right_pointing.pointing_event is None else right_pointing.pointing_event
            ])
                        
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
    parser.add_argument("--workers", type=int, nargs="?",   help="How many configs to evaluate simultaneously. Default=6", default=6)
    parser.add_argument("--precomputed", help="Should this be evaluated against precomputed model output?", default=False, action='store_const', const=True)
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

    return checkpoint_dir, checkpoint_path, architecture, expected_trial_length, input_feature_lists, output_features, model_args, -1 if args.trial_limit < 0 else args.trial_limit/100., args.workers, args.precomputed

def load_dataset(trials, input_features, output_features, expected_trial_length, model_params, nan_strategy):
    # right_handed_data = lambda _, trial_annotations: trial_annotations[PointingDatasetBuilder.POINTING_HAND] == "RIGHT"
    
    data_cache = OrderedDict()
    test_dataset_builder = PointingDatasetBuilder(
        model_args.training_data_dir,
        data_cache,
        nan_strategy(input_features, output_features, None, expected_trial_length),
        lambda df, _: get_features(df, input_features, output_features, model_params.get("window_size", expected_trial_length // model_args.resample) if (model_args.lstm or model_args.padding_allowed) else None, model_params.get("predicted_frames", -1), cadence=model_args.resample), 
        model_params.get("predicted_frames", -1), 
        model_params.get("window_size", -1), 
        8000,
        allow_padded_trials=model_args.padding_allowed,
        frame_restrictions=PointingDatasetBuilder.ANY_PHASE,
        overlapping=True,
        omit_nearby_windows=False,
        sample_rate=model_args.resample,
        trials=trials
    )
    with Progress(transient=True) as p_bar:
        lpocv_dataset, lpocv_dataset_breakdown, lpocv_excluded_breakdown = test_dataset_builder.build(progress_bar=p_bar, workers=16, log_file="")

    return lpocv_dataset, lpocv_dataset_breakdown, lpocv_excluded_breakdown

## Classical ML
def load_hmm(model_path, checkpoint_dir, output_class_sizes): # hidden markov model
    model_params_path = join(checkpoint_dir, "hyperparams.json")
    model_params = {}
    if isfile(model_params_path):
        with open(model_params_path, 'r') as model_params_file:
            model_params = json.load(model_params_file)

    if not isfile(model_path):
        print(f"Unable to locate HMM model at: {model_path}")
        return None
    
    # default to 1sec input with 0.2sec output
    hmm = lambda model_path=model_path, model_params=model_params: HMMWrapper(model_path, model_params.get("window_size", 20), model_params.get("predicted_frames", 4), model_params.get("covariance_type", "diag"))
    assert hmm.model.n_components == output_class_sizes[0]
    return hmm, model_params, HMMWrapper.nan_strategy
    

def load_adt(model_path, hyper_params, args): # adaboosted decision tree
    pass

def load_mock(model_name, checkpoint_dir, output_class_sizes, precomputed):
    output_channels = reduce(lambda x, y: x + y, output_class_sizes)
    model_params_path = join(checkpoint_dir, "hyperparams.json")
    model_params = {}
    if isfile(model_params_path):
        with open(model_params_path, 'r') as model_params_file:
            model_params = json.load(model_params_file)
    model_params = model_params | {"output_channels": output_channels}
    output_shape = "BOTH"
    match output_channels:
        case 3:
            output_shape = "LEFT" if "Left" in model_name else "RIGHT"
        case 5:
            output_shape = "JOINT"
        case 6:
            output_shape = "BOTH"
    model = lambda trials=precomputed[0], precomp_dir=precomputed[1], output_shape=output_shape, model_params=model_params: MockWrapper(trials, precomp_dir, output_shape, model_params)

    return model, model_params, MockWrapper.nan_strategy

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
            model = LSTMPointingRecognition
        case "TCN":
            model = TCNPointingRecognition
        case "STGCN":
            model = GraphPointingRecognition
    nan_strat = model.nan_strategy
    model = lambda model=model, model_params=model_params, model_path=model_path: NetworkWrapper(model, model_params, model_path)
    return model, model_params, nan_strat

def load_model_and_dataset(checkpoint_dir, trials, model_path, architecture, expected_trial_length, input_features, output_features, args, trial_limit, precomputed):
    '''
        Load the model from the provided checkpoint path
    '''

    output_feature_names = [x[0] for x in output_features]
    output_class_sizes = [x[1] for x in output_features] # drop the weights, Assume same class count for each output

    pointing_class = 2
    using_joint_classes = output_feature_names[0] in ["HANDED_IS_POINTING_PHASE", "HANDED_POINTING_PHASE_NUMERIC"]
    if output_class_sizes[0] == 2 or (output_class_sizes[0] == 3 and using_joint_classes):
        pointing_class = 1
    
    console.log(f"Detected model class count: {output_class_sizes} with pointing class: {pointing_class}")
    
    models = []
    model_params = None
    nan_strategy = None
    # load 2 instances of the model (one for each hand) if only trained on the right handed data
    for model_name in (["Left Hand Model", "Right Hand Model"] if args.one_handed else ["Two Handed Model"]):
        print(f"Loading {model_name}")
        match architecture:
            case "LSTM" | "TCN" | "STGCN":
                model, model_params, nan_strat = load_nn(model_path, checkpoint_dir, architecture, output_class_sizes)
            case "HMM":
                model, model_params, nan_strat = load_hmm(model_path, checkpoint_dir, output_class_sizes)
            case "ADT":
                model, model_params, nan_strat = load_adt()
            case "PRECOMPUTED":
                model, model_params, nan_strat = load_mock(model_name, checkpoint_dir, output_class_sizes, precomputed)
        models.append(model)
        if nan_strategy is None:
            nan_strategy = nan_strat
        
    if "input_features" in model_params:
        input_features = model_params["input_features"]

    lpocv_dataset, _lpocv_dataset_breakdown, _lpocv_excluded_breakdown = load_dataset(trials, input_features, output_feature_names, expected_trial_length, model_params, nan_strategy)

    return models, model_params, lpocv_dataset, input_features, output_class_sizes, pointing_class, using_joint_classes

# TODO
#   For a given model, evaluate accuracy metrics.
#   - Per Window Metrics (Any-Hit Rate vs False Positive Rate) 
#       While it would be good to have a model that is good per-frame, this isn't strictly necessary for practical use.
#       In order to process a pointing gesture, what we need is to accurately detect at least 'one' valid pointing frame, with a low false-positive rate.
#       As such, for each window, we should evaluate:
#           - If a pointing frame was present, was a valid pointing prediction also made?
#           - What is the false-positive rate for the hold-phase?
#       A good model will have a low FP and detect at least one hold-phase per pointing gesture.
#       To complement this, we could also look at the start-phase accuracy. If this is good, we can use as a prior/predicate for detecting pointing
#        gestures, e.g. a hold-phase must be detected within x frames of a window containing >70% Start phase, or other similar heuristics.
# Success Latency
#   - How delayed is the Hold phase hit after pointing starts
def evaluate_detection(
        model:FreePointDetection, using_joint_classes: bool, pointing_class: int,
        dataset:PointingDataset, trials:dict[str,tuple[dict[str,Any],list[tuple[int,int,int]]]], 
        p_bar:Progress, accepted_gt_pointing_labels:list[int], distance:int, fold_idx:int, 
        use_precomputed:bool=False, exit_event:Event|None = None
    ):
    # TP (I) - Pointing detected only during the hold phase of a pointing gesture
    # TP (I) - Pointing detected only during the hold phase of a pointing gesture
    # FP (I) - Pointing detected in non-pointing phase of a pointing gesture (early or late detection)
    # FP (II) - Pointing detected in non-pointing phase of a pointing gesture (early or late detection)
    def pointing_detection_accuracy(
            on_hand:PointingDetection, off_hand:PointingDetection, gt:np.ndarray, accepted_gt_pointing_labels:list[int], distance:int,
            any_hit:bool, true_positives_i:bool, true_positives_ii:bool, false_positives_i:bool, false_positives_ii:bool,
            handed_frame_tp_rate:int, handed_frame_fp_rate:int, handed_frame_tn_rate:int, handed_frame_fn_rate:int, pointing_frames:int,
            latency_succeeded:list[int], latency_failed:list[int], hold_frames: tuple[int,int], window_start:int,
            fpi_class_probs, fpii_class_probs, tpi_class_probs, tpii_class_probs, fn_class_probs
        ):
        
        accepted_pointing_frames = np.isin(gt, accepted_gt_pointing_labels)
        actual_pointing_frames = (gt == pointing_class)
        pointing_frames = pointing_frames + np.sum(actual_pointing_frames)
        non_pointing_frames = ~actual_pointing_frames
        on_hand_non_pointing_frames = ~on_hand.detected_pointing_phases
        off_hand_non_pointing_frames = ~off_hand.detected_pointing_phases

        # During Pointing (only pointing frames relevant)
        # Pointing detected when it occurs
        handed_frame_tp_rate = handed_frame_tp_rate + np.sum(
            actual_pointing_frames & (on_hand.detected_pointing_phases & off_hand_non_pointing_frames)
        )
        # During Pointing and wrong hand, or outside pointing and pointing hand (all frames relevant)
        # Pointing detected when it didn't
        handed_frame_fp_rate = handed_frame_fp_rate + np.sum(
            off_hand.detected_pointing_phases | (non_pointing_frames & on_hand.detected_pointing_phases)
        )
        # During Non-Pointing (only care about non-pointing frames)
        # No pointing detected while not pointing
        handed_frame_tn_rate = handed_frame_tn_rate + np.sum(
            non_pointing_frames & (off_hand_non_pointing_frames & on_hand_non_pointing_frames)
        )
        # During pointing (only pointing frames relevant)
        # No pointing detected when pointing occurred
        handed_frame_fn_rate = handed_frame_fn_rate + np.sum(
            actual_pointing_frames & (on_hand_non_pointing_frames & off_hand_non_pointing_frames)
        )

        if on_hand.pointing_event is not None:
            raw_labels = np.concat((
                on_hand.raw_labels[on_hand.pointing_event, :],
                np.zeros(on_hand.raw_labels.shape[1]) if off_hand is None else off_hand.raw_labels[on_hand.pointing_event, :]
            ), axis=0)
            raw_labels = raw_labels.reshape(1, raw_labels.shape[0])

            trial_frame = window_start + (on_hand.pointing_event*5)
            # Pointing is detected
            if accepted_pointing_frames[on_hand.pointing_event] or (hold_frames[0] <= trial_frame <= hold_frames[1]+(distance*5)):
                any_hit = True
                latency_succeeded.append(trial_frame-hold_frames[0])
                if not false_positives_i:
                    true_positives_i = True
                    tpi_class_probs.append(raw_labels)
                if not false_positives_ii:
                    tpii_class_probs.append(raw_labels)
                    true_positives_ii = True
            else:
                false_positives_i = True
                fpi_class_probs.append(raw_labels)
                false_positives_ii = True
                fpii_class_probs.append(raw_labels)
                true_positives_i = False
                true_positives_ii = False
                if trial_frame <= hold_frames[0]:
                    latency = trial_frame-hold_frames[0]
                elif trial_frame >= hold_frames[1]:
                    latency = trial_frame-hold_frames[1]
                    if latency < 1:
                        latency = 1
                else:
                    latency = -300
                    # print(f"What? {hand} | {hold_frames[0]} -> {hold_frames[1]} | {trial_frame}({window_start}, {on_hand.pointing_event}) | {gt[on_hand.pointing_event]} in {accepted_gt_pointing_labels} ({accepted_pointing_frames[on_hand.pointing_event]}, {gt}) | {latency}")
                # if latency < 0 and latency > -distance:
                    # print(f"What? {hand} | {hold_frames[0]} -> {hold_frames[1]} | {trial_frame}({window_start}, {on_hand.pointing_event}) | {gt[on_hand.pointing_event]} in {accepted_gt_pointing_labels} ({accepted_pointing_frames[on_hand.pointing_event]}, {gt}) | {latency}")

                latency_failed.append(latency)
        elif on_hand is not None and off_hand is not None and accepted_pointing_frames.shape[0] > 0:
            missing_holds = np.concat((
                on_hand.raw_labels[accepted_pointing_frames, :],
                off_hand.raw_labels[accepted_pointing_frames, :]
            ), axis=(1 if accepted_pointing_frames.shape[0]>1 else 0))
            if missing_holds.ndim < 2:
                missing_holds = missing_holds.reshape(1, missing_holds.shape[0])
            fn_class_probs.append(missing_holds)

        if off_hand.pointing_event is not None:
            false_positives_ii = True
            raw_labels = np.concat((
                off_hand.raw_labels[off_hand.pointing_event, :],
                np.zeros(off_hand.raw_labels.shape[1]) if on_hand is None else on_hand.raw_labels[off_hand.pointing_event, :]
            ), axis=0)

            raw_labels = raw_labels.reshape(1, raw_labels.shape[0])
            fpii_class_probs.append(raw_labels)
            true_positives_ii = False
            # trial_frame = window_start + (off_hand.pointing_event*5)
            # if trial_frame <= hold_frames[0]:
            #     latency_failed.append(trial_frame-hold_frames[0])
            # else:
            #     delay = trial_frame-hold_frames[1]
            #     latency_failed.append(delay if delay > 0 else 1)

        return any_hit, true_positives_i, true_positives_ii, false_positives_i, false_positives_ii, handed_frame_tp_rate, handed_frame_fp_rate, handed_frame_tn_rate, handed_frame_fn_rate, pointing_frames
    
    # FP (III) - Pointing detected in non-pointing gesture
    def non_pointing_detection_accuracy(
            left_hand:PointingDetection, right_hand:PointingDetection,
            false_positives_iii:bool, handed_frame_fp_rate:int, handed_frame_tn_rate:int, 
            within_latency:list[int], without_latency: list[int], gesture_frames: tuple[int,int], window_start:int,
            fpiii_class_probs, tn_class_probs
        ):
        left_hand_non_pointing_frames = ~left_hand.detected_pointing_phases
        right_hand_non_pointing_frames = ~right_hand.detected_pointing_phases

        handed_frame_tn_rate = handed_frame_tn_rate + np.sum(
            (right_hand_non_pointing_frames & left_hand_non_pointing_frames)
        )
        handed_frame_fp_rate = handed_frame_fp_rate + np.sum(
            (right_hand.detected_pointing_phases | left_hand.detected_pointing_phases)
        )
        
        trial_frame = None
        if left_hand.pointing_event is not None or right_hand.pointing_event is not None:
            false_positives_iii = True
            raw_labels = np.concat(
                (
                    np.zeros(left_hand.raw_labels.shape[1]) if left_hand.pointing_event is None else left_hand.raw_labels[left_hand.pointing_event, :],
                    np.zeros(right_hand.raw_labels.shape[1]) if right_hand.pointing_event is None else right_hand.raw_labels[right_hand.pointing_event, :]
                ), axis=0
            )
            raw_labels = raw_labels.reshape(1, raw_labels.shape[0])
            fpiii_class_probs.append(raw_labels)

            left_trial_frame = None if left_hand.pointing_event is None else window_start + (left_hand.pointing_event*5)
            right_trial_frame = None if right_hand.pointing_event is None else window_start + (right_hand.pointing_event*5)

            # Pick the worst frame of the two
            if left_trial_frame is not None and left_trial_frame < gesture_frames[0]: # pre
                trial_frame = right_trial_frame if right_trial_frame is not None and right_trial_frame < left_trial_frame else left_trial_frame
            elif left_trial_frame is not None and left_trial_frame > gesture_frames[0]: # post
                trial_frame = right_trial_frame if right_trial_frame is not None and right_trial_frame > left_trial_frame else left_trial_frame
            elif right_trial_frame is not None and (right_trial_frame < gesture_frames[0] or right_trial_frame > gesture_frames[1]): # right pre or post
                trial_frame = right_trial_frame
            elif right_trial_frame is not None and left_trial_frame is not None: # both within
                trial_frame = min(right_trial_frame, left_trial_frame) # take earliest
            else: # one within
                trial_frame = right_trial_frame if right_trial_frame is not None else left_trial_frame
        elif left_hand is not None and right_hand is not None:
            raw_labels = np.concat(
                (
                    np.zeros(right_hand.raw_labels.shape[1]) if left_hand is None else left_hand.raw_labels,
                    np.zeros(left_hand.raw_labels.shape[1]) if right_hand is None else right_hand.raw_labels
                ), axis=1
            )
            if raw_labels.ndim < 2:
                raw_labels = raw_labels.reshape(1, raw_labels.shape[0])
            tn_class_probs.append(raw_labels)

        if trial_frame is not None:
            if trial_frame < gesture_frames[0]: # pre
                without_latency.append(trial_frame-gesture_frames[0])
            elif trial_frame > gesture_frames[1]: # post
                without_latency.append(trial_frame-gesture_frames[1])
            else: # within
                within_latency.append(trial_frame-gesture_frames[0])

        return false_positives_iii, handed_frame_fp_rate, handed_frame_tn_rate
    
    evaluation_results = {}
    
    trials_task = p_bar.add_task(f"{fold_idx} | Processing Trials", total=len(trials))
    # windows_task = p_bar.add_task(f"Evaluating Trial Windows", total=None)
    
    # evaluation_results[threshold_label] = {}
    evaluation_results = {
        # Trial metadata
        "Behaviour": [], # The type of gesture performed, for grouping
        "Observed Pointing Frames": [], # The number of pointing frames that could be predicted per trial
        "Is Pointing": [],
        "Predicted Frames": [],
        # How often do we successfully detect a gesture, independent of any erroneous predictions for the trial
        "Any Hit": [], # where the hold phase was correctly identified for at least one valid frame, or null for non-pointing gesture
        # Trial Level 'accuracy', only accounting for the 'on-hand'
        "True Positives (I)": [], # Pointing detected only during the hold phase of a pointing gesture
        "True Positives (II)": [], # Pointing detected only during the hold phase of a pointing gesture
        "True Negatives": [], # Pointing not detected during non-pointing gestures
        "False Positives (I)": [], # Pointing detected in non-pointing phase of a pointing gesture (early or late detection) (Pointing Hand)
        "False Positives (II)": [], # Pointing detected in non-pointing phase of a pointing gesture (early or late detection) (Either hand)
        "False Positives (III)": [], # Pointing detected in non-pointing gesture
        "False Negatives": [], # Pointing not detected during a pointing gesture
        # What were the class probabilities during misclassification?
        "True Positive (I) Class Probabilities": [],
        "True Positive (II) Class Probabilities": [],
        "False Positive (I) Class Probabilities": [],
        "False Positive (II) Class Probabilities": [],
        "False Positive (III) Class Probabilities": [],
        "True Negative Class Probabilities": [],
        "False Negative Class Probabilities": [],
        # What's the window/frame level accuracy when looking at both hands?
        "Handed Frame-Level TP Rate": [],
        "Handed Frame-Level TN Rate": [],
        "Handed Frame-Level FP Rate": [],
        "Handed Frame-Level FN Rate": [],
        # Latency
        "True Latency": [],
        "False Latency": [],
        "False Frame Latency": [],
        "Within Non-Pointing Gesture Latency": [],
        "Outside Non-Pointing Gesture Latency": [],
    }
    l_len = 0
    classification_failures = []
    for trial_key, (trial_annotations, trial_windows) in trials.items():
        if exit_event.is_set():
            break
        # Trial Meta
        hand                      = trial_annotations[PointingDatasetBuilder.POINTING_HAND]
        behaviour                 = trial_annotations[PointingDatasetBuilder.BEHAVIOUR_INFO][1]
        hold_frames               = (trial_annotations[PointingDatasetBuilder.FIRST_HOLD_FRAME], trial_annotations[PointingDatasetBuilder.LAST_HOLD_FRAME])
        is_pointing_gesture       = behaviour in PointingDatasetBuilder.POINTING_BEHAVIOURS
        is_left_pointing_gesture  = is_pointing_gesture and (hand == "LEFT")
        is_right_pointing_gesture = is_pointing_gesture and (hand == "RIGHT")
        predicted_frame_count     = 0
        pointing_frames           = 0
        window_count              = 0

        # Trial Level Accuracy
        any_hit             = False # Was pointing accurately detected at least once?
        true_positives_i    = False # TP (I)   - Pointing detected only during the hold phase of a pointing gesture (Pointing hand Only)
        true_positives_ii   = False # TP (II)  - Pointing detected only during the hold phase of a pointing gesture (Either hand)
        false_positives_i   = False # FP (I)   - Pointing detected in non-pointing phase of a pointing gesture (early or late detection) (Pointing hand Only)
        false_positives_ii  = False # FP (II)  - Pointing detected in non-pointing phase of a pointing gesture (early or late detection) (Either hand)
        false_positives_iii = False # FP (III) - Pointing detected in non-pointing gesture
        true_negatives      = False # TN       - Pointing not detected during non-pointing gestures
        false_negatives     = False # FN       - Pointing not detected during a pointing gesture
        
        # Handed Frame Level Accuracy - As above, but getting the rates over each frame
        #   e.g. looking at accuracy of each predicted frame
        handed_frame_tp_rate    = 0
        handed_frame_fp_rate    = 0
        handed_frame_tn_rate    = 0
        handed_frame_fn_rate    = 0
        
        
        # TODO
        # Record raw value when misclassification appears
        # create histogram for each class and mis classification to show the corresponding probabilities
        # why - understand what the model is predicting in the failure cases.
        #   Is it just uncertainty (many possible states are likely)
        #   Is it just bad predictions?
        fpi_class_probs = []
        fpii_class_probs = []
        fpiii_class_probs = []
        tpi_class_probs = []
        tpii_class_probs = []
        tn_class_probs = []
        fn_class_probs = []

        latency_succeeded       = []
        latency_failed          = []

        in_npg_latency          = []
        out_npg_latency         = []

        # process trial windows in order
        trial_windows = sorted(trial_windows, key=lambda x: x[0])
        assert len(trial_windows) > 0

        trial_log_key = trial_key.split('_')[:2]
        trial_log_key = f"{trial_log_key[1]}[R={trial_log_key[0]},N={len(trial_windows)}]"
        # console.log(f"Processing {trial_key.split('_')[:2]} trial windows ({[f'{idx} | {start}->{end}' for start, end, idx in trial_windows]})")
        windows_task = p_bar.add_task(description=f"{fold_idx} | {trial_log_key}", total=len(trial_windows), start=True)
        failed_predictions = []
        for w_idx, (window_start_frame, window_end_frame, window_idx) in enumerate(trial_windows):
            model_in, ground_truth, _length, _annotations = dataset[window_idx]
            assert _annotations["FIRST_FRAME_IDX"] == window_start_frame
            assert _annotations["LAST_FRAME_IDX"] == window_end_frame
            prediction_start_frame = _annotations["PREDICTION_START_IDX"]
            prediction_length = ground_truth.shape[0]
            if use_precomputed:
                for dm in [model.detection_model, model.left_handed_detection_model, model.right_handed_detection_model]:
                    if dm is not None:
                        # Should be a mocked wrapper for the model in this instance
                        err = dm.prepare_mock(trial_key, w_idx)
                        if err is not None:
                            console.log(f"{trial_key} - {w_idx}({window_idx}) - {err}")

            left_pointing_event, right_pointing_event = model.detect_pointing(model_in)
            if left_pointing_event is None or right_pointing_event is None:
                failed_predictions.append(f"  {window_idx} | {window_start_frame} -> {prediction_start_frame} ->{window_end_frame}\n")
                p_bar.advance(windows_task)
                continue
            
            window_count = window_count + 1
            predicted_frame_count = predicted_frame_count + np.max((left_pointing_event.raw_labels.shape[0], right_pointing_event.raw_labels.shape[0]))

            # get the ground truth data for each hand from the labels
            gt_left = np.zeros(prediction_length)
            gt_right = np.zeros(prediction_length)
            # prediction_start_frame = window_end_frame-prediction_length
            if ground_truth.ndim == 1 or ground_truth.shape[1] == 1:
                if using_joint_classes:
                    if ground_truth.ndim > 1:
                        ground_truth = ground_truth.ravel()
                    gt_left[ground_truth[:]<=pointing_class] = ground_truth[(ground_truth[:]<=pointing_class)]
                    # gt_right[ground_truth[:]==0] = ground_truth[ground_truth[:]==0, 0]
                    gt_right[ground_truth[:]>pointing_class] = ground_truth[(ground_truth[:]>pointing_class)]-pointing_class
                else:
                    if is_left_pointing_gesture and not model.one_handed:
                        gt_left[:] = ground_truth[:, 0]
                    if is_right_pointing_gesture:
                        gt_right[:] = ground_truth[:, 0]
            else:
                gt_left[:] = ground_truth[:, 0]
                gt_right[:] = ground_truth[:, 1]
            
            on_hand = left_pointing_event
            # evaluate the window accuracy
            if is_left_pointing_gesture:

                # use the left hand data
                any_hit, true_positives_i, true_positives_ii, false_positives_i, false_positives_ii, handed_frame_tp_rate, handed_frame_fp_rate, handed_frame_tn_rate, handed_frame_fn_rate, pointing_frames = pointing_detection_accuracy(
                        left_pointing_event, right_pointing_event, gt_left, accepted_gt_pointing_labels, distance,
                        any_hit, true_positives_i, true_positives_ii, false_positives_i, false_positives_ii, 
                        handed_frame_tp_rate, handed_frame_fp_rate, handed_frame_tn_rate, handed_frame_fn_rate, pointing_frames,
                        latency_succeeded, latency_failed, hold_frames, prediction_start_frame,
                        fpi_class_probs, fpii_class_probs, tpi_class_probs, tpii_class_probs, fn_class_probs
                    )
                # if (left_pointing_event.pointing_event is not None):
                #     scaled_frame = prediction_start_frame + (left_pointing_event.pointing_event*5)
                #     console.log(f"{window_idx} | {window_start_frame} -> {prediction_start_frame} -> {window_end_frame}: {scaled_frame} ({left_pointing_event.pointing_event*5}) | {hold_frames} -> {scaled_frame-hold_frames[0]}")
                # elif prediction_start_frame < hold_frames[0] < window_end_frame or prediction_start_frame < hold_frames[1] < window_end_frame:
                #     console.log(f"{window_idx} | {window_start_frame} -> {prediction_start_frame} -> {window_end_frame}: N/A | {hold_frames} -> {scaled_frame-hold_frames[0]}")
            elif is_right_pointing_gesture:
                # use the right hand data
                on_hand = right_pointing_event
                any_hit, true_positives_i, true_positives_ii, false_positives_i, false_positives_ii, handed_frame_tp_rate, handed_frame_fp_rate, handed_frame_tn_rate, handed_frame_fn_rate, pointing_frames = pointing_detection_accuracy(
                        right_pointing_event, left_pointing_event, gt_right, accepted_gt_pointing_labels, distance,
                        any_hit, true_positives_i, true_positives_ii, false_positives_i, false_positives_ii, 
                        handed_frame_tp_rate, handed_frame_fp_rate, handed_frame_tn_rate, handed_frame_fn_rate, pointing_frames,
                        latency_succeeded, latency_failed, hold_frames, prediction_start_frame,
                        fpi_class_probs, fpii_class_probs, tpi_class_probs, tpii_class_probs, fn_class_probs
                    )
                # if (right_pointing_event.pointing_event is not None):
                #     scaled_frame = prediction_start_frame + (right_pointing_event.pointing_event*5)
                #     console.log(f"{window_idx} | {window_start_frame} -> {prediction_start_frame} -> {window_end_frame}: {scaled_frame} ({right_pointing_event.pointing_event*5}) | {hold_frames} -> {scaled_frame-hold_frames[0]}")
                # elif prediction_start_frame < hold_frames[0] < window_end_frame or prediction_start_frame < hold_frames[1] < window_end_frame:
                #     console.log(f"{window_idx} | {window_start_frame} -> {prediction_start_frame} -> {window_end_frame}: N/A | {hold_frames} -> {scaled_frame-hold_frames[0]}")
            else:
                # We can ignore the ground truth, as it will be all 0, regardless of the hand
                false_positives_iii, handed_frame_fp_rate, handed_frame_tn_rate = non_pointing_detection_accuracy(
                    left_pointing_event, right_pointing_event, 
                    false_positives_iii, handed_frame_fp_rate, handed_frame_tn_rate,
                    in_npg_latency, out_npg_latency, hold_frames, window_start_frame,
                    fpiii_class_probs, tn_class_probs
                )
            if l_len < len(latency_failed) and (latency_failed[-1] == -300 or -distance < latency_failed[-1] <= 0):
                trial_frame = prediction_start_frame + (on_hand.pointing_event*5)
                print(f"{trial_key} - {hand} | HOLD PHASE - {hold_frames[0]} -> {hold_frames[1]} | WINDOW - S: {window_start_frame} -> P: {prediction_start_frame} -> E: {window_end_frame} | Prediction - {trial_frame} ({on_hand.pointing_event}) | Raw Data - {ground_truth[on_hand.pointing_event]} in {accepted_gt_pointing_labels} ({on_hand.raw_labels}) | {latency_failed[-1]}")

            l_len = len(latency_failed)
            p_bar.advance(windows_task)
        p_bar.remove_task(windows_task)

        # Reset the buffers to NULL pointing between trials
        if use_precomputed:
            for dm in [model.detection_model, model.left_handed_detection_model, model.right_handed_detection_model]:
                if dm is not None:
                    dm.prepare_mock(window_idx=model.prediction_length)
            for i in range(model.event_buffer.shape[0]):
                model.detect_pointing(model_in)

        if len(failed_predictions) > 0:
            console.log(f"Predictions were not made for the following windows for trial '{trial_key}':\n{''.join(failed_predictions)}")

        # if len(left_classes) > 0:
        #     left_classes = np.unique_counts(np.array(left_classes))
        #     console.log(f"  | {trial_log_key} - Left classes: {list(zip(left_classes.values, left_classes.counts))}")
        # if len(right_classes) > 0:
        #     right_classes = np.unique_counts(np.array(right_classes))
        #     console.log(f"  | {trial_log_key} - Right classes: {list(zip(right_classes.values, right_classes.counts))}")

        # Could end-up with a window selection that doesn't contain the hold phase depending on resample idx...
        #   Treat instead as a true negative
        if is_pointing_gesture and pointing_frames < 1 and len(accepted_gt_pointing_labels) < 2:
            is_pointing_gesture = False
        
        # Validate Negative predictions
        if is_pointing_gesture:
            if not false_positives_ii and not true_positives_ii:
                # pointing was not predicted for a pointing gesture
                false_negatives = True
        else:
            if not false_positives_iii:
                # pointing was not predicted for a non-pointing gesture
                true_negatives = True

        evaluation_results["Is Pointing"].append(1 if is_pointing_gesture else 0)
        evaluation_results["Behaviour"].append(behaviour)

        evaluation_results["Any Hit"].append(any_hit)
        evaluation_results["Observed Pointing Frames"].append(pointing_frames)
        evaluation_results["Predicted Frames"].append(predicted_frame_count)

        evaluation_results["True Positives (I)"].append(true_positives_i)
        evaluation_results["True Positives (II)"].append(true_positives_ii)
        evaluation_results["False Positives (I)"].append(false_positives_i)
        evaluation_results["False Positives (II)"].append(false_positives_ii)
        evaluation_results["False Positives (III)"].append(false_positives_iii)
        evaluation_results["True Negatives"].append(true_negatives)
        evaluation_results["False Negatives"].append(false_negatives)

        evaluation_results["True Positive (I) Class Probabilities"].append(tpi_class_probs)
        evaluation_results["True Positive (II) Class Probabilities"].append(tpii_class_probs)
        evaluation_results["False Positive (I) Class Probabilities"].append(fpi_class_probs)
        evaluation_results["False Positive (II) Class Probabilities"].append(fpii_class_probs)
        evaluation_results["False Positive (III) Class Probabilities"].append(fpiii_class_probs)
        evaluation_results["True Negative Class Probabilities"].append(tn_class_probs)
        evaluation_results["False Negative Class Probabilities"].append(fn_class_probs)

        evaluation_results["Handed Frame-Level TP Rate"].append(handed_frame_tp_rate)
        evaluation_results["Handed Frame-Level FP Rate"].append(handed_frame_fp_rate)
        evaluation_results["Handed Frame-Level TN Rate"].append(handed_frame_tn_rate)
        evaluation_results["Handed Frame-Level FN Rate"].append(handed_frame_fn_rate)

        evaluation_results["True Latency"].append(latency_succeeded)
        evaluation_results["False Latency"].append(latency_failed)
        evaluation_results["Within Non-Pointing Gesture Latency"].append(in_npg_latency)
        evaluation_results["Outside Non-Pointing Gesture Latency"].append(out_npg_latency)
        p_bar.advance(trials_task)

        if np.any([false_positives_i, false_positives_ii, false_positives_iii, false_negatives]):
            classification_failures.append([trial_key, false_positives_i, false_positives_ii, false_positives_iii, false_negatives])
    classification_failure_columns = ["Trial", "FP (I)", "FP (II)", "FP (III)", "FN"]
    p_bar.remove_task(trials_task)

    return evaluation_results.copy(), pd.DataFrame(classification_failures, columns=classification_failure_columns)

def process_evaluation(evaluation_results, model_config_label, trial_count, pointing_trial_count, fold_idx=None, log=True):
    non_pointing_trial_count = trial_count - pointing_trial_count
    any_hit_sum = np.array(evaluation_results["Any Hit"]).sum()
    any_hit = (any_hit_sum/pointing_trial_count)*100
    t = f'Fold {fold_idx} - ' if fold_idx is not None else ""
    if log:
        metrics_table = Table(title=f"{t}Evaluation For {model_config_label}")
        metrics_table.add_column("Metric")
        metrics_table.add_column("Value")
        metrics_table.add_column("Description")
    predicted_frames = np.array(evaluation_results["Predicted Frames"]).sum()
    possible_pointing_frames_to_detect = np.array(evaluation_results["Observed Pointing Frames"]).sum()
    possible_non_pointing_frames_to_detect = predicted_frames-possible_pointing_frames_to_detect
    
    if log:
        metrics_table.add_row("Any Hit Count", f"{any_hit_sum} ({any_hit:.2f}%)", "At least one pointing event detected during pointing")
        metrics_table.add_row("Observed Pointing Frames", f"{possible_pointing_frames_to_detect} ({(possible_pointing_frames_to_detect/predicted_frames)*100:.2f}%)", "Possible pointing frames that could be predicted")

    # One Handed
    if log:
        metrics_table.add_section()
        metrics_table.add_row("One Handed Accuracy", "", "Trial Level Accuracy For Hand Used In Gesture")
    true_positives_i = np.array(evaluation_results["True Positives (I)"]).sum()
    tpr_i = (true_positives_i/pointing_trial_count)*100
    true_positives_ii = np.array(evaluation_results["True Positives (II)"]).sum()
    tpr_ii = (true_positives_ii/pointing_trial_count)*100
    true_negatives = np.array(evaluation_results["True Negatives"]).sum()
    tnr = (true_negatives/non_pointing_trial_count)*100
    false_positives_i = np.array(evaluation_results["False Positives (I)"]).sum()
    fpr_i = (false_positives_i/pointing_trial_count)*100
    false_positives_ii = np.array(evaluation_results["False Positives (II)"]).sum()
    fpr_ii = (false_positives_ii/pointing_trial_count)*100
    false_positives_iii = np.array(evaluation_results["False Positives (III)"]).sum()
    fpr_iii = (false_positives_iii/non_pointing_trial_count)*100
    false_positives = false_positives_ii + false_positives_iii
    fpr = (false_positives / trial_count)*100
    false_negatives = np.array(evaluation_results["False Negatives"]).sum()
    fnr = (false_negatives/pointing_trial_count)*100
    accuracy = ((true_positives_ii + true_negatives) / trial_count)*100

    precision_i = true_positives_ii / (true_positives_ii + false_positives_iii)
    precision_ii = true_positives_ii / (true_positives_ii + false_positives_iii + false_positives_i)
    recall = true_positives_ii / (true_positives_ii + false_negatives)
    f1_i = 2*((precision_i*recall)/(precision_i+recall))
    f1_ii = 2*((precision_ii*recall)/(precision_ii+recall))

    if log:
        metrics_table.add_row("Accuracy", f"{accuracy:.2f}%", "Percentage of gestures for which pointing and non-pointing gestures were accurately detected")
        metrics_table.add_row("Recall", f"{recall*100:.2f}%", "Ratio of true positive predictions to positive trials")
        metrics_table.add_row("Precision (II)", f"{precision_ii*100:.2f}%", "Ratio of true positive predictions to total positive predictions (including early detections)")
        metrics_table.add_row("F1 (II)", f"{f1_ii*100:.2f}%", "Harmonic mean of precision (ii) and recall")
        metrics_table.add_row("Precision (I)", f"{precision_i*100:.2f}%", "Ratio of true positive predictions to total positive predictions (omitting early detections)")
        metrics_table.add_row("F1 (I)", f"{f1_i*100:.2f}%", "Harmonic mean of precision (i) and recall")
        metrics_table.add_row("True Positives (II)", f"{true_positives_ii} ({tpr_ii:.2f}%)", "Pointing event/s correctly detected on the pointing hand only")
        metrics_table.add_row("False Positives (II)", f"{false_positives_ii} ({fpr_ii:.2f}%)", "Pointing event/s detected early/late or on the wrong hand")
        metrics_table.add_row("False Negatives", f"{false_negatives} ({fnr:.2f}%)", "Pointing event/s not detected during pointing gestures\n")
        metrics_table.add_row("True Negatives", f"{true_negatives} ({tnr:.2f}%)", "Pointing event/s not detected during non-pointing gestures")
        metrics_table.add_row("False Positives (III)", f"{false_positives_iii} ({fpr_iii:.2f}%)", "Pointing event/s detected during non-pointing gestures\n")
        metrics_table.add_row("False Positives", f"{false_positives} ({fpr:.2f}%)", "Pointing event/s detected when pointing was not occurring")
        metrics_table.add_row("True Positives (I)", f"{true_positives_i} ({tpr_i:.2f}%)", "Pointing event/s correctly detected on the pointing hand")
        metrics_table.add_row("False Positives (I)", f"{false_positives_i} ({fpr_i:.2f}%)", "Pointing event/s detected early/late on the pointing hand")


    # Frame-Level
    if log:
        metrics_table.add_section()
        metrics_table.add_row("Frame-Level Accuracy", "", "Trial Level Accuracy Of Model Pointing Detection at Frame Level, accounting for both hands")
    handed_tp_rate = (np.array(evaluation_results["Handed Frame-Level TP Rate"]).sum() / possible_pointing_frames_to_detect)*100
    handed_fp_rate = (np.array(evaluation_results["Handed Frame-Level FP Rate"]).sum() / predicted_frames)*100
    handed_tn_rate = (np.array(evaluation_results["Handed Frame-Level TN Rate"]).sum() / possible_non_pointing_frames_to_detect)*100
    handed_fn_rate = (np.array(evaluation_results["Handed Frame-Level FN Rate"]).sum() / possible_pointing_frames_to_detect)*100
    if log:
        metrics_table.add_row("TP Rate", f"{handed_tp_rate:.2f}%", "Frame-Level true positive rate, mean and standard deviation")
        metrics_table.add_row("TN Rate", f"{handed_tn_rate:.2f}%", "Frame-Level true negative rate, mean and standard deviation")
        metrics_table.add_row("FP Rate", f"{handed_fp_rate:.2f}%", "Frame-Level false positive rate, mean and standard deviation")
        metrics_table.add_row("FN Rate", f"{handed_fn_rate:.2f}%", "Frame-Level false negative rate, mean and standard deviation")

    # Latency
    # list for each sample. Might only fail on some samples
    if log:
        metrics_table.add_section()
        metrics_table.add_row("Latency", "", "How Early/Late the predicted pointing frames were detected relative to the hold phase.")
    true_pointing_latency = evaluation_results["True Latency"]
    false_pointing_latency = evaluation_results["False Latency"]
    in_non_pointing_gesture_latency = evaluation_results["Within Non-Pointing Gesture Latency"]
    out_non_pointing_gesture_latency = evaluation_results["Outside Non-Pointing Gesture Latency"]
    
    print("Getting latency")
    tpl = []
    fpl = []
    in_npgl = []
    out_npgl = []
    for trial_idx in range(len(true_pointing_latency)):
        r_tpl = np.array(true_pointing_latency[trial_idx])
        tpl.append(r_tpl)
        r_fpl = np.array(false_pointing_latency[trial_idx])
        fpl.append(r_fpl)
        in_npgl.append(np.array(in_non_pointing_gesture_latency[trial_idx]))
        out_npgl.append(np.array(out_non_pointing_gesture_latency[trial_idx]))

        # if log:
        #     r_tpl_mean = r_tpl.mean()
        #     r_tpl_sd = r_tpl.std()
        #     r_fpl_mean = r_fpl.mean()
        #     r_fpl_sd = r_fpl.std()
        #     r_ffpl_mean = r_ffpl.mean()
        #     r_ffpl_sd = r_ffpl.std()

        #     metrics_table.add_row(f"True Latency ({trial_idx})", f"{r_tpl_mean:.2f} ({r_tpl_sd:.2f})", "How many frames after the start of the hold phase did it take for pointing to be accurately detected")
        #     metrics_table.add_row(f"False Latency ({trial_idx})", f"{r_fpl_mean:.2f} ({r_fpl_sd:.2f})", "How many frames before/after the hold phase was pointing predicted (<0 is before the hold phase, >0 for after)")
        #     metrics_table.add_row(f"False Frame Latency ({trial_idx})", f"{r_ffpl_mean:.2f} ({r_ffpl_sd:.2f})", "How many frames before/after the hold phase was pointing predicted for each frame")
    
    tpl = np.concat(tpl)
    fpl = np.concat(fpl)
    early_fpl = fpl[(fpl<0)]
    early_fpl_mean = early_fpl.mean()
    early_fpl_sd = early_fpl.std()
    late_fpl = fpl[(fpl>=0)]
    late_fpl_mean = late_fpl.mean()
    late_fpl_sd = late_fpl.std()

    in_npgl = np.concat(in_npgl)
    out_npgl = np.concat(out_npgl)
    pre_npgl = out_npgl[(out_npgl<0)]
    pre_npgl_mean = pre_npgl.mean()
    pre_npgl_sd = pre_npgl.std()
    post_npgl = out_npgl[(out_npgl>=0)]
    post_npgl_mean = post_npgl.mean()
    post_npgl_sd = post_npgl.std()

    if log:
        tpl_mean = tpl.mean()
        tpl_sd = tpl.std()
        metrics_table.add_row(f"Early Pointing Latency", f"{early_fpl_mean:.2f} (S.D.={early_fpl_sd:.2f},N={early_fpl.shape[0]})", "How many frames pre hold phase was pointing predicted")
        metrics_table.add_row(f"Within Pointing Latency", f"{tpl_mean:.2f} ({tpl_sd:.2f})", "How many frames after the start of the hold phase did it take for pointing to be accurately detected")
        metrics_table.add_row(f"Late Pointing Latency", f"{late_fpl_mean:.2f} (S.D.={late_fpl_sd:.2f},N={late_fpl.shape[0]})", "How many frames post hold phase was pointing predicted")
        metrics_table.add_row(f"Pre Non-Pointing Latency", f"{pre_npgl_mean:.2f} (S.D.={pre_npgl_sd:.2f},N={pre_npgl.shape[0]})", "How many frames pre gesture was pointing detected")
        metrics_table.add_row(f"Within Non-Pointing Latency", f"{late_fpl_mean:.2f} (S.D.={late_fpl_sd:.2f},N={late_fpl.shape[0]})", "How many frames after the gesture start was pointing detected")
        metrics_table.add_row(f"Post Non-Pointing Latency", f"{post_npgl_mean:.2f} (S.D.={post_npgl_sd:.2f},N={post_npgl.shape[0]})", "How many frames post gesture was pointing detected")
    
    if log:
        console.print(metrics_table)

    print("Getting misclassification class probs")
    classificication_class_probs = {}
    for class_prob_label in [
        "True Positive (I) Class Probabilities",
        "True Positive (II) Class Probabilities",
        "False Positive (I) Class Probabilities",
        "False Positive (II) Class Probabilities",
        "False Positive (III) Class Probabilities",
        "True Negative Class Probabilities",
        "False Negative Class Probabilities"
    ]:
        if class_prob_label in evaluation_results:
            # print(class_prob_label)
            class_probs = evaluation_results[class_prob_label]
            classificication_class_probs[class_prob_label] = []
            if len(class_probs) > 0:
                # print(class_probs)
                for i in range(len(class_probs)):
                    if len(class_probs[i]) > 1:
                        classificication_class_probs[class_prob_label].append(np.concatenate(class_probs[i], axis=0))
                    elif len(class_probs[i]) > 0:
                        classificication_class_probs[class_prob_label].append(class_probs[i][0])
                # print(classificication_class_probs)
                classificication_class_probs[class_prob_label] = np.concatenate(classificication_class_probs[class_prob_label], axis=0)
                # print(classificication_class_probs)
    
    # print("Building Metrics Dictionairy")
    return {
        "Any Hit Count": any_hit,
        # one handed
        "Accuracy": accuracy,
        "Recall": recall,
        "Precision (II)": precision_ii,
        "Precision (I)": precision_i,
        "F1 (II)": f1_ii,
        "F1 (I)": f1_i,
        "True Positive Rate (I)": tpr_i,
        "True Positive Rate (II)": tpr_ii,
        "False Positive Rate": fpr,
        "False Positive Rate (I)": fpr_i,
        "False Positive Rate (II)": fpr_ii,
        "False Positive Rate (III)": fpr_iii,
        "True Negative Rate": tnr,
        "False Negative Rate": fnr,
        "True Positive (I) Class Probabilities": classificication_class_probs["True Positive (I) Class Probabilities"],
        "True Positive (II) Class Probabilities": classificication_class_probs["True Positive (II) Class Probabilities"],
        "False Positive (I) Class Probabilities": classificication_class_probs["False Positive (I) Class Probabilities"],
        "False Positive (II) Class Probabilities": classificication_class_probs["False Positive (II) Class Probabilities"],
        "False Positive (III) Class Probabilities": classificication_class_probs["False Positive (III) Class Probabilities"],
        "True Negative Class Probabilities": classificication_class_probs["True Negative Class Probabilities"],
        "False Negative Class Probabilities": classificication_class_probs["False Negative Class Probabilities"],
        # frame-level
        "Frame-Level True Positive Rate": handed_tp_rate,
        "Frame-Level False Positive Rate": handed_fp_rate,
        "Frame-Level True Negative Rate": handed_tn_rate,
        "Frame-Level False Negative Rate": handed_fn_rate,
        # latency
        "Valid Detection Latencies": tpl,
        "Early Detection Latencies": early_fpl,
        "Late Detection Latencies": late_fpl,
        # "False Raw Latencies": fpl,
        "Within Non-Pointing Gesture Raw Latencies": in_npgl,
        "Pre Non-Pointing Gesture Raw Latencies": pre_npgl,
        "Post Non-Pointing Gesture Raw Latencies": post_npgl
    }

def mean_metrics(model_config, metrics, metrics_path, metrics_plots, prediction_length, sample_rate):
    metrics_csv = [*model_config]
    title = f"{model_config[0]} ({model_config[3]}) | {model_config[1]} | {model_config[2]}"
    metrics_table = Table(title=title)
    metrics_table.add_column("Metric")
    metrics_table.add_column("Value")
    metrics_table.add_column("Description")
    any_hit_mean = metrics['Any Hit Count'].mean()
    any_hit_std = metrics['Any Hit Count'].std()
    
    metrics_table.add_row("Any Hit Count", f"{any_hit_mean:.2f}% ({any_hit_std:.2f})", "At least one pointing event detected during pointing")

    # Accuracy Metrics
    trial_accuracy_mean = metrics['Accuracy'].mean()
    trial_accuracy_std = metrics['Accuracy'].std()
    trial_recall_mean = metrics["Recall"].mean()
    trial_recall_std = metrics["Recall"].std()
    trial_precisionii_mean = metrics["Precision (II)"].mean()
    trial_precisionii_std = metrics["Precision (II)"].std()
    trial_precisioni_mean = metrics["Precision (I)"].mean()
    trial_precisioni_std = metrics["Precision (I)"].std()
    trial_f1ii_mean = metrics["F1 (II)"].mean()
    trial_f1ii_std = metrics["F1 (II)"].std()
    trial_f1i_mean = metrics["F1 (I)"].mean()
    trial_f1i_std = metrics["F1 (I)"].std()
    trial_tpi_mean = metrics['True Positive Rate (I)'].mean()
    trial_tpi_std = metrics['True Positive Rate (I)'].std()
    trial_tpii_mean = metrics['True Positive Rate (II)'].mean()
    trial_tpii_std = metrics['True Positive Rate (II)'].std()
    trial_tn_mean = metrics['True Negative Rate'].mean()
    trial_tn_std = metrics['True Negative Rate'].std()
    trial_fp_mean = metrics['False Positive Rate'].mean()
    trial_fp_std = metrics['False Positive Rate'].std()
    trial_fpi_mean = metrics['False Positive Rate (I)'].mean()
    trial_fpi_std = metrics['False Positive Rate (I)'].std()
    trial_fpii_mean = metrics['False Positive Rate (II)'].mean()
    trial_fpii_std = metrics['False Positive Rate (II)'].std()
    trial_fpiii_mean = metrics['False Positive Rate (III)'].mean()
    trial_fpiii_std = metrics['False Positive Rate (III)'].std()
    trial_fn_mean = metrics['False Negative Rate'].mean()
    trial_fn_std = metrics['False Negative Rate'].std()
    metrics_csv.extend([any_hit_mean, trial_accuracy_mean, trial_tpi_mean,trial_tpii_mean, trial_tn_mean, trial_fp_mean, trial_fpi_mean, trial_fpii_mean, trial_fpiii_mean, trial_fn_mean])

    metrics_table.add_section()
    metrics_table.add_row("Accuracy Metrics", "", "Trial Level Accuracy")
    metrics_table.add_row("Accuracy", f"{trial_accuracy_mean:.2f}% ({trial_accuracy_std:.2f})", "Percentage of gestures for which pointing and non-pointing gestures were accurately detected")
    metrics_table.add_row("Recall", f"{trial_recall_mean:.2f} ({trial_recall_std:.2f})", "Ratio of true positive predictions to positive trials")
    metrics_table.add_row("Precision (II)", f"{trial_precisionii_mean:.2f} ({trial_precisionii_std:.2f})", "Ratio of true positive predictions to total positive predictions (including early detections)")
    metrics_table.add_row("F1 (II)", f"{trial_f1ii_mean:.2f} ({trial_f1ii_std:.2f})", "Harmonic mean of precision (ii) and recall")
    metrics_table.add_row("Precision (I)", f"{trial_precisioni_mean:.2f} ({trial_precisioni_std:.2f})", "Ratio of true positive predictions to total positive predictions (omitting early detections)")
    metrics_table.add_row("F1 (I)", f"{trial_f1i_mean:.2f} ({trial_f1i_std:.2f})", "Harmonic mean of precision (i) and recall")
    metrics_table.add_row("True Positives (II)", f"{trial_tpii_mean:.2f} ({trial_tpii_std:.2f})", "Pointing event/s correctly detected on the pointing hand ONLY")
    metrics_table.add_row("False Positives (II)", f"{trial_fpii_mean:.2f}% ({trial_fpii_std:.2f})", "Pointing event/s detected early/late or on the wrong hand")
    metrics_table.add_row("False Negatives", f"{trial_fn_mean:.2f}% ({trial_fn_std:.2f})", "Pointing event/s not detected during pointing gestures\n")
    metrics_table.add_row("False Positives (III)", f"{trial_fpiii_mean:.2f}% ({trial_fpiii_std:.2f})", "Pointing event/s detected during non-pointing gestures")
    metrics_table.add_row("True Negatives", f"{trial_tn_mean:.2f}% ({trial_tn_std:.2f})", "Pointing event/s not detected during non-pointing gestures\n")
    metrics_table.add_row("False Positives", f"{trial_fp_mean:.2f}% ({trial_fp_std:.2f})", "Pointing event/s detected when pointing was not occurring")
    metrics_table.add_row("True Positives (I)", f"{trial_tpi_mean:.2f}% ({trial_tpi_std:.2f})", "Pointing event/s correctly detected on the pointing hand (ignoring off hand)")
    metrics_table.add_row("False Positives (I)", f"{trial_fpi_mean:.2f}% ({trial_fpi_std:.2f})", "Pointing event/s detected early/late on the pointing hand")

    # Frame Metrics
    frame_tp_mean = metrics['Frame-Level True Positive Rate'].mean()
    frame_tp_std = metrics['Frame-Level True Positive Rate'].std()
    frame_tn_mean = metrics['Frame-Level True Negative Rate'].mean()
    frame_tn_std = metrics['Frame-Level True Negative Rate'].std()
    frame_fp_mean = metrics['Frame-Level False Positive Rate'].mean()
    frame_fp_std = metrics['Frame-Level False Positive Rate'].std()
    frame_fn_mean = metrics['Frame-Level False Negative Rate'].mean()
    frame_fn_std = metrics['Frame-Level False Negative Rate'].std()
    metrics_csv.extend([frame_tp_mean, frame_tn_mean, frame_fp_mean, frame_fn_mean])
    
    metrics_table.add_section()
    metrics_table.add_row("Frame-Level Metrics", "", "Frame Level metrics, accounting for both hands")
    metrics_table.add_row("TP Rate", f"{frame_tp_mean:.2f}% ({frame_tp_std:.2f})", "True positive rate, mean and standard deviation")
    metrics_table.add_row("TN Rate", f"{frame_tn_mean:.2f}% ({frame_tn_std:.2f})", "True negative rate, mean and standard deviation")
    metrics_table.add_row("FP Rate", f"{frame_fp_mean:.2f}% ({frame_fp_std:.2f})", "False positive rate, mean and standard deviation")
    metrics_table.add_row("FN Rate", f"{frame_fn_mean:.2f}% ({frame_fn_std:.2f})", "False negative rate, mean and standard deviation")

    # Pointing Latency
    true_latency = (metrics["Valid Detection Latencies"]) * 10
    true_latency_mean = true_latency.mean()
    true_latency_sd = true_latency.std()

    early_false_latency = (metrics["Early Detection Latencies"]) * 10
    early_false_latency_mean = early_false_latency.mean()
    early_false_latency_sd = early_false_latency.std()
    late_false_latency = (metrics["Late Detection Latencies"]) * 10
    late_false_latency_mean = late_false_latency.mean()
    late_false_latency_sd = late_false_latency.std()
    metrics_csv.extend([early_false_latency_mean,early_false_latency_sd,true_latency_mean,true_latency_sd,late_false_latency_mean,late_false_latency_sd])

    metrics_table.add_section()
    metrics_table.add_row("Pointing Latency", "", "How early/late pointing predictions are made compared to ground truth")
    metrics_table.add_row("Valid Event Latency", f"{true_latency_mean:.2f} (S.D.={true_latency_sd:.2f}, N={true_latency.shape[0]})", "Latency of valid predictions")
    # metrics_table.add_row("Invalid Event Latency", f"{false_latency_mean:.2f} (S.D.={false_latency_sd:.2f}, N={false_latency.shape[0]})", "Latency of invalid predictions (negative: pre-hold, positive: post-hold)")
    metrics_table.add_row("Early Invalid Event Latency", f"{early_false_latency_mean:.2f} (S.D.={early_false_latency_sd:.2f}, N={early_false_latency.shape[0]})", "Latency of invalid predictions before the hold phase")
    metrics_table.add_row("Late Invalid Event Latency", f"{late_false_latency_mean:.2f} (S.D.={late_false_latency_sd:.2f}, N={late_false_latency.shape[0]})", "Latency of invalid predictions after the hold phase")

    # Non-Pointing Latency
    npg_latency = (metrics["Within Non-Pointing Gesture Raw Latencies"]) * 10
    npg_latency_mean = npg_latency.mean()
    npg_latency_sd = npg_latency.std()
    early_npg_latency = (metrics["Pre Non-Pointing Gesture Raw Latencies"]) * 10
    early_npg_latency_mean = early_npg_latency.mean()
    early_npg_latency_sd = early_npg_latency.std()
    late_npg_latency = (metrics["Post Non-Pointing Gesture Raw Latencies"]) * 10
    late_npg_latency_mean = late_npg_latency.mean()
    late_npg_latency_sd = late_npg_latency.std()
    metrics_csv.extend([early_npg_latency_mean,early_npg_latency_sd,npg_latency_mean,npg_latency_sd,late_npg_latency_mean,late_npg_latency_sd])

    metrics_table.add_section()
    metrics_table.add_row("Non-Pointing Latency", "", "How early/late pointing predictions are made for non-pointing gestures")
    metrics_table.add_row("Within Gesture Latency", f"{npg_latency_mean:.2f} (S.D.={npg_latency_sd:.2f}, N={npg_latency.shape[0]})", "Latency of predictions within non-pointing gestures")
    metrics_table.add_row("Pre-Gesture Latency", f"{early_npg_latency_mean:.2f} (S.D.={early_npg_latency_sd:.2f}, N={early_npg_latency.shape[0]})", "Latency of predictions before non-pointing gestures")
    metrics_table.add_row("Post-Gesture Latency", f"{late_npg_latency_mean:.2f} (S.D.={late_npg_latency_sd:.2f}, N={late_npg_latency.shape[0]})", "Latency of predictions after non-pointing gestures")

    console.print(metrics_table)
    with open(metrics_path, 'a') as metrics_file:
        metrics_file.write(f"{','.join([str(m) for m in metrics_csv])}\n")

    bin_count = 50

    # Pointing Gesture Latency
    fig, axes = plt.subplots(ncols=3, figsize=(16, 8), sharey=True)

    ## Early
    if early_false_latency.shape[0] > 0:
        early_start = int(np.floor(np.min(early_false_latency)))
        early_end = int(np.ceil(np.max(early_false_latency)))
        early_hist_bins = np.linspace(early_start, early_end, bin_count+1)
        early_hist, _ = np.histogram(early_false_latency, bins=early_hist_bins, range=(early_start, early_end))
        axes[0].hist(early_hist_bins[:-1], early_hist_bins, histtype='bar', edgecolor='k', linewidth=0.2, weights=early_hist, color="#8F6F44")
        # axes[0].set_yscale('log')
        del early_hist_bins, early_hist
    else:
        axes[0].text(0.5, 0.5, "N/A...", color='r')
    axes[0].set_ylabel("Detection Event Count (log)")
    axes[0].set_xlabel("Latency (ms)")
    axes[0].set_title("Early Detection Event")

    ## Valid
    if true_latency.shape[0] > 0:
        valid_start = int(np.floor(np.min(true_latency)))
        valid_end = int(np.ceil(np.max(true_latency)))
        valid_hist_bins = np.linspace(valid_start, valid_end, bin_count+1)
        valid_hist, _ = np.histogram(true_latency, bins=valid_hist_bins, range=(valid_start, valid_end))
        axes[1].hist(valid_hist_bins[:-1], valid_hist_bins, histtype='bar', edgecolor='k', linewidth=0.2, weights=valid_hist, color="#415E85")
        # axes[1].set_yscale('log')
        del valid_hist_bins, valid_hist
    else:
        axes[1].text(0.5, 0.5, "N/A...", color='r')
    axes[1].set_xlabel("Latency (ms)")
    axes[1].set_title("Valid Detection Events")

    ## Late
    if late_false_latency.shape[0] > 0:
        late_start = int(np.floor(np.min(late_false_latency)))
        late_end = int(np.ceil(np.max(late_false_latency)))
        late_hist_bins =  np.linspace(late_start, late_end, bin_count+1)
        late_hist, _ = np.histogram(late_false_latency, bins=late_hist_bins, range=(late_start, late_end))
        axes[2].hist(late_hist_bins[:-1], late_hist_bins, histtype='bar', edgecolor='k', linewidth=0.2, weights=late_hist, color="#8F4444")
        # axes[2].set_yscale('log')
        del late_hist_bins, late_hist
    else:
        axes[2].text(0.5, 0.5, "N/A...", color='r')
    axes[2].set_xlabel("Latency (ms)")
    axes[2].set_title("Late Detection Events")

    ## Save
    fig.suptitle(f"{title} - Pointing Gesture Detection Event Latency Histograms")
    strict_path = join(metrics_plots, model_config[1])
    if not isdir(strict_path):
        mkdir(strict_path)
    resolution_config_path = join(strict_path, model_config[3])
    if not isdir(resolution_config_path):
        mkdir(resolution_config_path)
    model_config_path = join(resolution_config_path, model_config[0])
    if not isdir(model_config_path):
        mkdir(model_config_path)
    latency_fig_path = join(model_config_path, f"{model_config[2]}_PGLatency.png")
    fig.savefig(latency_fig_path)
    plt.close(fig)

    # Non-Pointing Gesture Latency
    fig, axes = plt.subplots(ncols=3, figsize=(16, 8), sharey=True)

    ## Early
    if early_npg_latency.shape[0] > 0:
        early_start = int(np.floor(np.min(early_npg_latency)))
        early_end = int(np.ceil(np.max(early_npg_latency)))
        early_hist_bins = np.linspace(early_start, early_end, bin_count+1)
        early_hist, _ = np.histogram(early_npg_latency, bins=early_hist_bins, range=(early_start, early_end))
        axes[0].hist(early_hist_bins[:-1], early_hist_bins, histtype='bar', edgecolor='k', linewidth=0.2, weights=early_hist, color="#8F6F44")
        axes[0].set_yscale('log')
        del early_hist_bins, early_hist
    else:
        axes[0].text(0.5, 0.5, "N/A...", color='r')
    axes[0].set_ylabel("Detection Event Count (log)")
    axes[0].set_xlabel("Latency (ms)")
    axes[0].set_title("Pre-Gesture Detection Events")

    ## Valid
    if npg_latency.shape[0] > 0:
        valid_start = int(np.floor(np.min(npg_latency)))
        valid_end = int(np.ceil(np.max(npg_latency)))
        valid_hist_bins = np.linspace(valid_start, valid_end, bin_count+1)
        valid_hist, _ = np.histogram(npg_latency, bins=valid_hist_bins, range=(valid_start, valid_end))
        axes[1].hist(valid_hist_bins[:-1], valid_hist_bins, histtype='bar', edgecolor='k', linewidth=0.2, weights=valid_hist, color="#415E85")
        axes[1].set_yscale('log')
        del valid_hist_bins, valid_hist
    else:
        axes[1].text(0.5, 0.5, "N/A...", color='r')
    axes[1].set_xlabel("Latency (ms)")
    axes[1].set_title("In-Gesture Detection Events")

    ## Late
    if late_npg_latency.shape[0] > 0:
        late_start = int(np.floor(np.min(late_npg_latency)))
        late_end = int(np.ceil(np.max(late_npg_latency)))
        late_hist_bins =  np.linspace(late_start, late_end, bin_count+1)
        late_hist, _ = np.histogram(late_npg_latency, bins=late_hist_bins, range=(late_start, late_end))
        axes[2].hist(late_hist_bins[:-1], late_hist_bins, histtype='bar', edgecolor='k', linewidth=0.2, weights=late_hist, color="#8F4444")
        axes[2].set_yscale('log')
        del late_hist_bins, late_hist
    else:
        axes[2].text(0.5, 0.5, "N/A...", color='r')
    axes[2].set_xlabel("Latency (ms)")
    axes[2].set_title("Post-Gesture Detection Events")

    ## Save
    fig.suptitle(f"{title} - Non-Pointing Gesture Detection Event Latency Histograms")
    strict_path = join(metrics_plots, model_config[1])
    if not isdir(strict_path):
        mkdir(strict_path)
    resolution_config_path = join(strict_path, model_config[3])
    if not isdir(resolution_config_path):
        mkdir(resolution_config_path)
    model_config_path = join(resolution_config_path, model_config[0])
    if not isdir(model_config_path):
        mkdir(model_config_path)
    latency_fig_path = join(model_config_path, f"{model_config[2]}_NPGLatency.png")
    fig.savefig(latency_fig_path)
    plt.close(fig)

    return trial_accuracy_mean

def save_metrics(model_config, metrics, metrics_path, metrics_plots):
    metrics_csv = [*model_config]
    title = f"{model_config[0]} ({model_config[3]}) - {model_config[1]} - {model_config[2]}"
    print(title)
    metrics_table = Table(title=title)
    metrics_table.add_column("Metric")
    metrics_table.add_column("Value")
    metrics_table.add_column("Description")
    any_hit_mean = metrics['Any Hit Count']
    
    metrics_table.add_row("Any Hit Count", f"{any_hit_mean:.2f}%", "At least one pointing event detected during pointing")

    # Accuracy Metrics
    # print("Getting classification confusion")
    trial_accuracy_mean = metrics['Accuracy']
    trial_recall_mean = metrics["Recall"]
    trial_precisionii_mean = metrics["Precision (II)"]
    trial_precisioni_mean = metrics["Precision (I)"]
    trial_f1ii_mean = metrics["F1 (II)"]
    trial_f1i_mean = metrics["F1 (I)"]
    trial_tpi_mean = metrics['True Positive Rate (I)']
    trial_tpii_mean = metrics['True Positive Rate (II)']
    trial_tn_mean = metrics['True Negative Rate']
    trial_fp_mean = metrics['False Positive Rate']
    trial_fpi_mean = metrics['False Positive Rate (I)']
    trial_fpii_mean = metrics['False Positive Rate (II)']
    trial_fpiii_mean = metrics['False Positive Rate (III)']
    trial_fn_mean = metrics['False Negative Rate']
    metrics_csv.extend([
        any_hit_mean, trial_accuracy_mean, 
        trial_recall_mean, trial_precisioni_mean, trial_precisionii_mean, trial_f1i_mean, trial_f1ii_mean,
        trial_tpi_mean, trial_tpii_mean, trial_tn_mean, trial_fp_mean, trial_fpi_mean, trial_fpii_mean, trial_fpiii_mean, trial_fn_mean
    ])

    metrics_table.add_section()
    metrics_table.add_row("Accuracy Metrics", "", "Trial Level Accuracy")
    metrics_table.add_row("Accuracy", f"{trial_accuracy_mean:.2f}%", "Percentage of gestures for which pointing and non-pointing gestures were accurately detected")
    metrics_table.add_row("Recall", f"{trial_recall_mean*100:.2f}%", "Ratio of true positive predictions to positive trials")
    metrics_table.add_row("Precision (II)", f"{trial_precisionii_mean*100:.2f}%", "Ratio of true positive predictions to total positive predictions (including early detections)")
    metrics_table.add_row("F1 (II)", f"{trial_f1ii_mean*100:.2f}%", "Harmonic mean of precision (ii) and recall")
    metrics_table.add_row("Precision (I)", f"{trial_precisioni_mean*100:.2f}%", "Ratio of true positive predictions to total positive predictions (omitting early detections)")
    metrics_table.add_row("F1 (I)", f"{trial_f1i_mean*100:.2f}%", "Harmonic mean of precision (i) and recall")
    metrics_table.add_row("True Positives (II)", f"{trial_tpii_mean:.2f}%", "Pointing event/s correctly detected on the pointing hand ONLY")
    metrics_table.add_row("False Positives (II)", f"{trial_fpii_mean:.2f}%", "Pointing event/s detected early/late or on the wrong hand")
    metrics_table.add_row("False Negatives", f"{trial_fn_mean:.2f}%", "Pointing event/s not detected during pointing gestures\n")
    metrics_table.add_row("False Positives (III)", f"{trial_fpiii_mean:.2f}%", "Pointing event/s detected during non-pointing gestures")
    metrics_table.add_row("True Negatives", f"{trial_tn_mean:.2f}%", "Pointing event/s not detected during non-pointing gestures\n")
    metrics_table.add_row("False Positives", f"{trial_fp_mean:.2f}%", "Pointing event/s detected when pointing was not occurring")
    metrics_table.add_row("True Positives (I)", f"{trial_tpi_mean:.2f}%", "Pointing event/s correctly detected on the pointing hand (ignoring off hand)")
    metrics_table.add_row("False Positives (I)", f"{trial_fpi_mean:.2f}%", "Pointing event/s detected early/late on the pointing hand")

    # Frame Metrics
    # print("Getting per-frame classification confusion")
    frame_tp_mean = metrics['Frame-Level True Positive Rate']
    frame_tn_mean = metrics['Frame-Level True Negative Rate']
    frame_fp_mean = metrics['Frame-Level False Positive Rate']
    frame_fn_mean = metrics['Frame-Level False Negative Rate']
    metrics_csv.extend([frame_tp_mean, frame_tn_mean, frame_fp_mean, frame_fn_mean])
    
    metrics_table.add_section()
    metrics_table.add_row("Frame-Level Metrics", "", "Frame Level metrics, accounting for both hands")
    metrics_table.add_row("TP Rate", f"{frame_tp_mean:.2f}%", "True positive rate")
    metrics_table.add_row("TN Rate", f"{frame_tn_mean:.2f}%", "True negative rate")
    metrics_table.add_row("FP Rate", f"{frame_fp_mean:.2f}%", "False positive rate")
    metrics_table.add_row("FN Rate", f"{frame_fn_mean:.2f}%", "False negative rate")

    # Pointing Latency
    # print("Getting Pointing Latency")
    true_latency = (metrics["Valid Detection Latencies"]) * 10
    true_latency_mean = true_latency.mean()
    true_latency_sd = true_latency.std()

    early_false_latency = (metrics["Early Detection Latencies"]) * 10
    early_false_latency_mean = early_false_latency.mean()
    early_false_latency_sd = early_false_latency.std()
    late_false_latency = (metrics["Late Detection Latencies"]) * 10
    late_false_latency_mean = late_false_latency.mean()
    late_false_latency_sd = late_false_latency.std()
    metrics_csv.extend([early_false_latency_mean,early_false_latency_sd,true_latency_mean,true_latency_sd,late_false_latency_mean,late_false_latency_sd])

    metrics_table.add_section()
    metrics_table.add_row("Pointing Latency", "", "How early/late pointing predictions are made compared to ground truth")
    metrics_table.add_row("Valid Event Latency", f"{true_latency_mean:.2f} (S.D.={true_latency_sd:.2f}, N={true_latency.shape[0]})", "Latency of valid predictions")
    # metrics_table.add_row("Invalid Event Latency", f"{false_latency_mean:.2f} (S.D.={false_latency_sd:.2f}, N={false_latency.shape[0]})", "Latency of invalid predictions (negative: pre-hold, positive: post-hold)")
    metrics_table.add_row("Early Invalid Event Latency", f"{early_false_latency_mean:.2f} (S.D.={early_false_latency_sd:.2f}, N={early_false_latency.shape[0]})", "Latency of invalid predictions before the hold phase")
    metrics_table.add_row("Late Invalid Event Latency", f"{late_false_latency_mean:.2f} (S.D.={late_false_latency_sd:.2f}, N={late_false_latency.shape[0]})", "Latency of invalid predictions after the hold phase")

    # Non-Pointing Latency
    # print("Getting Non-Pointing Latency")
    npg_latency = (metrics["Within Non-Pointing Gesture Raw Latencies"]) * 10
    npg_latency_mean = npg_latency.mean()
    npg_latency_sd = npg_latency.std()
    early_npg_latency = (metrics["Pre Non-Pointing Gesture Raw Latencies"]) * 10
    early_npg_latency_mean = early_npg_latency.mean()
    early_npg_latency_sd = early_npg_latency.std()
    late_npg_latency = (metrics["Post Non-Pointing Gesture Raw Latencies"]) * 10
    late_npg_latency_mean = late_npg_latency.mean()
    late_npg_latency_sd = late_npg_latency.std()
    metrics_csv.extend([early_npg_latency_mean,early_npg_latency_sd,npg_latency_mean,npg_latency_sd,late_npg_latency_mean,late_npg_latency_sd])

    metrics_table.add_section()
    metrics_table.add_row("Non-Pointing Latency", "", "How early/late pointing predictions are made for non-pointing gestures")
    metrics_table.add_row("Within Gesture Latency", f"{npg_latency_mean:.2f} (S.D.={npg_latency_sd:.2f}, N={npg_latency.shape[0]})", "Latency of predictions within non-pointing gestures")
    metrics_table.add_row("Pre-Gesture Latency", f"{early_npg_latency_mean:.2f} (S.D.={early_npg_latency_sd:.2f}, N={early_npg_latency.shape[0]})", "Latency of predictions before non-pointing gestures")
    metrics_table.add_row("Post-Gesture Latency", f"{late_npg_latency_mean:.2f} (S.D.={late_npg_latency_sd:.2f}, N={late_npg_latency.shape[0]})", "Latency of predictions after non-pointing gestures")

    console.print(metrics_table)
    # print("Writing Metrics")
    with open(metrics_path, 'a') as metrics_file:
        metrics_file.write(f"{','.join([str(m) for m in metrics_csv])}\n")

    bin_count = 50

    # Pointing Gesture Latency
    # print("Creating Latency Plots")
    fig, axes = plt.subplots(ncols=3, figsize=(16, 8), sharey=True)

    ## Early
    if early_false_latency.shape[0] > 0:
        early_start = int(np.floor(np.min(early_false_latency)))
        early_end = int(np.ceil(np.max(early_false_latency)))
        early_hist_bins = np.linspace(early_start, early_end, bin_count+1)
        early_hist, _ = np.histogram(early_false_latency, bins=early_hist_bins, range=(early_start, early_end))
        axes[0].hist(early_hist_bins[:-1], early_hist_bins, histtype='bar', edgecolor='k', linewidth=0.2, weights=early_hist, color="#8F6F44")
        axes[0].set_yscale('log')
        del early_hist_bins, early_hist
    else:
        axes[0].text(0.5, 0.5, "N/A...", color='r')
    axes[0].set_ylabel("Detection Event Count (log)")
    axes[0].set_xlabel("Latency (ms)")
    axes[0].set_title("Early Detection Event")

    ## Valid
    if true_latency.shape[0] > 0:
        valid_start = int(np.floor(np.min(true_latency)))
        valid_end = int(np.ceil(np.max(true_latency)))
        valid_hist_bins = np.linspace(valid_start, valid_end, bin_count+1)
        valid_hist, _ = np.histogram(true_latency, bins=valid_hist_bins, range=(valid_start, valid_end))
        axes[1].hist(valid_hist_bins[:-1], valid_hist_bins, histtype='bar', edgecolor='k', linewidth=0.2, weights=valid_hist, color="#415E85")
        axes[1].set_yscale('log')
        del valid_hist_bins, valid_hist
    else:
        axes[1].text(0.5, 0.5, "N/A...", color='r')
    axes[1].set_xlabel("Latency (ms)")
    axes[1].set_title("Valid Detection Events")

    ## Late
    if late_false_latency.shape[0] > 0:
        late_start = int(np.floor(np.min(late_false_latency)))
        late_end = int(np.ceil(np.max(late_false_latency)))
        late_hist_bins =  np.linspace(late_start, late_end, bin_count+1)
        late_hist, _ = np.histogram(late_false_latency, bins=late_hist_bins, range=(late_start, late_end))
        axes[2].hist(late_hist_bins[:-1], late_hist_bins, histtype='bar', edgecolor='k', linewidth=0.2, weights=late_hist, color="#8F4444")
        axes[2].set_yscale('log')
        del late_hist_bins, late_hist
    else:
        axes[2].text(0.5, 0.5, "N/A...", color='r')
    axes[2].set_xlabel("Latency (ms)")
    axes[2].set_title("Late Detection Events")

    ## Save
    fig.suptitle(f"{title} - Pointing Gesture Detection Event Latency Histograms")
    strict_path = join(metrics_plots, model_config[1])
    if not isdir(strict_path):
        mkdir(strict_path)
    resolution_config_path = join(strict_path, model_config[3])
    if not isdir(resolution_config_path):
        mkdir(resolution_config_path)
    model_config_path = join(resolution_config_path, model_config[0])
    if not isdir(model_config_path):
        mkdir(model_config_path)
    latency_fig_path = join(model_config_path, f"{model_config[2]}_PGLatency.png")
    fig.savefig(latency_fig_path)
    plt.close(fig)

    # Non-Pointing Gesture Latency
    fig, axes = plt.subplots(ncols=3, figsize=(16, 8), sharey=True)

    ## Early
    if early_npg_latency.shape[0] > 0:
        early_start = int(np.floor(np.min(early_npg_latency)))
        early_end = int(np.ceil(np.max(early_npg_latency)))
        early_hist_bins = np.linspace(early_start, early_end, bin_count+1)
        early_hist, _ = np.histogram(early_npg_latency, bins=early_hist_bins, range=(early_start, early_end))
        axes[0].hist(early_hist_bins[:-1], early_hist_bins, histtype='bar', edgecolor='k', linewidth=0.2, weights=early_hist, color="#8F6F44")
        axes[0].set_yscale('log')
        del early_hist_bins, early_hist
    else:
        axes[0].text(0.5, 0.5, "N/A...", color='r')
    axes[0].set_ylabel("Detection Event Count (log)")
    axes[0].set_xlabel("Latency (ms)")
    axes[0].set_title("Pre-Gesture Detection Events")

    ## Valid
    if npg_latency.shape[0] > 0:
        valid_start = int(np.floor(np.min(npg_latency)))
        valid_end = int(np.ceil(np.max(npg_latency)))
        valid_hist_bins = np.linspace(valid_start, valid_end, bin_count+1)
        valid_hist, _ = np.histogram(npg_latency, bins=valid_hist_bins, range=(valid_start, valid_end))
        axes[1].hist(valid_hist_bins[:-1], valid_hist_bins, histtype='bar', edgecolor='k', linewidth=0.2, weights=valid_hist, color="#415E85")
        axes[1].set_yscale('log')
        del valid_hist_bins, valid_hist
    else:
        axes[1].text(0.5, 0.5, "N/A...", color='r')
    axes[1].set_xlabel("Latency (ms)")
    axes[1].set_title("In-Gesture Detection Events")

    ## Late
    if late_npg_latency.shape[0] > 0:
        late_start = int(np.floor(np.min(late_npg_latency)))
        late_end = int(np.ceil(np.max(late_npg_latency)))
        late_hist_bins =  np.linspace(late_start, late_end, bin_count+1)
        late_hist, _ = np.histogram(late_npg_latency, bins=late_hist_bins, range=(late_start, late_end))
        axes[2].hist(late_hist_bins[:-1], late_hist_bins, histtype='bar', edgecolor='k', linewidth=0.2, weights=late_hist, color="#8F4444")
        axes[2].set_yscale('log')
        del late_hist_bins, late_hist
    else:
        axes[2].text(0.5, 0.5, "N/A...", color='r')
    axes[2].set_xlabel("Latency (ms)")
    axes[2].set_title("Post-Gesture Detection Events")

    ## Save
    fig.suptitle(f"{title} - Non-Pointing Gesture Detection Event Latency Histograms")
    strict_path = join(metrics_plots, model_config[1])
    if not isdir(strict_path):
        mkdir(strict_path)
    resolution_config_path = join(strict_path, model_config[3])
    if not isdir(resolution_config_path):
        mkdir(resolution_config_path)
    model_config_path = join(resolution_config_path, model_config[0])
    if not isdir(model_config_path):
        mkdir(model_config_path)
    latency_fig_path = join(model_config_path, f"{model_config[2]}_NPGLatency.png")
    fig.savefig(latency_fig_path)
    plt.close(fig)

    # print("Class Probabilities")
    # Class probabilities
    # print("Creating Missclassification Plots")
    tpi_class_probs = metrics["True Positive (I) Class Probabilities"]
    tpii_class_probs = metrics["True Positive (II) Class Probabilities"]
    fpi_class_probs = metrics["False Positive (I) Class Probabilities"]
    fpii_class_probs = metrics["False Positive (II) Class Probabilities"]
    fpiii_class_probs = metrics["False Positive (III) Class Probabilities"]
    tn_class_probs = metrics["True Negative Class Probabilities"]
    fn_class_probs = metrics["False Negative Class Probabilities"]

    # tpi
    class_colours = [
        "#790D0D", "#A72020","#DD7474",
        "#0D3379", "#205BA7","#74A2DD",
    ]
    class_names = ["P(Null)", "P(Start)", "P(Hold)"]
    hand_names = [("On Hand", "Left"), ("Off Hand", "Right")]
    start = 0.
    end = 1.
    hist_bins = np.linspace(start, end, bin_count+1)
    for s_name, name, sub_probs in [
        ("TruePositives", "True Positives Class Probabilities", [    
            ("True Positive (I)", tpi_class_probs, 0),
            ("True Positive (II)", tpii_class_probs, 0)
        ]),
        ("FalsePositives", "False Positives Class Probabilities", [
            ("False Positive (I)", fpi_class_probs, 0),
            ("False Positive (II)", fpii_class_probs, 0),
            ("False Positive (III)", fpiii_class_probs, 1)
        ]),
        ("Negatives", "Negative Trial Class Probabilities", [
            ("True Negative", tn_class_probs, 1),
            ("False Negative", fn_class_probs, 0)
        ])
    ]:
        # print(f"Plotting {name} - {probs.shape}")
        fig, axes = plt.subplots(ncols=len(sub_probs), nrows=2, figsize=(16, 8), sharex=True, sharey=True)
        fig.suptitle(name)

        # print(axes.shape)
        for i, (p_name, probs, hand_name_idx) in enumerate(sub_probs):
            if probs.shape[0] > 0:
                for j in range(2):
                    hand_hist_data = []
                    hand_hist_colours = []
                    hand_hist_labels = []
                    for k in range(3):
                        idx = (3*j) + k
                        class_probs = probs[:, idx]
                        hist, _ = np.histogram(class_probs, bins=hist_bins, range=(start, end))
                        hand_hist_data.append(hist)
                        hand_hist_colours.append(class_colours[idx])
                        hand_hist_labels.append(class_names[k])
                    axes[j,i].set_ylabel(f"{hand_names[j][hand_name_idx]}")

                    if j > 0:
                        axes[j,i].set_xlabel(f"{p_name} Probability")
                    axes[j, i].hist([hist_bins[:-1] for _ in hand_hist_data], hist_bins, histtype='bar', edgecolor='k', linewidth=0.2, weights=hand_hist_data, color=hand_hist_colours, label=hand_hist_labels)
                    axes[j, i].legend()
                    # del hand_hist_data, hand_hist_colours, hand_hist_labels
            # print(f"Getting path for {name}")
            strict_path = join(metrics_plots, model_config[1])
            if not isdir(strict_path):
                mkdir(strict_path)
            resolution_config_path = join(strict_path, model_config[3])
            if not isdir(resolution_config_path):
                mkdir(resolution_config_path)
            model_config_path = join(resolution_config_path, model_config[0])
            if not isdir(model_config_path):
                mkdir(model_config_path)
            class_prob_fig_path = join(model_config_path, f"ClassProb_{model_config[2]}_{s_name}.png")
            # print(f"Saving {class_prob_fig_path} plot")
            fig.savefig(class_prob_fig_path)
            plt.close(fig)

    return trial_accuracy_mean, model_config_path

def plot_ROC(evaluation):
    pass

def group_windows_by_trial(dataset, fields=None):
    grouped_test_trials = {} # {t: (a[1], []) for t, a in test_trials.items()}

    for idx in range(len(dataset)):
        trial_key, _file, window, annotations = dataset.data[idx]
        if fields is not None and trial_key.split("_")[0] not in fields:
            continue
        window_start_idx = window[0]
        window_end_idx = window[-1]
        resample_idx = annotations["Resample"]
        resampled_trial_key  = f"{resample_idx}_{trial_key}"
        # Track the window start and end (within the trial) and the index within the dataset for the window data
        if resampled_trial_key not in grouped_test_trials:
            grouped_test_trials[resampled_trial_key] = (annotations, [])
        grouped_test_trials[resampled_trial_key][1].append((window_start_idx, window_end_idx, idx))

    return grouped_test_trials

def lpocv_processing(trials, checkpoint_dir, model_path, architecture, expected_trial_length, input_features, output_features, model_args, trial_limit, metrics_path, metrics_plots):
    def process_lpocv_fold(fold_grouped_trial_windows, lpocv_dataset, model_builder, threshold, using_joint_classes, pointing_class,accepted_gt_pointing_labels, distance, dual_pointing_resulution_strategy, p_bar, lpocv_task, fold_idx, lpocv_queue:Queue, e:Event):
        try:
            if e.is_set():
                lpocv_queue.put((None, None))
                return
            model = model_builder(threshold, dual_pointing_resulution_strategy)
            evaluation, classification_failures = evaluate_detection(model, using_joint_classes, pointing_class, lpocv_dataset, fold_grouped_trial_windows, p_bar, accepted_gt_pointing_labels, distance, fold_idx, exit_event=e)
            model.free()

            # lpocv_evaluations.append(processed_evaluation)
            lpocv_queue.put((fold_idx, evaluation, classification_failures))
        except Exception as e:
            console.print(f"\n".join(traceback.format_exception(e)))
            lpocv_queue.put((fold_idx, None, None))

        p_bar.advance(lpocv_task)
    
    train_trials, validate_trials, test_trials, excluded_trial_groups = PointingDataset.lno_test_train_trial_split(
        trials, 0.3,
        lambda a: a[PointingDatasetBuilder.DATASET_ID],
        lambda a: a[PointingDatasetBuilder.PARTICIPANT]
    )
    
    models, model_params, lpocv_dataset, input_features, model_class_sizes, pointing_class, using_joint_classes = load_model_and_dataset(checkpoint_dir, train_trials | validate_trials, model_path, architecture, expected_trial_length, input_features, output_features, model_args, trial_limit)

    # grouped_trial_windows = group_windows_by_trial(lpocv_dataset)
    # 250ms / sample_rate = prediction frame distance
    valid_early_distance = 250 // (10)
    lpocv_fold_count = 3
    console.log(f"Generating {lpocv_fold_count} LPOCV folds")
    lpocv_folds = None
    with Progress(console=console, transient=True) as p_bar:
        lpocv_folds = lpocv_dataset.nested_leavepout_split(
            lpocv_fold_count, 
            lambda a: a[PointingDatasetBuilder.DATASET_ID],
            lambda a: a[PointingDatasetBuilder.PARTICIPANT],
            p_bar=p_bar
        )

    grouped_trial_lpocv_folds = []
    with Progress(console=console, transient=True) as p_bar:
        lpocv_task = p_bar.add_task("Grouping Windows in LPO folds by trial key and resample idx", total=None)
        for fold_idx, (train_indices, validate_indices, fields) in enumerate(lpocv_folds):
            console.log(f"Fold-{fold_idx} | Train: {train_indices.shape}, Validate: {validate_indices.shape}, LPO Participants: {fields}")
            fold_grouped_trial_windows = group_windows_by_trial(lpocv_dataset, fields)
            grouped_trial_lpocv_folds.append(fold_grouped_trial_windows)
            p_bar.update(lpocv_task, total=lpocv_fold_count, completed=fold_idx+1, refresh=True)

    console.print("\n########## Model Evaluation ##########\n")

    best_model_score = 0
    best_model_config = None
    strict_eval = ("Strict (HOLD only)", [pointing_class]) 
    relaxed_eval = ("Relaxed (START & HOLD)", [pointing_class, pointing_class-1])

    model_configurations = get_model_configs(models, input_features, model_class_sizes, pointing_class, 1 if model_args.resample is None else model_args.resample)
    cancelled = False
    exit_event = Event()
    executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="ModelConfigTesting")
    queue = Queue()
    def shutdown_pool(signum, frame):
        print(f"Shutting down the threadpool {executor._thread_name_prefix}")
        print(f"Shutting down the threadpool {executor._thread_name_prefix}")
        print(f"Shutting down the threadpool {executor._thread_name_prefix}")
        print(f"Shutting down the threadpool {executor._thread_name_prefix}")
        queue.put((None, None))
        exit_event.set()
        executor.shutdown(wait=False, cancel_futures=True)
    print("Updating interrupt handler")
    original_sig_handler = signal.signal(signal.SIGINT, shutdown_pool)
    print("interrupt handler updated")
    with Progress(console=console) as p_bar:
        mc_task = p_bar.add_task("Evaluating trial level performance for model configurations", total=len(model_configurations))
        threshold_task = p_bar.add_task("Evaluating current model configuration against thresholds", total=None)
        lpocv_task = p_bar.add_task("Evaluating trial level performance for model configuration", total=None)
        # multipoint = p_bar.add_task("Evaluating against different multiple pointing event resolution", total=None)
        for model_name, model_builder, thresholds, strict_evaluation_only in model_configurations:
            # Some decoders may not be applicable to all underlying models due to the number of classes they predict, so we want to skip if the case.
            if cancelled:
                break
            if thresholds is None:
                console.print(f"Skipping {model_name} as it is not applicable for the underlying model")
                continue
            for strictness_level, accepted_gt_pointing_labels in [strict_eval] if strict_evaluation_only else [relaxed_eval]:#, strict_eval]:
                if cancelled:
                    break
                if len(accepted_gt_pointing_labels) > pointing_class:
                    console.print(f"Skipping {strictness_level} evaluation as there are no start phases in the ground truth")
                    continue
                p_bar.reset(threshold_task, description=f"{strictness_level} evaluation (Pointing Detected in {accepted_gt_pointing_labels}) of {model_name}", total=len(thresholds))
                for threshold_label, threshold in thresholds:
                    if cancelled:
                        break
                    console.log(f"Accepting Early detections if within {valid_early_distance} frames")
                    # p_bar.reset(multipoint, description=f"Evaluating against different multiple pointing event resolution", total=3)
                    dual_pointing_resulution_strategy = FreePointDetection.HIGHEST_CONFIDENCE
                    # for dual_pointing_resulution_strategy in [FreePointDetection.HIGHEST_CONFIDENCE]: #, FreePointDetection.OMIT, FreePointDetection.FIRST_EVENT]:
                    lpocv_queue = Queue()
                    p_bar.reset(lpocv_task, description=f"Evaluating against LPOCV Folds with {dual_pointing_resulution_strategy} resolution", total=lpocv_fold_count)
                    futures = []
                    for fold_idx, fold_trial_grouped_windows in enumerate(grouped_trial_lpocv_folds):
                        console.log(f"{fold_idx} | Evaluating {len(fold_grouped_trial_windows)} Resampled Trials")
                        f = executor.submit(process_lpocv_fold, fold_trial_grouped_windows, lpocv_dataset, model_builder, threshold, using_joint_classes, pointing_class, accepted_gt_pointing_labels, valid_early_distance, dual_pointing_resulution_strategy, p_bar, lpocv_task, fold_idx, lpocv_queue, exit_event)
                        futures.append(f)
                
                    lpocv_metrics = {}
                    behaviour_metrics = {}
                    classification_failures = []
                    for future in as_completed(futures):
                        if cancelled:
                            break
                        future_except = future.exception()
                        if future_except is not None:
                            console.log(f"Future Failed: {''.join(traceback.format_exception(future_except))}")
                        if future.cancelled():
                            cancelled = True
                            break
                        while not lpocv_queue.empty():
                            fold_idx, fold_result = lpocv_queue.get()
                            if fold_idx is None and fold_result is None:
                                cancelled = True
                                break
                            if fold_result is None:
                                console.log(f"LPOCV Fold {fold_idx} could not be performed, see logs for error")
                            else:
                                fold_eval, cf = fold_result
                                trial_count = len(fold_eval["Behaviour"])
                                pointing_trials = np.array(fold_eval["Is Pointing"]).sum()
                                
                                processed_evaluation = process_evaluation(fold_eval, f"{model_name} ({dual_pointing_resulution_strategy}) with {threshold_label} - {strictness_level}", trial_count, pointing_trials, fold_idx)
                                classification_failures.append(cf)

                                # TODO: Breakdown by behaviour

                                for k in processed_evaluation.keys():
                                    if k not in lpocv_metrics:
                                        if isinstance(processed_evaluation[k], np.ndarray):
                                            lpocv_metrics[k] = processed_evaluation[k]
                                        else:
                                            lpocv_metrics[k] = np.array([processed_evaluation[k]])
                                    else:
                                        if isinstance(processed_evaluation[k], np.ndarray):
                                            lpocv_metrics[k] = np.concat((lpocv_metrics[k], processed_evaluation[k]), axis=0)
                                        else:
                                            lpocv_metrics[k] = np.concat((lpocv_metrics[k], [processed_evaluation[k]]), axis=0)

                    console.log("Processing LPOCV Metric Averages")
                    strict_path = join(metrics_plots, strictness_level)
                    if not isdir(strict_path):
                        mkdir(strict_path)
                    resolution_config_path = join(strict_path, dual_pointing_resulution_strategy)
                    if not isdir(resolution_config_path):
                        mkdir(resolution_config_path)
                    model_config_path = join(resolution_config_path, model_name)
                    if not isdir(model_config_path):
                        mkdir(model_config_path)
                    classification_failures = pd.concat(classification_failures, ignore_index=True)
                    classification_failures.to_csv(join(model_config_path, f"ClassificationFailures{threshold_label}.csv"), index=False)

                    handed_trial_accuracy_mean = mean_metrics((model_name, strictness_level, threshold_label, dual_pointing_resulution_strategy), lpocv_metrics, metrics_path, metrics_plots, model_params.get("predicted_frames", -1), 5)

                    # Only accept strictly evaluated models
                    if len(accepted_gt_pointing_labels) == 1 and handed_trial_accuracy_mean > best_model_score:
                        best_model_config = ((model_name, model_builder, model_params, models[0].nan_strategy), (threshold_label, threshold, dual_pointing_resulution_strategy), pointing_class)
                        best_model_score = handed_trial_accuracy_mean
                        
                    # p_bar.advance(multipoint)                
                    p_bar.advance(threshold_task)
                    
            p_bar.advance(mc_task)
            if cancelled:
                break

    if cancelled:
        exit(1)

    signal.signal(signal.SIGINT, original_sig_handler)
    executor.shutdown()

    del lpocv_dataset
    del lpocv_folds
    return best_model_config

def test_processing(trials, checkpoint_dir, model_path, architecture, expected_trial_length, input_features, output_features, model_args, trial_limit, metrics_path, metrics_plots, workers=6, precomputed=None):
    def process_threshold(grouped_trial_windows, dataset, model_builder, threshold, using_joint_classes, pointing_class,accepted_gt_pointing_labels, distance, dual_pointing_resulution_strategy, use_precomputed, p_bar, fold_idx, queue:Queue, exit_event:Event):
        if exit_event.is_set():
            queue.put((None, None))
            return
        try:
            model = model_builder(threshold, dual_pointing_resulution_strategy)
            evaluation = evaluate_detection(model, using_joint_classes, pointing_class, dataset, grouped_trial_windows, p_bar, accepted_gt_pointing_labels, distance, fold_idx, use_precomputed, exit_event)
            model.free()
            queue.put((fold_idx, evaluation))
            # return (fold_idx, evaluation)
        except Exception as e:
            console.print_exception() # f"\n".join(traceback.format_exception(e))
            queue.put((fold_idx, None))
            # return (fold_idx, None)
    
    train_trials, validate_trials, test_trials, excluded_trial_groups = PointingDataset.lno_test_train_trial_split(
        trials, 0.3,
        lambda a: a[PointingDatasetBuilder.DATASET_ID],
        lambda a: a[PointingDatasetBuilder.PARTICIPANT]
    )
    
    models, model_params, dataset, input_features, model_class_sizes, pointing_class, using_joint_classes = load_model_and_dataset(checkpoint_dir, validate_trials, model_path, architecture, expected_trial_length, input_features, output_features, model_args, trial_limit, precomputed)

    # grouped_trial_windows = group_windows_by_trial(lpocv_dataset)
    # 250ms / sample_rate = prediction frame distance
    valid_late_distance = 100 // dataset.frame_length_ms # get number of frames that represents 100 ms
    
    console.log("Grouping Windows in LPO folds by trial key and resample idx")
    grouped_trials = group_windows_by_trial(dataset)

    console.print("\n########## Model Evaluation ##########\n")

    best_model_score = 0
    best_model_config = None
    strict_eval = ("Strict (HOLD only)", [pointing_class]) 
    relaxed_eval = ("Relaxed (START & HOLD)", [pointing_class, pointing_class-1])

    model_configurations = get_model_configs(models, input_features, model_class_sizes, pointing_class, 1 if model_args.resample is None else model_args.resample)
    cancelled = False
    exit_event = Event()
    executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="ModelConfigTesting")
    queue = Queue()

    def shutdown_pool(signum, frame):
        print(f"Shutting down the threadpool {executor._thread_name_prefix}")
        print(f"Shutting down the threadpool {executor._thread_name_prefix}")
        print(f"Shutting down the threadpool {executor._thread_name_prefix}")
        print(f"Shutting down the threadpool {executor._thread_name_prefix}")
        queue.put((None, None))
        exit_event.set()
        cancelled = True
        executor.shutdown(wait=False, cancel_futures=True)

    original_sig_handler = signal.signal(signal.SIGINT, shutdown_pool)
    with Progress(console=console, refresh_per_second=0.5) as p_bar:
        mc_task = p_bar.add_task("Evaluating trial level performance for model configurations", total=len(model_configurations))
        threshold_task = p_bar.add_task("Evaluating current model configuration against thresholds", total=None)
        # multipoint = p_bar.add_task("Evaluating against different multiple pointing event resolution", total=None)
        for model_name, model_builder, thresholds, strict_evaluation_only in model_configurations:
            if cancelled:
                break
            # Some decoders may not be applicable to all underlying models due to the number of classes they predict, so we want to skip if the case.
            if thresholds is None:
                console.print(f"Skipping {model_name} as it is not applicable for the underlying model")
                continue
            for strictness_level, accepted_gt_pointing_labels in [relaxed_eval] if strict_evaluation_only else [relaxed_eval, strict_eval]:
                if cancelled:
                    break
                if len(accepted_gt_pointing_labels) > pointing_class:
                    console.print(f"Skipping {strictness_level} evaluation as there are no start phases in the ground truth")
                    continue
                p_bar.reset(threshold_task, description=f"{strictness_level} evaluation (Pointing Detected in {accepted_gt_pointing_labels}) of {model_name}", total=len(thresholds))
                console.log(f"Accepting Early detections if within {valid_late_distance} frames")
                # p_bar.reset(multipoint, description=f"Evaluating against different multiple pointing event resolution", total=3)
                dual_pointing_resulution_strategy = FreePointDetection.HIGHEST_CONFIDENCE
                futures = []
                for fold_idx, threshold in thresholds:
                    console.log(f"Scheduling threshold: {fold_idx}")
                    f = executor.submit(process_threshold, grouped_trials, dataset, model_builder, threshold, using_joint_classes, pointing_class, accepted_gt_pointing_labels, valid_late_distance, dual_pointing_resulution_strategy, precomputed is not None, p_bar, fold_idx, queue, exit_event)
                    futures.append(f)

                # console.log("Awaiting futures")
                for future in as_completed(futures):
                    if cancelled:
                        break
                    # print("Eval completed")
                    try:
                        future_except = future.exception(5)
                        if future_except is not None:
                            print(f"Future Failed: {''.join(traceback.format_exception(future_except))}")
                            continue
                        future_cancelled = future.cancelled()
                        if future_cancelled:
                            print(f"Future Cancelled")
                            continue
                    except:
                        console.print_exception(width=120, word_wrap=True, show_locals=True)

                    while not queue.empty():
                        print(f"Future Completed")
                        threshold_label, fold_result = queue.get()
                        if threshold_label is None and fold_result is None:
                            print("Cancelling")
                            cancelled=True
                            break
                        if fold_result is None:
                            print(f"{threshold_label} | could not be performed, see logs for error")
                        else:
                            print(f"{threshold_label} | Threshold evaluated")
                            fold_eval, classification_failures = fold_result
                            trial_count = len(fold_eval["Behaviour"])
                            pointing_trials = np.array(fold_eval["Is Pointing"]).sum()

                            print(f"{threshold_label} | Processing Evaluation")
                            processed_evaluation = process_evaluation(fold_eval, f"{model_name} ({dual_pointing_resulution_strategy}) with {threshold_label} - {strictness_level}", trial_count, pointing_trials, threshold_label, log=False)

                            print(f"{threshold_label} | Saving Metrics")
                            handed_trial_accuracy_mean, model_config_path = save_metrics((model_name, strictness_level, threshold_label, dual_pointing_resulution_strategy), processed_evaluation, metrics_path, metrics_plots)

                            print(f"{threshold_label} | Saving misclassifications: {model_config_path}")
                            classification_failures.to_csv(join(model_config_path, f"ClassificationFailures_{threshold_label}.csv"), index=False)
                            
                            # # TODO: Breakdown by behaviour
                            # if len(accepted_gt_pointing_labels) == 1 and handed_trial_accuracy_mean > best_model_score:
                            #     best_model_config = ((model_name, model_builder), (threshold_label, dual_pointing_resulution_strategy), pointing_class)
                            #     best_model_score = handed_trial_accuracy_mean
                        
                            print(f"{threshold_label} | Comparing to best model")
                            if len(accepted_gt_pointing_labels) == 1 and handed_trial_accuracy_mean > best_model_score:
                                print(f"{threshold_label} | Set as new best model")
                                best_model_config = ((model_name, model_builder, model_params, models[0].nan_strategy), (threshold_label, threshold, dual_pointing_resulution_strategy), pointing_class)
                                best_model_score = handed_trial_accuracy_mean
                        p_bar.advance(threshold_task)
                    # p_bar.advance(multipoint)       

                    if cancelled:
                        break         
            p_bar.advance(mc_task)
            if cancelled:
                break

    if cancelled:
        exit(1)

    signal.signal(signal.SIGINT, original_sig_handler)
    executor.shutdown()
    del dataset
    del grouped_trials
    
    return best_model_config

def get_model_configs(models, input_features, model_class_sizes, pointing_class, resample):
    model_configurations = [
        # ( 
        #     "Require StartOrHold Thresholded", 
        #     lambda t, r: FreePointDetection(models, lambda: RequirePrecedingStartPhasesWithThreshold(pointing_class, *t), input_features, model_class_sizes, pointing_class, resample, two_hand_strategy=r), 
        #     [
        #         (f"{i}-start-prior-to-hold_1-buffer_{t}_{k}-thresholds", (t, i, 1, True, k))
        #         for t in [0.7,0.75,0.8] for i in [3,5,7]for k in [0.8,0.85,0.9]
        #     ] if pointing_class > 1 else None,
        #     True
        # ),
        (
            "Require Contiguous StartOrHold Thresholded", 
            lambda t, r: FreePointDetection(models, lambda: RequireContiguousPrecedingStartPhases(pointing_class, *t), input_features, model_class_sizes, pointing_class, resample, two_hand_strategy=r), 
            [
                (f"{i}-contiguous-startOrHoldThresholded-prior-to-hold_{t}_{j}-thresholds", (t, i, 1, True, j)) 
                for t in [0.75,0.8,0.85] for i in [3,5,7] for j in [0.8,0.85,0.9]
            ] if pointing_class > 1 else None, 
            True
        ),
        (
            "Require Contiguous Start", 
            lambda t, r: FreePointDetection(models, lambda: RequireContiguousPrecedingStartPhases(pointing_class, *t), input_features, model_class_sizes, pointing_class, resample, two_hand_strategy=r), 
            [
                (f"{i}-contiguous-start-prior-to-hold_{t}_{k}-thresholds", (t, i, 1, False, k)) 
                for t in [0.75,0.8,0.85] for i in [3,5,7] for k in [0.7,0.75,0.8,0.85]
            ] if pointing_class > 1 else None, 
            True
        ),
        (
            "Require Contiguous StartOrHold", 
            lambda t, r: FreePointDetection(models, lambda: RequireContiguousPrecedingStartPhases(pointing_class, *t), input_features, model_class_sizes, pointing_class, resample, two_hand_strategy=r), 
            [
                (f"{i}-contiguous-startOrHold-prior-to-hold_{t}-threshold", (t, i, 1, True, None)) 
                for t in [0.75,0.8,0.85] for i in [3,5,7]
            ] if pointing_class > 1 else None, 
            True
        ),
        ( 
            "Require Start With Hold Threshold", 
            lambda t, r: FreePointDetection(models, lambda: RequirePrecedingStartPhasesWithThreshold(pointing_class, *t), input_features, model_class_sizes, pointing_class, resample, two_hand_strategy=r), 
            [
                (f"{i}-start-prior-to-hold_{t}-threshold", (t, i, 1, False, None))
                for t in [0.75,0.8,0.85] for i in [3,5,7]
            ] if pointing_class > 1 else None,
            True
        ),
        ( 
            "Require StartOrHold With Hold Threshold", 
            lambda t, r: FreePointDetection(models, lambda: RequirePrecedingStartPhasesWithThreshold(pointing_class, *t), input_features, model_class_sizes, pointing_class, resample, two_hand_strategy=r), 
            [
                (f"{i}-startOrHold-prior-to-hold_{t}-threshold", (t, i, 1, True, None))
                for t in [0.75,0.8,0.85] for i in [3,5]
            ] if pointing_class > 1 else None,
            True
        ),
        (
            "Require Min Hold", 
            lambda t, r: FreePointDetection(models, lambda: RequireMinimumHoldDuration(pointing_class, *t), input_features, model_class_sizes, pointing_class, resample, two_hand_strategy=r), 
            [
                (f"{i}-hold_threshold-{t}", (t, i, 1)) for t in [0.5,0.55,0.6,0.65] for i in range(1,4)
            ] if pointing_class > 1 else None, 
            True
        ), 
        (
            "Naive", 
            lambda _, r: FreePointDetection(models, lambda: NaiveModelHeuristics(pointing_class), input_features, model_class_sizes, pointing_class, resample, two_hand_strategy=r), 
            [("NA", None)], 
            True
        ),
        (
            "Naive Threshold", 
            lambda t, r: FreePointDetection(models, lambda: PointingClassThresholdHeuristics(pointing_class, t), input_features, model_class_sizes, pointing_class, resample, two_hand_strategy=r), 
            [(f"0.{i}-threshold", i*0.1) for i in range(1, 10)], 
            True
        ),
        # ("Naive One-Handed Model", lambda _: FreePointDetection(models, lambda: NaiveModelHeuristics(pointing_class), input_features, model_class_sizes, one_handed = True), [("NA", None)] if using_joint_classes else None, False), # skip if model predicts joint class for hand and phase
    ]
    return model_configurations

def precompute_model_output(precomputed_dir_path, trials, checkpoint_dir, model_path, architecture, expected_trial_length, input_features, output_features, model_args, workers):
    def save_precomputed_data(model_output:pd.DataFrame, trial_key, output_path, p_bar, spc_task):
        model_output.to_csv(join(output_path, f"{trial_key}_PC.csv"), float_format='%.8g')
        p_bar.advance(spc_task)

    train_trials, validate_trials, test_trials, excluded_trial_groups = PointingDataset.lno_test_train_trial_split(
        trials, 0.3,
        lambda a: a[PointingDatasetBuilder.DATASET_ID],
        lambda a: a[PointingDatasetBuilder.PARTICIPANT]
    )
    models, model_params, dataset, input_features, model_class_sizes, pointing_class, using_joint_classes = load_model_and_dataset(checkpoint_dir, validate_trials | test_trials, model_path, architecture, expected_trial_length, input_features, output_features, model_args, -1, None)

    precomputed_trials = {}
    model = FreePointDetection(models, lambda: NaiveModelHeuristics(pointing_class), input_features, model_class_sizes, pointing_class, 1 if model_args.resample is None else model_args.resample)

    cancelled = False
    exit_event = Event()
    executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="ModelPrecomp")
    queue = Queue()
    print("Updating interrupt handler")
    original_sig_handler = signal.signal(signal.SIGINT, lambda i, f, p=executor, q=queue, e=exit_event: shutdown_pool(i, f, p, q, e))
    print("interrupt handler updated")
    with Progress(console=console) as p_bar:
        grouped_trials = group_windows_by_trial(dataset)
        tpc_task = p_bar.add_task("Precomputing model output", total=len(grouped_trials))
        wpc_task = p_bar.add_task("...", total=None)
        spc_task = p_bar.add_task("Saving precomputed output", total=len(grouped_trials))
        for k in grouped_trials.keys():
            annotations, windows = grouped_trials[k]
            hand                      = annotations[PointingDatasetBuilder.POINTING_HAND]
            behaviour                 = annotations[PointingDatasetBuilder.BEHAVIOUR_INFO][1]
            is_pointing_gesture       = behaviour in PointingDatasetBuilder.POINTING_BEHAVIOURS
            is_left_pointing_gesture  = is_pointing_gesture and (hand == "LEFT")
            is_right_pointing_gesture = is_pointing_gesture and (hand == "RIGHT")
            window_output = []
            p_bar.reset(wpc_task, total=len(windows), description=f"Precomputing model output for: {k}")
            for window_start_frame, window_end_frame, window_idx in windows:
                model_in, ground_truth, _length, _annotations = dataset[window_idx]
                prediction_length = ground_truth.shape[0]
                left_pointing_event, right_pointing_event = model.detect_pointing(model_in)
                gt_left = np.zeros(prediction_length)
                gt_right = np.zeros(prediction_length)
                # prediction_start_frame = window_end_frame-prediction_length
                if ground_truth.ndim == 1 or ground_truth.shape[1] == 1:
                    if using_joint_classes:
                        if ground_truth.ndim > 1:
                            ground_truth = ground_truth.ravel()
                        gt_left[ground_truth[:]<=pointing_class] = ground_truth[(ground_truth[:]<=pointing_class)]
                        # gt_right[ground_truth[:]==0] = ground_truth[ground_truth[:]==0, 0]
                        gt_right[ground_truth[:]>pointing_class] = ground_truth[(ground_truth[:]>pointing_class)]-pointing_class
                    else:
                        if is_left_pointing_gesture and not model.one_handed:
                            gt_left[:] = ground_truth[:, 0]
                        if is_right_pointing_gesture:
                            gt_right[:] = ground_truth[:, 0]
                else:
                    gt_left[:] = ground_truth[:, 0]
                    gt_right[:] = ground_truth[:, 1]
                raw_model_output = np.concat((left_pointing_event.raw_labels, right_pointing_event.raw_labels, np.column_stack((gt_left, gt_right))), axis=1)
                window_output.append(raw_model_output)
                p_bar.advance(wpc_task)

            stacked = np.vstack(window_output)

            multi_index = pd.MultiIndex.from_product(
                [range(len(window_output)), range(window_output[0].shape[0])],
                names=["window", "frame"]
            )
            df = pd.DataFrame(stacked, index=multi_index, columns=["LN","LS","LH","RN","RS","RH","LGT","RGT"])
            precomputed_trials[k] = df
            p_bar.advance(tpc_task)
            executor.submit(save_precomputed_data, df, k, precomputed_dir_path, p_bar, spc_task)

    del dataset
    model.free()
    del model

    if cancelled:
        exit(1)

    signal.signal(signal.SIGINT, original_sig_handler)
    executor.shutdown()

    return precomputed_trials

    # TODO - Gesture end (once hold detected, when does hold stop)
    # TODO - Interact on pointing end (try to determine pointing as contiguous hold phase within buffer) - event on mouse-up
    # TODO - Ignore subsequent detections within the hold
    # TODO - Evaluate classification based on the overlap of predicted hold phase block and ground truth, within some range of gesture end (e.g. if the 'gesture' is predicted and exceeds by a ~100ms, that should be fine.)

def main(checkpoint_dir, model_path, architecture, expected_trial_length, input_features, output_features, model_args, trial_limit, workers, use_precomputed):
    trials = PointingDatasetBuilder.__fetchtrials__(model_args.training_data_dir, limit=trial_limit) #, restrictions = right_handed_data if one_handed else None)
    
    metrics_path = join(checkpoint_dir, "ModelConfigMetrics-LPOCV.csv")
    metrics_plots = join(checkpoint_dir, "ModelConfigMetrics-LPOCV-plots")
    if not isdir(metrics_plots):
        mkdir(metrics_plots)
    with open(metrics_path, 'w') as metrics_file:
        metrics_file.write("Config Name,Strictness,Threshold,Dual Pointing Event Resolution Strategy,Any Hit,Accuracy,Recall,Precision (I),Precision (II),F1 (I),F1 (II),True Positive Rate (I),True Positive Rate (II),True Negative Rate,False Positive Rate,False Positive Rate (I),False Positive Rate (II),False Positive Rate (III),False Negative Rate,Frame-Level TPR,Frame-Level TNR,Frame-Level FPR,Frame-Level FNR,Early Latency (Mean),Early Latency (Std.Dev.),Valid Latency (Mean),Valid Latency (Std.Dev.),Late Latency (Mean),Late Latency (Std.Dev.),Pre Non-Pointing Latency (Mean),Pre Non-Pointing Latency (Std.Dev.),Within Non-Pointing Latency (Mean),Within Non-Pointing Latency (Std.Dev.),Post Non-Pointing Latency (Mean),Post Non-Pointing Latency (Std.Dev.)\n")

    precomputed_trials = None
    precomputed_dir_path = Path(join(checkpoint_dir, "precomputed_model_output"))
    if use_precomputed:
        if isdir(precomputed_dir_path):
            if len(listdir(precomputed_dir_path)) > 0:
                with Progress(transient=True, console=console) as p_bar:
                    pcd_task = p_bar.add_task(f"Loading precomputed model output validate and test trials: {precomputed_dir_path}", total=None)
                    precomputed_trials = MockWrapper.load_precomputed_model_output(precomputed_dir_path, (p_bar, pcd_task))
            else:
                console.log(f"Unable to find any precomputed files in the given directory: {precomputed_dir_path}")
        else:
            console.log(f"Unable to find the given directory for precomputed files: {precomputed_dir_path}")
            mkdir(precomputed_dir_path)
    
    if use_precomputed and precomputed_trials is None:
        precomputed_trials = precompute_model_output(precomputed_dir_path, trials, checkpoint_dir, model_path, architecture, expected_trial_length, input_features, output_features, model_args, workers)
    
    # lpocv_processing(trials, checkpoint_dir, model_path, architecture, expected_trial_length, input_features, output_features, model_args, trial_limit, metrics_path, metrics_plots)
    console.log(f"Evaluating best config on validation set - RELAXED")
    ((model_name, model_builder, model_params, nan_strategy), (threshold_label, threshold, dual_pointing_resulution_strategy), pointing_class) = test_processing(trials, checkpoint_dir, model_path, "PRECOMPUTED" if precomputed_trials is not None else architecture, expected_trial_length, input_features, output_features, model_args, trial_limit, metrics_path, metrics_plots, workers, (precomputed_trials, precomputed_dir_path) if precomputed_trials is not None else None)

    train_trials, validate_trials, test_trials, excluded_trial_groups = PointingDataset.lno_test_train_trial_split(
        trials, 0.3,
        lambda a: a[PointingDatasetBuilder.DATASET_ID],
        lambda a: a[PointingDatasetBuilder.PARTICIPANT]
    )
    output_feature_names = [x[0] for x in output_features]
    dataset, _dataset_breakdown, _excluded_breakdown = load_dataset(test_trials, input_features, output_feature_names, expected_trial_length, model_params, nan_strategy)
    grouped_trials = group_windows_by_trial(dataset)
    
    model = model_builder(threshold, dual_pointing_resulution_strategy)
    console.log(f"Evaluating best config on test set - RELAXED")
    using_joint_classes = output_feature_names[0] in ["HANDED_IS_POINTING_PHASE", "HANDED_POINTING_PHASE_NUMERIC"]
    with Progress(console=console) as p_bar:
        relaxed_evaluation = evaluate_detection(model, using_joint_classes, pointing_class, dataset, grouped_trials, p_bar, [pointing_class, pointing_class-1], -1, 0, use_precomputed)
        trial_count = len(relaxed_evaluation["Behaviour"])
        pointing_trials = np.array(relaxed_evaluation["Is Pointing"]).sum()
        processed_relaxed_evaluation = process_evaluation(relaxed_evaluation, f"EVAL - {model_name} ({dual_pointing_resulution_strategy}) with {threshold_label} - Relaxed", trial_count, pointing_trials, threshold_label, log=False)
        save_metrics((f"EVAL-{model_name}", "Relaxed", threshold_label, dual_pointing_resulution_strategy), processed_relaxed_evaluation, metrics_path, metrics_plots)
        json.dump(processed_relaxed_evaluation | {"Model": model_name, "Threshold": threshold, "Concurrent Pointing Resolution Strategy": dual_pointing_resulution_strategy}, join(checkpoint_dir, "OptimalModelConfigTestMetrics-RELAXED.json"))

    console.log(f"Evaluating best config on test set - STRICT")
    with Progress(console=console) as p_bar:
        strict_evaluation = evaluate_detection(model, using_joint_classes, pointing_class, dataset, grouped_trials, p_bar, [pointing_class], -1, 0, use_precomputed)
        trial_count = len(strict_evaluation["Behaviour"])
        pointing_trials = np.array(strict_evaluation["Is Pointing"]).sum()
        processed_strict_evaluation = process_evaluation(strict_evaluation, f"EVAL - {model_name} ({dual_pointing_resulution_strategy}) with {threshold_label} - Strict", trial_count, pointing_trials, threshold_label, log=False)
        save_metrics((f"EVAL-{model_name}", "Strict", threshold_label, dual_pointing_resulution_strategy), processed_strict_evaluation, metrics_path, metrics_plots)
        json.dump(processed_strict_evaluation | {"Model": model_name, "Threshold": threshold, "Concurrent Pointing Resolution Strategy": dual_pointing_resulution_strategy}, join(checkpoint_dir, "OptimalModelConfigTestMetrics-STRICT.json"))

if __name__ == '__main__':
    checkpoint_dir, model_path, architecture, expected_trial_length, input_features, output_features, model_args, trial_limit, workers, use_precomputed = process_args()
    try:
        main(checkpoint_dir, model_path, architecture, expected_trial_length, input_features, output_features, model_args, trial_limit, workers, use_precomputed)
    except Exception as pkmn_ex:
        trace_file = join(checkpoint_dir, "test_err.log")
        print(f"Unexpected error encountered. Writing trace to: {trace_file}")
        tb = traceback.format_exception(pkmn_ex)
        with open(trace_file, 'a') as err_file:
            err_file.writelines(tb)
            err_file.write("\n")
        print('\n'.join(tb))