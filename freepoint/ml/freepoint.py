import sys
from os.path import isdir, realpath, dirname, join, basename, isfile, relpath
script_root = dirname(dirname(dirname(realpath(__file__))))
sys.path.insert(1, script_root)

from ml.detection.detection_model_training import get_features, GraphPointingRecognition, LSTMPointingRecognition, TCNPointingRecognition
from ml.common.core_model_training import ModelKeys, load_input_features, load_output_features, unpack_batch, fill_nan, UPPER_BODY_SKELETON_JOINTS, EASY_NON_POINTING, HARD_NON_POINTING

# Parallel Processing
from concurrent.futures import ThreadPoolExecutor, CancelledError
from queue import Queue

from pathlib import Path
from os import mkdir, listdir

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter

## Models
# from torchsummary import summary
import torch
from hmmlearn.hmm import GaussianHMM


class DetectionModel():
    def __init__(self, model_name, window_size, prediction_length):
        self.window_size = window_size
        self.prediction_length = prediction_length
        self.model_name = model_name

    def make_prediction(self, window) -> np.ndarray:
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
    def make_prediction(self, window) -> np.ndarray:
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
    '''
        @argument indices: Which indices from the model output should be used (dependent on the hand)
    '''
    def __init__(self, precomputed_output_dir, indices:list[int], window_size, prediction_length):
        super().__init__(f"PC - {precomputed_output_dir}", window_size, prediction_length)
        self.grouped_trial_windows = {}
        self.mocked_response = None
        self.mocking_error = None
        self.indices = indices

    def prepare_mock(self, trial_key:str, window_idx:int):
        if trial_key not in self.grouped_trial_windows:
            self.mocked_response = None
            self.mocking_error = f"Unable to locate precomputed {self.model_name} data for {trial_key}"
            return 
        
        windows = self.grouped_trial_windows.get[trial_key]
        if len(windows) >= window_idx:
            self.mocked_response = None
            self.mocking_error = f"Unable to locate precomputed {self.model_name} data for window {window_idx} in {trial_key}"
            return
        
        self.mocked_response = windows[window_idx]

    def make_prediction(self, window) -> np.ndarray:
        return self.mocked_response[:, self.indices]

class NetworkWrapper(DetectionModel):
    def __init__(self, model: LSTMPointingRecognition | GraphPointingRecognition | TCNPointingRecognition, model_params, model_path, device='cuda:0'):
        self.model = model(None)
        super().__init__(self.model.name if self.model is not None else "NA", model_params.get("window_size", 1), model_params.get("predicted_frames", 1))
        if self.model is not None and model_params is not None and len(model_params) > 0:
            self.model.build_network(model_params)
        else:
            print(f"Unable to load model ({model.name}) or model params ({model_path})")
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
    def make_prediction(self, window) -> np.ndarray:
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
        
class OneHandedModelWrapper(DetectionModel):
    def __init__(self, left: DetectionModel, right: DetectionModel, executor: ThreadPoolExecutor|None=None, timeout_seconds:int=2):
        super().__init__(f"2x One-Handed {left.name}", left.window_size, left.prediction_length)
        self.left = left
        self.right = right
        self.executor = executor
        self.timeout_seconds = timeout_seconds

    def make_prediction(self, window):
        if self.executor is not None:
            left_out = self.executor.submit(self.left.make_prediction, window)
            right_out = self.right.make_prediction(window)
            try:
                left_out = left_out.result(self.timeout_seconds)
            except CancelledError as ce:
                left_out = np.zeros_like(right_out)
            except Exception as ex:
                left_out = np.zeros_like(right_out)
        else:
            left_out = self.left.make_prediction(window)
            right_out = self.right.make_prediction(window)

        return np.concatenate((left_out, right_out), axis=1 if left_out.ndim > 1 else 0)


############################################################################################################################################################ 
#   
#       Example Raw Model Output
#   
#   Hold    | _______▬■■■■■■■▬_____
#   Start   | ____▬■■■▬▬____▬▬_____
#   Null    | ■■■■____▬▬▬▬▬▬▬■■■■■■
#   -------------------------------
#   G.T.    | _____▬▬▬▬■■■■■_______
#   
#   For compatibility between models we treat each hand independently.
#   Given the model output, for each hand, FreePoint should identify frames belonging to a pointing gesture. It should also prevent 'double-clicking', by
#     utilising a cool-down/limit, derived from the smallest 'expected' pointing duration reported in Whiffing. J, et. al, 2025.
#   
#   
#   Identifying Pointing Region:
#     Option 1) Use two model output decoder to identify valid hold frames, looking for continuous regions.
#       Can use decoder that looks for hold phases preceded by start or hold frames (not likely to be hold).
#       We can also report the frame that is most likely to be a pointing phase as 'the' pointing event.
#
#     Option 2) We use two separate model output decoders, one for finding the start of a gesture, and another for finding the end.
#       This could be done sequentially, e.g. once the start is identified, then look for the end, or concurrently.
#
#     Problems:
#       - How do we identify gesture end if at end of frame (will need to wait for next window to return)
#
#   Processing Questions:
#     Do we run decoding over the model output + buffer, or over the buffer alone?
#     Do we return a single event, which contains the start and end, once the end has been found?
#       Would prevent miss-firing, but will add latency.
#     Do we raise different events for each detection (e.g. pointing started vs pointing ending?)
#
#   FreePoint.submit(frame) - provide a frame to the FreePoint Queue
#   FreePoint.loop() - internal, loop until stopped, check queue, add to buffer. Once buffer exceeds window length, submit to Detection Daemon
#   FreePoint.detection() - internal
#   
#   
############################################################################################################################################################ 

class PointingDetectionEvent():
    def __init__(self, start:int, hold_confidence:np.ndarray, end:int|None=None, max_buffer_length:int=40):
        self.start = start
        self.end = end
        self.buffer = np.copy(hold_confidence)
        self.max_buffer_length = max_buffer_length
    
    @property
    def duration(self):
        return self.buffer.shape[0]
    
    @property
    def is_complete(self):
        return self.end is not None
    
    @property
    def most_confident(self):
        idx = np.argmax(self.buffer, axis=self.buffer.ndim-1)
        return self.start+idx, self.buffer[idx]
    
    def extend(self, window_length:int, hold_confidence:np.ndarray, end:int|None=None):
        buffer = np.concatenate((self.buffer, hold_confidence), axis = self.buffer.ndim-1)
        self.end = end
        self.start = self.start-window_length
        if buffer.shape[0] > self.max_buffer_length:
            buffer = buffer[-self.max_buffer_length:]

class OutputDecoder():
    def __init__(self, pointing_label:int, description:str):
        self.pointing_label = pointing_label
        self.description = description

    def decode_output(self, class_predictions:np.ndarray, ongoing_event:PointingDetectionEvent) -> PointingDetectionEvent:
        raise NotImplementedError("Please Implement this method")

class MultiThresholdPrecedingStartDecoder(OutputDecoder):
    def __init__(
        self, min_start_duration:int, 
        min_start_threshold:float, min_hold_threshold:float, required_start_threshold:tuple[float, int]=(0.,0), required_hold_threshold:tuple[float,int]=(0.,0),
        smooth_model_output:bool=False, is_contiguous:bool=False, fragmentation_allowance:int=0
    ):
        '''
            :param min_start_duration: The number of predicted `START` frames required ahead of a predicted `HOLD` phase
            :param min_start_threshold: The minimum threshold accepted for the `START` phase
            :param min_hold_threshold: The minimum threshold accepted for the `HOLD` phase
            :param required_start_threshold: The threshold and number of frames that must exceed this threshold in the predicted `START` phase
            :param required_hold_threshold: he threshold and number of frames that must exceed this threshold in the predicted `HOLD` phase
            :param smooth_model_output: Whether model output should be smoothed using a median filter. This is to help reduce effects of model output fragmentation
            :param is_contiguous: Whether the predicted `START` phases must be contiguous.
            :param fragmentation_allowance: How many frames ahead of the predicted `HOLD` phase can the predicted `START` phase be?
        '''
        
        contiguous_description = ' Contiguous' if is_contiguous else ''
        fragmentation_description = f', within {fragmentation_allowance} frames,' if fragmentation_allowance>0 else ''
        advanced_start_phase_thresholding = f", w/ >= {required_start_threshold[0]} frames >= {required_start_threshold[1]}" if required_start_threshold[0] > 0 else ''
        advanced_hold_phase_thresholding = f", w/ >= {required_hold_threshold[0]} frames >= {required_hold_threshold[1]}" if required_hold_threshold[0] > 0 else ''
        description = f"Require {min_start_duration}{contiguous_description} Start frames{fragmentation_description} of a Hold frame. P(Start) >= {min_start_threshold}{advanced_start_phase_thresholding}, P(Hold) >= {min_hold_threshold}{advanced_hold_phase_thresholding}"
        super().__init__(2, description) # must be 2, as only works for models that predict NULL (0), START (1), and HOLD (2)
        
        self.min_start_duration = min_start_duration
        self.min_start_threshold = min_start_threshold
        self.min_hold_threshold = min_hold_threshold
        self.required_start_threshold = required_start_threshold
        self.required_hold_threshold = required_hold_threshold
        self.smooth_model_output = smooth_model_output
        self.is_contiguous = is_contiguous
        if self.is_contiguous:
            self.valid_sequence_mask = np.ones(self.min_start_duration)
        self.fragmentation_allowance = fragmentation_allowance

        self.buffer = np.zeros((min_start_duration+self.fragmentation_allowance, 2))

    def decode_output(self, class_predictions:np.ndarray, ongoing_event:PointingDetectionEvent|None) -> PointingDetectionEvent:
        start_class_indices = [0, 1] if ongoing_event is not None else [0]

        buffer_len = self.buffer.shape[0]

        buf = np.zeros((buffer_len+class_predictions.shape[0], self.buffer.shape[1]))
        buf[:buffer_len,:] = self.buffer
        buf[buffer_len:,:] = class_predictions[:, 1:]

        if self.smooth_model_output:
            # Only need to smooth the last value from the buffer
            buf[buffer_len-1:, :] = median_filter(buf[buffer_len-1:], 3, axes=1)
        
        is_start = (buf[:, start_class_indices] > self.min_start_threshold)
        if is_start.ndim > 1:
            is_start = np.any(is_start, axis=0)
        
        if self.required_start_threshold[0] > 0:
            # Ignore detected start if below require threshold
            strict_is_start = buf[is_start, start_class_indices] > self.required_start_threshold[1]
            if strict_is_start.ndim > 1:
                strict_is_start = np.any(strict_is_start, axis=0)
            if np.sum(strict_is_start) < self.required_start_threshold[0]:
                is_start[:] = False

        ## Find Hold Frames:
        is_hold = (buf[buffer_len:,1] >= self.min_hold_threshold)

        if self.required_hold_threshold[0] > 0:
            # Ignore detected hold if below require threshold
            strict_is_hold = buf[is_hold, 1] > self.required_hold_threshold[1]
            if np.sum(strict_is_hold) < self.required_hold_threshold[0]:
                is_hold[:] = False

        # possible hold frame indices
        is_hold = (np.nonzero(is_hold)[0]+buffer_len)
        
        for possible_hold_idx in is_hold.tolist():
            # Remove pointing detections if there is less than the required number of the start phase being predicted
            if self.is_contiguous:
                found_start_sequences = np.correlate(is_start[possible_hold_idx-buffer_len:possible_hold_idx] > 0, self.valid_sequence_mask) >= self.min_start_duration
                if not np.any(found_start_sequences):
                    is_hold[possible_hold_idx-buffer_len] = False
            else:
                start_count = np.sum(is_start[possible_hold_idx-buffer_len:possible_hold_idx])
                if start_count < self.min_start_duration:
                    is_hold[possible_hold_idx-buffer_len] = False
        
        self.buffer = np.array(buf[buf.shape[0]-buffer_len:])

        # check for valid hold phases
        hold_start = None
        hold_end = None
        for h_idx in range(is_hold.shape[0]):
            if not is_hold[h_idx]:
                if hold_start is not None:
                    # TODO: check if null is likely...
                    break
            else:
                if hold_start is None:
                    hold_start = h_idx
                hold_end = h_idx

        # TODO: check for existing event, check if end of hold phase or 

    def clear(self):
        self.buffer[:,:] = 0.
    
# TODO:
# - Adjust detection to manage a PointingEvent for each hand.
# - When not None, it describes an ongoing event, with the index for first frame of the pointing hold phase.
#     If the end has been detected (Hold followed by NULL), we track the frame for the end of the hold phase.
#     otherwise, we wait for the next window to check if the gesture has ended.
# - While a pointing event is ongoing, we'll need to track the input frames to get the user pose during the gesture
#   ? We might want to raise a pointing event during a gesture, if we want live feedback or interaction, for example
# - When the end of a hold phase is detected, we raise the pointing event.
#     - We'll need to take the pointing pose for the frames
#     - Ideally identify the most 'likely' frame
#     - Have the Vector Prediction thread evaluate the pointing event.
#     - We may want to track the target positions, either in global space, or in the egocentric space...
# - Once an event has been detected, we should suppress subsequent events, based on the expected selection/gesture time from our prior work.


class GestureDetection():
    FIRST_EVENT = "FIRST"
    HIGHEST_CONFIDENCE = "CONFIDENCE"
    OMIT = "OMIT"

    def __init__(
        self, model: DetectionModel, output_decoders: tuple[OutputDecoder, OutputDecoder], 
        frame_duration_ms:int, 
        executor: ThreadPoolExecutor|None = None,
        provide_class_probabilities:bool=False
    ):
        self.left_hand_decoder = output_decoders[0]
        self.right_hand_decoder = output_decoders[1]
        self.executor = executor
        self.detection_model = model
        self.prediction_length = self.detection_model.prediction_length
        self.provide_class_probabilities = provide_class_probabilities

        selection_time_min = 962.61 - 248.51 # median and iqr. of the selection time from (Whiffing. J, et. al, 2025), this will capture 75% of trials from their study.
        event_buffer_len = int(np.ceil(selection_time_min / (frame_duration_ms * self.detection_model.prediction_length))) # get the number of windows that represents the 'minimum' selection duration
        self.event_buffer = np.zeros(event_buffer_len)
        
        self.left_pointing_event = None
        self.right_pointing_event = None

    @staticmethod
    def get_handed_probabilities(class_probabilities: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        match class_probabilities.shape[1]:
            case 3: # Joint Labels     | [NULL, LEFT_HOLD, RIGHT_HOLD]
                left = class_probabilities[:, [0,1]].copy()
                right = class_probabilities[:, [0,2]].copy()
            case 4: # MultiHead Labels | LEFT: [NULL, HOLD], RIGHT: [NULL, HOLD]
                left = class_probabilities[:, :2].copy()
                right = class_probabilities[:, 2:].copy()
            case 5: # Joint Labels     | [NULL, LEFT_HOLD, RIGHT_HOLD]
                left = class_probabilities[:, [0,1,2]].copy()
                right = class_probabilities[:, [0,3,4]].copy()
            case 6:  # MultiHead Labels | LEFT: [NULL, START, HOLD], RIGHT: [NULL, START, HOLD]
                left = class_probabilities[:, :3].copy()
                right = class_probabilities[:, 3:].copy()
        
        return left, right, 2 if class_probabilities.shape[1] > 4 else 1
    
    def process_window(self, window: np.ndarray) -> tuple[PointingDetectionEvent|None, PointingDetectionEvent|None] | tuple[PointingDetectionEvent|None, np.ndarray, PointingDetectionEvent|None, np.ndarray]:
        def take_first(left, right):
            if left.pointing_event[0] < right.pointing_event[0]:
                right.pointing_event = None
            else:
                left.pointing_event = None
        
        def take_most_confident(left, right, pointing_class):
            if left.raw_labels[left.pointing_event[1], pointing_class] > right.raw_labels[right.pointing_event[1], pointing_class]:
                right.pointing_event = None
            else:
                left.pointing_event = None
        
        def omit_both(left, right, left_buffer, right_buffer):
            if left_buffer[-1] and not right_buffer[-1]:
                right.pointing_event = None
            elif right_buffer[-1] and not left_buffer[-1]:
                left.pointing_event = None
            else:


        class_probabilities = self.detection_model.make_prediction(window)
        left_class_probabilities, right_class_probabilities, pointing_class = GestureDetection.get_handed_probabilities(class_probabilities)
        
        left_pointing = self.left_hand_decoder.decode_output(left_class_probabilities)
        right_pointing = self.left_hand_decoder.decode_output(right_class_probabilities)

        if left_pointing is not None and right_pointing is not None:
            if left_pointing.pointing_event is not None and right_pointing.pointing_event is not None:
                # how to choose the correct event
                match self.two_hand_strategy:
                    case GestureDetection.FIRST_EVENT:
                        take_first(left_pointing, right_pointing)

                    case GestureDetection.HIGHEST_CONFIDENCE:
                        

                    case GestureDetection.OMIT:
                        
                    case _:
                        # Do nothing
                        pass

        if left_pointing.pointing_event is not None and np.any(self.event_buffer[:] > left_pointing.raw_labels[left_pointing.pointing_event, self.pointing_class]):
                left_pointing.pointing_event = None
        if right_pointing.pointing_event is not None and np.any(self.event_buffer[:] > right_pointing.raw_labels[right_pointing.pointing_event, self.pointing_class]):
            right_pointing.pointing_event = None



    # @staticmethod
    # def build(models, model_args, model_kwargs, decoder, decoder_args, decoder_kwargs):
        
        
    #     return GestureDetection(

    #     )

class VectorPredictor():
    def __init__(self, model):
        pass
class FreePoint():

    def __init__(gesture_detection: GestureDetection, vector_prediction: VectorPredictor):
        pass