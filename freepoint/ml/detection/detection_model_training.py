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
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, precision_recall_fscore_support, balanced_accuracy_score
import matplotlib.pyplot as plt
import matplotlib as mpl
from typing import Callable
from functools import reduce

# Parallel Processing
from concurrent.futures import ThreadPoolExecutor, as_completed
from queue import Queue

# from torchsummary import summary

## Data
from os import getpid, mkdir, listdir
from pathlib import Path
from collections import OrderedDict
import numpy as np
import pandas as pd
from ml.common.pointing_dataset import PointingDataset, PointingDatasetBuilder
from ml.common.core_model_training import load_input_features, load_output_features, pad_tailing, save_logs, fill_nan, drop_nan, halving_random_parameter_search, train_model, TCNBlockLayer, unpack_batch, ModelKeys, STGCN, STGCNTCNFusionHead, extract_pose_tensor, UPPER_BODY_SKELETON_EDGES, UPPER_BODY_SKELETON_JOINTS, EASY_NON_POINTING, HARD_NON_POINTING

## Torch ML
### Model
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.utils.data import DataLoader

### Training
import torch.optim as optim
import scipy.stats as stats

### Models
def common_calc_loss(output_class_sizes, loss_funcs, predictions, labels, sequence_lengths, annotations, reporting_func=None):
    # print(f"Raw data - labels: {labels.shape} - predictions: {predictions.shape}")
    unpacked_labels, unpacked_predictions = unpack_batch(labels, predictions, sequence_lengths)
    # print(f"Unpacked data - labels: {unpacked_labels.shape} - predictions: {unpacked_predictions.shape}")

    # We want the total loss for each 'head' of the output
    # We could weight each output if one is performing worse, but given we mirror the dataset, this should be fine.
    total_loss = None
    predicted_classes = []
    label_classes = []
    output_start = 0
    for i, (class_size, _) in enumerate(output_class_sizes):
        output_end = output_start+class_size
        # print(f"Getting outputs from {output_start} - {output_end} for label with {class_size} classes")
        output_group = unpacked_predictions[..., output_start:output_end]
        # print(f"Extracted class data: {output_group.shape}")
        if class_size == 1:
            output_group = output_group.ravel() # remove output dim, as should only be 1D array

        i_loss = loss_funcs[i](output_group, unpacked_labels[:, i] if class_size == 1 else unpacked_labels[:, i].long()) # should already be a long?
        if total_loss is None:
            total_loss = i_loss
        else:
            total_loss = total_loss + i_loss
        output_start = output_end
        
        if reporting_func is not None:
            if len(output_group.shape) == 1: # binary cross entropy - no argmax, just pick between 1 and 0.?
                predicted_classes.append(torch.round(torch.sigmoid(output_group)).cpu().numpy())
            else:
                predicted_classes.append(torch.argmax(torch.sigmoid(output_group), dim=-1).cpu().numpy())
            label_classes.append(unpacked_labels[:, i].cpu().numpy())

    # If the reporting function is given, call it with the label, prediction, and annotations (should be already unbatched)
    if reporting_func is not None:
        unpacked_lengths = sequence_lengths.numpy() if sequence_lengths is not None else (np.zeros(len(annotations), dtype=int) + labels.shape[1])
        reporting_func(label_classes, predicted_classes, unpacked_lengths.tolist(), annotations)

    return total_loss

class GraphPointingRecognition(nn.Module):
    _ALLOWED_KEYS = set(["input_features", "input_size", "window_size", "predicted_frames", "hidden_size", "channel_base", "kernel_size", "depth", "dilation_base", "dilation_base", "output_channels", "output_class_sizes", "residual_blocks", "one_by_one_conv", "learning_rate"])

    @staticmethod
    def get_hyperparameter_grid(feature_lists, expected_trial_length, sample_rate, learning_rate):    
        window_lengths = np.linspace(25//sample_rate, 100//sample_rate, num=3, dtype=int) # pick between 0.25 - 1s for window size
        prediction_lengths = lambda win_len: [win_len//2, win_len//4, 1][stats.randint(0, 3).rvs()] # half frames, quarter frames, last frame
        return [
            # parameter - ((sample_ranges), num_samples)
            ("input_features", lambda hp, fl=feature_lists: fl[stats.randint(0, len(feature_lists)).rvs()]), 
            ("window_size", lambda hp, win_lens=window_lengths: int(win_lens[stats.randint(0, len(win_lens)).rvs()])),
            ("predicted_frames", lambda hp, pl=prediction_lengths: int(pl(hp["window_size"]))), # this is dependent on the window size...
            ("hidden_size", lambda hp: 2**(stats.randint(4,8).rvs())),
            # ("depth", lambda hp: stats.randint(2, 5).rvs()),
            # ("channel_base", lambda hp: 2**(stats.randint(6,9).rvs())),
            ("kernel_size", lambda hp: stats.randint(6, 24).rvs()),
            # ("dilation_base", lambda hp: stats.randint(2, 4).rvs()),
            ("learning_rate", lambda hp: learning_rate)
        ]
    
    @staticmethod
    def nan_strategy(input_features, output_features, gap_fill_log_file, expected_trial_length):
        return lambda df, trial_key, phase_frame_indices: fill_nan(df, input_features, output_features, expected_trial_length, log=(gap_fill_log_file, trial_key) if gap_fill_log_file is not None else gap_fill_log_file, phase_frame_indices=phase_frame_indices)

    @property
    def packed(self):
        return False
    
    @property
    def built(self):
        return self._built
    
    def calc_loss(self, predictions, labels, sequence_lengths, annotations, reporting_func):
        return common_calc_loss(self._output_class_sizes, self._loss_funcs, predictions, labels, sequence_lengths, annotations, reporting_func)
    
    
    # def calc_loss(self, predictions, labels, sequence_lengths, annotations, reporting_func=None):
    #     return common_calc_loss(self._output_class_sizes, self._loss_funcs, predictions, labels, None, annotations, reporting_func)
    
    def from_hyperparams(self, **hyperparams):
        self._built = False
        self.optimiser = None
        invalid_params = []
        self.provided_keys = set()
        for k, v in hyperparams.items():
            if k in GraphPointingRecognition._ALLOWED_KEYS:
                match k:
                    case "input_features":
                        self.__dict__["_input_size"] = len(v)
                        # Need to identify the joints from the input features and define their indices and construct the edges map
                        feature_set = set(v)
                        provided_joints = set([j for j in UPPER_BODY_SKELETON_JOINTS if f"{j} X" in feature_set and f"{j} Y" in feature_set and f"{j} Z" in feature_set])
                        self.__dict__["_joints"] = provided_joints
                        self.__dict__["_edges"] = [edge for edge in UPPER_BODY_SKELETON_EDGES if edge[0] in provided_joints and edge[1] in provided_joints]
                        
                        # For each joint, which indices in the flat F dimension correspond to xyz
                        joint_indices = {}
                        feature_indices = {j: [] for j in provided_joints}
                        joint_count = 0
                        bio_feature_indices = []
                        for idx, j in enumerate(v):
                            joint_split = j.split(" ")

                            joint = joint_split[0]
                            if len(joint_split) > 1 and joint in provided_joints and joint_split[1] in ["X", "Y", "Z"]:
                                feature_indices[joint].append(idx)
                                if joint not in joint_indices:
                                    joint_indices[joint] = joint_count
                                    joint_count = joint_count + 1
                            else:
                                bio_feature_indices.append(idx)
                        self.__dict__["_bio_feature_indices"] = bio_feature_indices
                        self.__dict__["_joint_indices"] = joint_indices

                        # Flattened pose indices, in joint order
                        self.__dict__["_feature_indices"] = [
                            idx
                            for j in provided_joints
                            for idx in feature_indices[j]
                        ]
                        # indices for non-joint data (angles, acceleration, distances, etc)
                        self.provided_keys.add("_input_size")
                        self.provided_keys.add("_joints")
                        self.provided_keys.add("_edges")
                        self.provided_keys.add("_feature_indices")
                        self.provided_keys.add("_joint_indices")
                        self.provided_keys.add("_bio_feature_indices")

                    case "output_class_sizes":
                        loss_funcs = []
                        output_channels = 0
                        for class_count, class_weights in v:
                            output_channels = output_channels + class_count
                            if class_count == 1:
                                loss_funcs.append(torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(np.array(class_weights, dtype=np.float32), device='cuda')))
                            else:
                                loss_funcs.append(torch.nn.CrossEntropyLoss(weight=torch.tensor(np.array(class_weights, dtype=np.float32), device='cuda')))
                        self.__dict__["_loss_funcs"] = loss_funcs
                        self.__dict__["_output_channels"] = output_channels
                        self.__dict__[f"_{k}"] = v
                        self.provided_keys.add(f"_{k}")
                        self.provided_keys.add("_loss_funcs")
                        self.provided_keys.add("_output_channels")

                    case _:
                        self.__dict__[f"_{k}"] = v
                        self.provided_keys.add(f"_{k}")

            else:
                invalid_params.append(k)
        if len(invalid_params) > 0:
            print(f"Invalid parameters were given and ignored: {', '.join(invalid_params)}")
        # print(f"Using provided hyper-params: {self.provided_keys}")

    def __init__(self, output_class_sizes, dropout=0.2, device="cuda", **kwargs):
        super().__init__()
        self.optimiser = None
        self._built = False
        self.name = "ST-GCN"
        self.device = device
        self.dropout = dropout
        if output_class_sizes is not None:
            self.from_hyperparams(**({"output_class_sizes": output_class_sizes} | kwargs))

    def build_network(self, hyperparams = None):
        if hyperparams is not None:
            self.from_hyperparams(**hyperparams)
        print(f"Building from hyper-params: {self.provided_keys}")
        
        # Take Joint features only, output to hidden layer size
        self.stgcn = STGCN(hidden=self._hidden_size, device=self.device)

        # dilation_size = self._dilation_base ** i
        dilation_size = 1
        padding = (self._kernel_size-1) # * dilation_size
        bio_feature_count = len(self._bio_feature_indices)
        # take biomechanics size 
        self.tcn   = TCNBlockLayer(bio_feature_count, self._hidden_size, self._kernel_size, stride=1, dilation=dilation_size,
                                     padding=padding, dropout=self.dropout, device=self.device)
        
        self.fusion = STGCNTCNFusionHead(self._hidden_size, self._hidden_size, self._output_channels, self._predicted_frames, device=self.device)

        print(f"ST-GCN Model")
        print(f"  | Possible Joints: {UPPER_BODY_SKELETON_JOINTS}")
        print(f"  | Model I/O       - In: (B x {self._window_size} x {self._input_size}), Out: ({self._output_channels} x {self._predicted_frames})")
        print(f"  | STGCN I/O       - In Channel: 3, Out: {self._hidden_size}")
        print(f"  | TCN I/O         - In Channel: {bio_feature_count}, Out: {self._hidden_size}, Padding: {padding}, kernel: {self._kernel_size}")
        print(f"  | Fusion Head I/O - In Channel: ({self._hidden_size} x {self._hidden_size}), Out: ({self._output_channels} x {self._predicted_frames})")
        print(f"  | Joints (N={len(self._joints)}): {self._joints}")
        print(f"  | Biomechanical Measures ({len(self._bio_feature_indices)}): {self._bio_feature_indices}")
        print(f"  | Feature Indices ({len(self._feature_indices)}): {self._feature_indices}")
        print(f"  | Edges (N={len(self._edges)}): {self._edges}")
        self.edge_index = torch.tensor([
            [self._joint_indices[a], self._joint_indices[b]] for a, b in self._edges
        ], device=self.device).T
        print(f"  | Edge Index ({self.edge_index.shape}): {self.edge_index}")

        self.optimiser = optim.Adam(self.parameters(), lr=self._learning_rate)
        self._built = True

    def forward(self, X, seq_lengths=None):
        assert self._built
        
        pose = extract_pose_tensor(X, self._feature_indices, len(self._joints))
        # print(f"  | Extracted Pose - {pose.shape}, expecting (B x T x J x 3)")
        h_skel = self.stgcn(pose, self.edge_index)

        bio  = X[..., self._bio_feature_indices]
        bio_transpose = (1,2) if len(X.shape) > 2 else (0,1)
        bio  = bio.transpose(*bio_transpose)
        h_bio, padding_mask  = self.tcn(bio)

        return self.fusion(h_skel, h_bio.transpose(*bio_transpose))

class LSTMPointingRecognition(nn.Module):
    _ALLOWED_KEYS = set(["input_features", "input_size", "hidden_size", "lstm_layers", "fcn_layers", "fcn_width", "output_channels", "output_class_sizes", "learning_rate"])

    @staticmethod
    def get_hyperparameter_grid(feature_lists, expected_trial_length, sample_rate, learning_rate):    
        return [
            # parameter - ((sample_ranges), num_samples)
            ("input_features", lambda hp, fl=feature_lists: fl[stats.randint(0, len(feature_lists)).rvs()]), 
            ("hidden_size", lambda hp: 2**(stats.randint(3,8).rvs())),
            ("lstm_layers", lambda hp: stats.randint(1, 4).rvs()),
            ("learning_rate", lambda hp: learning_rate)
        ]

    @property
    def packed(self):
        return True
    
    @property
    def built(self):
        return self._built
    
    def calc_loss(self, predictions, labels, sequence_lengths, annotations, reporting_func=None):
        return common_calc_loss(self._output_class_sizes, self._loss_funcs, predictions, labels, sequence_lengths, annotations, reporting_func)
    
    def from_hyperparams(self, **hyperparams):
        self._built = False
        self.optimiser = None
        invalid_params = []
        for k, v in hyperparams.items():
            if k in LSTMPointingRecognition._ALLOWED_KEYS:
                match k:
                    case "input_features":
                        self.__dict__["_input_size"] = len(v)
                    case "output_class_sizes":
                        loss_funcs = []
                        output_channels = 0
                        for class_count, class_weights in v:
                            output_channels = output_channels + class_count
                            if class_count == 1:
                                loss_funcs.append(torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(np.array(class_weights, dtype=np.float32), device='cuda')))
                            else:
                                loss_funcs.append(torch.nn.CrossEntropyLoss(weight=torch.tensor(np.array(class_weights, dtype=np.float32), device='cuda')))
                        self.__dict__["_loss_funcs"] = loss_funcs
                        self.__dict__["_output_channels"] = output_channels
                        self.__dict__[f"_{k}"] = v
                    case _:
                        self.__dict__[f"_{k}"] = v
            else:
                invalid_params.append(k)
        if len(invalid_params) > 0:
            print(f"Invalid parameters were given and ignored: {', '.join(invalid_params)}")

    def build_network(self, hyperparams = None):
        if hyperparams is not None:
            self.from_hyperparams(**hyperparams)

        self.lstm = nn.LSTM(input_size=self._input_size, hidden_size=self._hidden_size,
                            num_layers=self._lstm_layers, batch_first=True, device=self.device, bidirectional=False, dropout=self.dropout)
        
        # init weights
        for n, p in self.lstm.named_parameters():
            match n:
                case 'weight_ih':
                    nn.init.xavier_uniform_(p)
                case 'weight_hh':
                    nn.init.orthogonal_(p)
                case 'bias':
                    nn.init.zeros_(p)
                    p.data[self._hidden_size:2*self._hidden_size].fill_(1.0)
        torch.nn.utils.clip_grad_norm_(self.lstm.parameters(), 1.0)
        self.fc = nn.Linear(self._hidden_size, self._output_channels, device=self.device)
        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)

        # if self._fcn_layers > 1:
        #     hidden_to_fcn = nn.Linear(self._hidden_size, self._fcn_width, device=self.device)
        #     nn.init.xavier_uniform_(hidden_to_fcn.weight)
        #     nn.init.zeros_(hidden_to_fcn.bias)
        #     seq = [hidden_to_fcn]
        #     if self._fcn_layers > 2:
        #         for _ in range(self._fcn_layers-2):
        #             fcn_layer = nn.Linear(self._fcn_width, self._fcn_width, device=self.device)
        #             nn.init.xavier_uniform_(fcn_layer.weight)
        #             nn.init.zeros_(fcn_layer.bias)
        #             seq.append(fcn_layer)
        #     self.fc = nn.Sequential(*seq, self.fc)# , nn.Sigmoid()) # Sigmoid shouldn't be used, as cross entropy expects logits and does internal softmax

        self.optimiser = optim.RMSprop(self.parameters(), lr=self._learning_rate)
        self._built = True

    def forward(self, x, seq_lengths=None):
        # h_0 = Variable(torch.zeros(
        #     (self.num_layers, x.size(0), self.hidden_size), dtype=np.float64))
        
        # c_0 = Variable(torch.zeros(
        #     (self.num_layers, x.size(0), self.hidden_size), dtype=np.float64))
        
        # Propagate input through LSTM
        if seq_lengths is not None:
            seq_lengths, perm_idx = seq_lengths.sort(0, descending=True)
            x = x[perm_idx]
            packed_in = pack_padded_sequence(x, seq_lengths.cpu(), batch_first=True, enforce_sorted=True)
        else:
            packed_in = x

        packed_out, (h_out, c_out) = self.lstm(packed_in)#, (h_0, c_0))
        
        if seq_lengths is not None:
            padded_out, input_sizes = pad_packed_sequence(packed_out, batch_first=True)
        else:
            padded_out = packed_out
        # h_out = h_out.view(-1, self.hidden_size)
        out = self.fc(padded_out)
        return out

    @staticmethod
    def nan_strategy(input_features, output_features, gap_fill_log_file, expected_trial_length):
        return lambda df, trial_key, phase_frame_indices: drop_nan(df, input_features, output_features, log=(gap_fill_log_file, trial_key) if gap_fill_log_file is not None else gap_fill_log_file, phase_frame_indices=phase_frame_indices)
    
    def __init__(self, output_class_sizes, dropout=0.2, device="cuda", **kwargs):
        super().__init__()
        self.optimiser = None
        self._built = False
        self.window_size = None
        self.name = "LSTM"
        self.output_window_size = -1
        self.device = device
        self.dropout = dropout
        if output_class_sizes is not None:
            self.from_hyperparams(**({"output_class_sizes": output_class_sizes} | kwargs))

class TCNPointingRecognition(nn.Module):
    _ALLOWED_KEYS = set(["input_features", "input_size", "window_size", "predicted_frames", "channel_base", "kernel_size", "depth", "dilation_base", "dilation_base", "output_channels", "output_class_sizes", "residual_blocks", "one_by_one_conv", "learning_rate"])
    
    @staticmethod
    def get_hyperparameter_grid(feature_lists, expected_trial_length, sample_rate, learning_rate):
        window_lengths = np.linspace(25//sample_rate, 100//sample_rate, num=3, dtype=int) # pick between 0.25 - 1s for window size
        prediction_lengths = lambda win_len: [win_len//2, win_len//4, 1][stats.randint(0, 3).rvs()] # whole, half frames, last frame
        return [
            # parameter - ((sample_ranges), num_samples)
            ("input_features", lambda hp, fl=feature_lists: fl[stats.randint(0, len(feature_lists)).rvs()]), 
            ("window_size", lambda hp, win_lens=window_lengths: int(win_lens[stats.randint(0, len(win_lens)).rvs()])),
            ("predicted_frames", lambda hp, pl=prediction_lengths: int(pl(hp["window_size"]))), # this is dependent on the window size...
            ("depth", lambda hp: stats.randint(2, 5).rvs()),
            ("channel_base", lambda hp: 2**(stats.randint(6,9).rvs())),
            ("kernel_size", lambda hp: stats.randint(6, 24).rvs()),
            ("dilation_base", lambda hp: stats.randint(2, 4).rvs()),
            ("learning_rate", lambda hp: learning_rate)
            # ("residual_blocks", lambda hp: False),
            # ("one_by_one_conv", lambda hp: False),
            # ("m_gap", lambda hp: True) # Masked Global Average Pooling
        ]
    
    @staticmethod
    def nan_strategy(input_features, output_features, gap_fill_log_file, expected_trial_length):
        return lambda df, trial_key, phase_frame_indices: fill_nan(df, input_features, output_features, expected_trial_length, log=(gap_fill_log_file, trial_key) if gap_fill_log_file is not None else gap_fill_log_file, phase_frame_indices=phase_frame_indices)

    @property
    def packed(self):
        return False
    
    @property
    def built(self):
        return self._built
    
    def calc_loss(self, predictions, labels, sequence_lengths, annotations, reporting_func):
        return common_calc_loss(self._output_class_sizes, self._loss_funcs, predictions, labels, sequence_lengths, annotations, reporting_func)
    
    def from_hyperparams(self, **hyperparams):    
        self._built = False
        self.optimiser = None
        invalid_params = []
        for k, v in hyperparams.items():
            if k in TCNPointingRecognition._ALLOWED_KEYS:
                match k:
                    case "input_features":
                        self.__dict__["_input_size"] = len(v)
                    case "output_class_sizes":
                        # TODO: Double check the weights used
                        loss_funcs = []
                        output_channels = 0
                        for class_count, class_weights in v:
                            output_channels = output_channels + class_count
                            if class_count == 1:
                                loss_funcs.append(torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(np.array(class_weights, dtype=np.float32), device='cuda')))
                            else:
                                loss_funcs.append(torch.nn.CrossEntropyLoss(weight=torch.tensor(np.array(class_weights, dtype=np.float32), device='cuda')))
                        self.__dict__["_output_channels"] = output_channels
                        self.__dict__["_loss_funcs"] = loss_funcs
                        self.__dict__[f"_{k}"] = v
                    case _:
                        self.__dict__[f"_{k}"] = v
            else:
                invalid_params.append(k)
        if len(invalid_params) > 0:
            print(f"Invalid parameters were given and ignored: {', '.join(invalid_params)}")

    def build_network(self, hyperparams = None):
        if hyperparams is not None:
            self.from_hyperparams(**hyperparams)
            
        self.layers = []
        mid_layer = (self._depth-1) / 2
        layer_in = self._input_size
        self.receptive_field = 1
        for i in range(self._depth):
            dilation_size = self._dilation_base ** i
            padding = (self._kernel_size-1) * dilation_size
            self.receptive_field += padding
            layer_out = self._channel_base // int(np.abs(mid_layer - i)+1)# if i < depth else window_size
            print(f"Block-{i}, in_channels: {layer_in}, channel_base: {layer_out}, dilation: {dilation_size}, kernel: {self._kernel_size}, padding: {padding}")
            self.layers.append(TCNBlockLayer(layer_in, layer_out, self._kernel_size, stride=1, dilation=dilation_size,
                                     padding=padding, dropout=self.dropout, device=self.device))
            layer_in = layer_out
        # layers.append(nn.Conv1d(layer_out, layer_out, 1, device=device))
        print(f"Decoder, window_size = {self._window_size}, last_layer_channels: {layer_out}, output: ({self._predicted_frames}, {self._output_channels})")
        
        # self.pool = nn.AdaptiveAvgPool1d(1)

        # decoder1 = nn.Linear(layer_out*self._window_size, layer_out, device=self.device)
        # nn.init.xavier_uniform_(decoder1.weight)
        # nn.init.zeros_(decoder1.bias)
        self.decoder = nn.Conv1d(layer_out, self._output_channels, kernel_size=1, device=self.device)
        nn.init.kaiming_normal_(self.decoder.weight, mode="fan_in", nonlinearity="relu")
        nn.init.zeros_(self.decoder.bias)

        # self.decoder = nn.Sequential(decoder, nn.Unflatten(1, (self._predicted_frames, self._output_channels)))# , nn.Sigmoid()) # Sigmoid shouldn't be used, as cross entropy expects logits and does internal softmax
        self.optimiser = optim.Adam(self.parameters(), lr=self._learning_rate)
        self._built = True

    def __init__(self, output_class_sizes, dropout=0.2, device="cuda", **kwargs):
        super().__init__()
        self.optimiser = None
        self._built = False
        self.name = "TCN"
        self.device = device
        self.dropout = dropout
        if output_class_sizes is not None:
            self.from_hyperparams(**({"output_class_sizes": output_class_sizes} | kwargs))

    def forward(self, x, mask=None, features_first=False):
        assert self._built

        # print(f"Model Input Tensor shape: {x.shape}")
        if not features_first:
            x = x.transpose(1,2)
        
        # TCN layers
        layer_out = x
        masked_out = mask
        for layer in self.layers:
            layer_out, masked_out = layer(layer_out, masked_out)
        # print(f"Blocks Output Tensor shape: {res.shape}")
        
        # Classification
        if self._predicted_frames == layer_out.shape[-1]:
            predicted = layer_out
        else:
            predicted = layer_out[..., -self._predicted_frames:]

        # print(f"Taking the Last {self._predicted_frames} frames: {predicted.shape} - expecting Batch x Channels x Predicted Frames")
        res = self.decoder(predicted)
        # print(f"Model Output Tensor shape: {res.shape}")
        return res.transpose(1,2)

####  Data loading and reporting  ####
def build_phase_confusion_matrix(labels, predictions, sequence_lengths, annotations, confusion_matrix):
    for i, (name, class_size, output_matrix, trial_level_metrics, get_groups) in enumerate(confusion_matrix):
        sequence_start = 0
        for j, annotation in enumerate(annotations):
            groups = get_groups(annotation)
            sequence_end = int(sequence_lengths[j])
            sequence_labels = labels[i][sequence_start:sequence_end]
            sequence_output = predictions[i][sequence_start:sequence_end]
            sequence_start = sequence_start + sequence_end
            for g in groups:
                output_matrix[g]["ACTUAL"].extend(sequence_labels)
                output_matrix[g]["PREDICTION"].extend(sequence_output)
                # trial_key = annotation["TRIAL_KEY"]
                # if trial_key not in trial_level_metrics[g]:
                #     trial_level_metrics[g][trial_key] = {
                #         "Any-hit": 0,
                #         "Window Any-hit": 0,
                #         "Frames": 0,
                #         "False-Positives": 0,
                #         "Pointing Window Count": 0
                #     }
                # match class_size:
                #     case 1:
                #         anyhit_labels = [1.]
                #     case 3 if "POINTING_PHASE_NUMERIC" in name:
                #         anyhit_labels = [2.]
                #     case 3 if not "POINTING_PHASE_NUMERIC" in name:
                #         anyhit_labels = [1.,2.]
                #     case 5:
                #         anyhit_labels = [2.,5.]
                # hit_indices = np.isin(sequence_labels, anyhit_labels)
                # fp_indices = (~hit_indices & np.isin(sequence_output, anyhit_labels))
                # fp_frames = np.sum(fp_indices)

                # trial_level_metrics[g][trial_key]["Frames"] = trial_level_metrics[g][trial_key]["Frames"] + sequence_labels.shape[0]

                # if fp_frames > 0:
                #     trial_level_metrics[g][trial_key]["False-Positives"] = trial_level_metrics[g][trial_key]["False-Positives"] + fp_frames
                
                # pointing_present = np.any(sequence_labels[hit_indices])
                # if pointing_present:
                #     trial_level_metrics[g][trial_key]["Pointing Window Count"] = trial_level_metrics[g][trial_key]["Pointing Window Count"] + 1
                #     hit = np.any(sequence_labels[hit_indices] == sequence_output[hit_indices])

                #     if hit:
                #         trial_level_metrics[g][trial_key]["Window Any-hit"] = trial_level_metrics[g][trial_key]["Window Any-hit"] + 1
                #         trial_level_metrics[g][trial_key]["Any-hit"] = 1
                

def plot_phase_confusion_matrix(plot_dir, idx, plots, lpocv_average=False):
    # reset
    if plot_dir is None:
        for name, class_size, output_matrix, trial_level_metrics, _ in plots:
            for k in output_matrix.keys():
                output_matrix[k]["ACTUAL"] = []
                output_matrix[k]["PREDICTION"] = []
                trial_level_metrics[k] = {}
        return
    
    if not isdir(plot_dir):
        mkdir(plot_dir)

    cmap = 'bone'
    norm = mpl.colors.Normalize(vmin=0., vmax=1.)
    overall_stats_labels = ["Class","Behaviour","Accuracy","Precision","Recall","MacroF1-Score"]
    overall_stats = []

    ## Process Per-Frame Metrics and Confusion matrix
    fig, axes = plt.subplots(ncols=np.max([len(cm.keys()) for n, c, cm, tlm, _ in plots]), nrows=len(plots), figsize=(16,9), sharex=True, sharey=True)
    fig.suptitle("Phase Confusion Matrices")
    for i, (name, class_size, output_matrix, trial_level_metrics, _) in enumerate(plots):
        match class_size:
            case 1:
                class_labels = ["NULL", "POINTING"]
            case 3 if "POINTING_PHASE_NUMERIC" in name:
                class_labels = ["NULL", "START", "HOLD"]
            case 3 if not "POINTING_PHASE_NUMERIC" in name:
                class_labels = ["NULL", "LEFT_POINTING", "RIGHT_POINTING"]
            case 5:
                class_labels = ["NULL", "LEFT_START", "LEFT_HOLD", "RIGHT_START", "RIGHT_HOLD"]
        output_stats = []
        for j, k in enumerate(output_matrix.keys()):
            if type(axes) is np.ndarray:
                if len(axes.shape) == 1:
                    ax = axes[j]
                else:
                    ax = axes[i, j]
                ax.set_title(k)
            else: 
                ax = axes
                ax.set_title("Overall")

            predictions_present = len(output_matrix[k]["ACTUAL"]) > 0 and len(output_matrix[k]["PREDICTION"]) > 0
            if predictions_present:
                conf_mat = ConfusionMatrixDisplay.from_predictions(
                    output_matrix[k]["ACTUAL"], 
                    output_matrix[k]["PREDICTION"],
                    labels=[i for i in range(len(class_labels))],
                    display_labels=class_labels,
                    values_format=".2f",
                    normalize="true",
                    colorbar=False,
                    cmap=cmap,
                    xticks_rotation="vertical",
                    im_kw={'cmap': cmap, 'norm': norm}
                )
                conf_mat.plot(ax=ax, colorbar=False, cmap=cmap, im_kw={'cmap': cmap, 'norm': norm}, xticks_rotation='vertical')
                accuracy = balanced_accuracy_score(output_matrix[k]["ACTUAL"], output_matrix[k]["PREDICTION"])
                prec, recall, fscore, _ = precision_recall_fscore_support(
                    output_matrix[k]["ACTUAL"], 
                    output_matrix[k]["PREDICTION"], 
                    labels=[0] if "NOT" in k else [i for i in range(len(class_labels))], 
                    average='macro',
                    zero_division=0
                )
                output_stats.append({
                    overall_stats_labels[0]: name,
                    overall_stats_labels[1]: k,
                    overall_stats_labels[2]: accuracy,
                    overall_stats_labels[3]: prec,
                    overall_stats_labels[4]: recall,
                    overall_stats_labels[5]: fscore
                })
            else:
                # plt.setp(ax, xlim=(0,1.), ylim=(0,1.))
                # ax.set_aspect(aspect='equal', anchor='C', adjustable='box')
                ax.text(0.5, 0.5, "N/A")

                ax.set_xlabel("Predicted Label")
                # ax.set_ylabel("True Label")

                ax.get_xaxis().set_ticks([])
                ax.get_yaxis().set_ticks([])

            if j == 0:
                ax.set_ylabel(f"{name} - {ax.get_ylabel()}")
            # ax.get_images()[0].set_clim(0, 1)
        output_stats = pd.DataFrame(output_stats, columns=overall_stats_labels)
        if lpocv_average:
            output_stats_values = output_stats.loc[:, overall_stats_labels[2:]].mean(axis=0, numeric_only=True).values
            output_stats = pd.DataFrame({
                overall_stats_labels[0]: name,
                overall_stats_labels[1]: "LPOCV_MEAN",
                overall_stats_labels[2]: output_stats_values[0],
                overall_stats_labels[3]: output_stats_values[1],
                overall_stats_labels[4]: output_stats_values[2],
                overall_stats_labels[5]: output_stats_values[3]
            }[[name, "LPOCV_MEAN", *output_stats]], columns=overall_stats_labels)
        overall_stats.append(output_stats)

    fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axes, cax=None, orientation='vertical', location='right', fraction=.1)

    # Log Stats
    overall_stats = overall_stats[0] if len(overall_stats) < 2 else pd.concat(overall_stats, axis=0, ignore_index=True)
    overall_stats.to_csv(join(plot_dir, f"{idx}-OverallClassificationStats.csv"), index=False)
    # with open(join(plot_dir, f"{idx}-OverallClassificationStats.csv"), 'w') as overall_err_stats_file:
    #     overall_err_stats_file.write("\n".join(overall_stats))

    fig.savefig(join(plot_dir, f"{idx}-ConfusionMatrix.png"))
    plt.close(fig)

    ## Process Trial Level Metrics
    # fig, axes = plt.subplots(ncols=np.max([len(cm.keys()) for n, c, cm, tlm, _ in plots]), nrows=len(plots), figsize=(16,9), sharex=True, sharey=True)
    # fig.suptitle("Phase Confusion Matrices")
    # for i, (name, class_size, output_matrix, trial_level_metrics, _) in enumerate(plots):
    #     behaviour_trial_metrics = { k: {
    #         "Average Per Window Hit": 0,
    #         "Hits": [],
    #         "Misses": [],
    #         "False-Positive Rate": 0
    #         } for k in trial_level_metrics.keys()
    #     }
    #     for tlm_g in trial_level_metrics.keys():
    #         hits = []
    #         misses = []
    #         fp_rate = []
    #         trial_count = []
    #         for t_id, tlm in trial_level_metrics[tlm_g].items():
    #             tlm["Any-hit"]

# How to extract features and labels from the data
def get_features(dataframe, in_features, out_features, expected_sequence_length, predicted_frames = -1, cadence=1, log=None):
    # shape_logs = []
    # # filtered_dataframe = dataframe
    # shape_logs.append(f"Original dataframe shape {dataframe.shape}")
    # get class indexes from the single pointing phase column. Change to an N x C vector (where C is number of classes) with rows containing class probabilities if trying to predict likely class rather than specific class. Our data doesn't quite suit that, as we don't have fuzzy labels.
    
    sequence_length = dataframe.shape[0]
    # drop nan frames if we're expecting a fixed-length input (LSTM)
    if expected_sequence_length is not None:
        filtered_dataframe = dataframe.loc[~dataframe[in_features].isnull().any(axis=1), :]
        if filtered_dataframe.shape[0] != dataframe.shape[0]:
            save_logs(log, "WARNING", f"Dropped {dataframe.shape[0] - filtered_dataframe.shape[0]} NaN frames.")

        sequence_length = filtered_dataframe.shape[0]
    else:
        filtered_dataframe = dataframe

    output_frame = filtered_dataframe.loc[:, out_features]
    output_frame = output_frame.astype('float32')
    # shape_logs.append(f"output frame shape {output_frame.shape}")

    input_frame = filtered_dataframe.loc[:, in_features].astype('float32')
    
    # We want to pad the leading frames since we want to predict the last n valid frames
    if expected_sequence_length is not None and sequence_length < expected_sequence_length:
        input_frame = pad_tailing(input_frame, expected_sequence_length, index_cadence=cadence)
        output_frame = pad_tailing(output_frame, expected_sequence_length, index_cadence=cadence)
        save_logs(log, "WARNING", f"Window padded as frame count ({sequence_length}) doesn't match expected sequence length ({expected_sequence_length})")

    # trim output size to predicted frames, if set
    if predicted_frames > 0:
        output_frame = output_frame.iloc[-predicted_frames:, :]

    # float64_cols = list(input_frame.select_dtypes(include='float32'))
    # if len(float64_cols) > 0:
    #     input_frame[float64_cols] = input_frame.loc[:, float64_cols].astype('float32')

    # shape_logs.append(f"input frame shape post float64 => float32 conversion {input_frame.shape}")
    
    # Only want to throw an error if the predicted frames is the window size.
    if input_frame.shape[0] != output_frame.shape[0] and predicted_frames < 0:
        # print(f"Somehow the features ({input_frame.shape[0]}) and labels ({output_frame.shape[0]}) dataframes have different lengths... raw frame: {dataframe.shape}, filtered frame: {filtered_dataframe.shape}", "\n".join(shape_logs))
        save_logs(log, "ERROR", f"Input Frame ({input_frame.shape[0]}) and Output Frame ({output_frame.shape[0]}) have different lengths...")
        return None, None, None
    
    # print(input_frame.dtypes, output_frame.dtypes)
    nan_input_cols = np.any(np.isnan(input_frame), axis=0)
    nan_output_cols = np.any(np.isnan(output_frame), axis=0)
    if np.any(nan_input_cols) or np.any(nan_output_cols):
        # print(input_frame, output_frame)
        # print(f"Either the input or output contains fields with missing values. Input - {np.sum(nan_input_cols)} cols, Output - {np.sum(nan_output_cols)} cols")
        save_logs(log, "ERROR", f"Either the input or output contains fields with missing values. Input - {np.sum(nan_input_cols)} cols, Output - {np.sum(nan_output_cols)} cols")
        return None, None, None
    
    invalid_frame_for_batch = False
    if expected_sequence_length is not None and input_frame.shape[0] > expected_sequence_length:
        save_logs(log, "ERROR", f"Somehow ended-up with an input frame with more rows ({input_frame.shape}) than expected input window frame count ({expected_sequence_length}))")
        invalid_frame_for_batch = True
    if (predicted_frames > 0 and output_frame.shape[0] > predicted_frames) or (expected_sequence_length is not None and output_frame.shape[0] > expected_sequence_length):
        save_logs(log, "ERROR", f"Somehow ended-up with an output frame with more rows ({output_frame.shape}) than expected predicted frame count ({predicted_frames if predicted_frames > 0 else expected_sequence_length}))")
        invalid_frame_for_batch = True
    
    if invalid_frame_for_batch:
        return None, None, None

    # float64_cols = list(input_frame.select_dtypes(include='float64'))
    # if len(float64_cols) > 0:
    #     save_logs(log, "WARNING", f"Features with `Double' dtype are present even after converting to `Float'... {float64_cols}")

    return (input_frame.loc[:, in_features].astype('float32').values, output_frame.astype('float32').values, sequence_length, output_frame.index[0])


### Program Setup and Start
def main(checkpoint_dir, sample_rate, architecture, expected_trial_length, input_feature_lists, output_feature_list, skip_training, checkpoint_path, args):
    right_handed_data = lambda trial_annotations: trial_annotations[PointingDatasetBuilder.POINTING_HAND] == "RIGHT"
    easy_non_pointing_data = lambda trial_annotations: "NonPointingData" not in trial_annotations[PointingDatasetBuilder.DATASET_ID] or trial_annotations[PointingDatasetBuilder.BEHAVIOUR_INFO][1] in EASY_NON_POINTING
    moderate_non_pointing_data = lambda trial_annotations: "NonPointingData" not in trial_annotations[PointingDatasetBuilder.DATASET_ID] or trial_annotations[PointingDatasetBuilder.BEHAVIOUR_INFO][1] not in HARD_NON_POINTING
    
    def trials_filter(trial_annotations: dict, restriction_list: list[Callable[[dict], bool]]):
        return reduce(lambda acc, f: acc and f(trial_annotations), restriction_list, True)
    
    print(f"{basename(checkpoint_dir)} (PID: {getpid()}) - {torch.cuda.is_available()}")
    
    trial_extraction_log_file = join(checkpoint_dir, "trial_extraction_logs.tsv")
    gap_fill_log_file = join(checkpoint_dir, "gap_fill_logs.tsv")
    dataset_builder_logfile = join(checkpoint_dir, "dataset_builder_logs.tsv")

    restrictions = []
    if args.one_handed:
        print("Restricting data to only right handed")
        restrictions.append(right_handed_data)
        
    if args.moderate_nonpointing:
        print("Restricting data to only non-pointing gestures moderately similar to pointing")
        restrictions.append(moderate_non_pointing_data)
    elif args.easy_nonpointing:
        print("Restricting data to only non-pointing gestures not similar to pointing")
        restrictions.append(easy_non_pointing_data)

    trials = PointingDatasetBuilder.__fetchtrials__(args.training_data_dir, restrictions = None if len(restrictions) < 1 else lambda _, trial_annotations, restrictions=restrictions: trials_filter(trial_annotations, restrictions))
    print(f"Found {len(trials)} Trials")
    train_trials, validate_trials, test_trials, excluded_trial_groups = PointingDataset.lno_test_train_trial_split(
        trials, args.split/100.0,
        lambda a: a[PointingDatasetBuilder.DATASET_ID],
        lambda a: a[PointingDatasetBuilder.PARTICIPANT]
    )
    train_validate_trials = train_trials | validate_trials

    print(f"Taking {args.split}% of participants from each dataset:")
    print("\n".join(excluded_trial_groups))
    with open(dataset_builder_logfile, 'a') as dataset_builder_log:
        dataset_builder_log.write(f"Taking {args.split}% of participants from each dataset:")
        dataset_builder_log.write("\n".join(excluded_trial_groups))

    model = None
    output_features = [x[0] for x in output_feature_list]
    output_class_sizes = [(x[1], x[2]) for x in output_feature_list]
    match architecture:
        case "LSTM":
            model_builder = lambda: LSTMPointingRecognition(output_class_sizes)
        case "TCN":
            model_builder = lambda: TCNPointingRecognition(output_class_sizes)
        case "STGCN":
            model_builder = lambda: GraphPointingRecognition(output_class_sizes)
    if model_builder is not None:
        model = model_builder()
    
    confusion_matrix = []
    
    def get_groups(a):
        groups = ["OVERALL"]
        match a.get(PointingDatasetBuilder.BEHAVIOUR_INFO, [None, "NOT POINTING"])[1]:
            case "HIPFIRE" | "HIP-FIRE":
                groups.append("HIPFIRE")
            case "PROXIMAL":
                groups.append("PROXIMAL")
            case "OUTSTRETCHED":
                groups.append("OUTSTRETCHED")
            case _:
                groups.append("NOT POINTING")
        return groups

    for of, of_size, _ in output_feature_list:
        cm = {
            "OVERALL": {
                "ACTUAL": [],
                "PREDICTION": []
            },
            "HIPFIRE": {
                "ACTUAL": [],
                "PREDICTION": []
            },
            "PROXIMAL": {
                "ACTUAL": [],
                "PREDICTION": []
            },
            "OUTSTRETCHED": {
                "ACTUAL": [],
                "PREDICTION": []
            },
            "NOT POINTING": {
                "ACTUAL": [],
                "PREDICTION": []
            }
        }
        tlm = {
            "OVERALL": {},
            "HIPFIRE": {},
            "PROXIMAL": {},
            "OUTSTRETCHED": {},
            "NOT POINTING": {}
        }
        confusion_matrix.append((of, of_size, cm, tlm, get_groups))

    report_func = (
        lambda plot_dir, idx, cm=confusion_matrix: plot_phase_confusion_matrix(plot_dir, idx, cm),
        lambda labels, predictions, sequence_lengths, annotations, cm=confusion_matrix: build_phase_confusion_matrix(labels, predictions, sequence_lengths, annotations, cm),
    )
    
    # Perform parameter tuning, or load last hyper_params.
    hyperparams = halving_random_parameter_search(
        model, model_builder, args.training_data_dir, input_feature_lists, output_features, expected_trial_length, sample_rate, 
        checkpoint_dir, args.cache_limit, get_features, lambda hp: PointingDatasetBuilder.CONTAINS_GESTURE, 
        report_func=report_func, trials=train_validate_trials, batch_size=args.batch_size, halving_rounds=args.halving_rounds, 
        max_dataset_ratio=args.halving_ratio, max_epoch_count=args.halving_epochs, halving_factor=args.halving_factor, 
        allow_padded_trials=(args.padding_allowed or args.lstm), lr=args.learning_rate, overlapping=args.overlapping, omit_nearby_windows=True
    )
    
    input_features = hyperparams.get("input_features", input_feature_lists[0])
    print(f"  | Using {len(input_features)} input features")

    model.from_hyperparams(**hyperparams)
    model.build_network()
    optimiser = model.optimiser
    padding = model.packed
    sample_rate = sample_rate if sample_rate else 1
    data_cache = OrderedDict()
    nan_strategy = model.nan_strategy(input_features, output_features, gap_fill_log_file, expected_trial_length)
    collate_func = lambda data_tuple: PointingDataset.collate(data_tuple, expected_trial_length//sample_rate, hyperparams.get("window_size", -1), hyperparams.get('predicted_frames', -1))

    print("  | {0} Model created with following HyperParams:\n{1}".format(architecture, '\n  |   '.join([f'{k}: {v if k != "input_features" else len(v)}' for k, v in hyperparams.items()])))
    # summary(model, (expected_sequence_length, len(hyperparams["input_features"])))

    if checkpoint_path is not None:
        if checkpoint_path.name.endswith(".pt2"):
            print(f"Loading checkpoint from: {checkpoint_path}")
            checkpoint_data = torch.load(checkpoint_path, weights_only=True)
            model.load_state_dict(checkpoint_data[ModelKeys.MODEL_WEIGHTS])
            optimiser.load_state_dict(checkpoint_data[ModelKeys.OPTIMISER_STATE])
            print(f"Model weights loaded for epoch: {checkpoint_data[ModelKeys.EPOCH_NUM]}")
        else:
            print(f"Loading model weights from: {checkpoint_path}")
            model.load_state_dict(torch.load(checkpoint_path, weights_only=True))
    model.train(True)

    epoch_count = args.training_epochs
    checkpoint_dir_path = checkpoint_dir.as_posix()
    batch_err_log_path = f"{checkpoint_dir_path}/" if checkpoint_dir_path[-1] != '/' else checkpoint_dir_path
    test_batch_err_log_path = f"{batch_err_log_path}test_batch_err.log"
    if not skip_training:
        # dataset construction (dataframes are loaded lazily (only when needed) and cached (can limit number loaded, exchanging mem usage for CPU))
        train_dataset_builder = PointingDatasetBuilder(
            args.training_data_dir,
            data_cache,
            nan_strategy,
            lambda df, trial_key: get_features(df, input_features, output_features, hyperparams.get("window_size", expected_trial_length // sample_rate) if (args.lstm or args.padding_allowed) else None, hyperparams.get("predicted_frames", -1), cadence=sample_rate, log=(trial_extraction_log_file, trial_key)), 
            hyperparams.get("predicted_frames", -1), 
            hyperparams.get("window_size", -1), 
            args.cache_limit,
            allow_padded_trials=args.padding_allowed,
            frame_restrictions=PointingDatasetBuilder.CONTAINS_GESTURE,
            overlapping=args.overlapping,
            sample_rate=sample_rate,
            trials=train_trials
        )
        with Progress(transient=True) as p_bar:
            train_dataset, train_dataset_breakdown, train_excluded_breakdown = train_dataset_builder.build(progress_bar=p_bar, log_file=dataset_builder_logfile)

        validate_dataset_builder = PointingDatasetBuilder(
            args.training_data_dir,
            data_cache,
            nan_strategy,
            lambda df, trial_key: get_features(df, input_features, output_features, hyperparams.get("window_size", expected_trial_length // sample_rate) if (args.lstm or args.padding_allowed) else None, hyperparams.get("predicted_frames", -1), cadence=sample_rate, log=(trial_extraction_log_file, trial_key)), 
            hyperparams.get("predicted_frames", -1), 
            hyperparams.get("window_size", -1), 
            args.cache_limit,
            allow_padded_trials=args.padding_allowed,
            frame_restrictions=PointingDatasetBuilder.CONTAINS_GESTURE,
            overlapping=args.overlapping,
            sample_rate=sample_rate,
            trials=validate_trials
        )
        with Progress(transient=True) as p_bar:
            validate_dataset, validate_dataset_breakdown, validate_excluded_breakdown = validate_dataset_builder.build(progress_bar=p_bar, log_file=dataset_builder_logfile)

        train_loader = DataLoader(train_dataset, args.batch_size, sampler=torch.utils.data.SubsetRandomSampler(np.arange(len(train_dataset))), collate_fn=collate_func)
        validation_loader = DataLoader(validate_dataset, 1, sampler=torch.utils.data.SubsetRandomSampler(np.arange(len(validate_dataset))), collate_fn=collate_func)
        with Progress(transient=True) as p_bar:
            _, output_dir = train_model(model, (train_loader, validation_loader), optimiser, checkpoint_dir, epoch_count = epoch_count, last_checkpoint_path = checkpoint_path, plot_dir = checkpoint_dir, p_bar=p_bar, patience=5, report_func=report_func, batch_err_log_dir=batch_err_log_path)
    else:
        output_dir = dirname(checkpoint_path)
        print("  | Skipping model training")

    test_logs_path = join(output_dir, "TestLoss.csv")
    if not isfile(test_logs_path):
        test_dataset_builder = PointingDatasetBuilder(
            args.training_data_dir,
            data_cache,
            nan_strategy,
            lambda df, trial_key: get_features(df, input_features, output_features, hyperparams.get("window_size", expected_trial_length // sample_rate) if (args.lstm or args.padding_allowed) else None, hyperparams.get("predicted_frames", -1), cadence=sample_rate, log=(trial_extraction_log_file, trial_key)), 
            hyperparams.get("predicted_frames", -1), 
            hyperparams.get("window_size", -1), 
            args.cache_limit,
            allow_padded_trials=args.padding_allowed,
            frame_restrictions=PointingDatasetBuilder.CONTAINS_GESTURE,
            overlapping=True,
            omit_nearby_windows=False,
            sample_rate=sample_rate,
            trials=test_trials
        )
        test_dataset = None
        with Progress() as p_bar:
            test_dataset, test_dataset_breakdown, test_excluded_breakdown = test_dataset_builder.build(progress_bar=p_bar, log_file=dataset_builder_logfile)
        test_loader = DataLoader(test_dataset, 1, sampler=torch.utils.data.SubsetRandomSampler(np.arange(len(test_dataset))), collate_fn=collate_func)

        model.eval()
        # # disable gradients
        # for param in model.parameters():
        #     param.requires_grad_(False)
        average_test_loss = 1_000_000
        running_tloss = 0

        with torch.no_grad(), Progress() as p_bar:
            t_task = p_bar.add_task(f"  | Evaluating Model on Testing Data.", total=len(test_loader))

            for i, tdata in enumerate(test_loader):
                tinputs, tlabels, tseq_lengths, annotations, dropped = tdata
                if len(dropped) > 0:
                    print(f"{len(dropped)} trials were dropped from the batch, check logs for cause - {dropped}")
                    if test_batch_err_log_path is not None and isdir(dirname(test_batch_err_log_path)):
                        with open(test_batch_err_log_path, 'a') as batch_err_log_file:
                            batch_err_log_file.writelines(dropped)
                    continue

                tinputs = tinputs.to("cuda:0")
                tlabels = tlabels.to("cuda:0")

                if padding:
                    tprediction = model(tinputs, tseq_lengths)
                else:
                    tprediction = model(tinputs)

                tloss = model.calc_loss(tprediction, tlabels, tseq_lengths if model.packed else None, annotations, report_func[1])
                running_tloss += tloss
                p_bar.advance(t_task, advance=1)

        report_func[0](output_dir, "Test")
        average_test_loss = running_tloss / (i+1)
        print(f"    | Loss - test: {average_test_loss:.4f}")
        with open(test_logs_path, 'w') as test_loss_file:
            test_loss_file.write(f"Test,{average_test_loss}\n")
    else:
        print(f"Model already evaluated against test set: {test_logs_path}")
    
    lpocv_dataset_builder = PointingDatasetBuilder(
        args.training_data_dir,
        data_cache,
        nan_strategy,
        lambda df, trial_key: get_features(df, input_features, output_features, hyperparams.get("window_size", expected_trial_length // sample_rate) if (args.lstm or args.padding_allowed) else None, hyperparams.get("predicted_frames", -1), cadence=sample_rate, log=(trial_extraction_log_file, trial_key)), 
        hyperparams.get("predicted_frames", -1), 
        hyperparams.get("window_size", -1), 
        args.cache_limit,
        allow_padded_trials=args.padding_allowed,
        frame_restrictions=PointingDatasetBuilder.CONTAINS_GESTURE,
        overlapping=True,
        omit_nearby_windows=True,
        sample_rate=sample_rate,
        trials=train_validate_trials
    )
    lpocv_dataset = None
    with Progress(transient=True) as p_bar:
        lpocv_dataset, lpocv_dataset_breakdown, lpocv_excluded_breakdown = lpocv_dataset_builder.build(progress_bar=p_bar, log_file=dataset_builder_logfile)
    
    if lpocv_dataset is not None:
        print("Running LPOCV model evaluation")
        lpocv_folds = lpocv_dataset.nested_leavepout_split(
            3, 
            lambda a: a[PointingDatasetBuilder.DATASET_ID],
            lambda a: a[PointingDatasetBuilder.PARTICIPANT]
        )

        lpocv_queue = Queue()
        confusion_matrix = []
        for of, of_size, _ in output_feature_list:
            cm = {
                f"{i}": {
                    "ACTUAL": [],
                    "PREDICTION": []
                } for i in range(len(lpocv_folds))
            }
            tlm = {
                f"{i}": {} for i in range(len(lpocv_folds))
            }
            confusion_matrix.append((of, of_size, cm, tlm, lambda i: [f"{i}"]))

        def process_lpocv_fold(fold_idx, lpocv_dataset, train_indices, validate_indices, confusion_matrix, lpocv_queue, p_bar):
            try:
                lpocv_build_func = lambda labels, predictions, sequence_lengths, annotations, cm=confusion_matrix: build_phase_confusion_matrix(labels, predictions, sequence_lengths, fold_idx, cm)
                lpocv_train_loader = DataLoader(lpocv_dataset, args.batch_size, sampler=torch.utils.data.SubsetRandomSampler(train_indices), collate_fn=collate_func)
                model = model_builder()
                model.train()
                model.build_network(hyperparams)
                lpocv_validate_loader = DataLoader(lpocv_dataset, args.batch_size, sampler=torch.utils.data.SubsetRandomSampler(validate_indices), collate_fn=collate_func)
                train_model(model, (lpocv_train_loader, lpocv_validate_loader), model.optimiser, None, epoch_count=15, last_checkpoint_path=None, plot_dir=None, p_bar=p_bar, patience=5, batch_err_log_dir=batch_err_log_path, fold_idx=fold_idx)
                model.eval()
                with torch.no_grad():
                    v_task = p_bar.add_task(f"    | Evaluating LPOCV({fold_idx}) Model On Validation Data.", total=validate_indices.shape[0])
                    for i, vdata in enumerate(lpocv_validate_loader):
                        vinputs, vlabels, vseq_lengths, vannotations, vdropped = vdata
                        if len(vdropped) > 0:
                            print(f"{len(vdropped)} trials were dropped from the batch, check logs for cause - {vdropped}")

                        vinputs = vinputs.to("cuda:0")
                        vlabels = vlabels.to("cuda:0")

                        if model.packed:
                            vprediction = model(vinputs, vseq_lengths)
                        else:
                            vprediction = model(vinputs)

                        _vloss = model.calc_loss(vprediction, vlabels, vseq_lengths if model.packed else None, vannotations, lpocv_build_func)
                        p_bar.advance(v_task, advance=1)
                lpocv_queue.put((fold_idx, None))
            except Exception as e:
                lpocv_queue.put((fold_idx, e))

        lpocv_plot_func = lambda plot_dir, idx, cm=confusion_matrix: plot_phase_confusion_matrix(plot_dir, idx, cm, lpocv_average=True)
        with ThreadPoolExecutor(max_workers=6) as executor, Progress(transient=True) as p_bar:
            futures = [
                executor.submit(process_lpocv_fold, fold_idx, lpocv_dataset, train_indices, validate_indices, confusion_matrix, lpocv_queue, p_bar)
                for fold_idx, (train_indices, validate_indices, fields) in enumerate(lpocv_folds)
            ]
        
            for future in as_completed(futures):
                future_except = future.exception()
                if future_except is not None:
                    print(f"Future Failed: {''.join(traceback.format_exception(future_except))}")
                while not lpocv_queue.empty():
                    fold_idx, exception = lpocv_queue.get()
                    if exception is not None:
                        print(f"LPOCV Fold {fold_idx} could not be performed:\n{''.join(traceback.format_exception(exception))}")
        
        lpocv_plot_func(output_dir, "LPOCV")
        
def process_args():
    parser = argparse.ArgumentParser(description="Train models for predicting when pointing occurs", fromfile_prefix_chars='@')
    parser.add_argument("-d", "--training_data_dir",        type=Path, nargs="+",   help="Path to directory containing training data.")
    parser.add_argument("-i", "--input_features",           type=Path, nargs="+",   help="Paths to files containing input features",        default=None)
    parser.add_argument("-o", "--output_features",          type=Path, nargs="?",   help="Path to file containing output features",         default=None)
    parser.add_argument("-e", "--export_dir",               type=Path, nargs="?",   help="Path to directory to save checkpoints",           default=None)
    parser.add_argument("-s", "--split",                    type=int,  nargs="?",   help="Percentage of trials for testing.",               default=20)
    parser.add_argument("-c", "--cache_limit",              type=int,               help="Size of cache for trial data.",                   default=1024)
    parser.add_argument("-b", "--batch_size",               type=int,               help="Size of batches for training",                    default=128)
    parser.add_argument("-r", "--resample",                 type=int,  nargs="?",   help="Factor with which to downsample data.",           default=None)
    parser.add_argument("-p", "--padding_allowed",          default=False, action='store_const', const=True, help="Allow trials shorter than window to be padded")
    parser.add_argument("--training_epochs",                type=int,  nargs="?",   help="How many epochs to train for",                    default=250)
    parser.add_argument("--halving_rounds",                 type=int,  nargs="?",   help="How many halving rounds to run during parameter optimisation.",           default=5)
    parser.add_argument("--halving_ratio",                  type=float,nargs="?",   help="How much of the dataset to use during parameter tuning",           default=0.4)
    parser.add_argument("--halving_epochs",                 type=int,  nargs="?",   help="How many epochs during parameter tuning",         default=10)
    parser.add_argument("--halving_factor",                 type=float,nargs="?",   help="How much to decrease the budget for each preceeding halving round. Must be greater than 1.",         default=1.4)
    parser.add_argument("--learning_rate",                  type=float,nargs="?",   help="Learning rate for model training",                default=0.01)
    parser.add_argument("--lstm",                                                   help="Use LSTM network",                                default=False, action='store_const', const=True)
    parser.add_argument("--tcn",                                                    help="Use TCN network",                                 default=False, action='store_const', const=True)
    parser.add_argument("--stgcn",                                                  help="Use STGCN network",                               default=False, action='store_const', const=True)
    parser.add_argument("--overlapping",                                            help="Use overlapping sliding windows",                 default=False, action='store_const', const=True)
    parser.add_argument("--resume",                                                 help="Pick-up from last run model",                     default=False, action='store_const', const=True)
    parser.add_argument("--checkpoint",                     type=Path, nargs="?",   help="Pick-up from a specific checkpoint",              default=None)
    parser.add_argument("--eval_only",                                              help="Load model provided with --checkpoint without continuing training and evaluate it.", default=False, action='store_const', const=True)
    parser.add_argument("-1", "--one_handed",               default=False, action='store_const', const=True, help="Restrict data to just one handed")
    parser.add_argument("--easy_nonpointing",               default=False, action='store_const', const=True, help="Restrict Non-Pointing Data to Easy to distinguish")
    parser.add_argument("--moderate_nonpointing",           default=False, action='store_const', const=True, help="Restrict Non-Pointing Data to moderately hard to distinguish")
    args = parser.parse_args()

    checkpoint_dir = None
    checkpoint_path = None
    if args.checkpoint:
        if args.checkpoint.name.endswith(".pt") or args.checkpoint.name.endswith(".pt2"):
            checkpoint_path = args.checkpoint
            checkpoint_dir = checkpoint_path.parent
        else:
            checkpoint_dir = args.checkpoint
    elif args.resume:
        last_trained_model_dir = sorted(listdir(args.export_dir), reverse=True)
        if len(last_trained_model_dir) < 1:
            print(f"Unable to locate any models in the provide export_dir: {args.export_dir}")
            parser.print_help()
            exit()
        checkpoint_dir = Path(join(args.export_dir, last_trained_model_dir[0]))

        checkpoint_path = sorted([d for d in listdir(checkpoint_dir) if d.endswith(".pt") or d.endswith(".pt2")], key=lambda f: int(f[7:-4 if f.endswith(".pt2") else -3]), reverse=True)
        if len(checkpoint_path) < 1:
            print("No prior checkpoint exists, will create new dir for output.")
            # empty_model_dir = last_trained_model_dir
            checkpoint_path = None
        else:
            checkpoint_path = Path(join(checkpoint_dir, checkpoint_path[0]))

    if checkpoint_dir is not None:
        args_file = join(checkpoint_dir, "args.txt")
        args = parser.parse_args([f'@{args_file}'])

    # if empty_model_dir:
    #     rmdir(empty_model_dir)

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